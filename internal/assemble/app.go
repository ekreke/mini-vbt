package assemble

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"gopkg.in/yaml.v3"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/hal"
	"github.com/ekreke/mini-vbt/internal/harness"
	"github.com/ekreke/mini-vbt/internal/kinematics"
	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/server"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
	"github.com/ekreke/mini-vbt/internal/ui"
	"github.com/ekreke/mini-vbt/internal/vision"
	"github.com/ekreke/mini-vbt/internal/vision/markerless"
	"github.com/ekreke/mini-vbt/web"
)

const defaultManualPixelsPerMeter = 400.0

// App orchestrates all mini-vbt subsystems: HAL acquisition, VBT/ROM kinematics,
// SQLite persistence, multimodal LLM coaching, gRPC/grpc-gateway API, O5 Harness/MCP tools,
// and the embedded LAN web dashboard.
type App struct {
	cfg     model.AppConfig
	version string
	clk     clock.Clock

	store    *storage.SQLiteStore
	llmProv  llm.Provider
	bundle   hal.Bundle
	lockHeld atomic.Bool

	mgr     *session.Manager
	hub     *server.TelemetryHub
	harness *harness.Registry

	grpcServer *grpc.Server
	httpServer *http.Server

	stateMu    sync.RWMutex
	scaleCal   vision.ScaleCalibration
	tiltCal    model.CameraTiltCalibration
	currentFPS float64

	trackerMu       sync.Mutex
	tracker         *vision.VBTTracker
	markerlessCoord *markerless.Coordinator
	personProvider  *NPUPersonProvider
	poseParser      *vision.PoseParser
	romEngine       *kinematics.ROMEngine

	camMu          sync.Mutex
	npuMu          sync.Mutex
	calMu          sync.Mutex
	runMu          sync.Mutex
	started        bool
	stopped        bool
	grpcLis        net.Listener
	httpLis        net.Listener
	grpcAddr       string
	httpAddr       string
	pipelineCancel context.CancelFunc
	httpBaseCancel context.CancelFunc
	wg             sync.WaitGroup
	errCh          chan error
	exitCh         chan struct{}
	lcdCtrl        *LCDController
}

// LoadConfig reads a YAML (or JSON) AppConfig file overlaid onto DefaultAppConfig and validates it.
func LoadConfig(path string) (model.AppConfig, error) {
	cfg := model.DefaultAppConfig()
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return cfg, cfg.Validate()
	}
	raw, err := os.ReadFile(trimmed)
	if err != nil {
		return model.AppConfig{}, fmt.Errorf("assemble: read config %q: %w", trimmed, err)
	}
	if err := yaml.Unmarshal(raw, &cfg); err != nil {
		return model.AppConfig{}, fmt.Errorf("assemble: parse config %q: %w", trimmed, err)
	}
	if err := cfg.Validate(); err != nil {
		return model.AppConfig{}, fmt.Errorf("assemble: validate config %q: %w", trimmed, err)
	}
	return cfg, nil
}

// NewApp wires all hardware, vision, kinematics, storage, LLM, session, and server components.
func NewApp(ctx context.Context, cfg model.AppConfig, version string) (*App, error) {
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("assemble: invalid config: %w", err)
	}
	if strings.TrimSpace(version) == "" {
		version = server.DefaultVersion
	}

	clk := clock.NewMonotonicClock()

	store, err := storage.NewSQLiteStore(ctx, cfg.SQLitePath)
	if err != nil {
		return nil, fmt.Errorf("assemble: init sqlite store: %w", err)
	}
	cleanup := func() {
		_ = store.Close()
	}

	apiKey := ""
	if envName := strings.TrimSpace(cfg.LLM.APIKeyEnv); envName != "" {
		apiKey = os.Getenv(envName)
	}
	llmProv, err := llm.NewProvider(cfg.LLM, apiKey)
	if err != nil {
		cleanup()
		return nil, fmt.Errorf("assemble: init llm provider: %w", err)
	}

	bundle, lockHeld, err := BuildHALBundle(ctx, cfg, clk)
	if err != nil {
		cleanup()
		return nil, err
	}
	cleanupAll := func() {
		if bundle.Camera != nil {
			_ = bundle.Camera.Close()
		}
		if bundle.NPU != nil {
			_ = bundle.NPU.Close()
		}
		if bundle.IMU != nil {
			_ = bundle.IMU.Close()
		}
		if lockHeld && bundle.Lock != nil {
			_ = bundle.Lock.Release()
		}
		_ = store.Close()
	}

	advisor := session.NewRecoveryAdvisor(session.DefaultRecoveryConfig(), store, nil, llmProv)
	reporter := session.NewReporter(session.DefaultReporterConfig(), store, llmProv)
	mgr, err := session.NewManager(
		store,
		session.WithClock(clk),
		session.WithRecoveryAdvisor(advisor),
		session.WithReporter(reporter),
	)
	if err != nil {
		cleanupAll()
		return nil, fmt.Errorf("assemble: init session manager: %w", err)
	}

	hub := server.NewTelemetryHub(server.DefaultHubBufferSize)
	reg, err := harness.NewRegistry(mgr, hub)
	if err != nil {
		cleanupAll()
		return nil, fmt.Errorf("assemble: init harness registry: %w", err)
	}

	trackerMode := cfg.EffectiveTrackerMode()
	var initialScale vision.ScaleCalibration
	if trackerMode == model.TrackerModeDetector {
		initialScale, _ = vision.NewManualScaleCalibration(defaultManualPixelsPerMeter, clk.NowNS())
	}

	app := &App{
		cfg:        cfg,
		version:    version,
		clk:        clk,
		store:      store,
		llmProv:    llmProv,
		bundle:     bundle,
		mgr:        mgr,
		hub:        hub,
		harness:    reg,
		scaleCal:   initialScale,
		tracker:    vision.NewVBTTracker(initialScale, model.CameraTiltCalibration{}, vision.DefaultTrackerConfig()),
		poseParser: vision.NewPoseParser(vision.DefaultPoseParserConfig()),
		romEngine:  kinematics.NewROMEngine(kinematics.DefaultROMEngineConfig()),
		errCh:      make(chan error, 2),
		exitCh:     make(chan struct{}, 1),
	}
	app.lockHeld.Store(lockHeld)

	if trackerMode == model.TrackerModeMarkerless {
		// Only enable multi-person pose gating when a real pose provider is present; unannotated
		// offline replays attach a no-op MockNPU that must not starve single-person markerless tracking.
		hasPoseProvider := bundle.NPU != nil &&
			!(cfg.HALMode == model.HALModeReplay && strings.TrimSpace(cfg.ReplayAnnotationsPath) == "")

		coordCfg := markerless.DefaultConfig()
		coordCfg.EnableMultiPerson = hasPoseProvider

		var provider markerless.PersonProvider
		if hasPoseProvider {
			app.personProvider = NewNPUPersonProvider(
				&app.npuMu,
				func() hal.NPU { return app.bundle.NPU },
				NPUPersonProviderConfig{
					NPUPoseIntervalMS: cfg.NPUPoseIntervalMS,
					EnableAsyncPose:   cfg.EnableAsyncPose,
				},
			)
			provider = app.personProvider
		}

		frameW := cfg.CameraWidth
		frameH := cfg.CameraHeight
		if bundle.Camera != nil {
			info := bundle.Camera.Info()
			if info.Width > 0 && info.Height > 0 {
				frameW = info.Width
				frameH = info.Height
			}
		}
		coord, coordErr := markerless.NewCoordinator(coordCfg, frameW, frameH, provider)
		if coordErr != nil {
			if app.personProvider != nil {
				app.personProvider.Close()
			}
			cleanupAll()
			return nil, fmt.Errorf("assemble: init markerless coordinator: %w", coordErr)
		}
		app.markerlessCoord = coord
	}

	cleanupApp := func() {
		if app.markerlessCoord != nil {
			app.markerlessCoord.Close()
		}
		if app.personProvider != nil {
			app.personProvider.Close()
		}
		cleanupAll()
	}

	// Run initial resting gravity tilt estimation when enabled and IMU is open.
	if cfg.EnableIMUTiltCorrection && bundle.IMU != nil {
		if tilt, tiltErr := app.CalibrateTiltFromIMU(ctx, 10); tiltErr == nil {
			app.stateMu.Lock()
			app.tiltCal = tilt
			scale := app.scaleCal
			app.stateMu.Unlock()

			app.trackerMu.Lock()
			app.tracker.UpdateCalibration(scale, tilt)
			app.trackerMu.Unlock()
		}
	}

	webFS, err := web.DistFS()
	if err != nil {
		cleanupApp()
		return nil, fmt.Errorf("assemble: load embedded web assets: %w", err)
	}

	routerCfg := server.RouterConfig{
		Training: server.NewTrainingService(mgr, hub),
		Report:   server.NewReportService(mgr),
		System: server.NewSystemService(
			version,
			clk,
			server.WithSystemStatusProvider(app.SystemStatus),
			server.WithCalibrationRunner(app.Calibrate),
		),
		HarnessHTTP: harness.NewHTTPHandler(reg),
		MCP:         harness.NewMCPHandler(reg, version),
		WebFS:       webFS,
	}

	httpHandler, err := server.NewHTTPHandler(ctx, routerCfg)
	if err != nil {
		cleanupApp()
		return nil, fmt.Errorf("assemble: init http router: %w", err)
	}

	app.grpcServer = server.NewGRPCServer(routerCfg)
	app.httpServer = &http.Server{
		Handler:           httpHandler,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    64 << 10,
	}

	if cfg.EnableLCD && cfg.HALMode == model.HALModeAX620E {
		disp, dispErr := hal.NewAX620EDisplay(hal.DisplayConfig{
			Width:  640,
			Height: 480,
			FPS:    60,
			Flip:   true,
			Mirror: false,
			Rotate: 90,
		})
		if dispErr != nil {
			cleanupApp()
			return nil, fmt.Errorf("assemble: init ax620e display: %w", dispErr)
		}
		input := hal.NewLinuxInputReader(hal.InputConfig{
			ScreenWidth:  640,
			ScreenHeight: 480,
			RawMaxX:      480,
			RawMaxY:      640,
		})
		app.lcdCtrl = NewLCDController(disp, input, mgr, DetectLocalDashboardURL(cfg.HTTPAddr), app.RequestExit)
	}
	return app, nil
}

// BuildHALBundle initializes Camera, NPU, IMU, and conditional BusyLock according to cfg.HALMode.
func BuildHALBundle(ctx context.Context, cfg model.AppConfig, clk clock.Clock) (hal.Bundle, bool, error) {
	var bundle hal.Bundle
	lockHeld := false

	// Enforce board busy lock in ax620e mode, or in mock/replay when a custom non-board path is explicitly requested.
	shouldLock := cfg.HALMode == model.HALModeAX620E ||
		(strings.TrimSpace(cfg.BusyLockPath) != "" && cfg.BusyLockPath != model.DefaultBusyLockPath)
	if shouldLock {
		bundle.Lock = hal.NewBusyLock(cfg.BusyLockPath)
		if err := bundle.Lock.Acquire(); err != nil {
			return hal.Bundle{}, false, fmt.Errorf("assemble: acquire busy lock: %w", err)
		}
		lockHeld = true
	}

	releaseOnError := func() {
		if bundle.Camera != nil {
			_ = bundle.Camera.Close()
		}
		if bundle.NPU != nil {
			_ = bundle.NPU.Close()
		}
		if bundle.IMU != nil {
			_ = bundle.IMU.Close()
		}
		if lockHeld && bundle.Lock != nil {
			_ = bundle.Lock.Release()
		}
	}

	switch cfg.HALMode {
	case model.HALModeMock:
		cam := hal.NewMockCamera(cfg.CameraWidth, cfg.CameraHeight, cfg.CameraFPS, model.PixelFormatRGB24, clk)
		if err := cam.Open(ctx); err != nil {
			releaseOnError()
			return hal.Bundle{}, false, fmt.Errorf("assemble: open mock camera: %w", err)
		}
		npu := hal.NewSyntheticSquatNPU(cfg.CameraWidth, cfg.CameraHeight, cfg.CameraFPS)
		if err := npu.LoadModel(ctx, "mock://synthetic-squat-halpe26"); err != nil {
			releaseOnError()
			return hal.Bundle{}, false, fmt.Errorf("assemble: load mock npu model: %w", err)
		}
		imu := hal.NewMockIMU(clk)
		if err := imu.Open(ctx); err != nil {
			releaseOnError()
			return hal.Bundle{}, false, fmt.Errorf("assemble: open mock imu: %w", err)
		}
		bundle.Camera = cam
		bundle.NPU = npu
		bundle.IMU = imu

	case model.HALModeReplay:
		cam := hal.NewReplayCamera(
			cfg.ReplayDir,
			hal.WithReplayPace(hal.PaceRealtime),
			hal.WithReplayLoop(true),
		)
		if err := cam.Open(ctx); err != nil {
			releaseOnError()
			return hal.Bundle{}, false, fmt.Errorf("assemble: open replay camera %q: %w", cfg.ReplayDir, err)
		}
		var npu *hal.MockNPU
		annPath := hal.ResolveReplayAnnotationsPath(cfg.ReplayDir, cfg.ReplayAnnotationsPath)
		if annPath != "" {
			loadedNPU, annErr := hal.NewReplayAnnotationNPU(annPath, cam.Meta().FrameCount)
			if annErr != nil {
				releaseOnError()
				return hal.Bundle{}, false, fmt.Errorf("assemble: load replay annotations: %w", annErr)
			}
			npu = loadedNPU
		} else {
			if strings.TrimSpace(cfg.ReplayAnnotationsPath) != "" {
				releaseOnError()
				return hal.Bundle{}, false, fmt.Errorf("assemble: replay annotations file not found: %q", cfg.ReplayAnnotationsPath)
			}
			npu = hal.NewMockNPU()
		}
		if err := npu.LoadModel(ctx, "replay://annotations-npu"); err != nil {
			releaseOnError()
			return hal.Bundle{}, false, fmt.Errorf("assemble: load replay npu model: %w", err)
		}
		imu := hal.NewMockIMU(clk)
		if err := imu.Open(ctx); err != nil {
			releaseOnError()
			return hal.Bundle{}, false, fmt.Errorf("assemble: open replay imu: %w", err)
		}
		bundle.Camera = cam
		bundle.NPU = npu
		bundle.IMU = imu

	case model.HALModeAX620E:
		format := cfg.CameraFormat
		if format == "" {
			format = model.PixelFormatRGB24
		}
		poseModelPath := strings.TrimSpace(cfg.PoseModelPath)
		if poseModelPath == "" {
			poseModelPath = model.DefaultPoseModelPath
		}
		axLockPath := cfg.BusyLockPath
		if lockHeld {
			axLockPath = ""
		}
		axCfg := hal.AX620EConfig{
			Width:             cfg.CameraWidth,
			Height:            cfg.CameraHeight,
			FPS:               cfg.CameraFPS,
			Format:            format,
			PoseModelPath:     poseModelPath,
			DetectModelPath:   strings.TrimSpace(cfg.DetectModelPath),
			UseVNPU:           true,
			BusyLockPath:      axLockPath,
			EnableIMU:         cfg.EnableIMUTiltCorrection,
			ConfThreshold:     0.25,
			IOUThreshold:      0.45,
			KeypointThreshold: 0.35,
			AsyncPose:         cfg.EnableAsyncPose,
			NPUPoseIntervalMS: cfg.NPUPoseIntervalMS,
		}
		axBundle, err := hal.NewAX620EBundle(ctx, axCfg, clk)
		if err != nil {
			releaseOnError()
			return hal.Bundle{}, false, fmt.Errorf("assemble: init ax620e hal bundle: %w", err)
		}
		bundle.Camera = axBundle.Camera
		bundle.NPU = axBundle.NPU
		bundle.IMU = axBundle.IMU
		if bundle.Lock == nil && axBundle.Lock != nil {
			bundle.Lock = axBundle.Lock
			lockHeld = true
		}

	default:
		releaseOnError()
		return hal.Bundle{}, false, fmt.Errorf("assemble: unsupported hal_mode %q", cfg.HALMode)
	}

	if bundle.Camera != nil {
		recCam := hal.NewRecordingCamera(bundle.Camera, hal.RecorderConfig{
			Dir:        cfg.RecordDir,
			Source:     string(cfg.HALMode),
			IncludePTS: cfg.RecordIncludePTS,
		})
		bundle.Camera = recCam
		if strings.TrimSpace(cfg.RecordDir) != "" {
			if recErr := recCam.StartRecording(cfg.RecordDir); recErr != nil {
				releaseOnError()
				return hal.Bundle{}, false, fmt.Errorf("assemble: start recording to %q: %w", cfg.RecordDir, recErr)
			}
		}
	}

	return bundle, lockHeld, nil
}

// Start opens gRPC and HTTP listeners and launches the background vision-kinematics loop.
func (a *App) Start(ctx context.Context) error {
	a.runMu.Lock()
	defer a.runMu.Unlock()
	if a.stopped {
		return errors.New("assemble: app already stopped")
	}
	if a.started {
		return errors.New("assemble: app already started")
	}

	grpcLis, err := net.Listen("tcp", a.cfg.GRPCAddr)
	if err != nil {
		return fmt.Errorf("assemble: listen grpc %q: %w", a.cfg.GRPCAddr, err)
	}
	httpLis, err := net.Listen("tcp", a.cfg.HTTPAddr)
	if err != nil {
		_ = grpcLis.Close()
		return fmt.Errorf("assemble: listen http %q: %w", a.cfg.HTTPAddr, err)
	}

	// Keep HTTP base context independent from the pipeline context so Stop can drain in-flight
	// HTTP write requests (e.g. StopSet/EndSession) cleanly without premature context cancellation.
	pipelineCtx, pipelineCancel := context.WithCancel(ctx)
	httpBaseCtx, httpBaseCancel := context.WithCancel(context.Background())
	a.httpServer.BaseContext = func(_ net.Listener) context.Context { return httpBaseCtx }

	a.grpcLis = grpcLis
	a.httpLis = httpLis
	a.grpcAddr = grpcLis.Addr().String()
	a.httpAddr = httpLis.Addr().String()
	a.pipelineCancel = pipelineCancel
	a.httpBaseCancel = httpBaseCancel
	a.started = true

	if a.markerlessCoord != nil {
		if err := a.markerlessCoord.SetAsyncGlobalSearch(true); err != nil {
			_ = grpcLis.Close()
			_ = httpLis.Close()
			pipelineCancel()
			httpBaseCancel()
			a.started = false
			return fmt.Errorf("assemble: enable markerless async global search: %w", err)
		}
	}

	if a.lcdCtrl != nil {
		a.lcdCtrl.SetDashboardURL(DetectLocalDashboardURL(a.httpAddr))
		if err := a.lcdCtrl.Start(pipelineCtx); err != nil {
			_ = grpcLis.Close()
			_ = httpLis.Close()
			pipelineCancel()
			httpBaseCancel()
			a.started = false
			return fmt.Errorf("assemble: start lcd controller: %w", err)
		}
	}

	a.wg.Add(3)
	go func() {
		defer a.wg.Done()
		if serveErr := a.grpcServer.Serve(grpcLis); serveErr != nil && !errors.Is(serveErr, grpc.ErrServerStopped) {
			select {
			case a.errCh <- fmt.Errorf("assemble: grpc serve: %w", serveErr):
			default:
			}
		}
	}()
	go func() {
		defer a.wg.Done()
		if serveErr := a.httpServer.Serve(httpLis); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			select {
			case a.errCh <- fmt.Errorf("assemble: http serve: %w", serveErr):
			default:
			}
		}
	}()
	go func() {
		defer a.wg.Done()
		a.RunPipelineLoop(pipelineCtx)
	}()

	return nil
}

// Run starts the application and blocks until ctx is cancelled or a server encounters a fatal error,
// then performs an orderly shutdown.
func (a *App) Run(ctx context.Context) error {
	if err := a.Start(ctx); err != nil {
		return err
	}

	var runErr error
	select {
	case <-ctx.Done():
	case <-a.exitCh:
	case err := <-a.errCh:
		runErr = err
	}

	stopCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stopErr := a.Stop(stopCtx)
	if runErr != nil {
		return runErr
	}
	return stopErr
}

// Stop gracefully shuts down the capture pipeline, HTTP/gRPC servers, HAL peripherals, SQLite store,
// and releases the hardware busy lock if held. It is safe to call Stop multiple times.
func (a *App) Stop(ctx context.Context) error {
	a.runMu.Lock()
	if a.stopped {
		a.runMu.Unlock()
		return nil
	}
	a.stopped = true
	pipelineCancel := a.pipelineCancel
	httpBaseCancel := a.httpBaseCancel
	started := a.started
	a.runMu.Unlock()

	if pipelineCancel != nil {
		pipelineCancel()
	}
	if a.hub != nil {
		a.hub.Close()
	}

	var errs []error
	if started {
		if a.httpServer != nil {
			if err := a.httpServer.Shutdown(ctx); err != nil && !errors.Is(err, http.ErrServerClosed) {
				if httpBaseCancel != nil {
					httpBaseCancel()
				}
				_ = a.httpServer.Close()
				errs = append(errs, fmt.Errorf("assemble: shutdown http: %w", err))
			}
		}
		if httpBaseCancel != nil {
			httpBaseCancel()
		}
		if a.grpcServer != nil {
			done := make(chan struct{})
			go func() {
				a.grpcServer.GracefulStop()
				close(done)
			}()
			select {
			case <-done:
			case <-ctx.Done():
				a.grpcServer.Stop()
			}
		}
		a.wg.Wait()
	} else if httpBaseCancel != nil {
		httpBaseCancel()
	}

	if a.markerlessCoord != nil {
		a.markerlessCoord.Close()
	}
	if a.personProvider != nil {
		a.personProvider.Close()
	}

	a.runMu.Lock()
	lcdCtrl := a.lcdCtrl
	a.runMu.Unlock()
	if lcdCtrl != nil {
		if err := lcdCtrl.Close(); err != nil {
			errs = append(errs, err)
		}
	}

	if a.bundle.Camera != nil {
		if err := a.bundle.Camera.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if a.bundle.NPU != nil {
		if err := a.bundle.NPU.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if a.bundle.IMU != nil {
		if err := a.bundle.IMU.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if a.store != nil {
		if err := a.store.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if a.lockHeld.Load() && a.bundle.Lock != nil {
		if err := a.bundle.Lock.Release(); err != nil {
			errs = append(errs, err)
		} else {
			a.lockHeld.Store(false)
		}
	}

	return errors.Join(errs...)
}

// RunPipelineLoop continuously acquires frames into a single reusable buffer, runs barbell/pose inference,
// advances VBT and ROM engines, updates session.Manager, and publishes non-blocking telemetry snapshots.
func (a *App) RunPipelineLoop(ctx context.Context) {
	trackerMode := a.cfg.EffectiveTrackerMode()
	if a.bundle.Camera == nil {
		return
	}
	if trackerMode == model.TrackerModeDetector && a.bundle.NPU == nil {
		return
	}

	// In live AX620E hardware mode, decouple hardware frame acquisition onto a dedicated
	// double-buffered capture goroutine so 30/60/120 FPS VI/IVPS capture, LCD viewfinder
	// playback, and recording never stall on periodic markerless global search ticks.
	if a.cfg.HALMode == model.HALModeAX620E {
		a.RunDecoupledHighFPSLoop(ctx, trackerMode)
		return
	}

	lcdCtrl := a.LCDController()
	var frame model.Frame
	var ticker *time.Ticker
	if a.cfg.HALMode == model.HALModeMock {
		fps := a.cfg.CameraFPS
		if fps <= 0 || fps > 60 {
			fps = 30
		}
		interval := time.Duration(float64(time.Second) / fps)
		if interval < time.Millisecond {
			interval = time.Millisecond
		}
		ticker = time.NewTicker(interval)
		defer ticker.Stop()
	}

	winStart := time.Now()
	winFrames := 0
	var (
		lastEpoch    session.FrameEpoch
		hasLastEpoch bool
		lastExercise model.ExerciseType
		hasLastEx    bool
	)

	for {
		if ticker != nil {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
			}
		} else if ctx.Err() != nil {
			return
		}

		a.camMu.Lock()
		epoch := a.mgr.FrameEpoch()
		readErr := a.bundle.Camera.ReadFrame(ctx, &frame)
		a.camMu.Unlock()
		if readErr != nil {
			if errors.Is(readErr, context.Canceled) || errors.Is(readErr, context.DeadlineExceeded) || errors.Is(readErr, hal.ErrCameraNotOpen) {
				return
			}
			// Short backoff prevents a tight 100% CPU spin on persistent non-fatal camera/replay read errors.
			select {
			case <-ctx.Done():
				return
			case <-time.After(20 * time.Millisecond):
			}
			continue
		}

		winFrames++
		if elapsed := time.Since(winStart); elapsed >= 500*time.Millisecond {
			fps := float64(winFrames) / elapsed.Seconds()
			a.stateMu.Lock()
			a.currentFPS = fps
			a.stateMu.Unlock()
			winStart = time.Now()
			winFrames = 0
		}

		if trackerMode == model.TrackerModeMarkerless && a.markerlessCoord != nil {
			curExercise := a.mgr.Config().Exercise
			if activeCfg, hasActive := a.mgr.ActiveSetConfig(); hasActive {
				curExercise = activeCfg.Exercise
			}
			if !hasLastEpoch || epoch != lastEpoch || (hasLastEx && curExercise != lastExercise) {
				liveSnap := a.mgr.LiveStatus()
				a.markerlessCoord.Reset(liveSnap.SessionID, liveSnap.SetIndex, uint64(epoch))
				if a.personProvider != nil {
					a.personProvider.Reset()
				}
				a.trackerMu.Lock()
				a.tracker.Reset()
				a.trackerMu.Unlock()
				lastEpoch = epoch
				hasLastEpoch = true
				lastExercise = curExercise
				hasLastEx = true
			}

			lastCommittedNS, epochValid := a.mgr.LastCommittedRepEndNS(epoch)
			if !epochValid {
				hasLastEpoch = false
				continue
			}

			dec, decErr := a.markerlessCoord.ProcessFrame(&frame, lastCommittedNS)
			if decErr != nil {
				if ctx.Err() != nil {
					return
				}
				continue
			}

			a.stateMu.RLock()
			fps := a.currentFPS
			oldScale := a.scaleCal
			tilt := a.tiltCal
			a.stateMu.RUnlock()

			scaleCopy := oldScale
			accepted := a.mgr.ProcessFrameStep(epoch, fps, func(engine *kinematics.VBTEngine) (vision.TrackSample, *model.RepMetrics, kinematics.VBTState) {
				a.trackerMu.Lock()
				rep, st := markerless.RunPipelineStep(a.tracker, engine, &scaleCopy, tilt, dec, frame.TimestampNS)
				a.trackerMu.Unlock()
				sample := vision.TrackSample{
					TimestampNS: frame.TimestampNS,
					Valid:       dec.VelocityValid,
					VelocityMPS: model.Vec3{Z: st.InstantVelocityMPS},
				}
				if dec.RealtimeBox != nil && scaleCopy.Valid && scaleCopy.PixelsPerMeter > 0 {
					c := dec.RealtimeBox.Center()
					sample.PositionM = model.Vec3{
						X: c.X / scaleCopy.PixelsPerMeter,
						Z: (float64(frame.Height) - c.Y) / scaleCopy.PixelsPerMeter,
					}
				}
				return sample, rep, st
			})
			if !accepted {
				liveSnap := a.mgr.LiveStatus()
				a.markerlessCoord.Reset(liveSnap.SessionID, liveSnap.SetIndex, uint64(a.mgr.FrameEpoch()))
				if a.personProvider != nil {
					a.personProvider.Reset()
				}
				a.trackerMu.Lock()
				a.tracker.Reset()
				a.trackerMu.Unlock()
				hasLastEpoch = false
				continue
			}

			// Allow single-source 450mm AutoScale updates even before a set becomes active,
			// unless the caller explicitly pinned a manual scale calibration.
			if dec.AutoScale != nil && dec.AutoScale.Valid && (!scaleCopy.Valid || !scaleCopy.Manual) {
				scaleCopy = *dec.AutoScale
			}
			activeScale := oldScale
			if !oldScale.Manual && scaleCopy.Valid && scaleCopy != oldScale {
				a.calMu.Lock()
				a.stateMu.Lock()
				if !a.scaleCal.Manual {
					a.scaleCal = scaleCopy
				}
				activeScale = a.scaleCal
				a.stateMu.Unlock()
				a.calMu.Unlock()

				a.trackerMu.Lock()
				a.tracker.UpdateCalibration(activeScale, tilt)
				a.trackerMu.Unlock()
			}

			if a.mgr.EffectiveEnableROM() {
				var poseRes *model.PoseResult
				if dec.SelectedLifter != nil && dec.SelectedLifter.Pose != nil {
					poseRes = dec.SelectedLifter.Pose
				} else if a.personProvider == nil && a.bundle.NPU != nil {
					a.npuMu.Lock()
					p, poseErr := a.bundle.NPU.InferPose(ctx, &frame)
					a.npuMu.Unlock()
					if poseErr == nil {
						poseRes = p
					}
				}
				if poseRes != nil {
					if parsed, parseErr := a.poseParser.Parse(poseRes); parseErr == nil {
						romRes := a.romEngine.Evaluate(parsed, activeScale, tilt)
						_ = a.mgr.ProcessFrameROM(ctx, epoch, romRes)
					}
				}
			}

			if lcdCtrl != nil && frame.Format == model.PixelFormatRGB24 {
				var overlayBox ui.OverlayBox
				if dec.RealtimeBox != nil {
					overlayBox = ui.OverlayBox{
						X1:     dec.RealtimeBox.X1,
						Y1:     dec.RealtimeBox.Y1,
						X2:     dec.RealtimeBox.X2,
						Y2:     dec.RealtimeBox.Y2,
						Valid:  true,
						Locked: dec.State == markerless.StateLocked,
					}
				}
				lcdCtrl.UpdateFrame(frame.Width, frame.Height, frame.Data, overlayBox, activeScale.Valid, activeScale.PixelsPerMeter, fps)
			}

			a.hub.Publish(a.mgr.LiveStatus())
			continue
		}

		a.npuMu.Lock()
		boxes, detErr := a.bundle.NPU.InferDetect(ctx, &frame)
		a.npuMu.Unlock()
		if detErr != nil {
			if ctx.Err() != nil {
				return
			}
			continue
		}

		a.stateMu.RLock()
		fps := a.currentFPS
		scale := a.scaleCal
		tilt := a.tiltCal
		a.stateMu.RUnlock()

		a.trackerMu.Lock()
		sample := a.tracker.Update(boxes, frame.TimestampNS)
		a.trackerMu.Unlock()

		if !a.mgr.ProcessFrameTrack(epoch, sample, fps) {
			// A rejected detection must not seed the filters for the next set.
			a.trackerMu.Lock()
			a.tracker.Reset()
			a.trackerMu.Unlock()
			continue
		}

		if a.mgr.EffectiveEnableROM() {
			a.npuMu.Lock()
			poseRes, poseErr := a.bundle.NPU.InferPose(ctx, &frame)
			a.npuMu.Unlock()
			if poseErr == nil && poseRes != nil {
				if parsed, parseErr := a.poseParser.Parse(poseRes); parseErr == nil {
					romRes := a.romEngine.Evaluate(parsed, scale, tilt)
					_ = a.mgr.ProcessFrameROM(ctx, epoch, romRes)
				}
			}
		}

		if lcdCtrl != nil && frame.Format == model.PixelFormatRGB24 {
			var overlayBox ui.OverlayBox
			if len(boxes) > 0 {
				b := boxes[0]
				overlayBox = ui.OverlayBox{
					X1:     b.X1,
					Y1:     b.Y1,
					X2:     b.X2,
					Y2:     b.Y2,
					Valid:  true,
					Locked: sample.Valid,
				}
			}
			lcdCtrl.UpdateFrame(frame.Width, frame.Height, frame.Data, overlayBox, scale.Valid, scale.PixelsPerMeter, fps)
		}

		a.hub.Publish(a.mgr.LiveStatus())
	}
}

// RunDecoupledHighFPSLoop runs hardware frame acquisition on a dedicated goroutine at full sensor FPS
// (e.g. 120 FPS on OS04D10 360p120) using a reusable double-buffer slot so vision search ticks never
// stall camera capture or recording, while the vision loop always processes the freshest frame.
func (a *App) RunDecoupledHighFPSLoop(ctx context.Context, trackerMode model.TrackerMode) {
	lcdCtrl := a.LCDController()
	var (
		slotMu   sync.Mutex
		slotData []byte
		slotMeta model.Frame
		slotEp   session.FrameEpoch
		hasSlot  bool
	)
	notifyCh := make(chan struct{}, 1)
	capDone := make(chan struct{})

	var capWG sync.WaitGroup
	capWG.Add(1)
	go func() {
		defer capWG.Done()
		defer close(capDone)

		var capFrame model.Frame
		winStart := time.Now()
		winFrames := 0

		for {
			if ctx.Err() != nil {
				return
			}
			a.camMu.Lock()
			epoch := a.mgr.FrameEpoch()
			readErr := a.bundle.Camera.ReadFrame(ctx, &capFrame)
			a.camMu.Unlock()
			if readErr != nil {
				if errors.Is(readErr, context.Canceled) || errors.Is(readErr, context.DeadlineExceeded) || errors.Is(readErr, hal.ErrCameraNotOpen) {
					return
				}
				select {
				case <-ctx.Done():
					return
				case <-time.After(10 * time.Millisecond):
				}
				continue
			}

			winFrames++
			if elapsed := time.Since(winStart); elapsed >= time.Second {
				instFPS := float64(winFrames) / elapsed.Seconds()
				a.stateMu.Lock()
				if a.currentFPS > 0 {
					a.currentFPS = 0.5*a.currentFPS + 0.5*instFPS
				} else {
					a.currentFPS = instFPS
				}
				a.stateMu.Unlock()
				winStart = time.Now()
				winFrames = 0
			}

			if lcdCtrl != nil && capFrame.Format == model.PixelFormatRGB24 {
				a.stateMu.RLock()
				curFPS := a.currentFPS
				a.stateMu.RUnlock()
				lcdCtrl.UpdatePreviewFrame(capFrame.Width, capFrame.Height, capFrame.Data, curFPS)
			}

			slotMu.Lock()
			if cap(slotData) < len(capFrame.Data) {
				slotData = make([]byte, len(capFrame.Data))
			} else {
				slotData = slotData[:len(capFrame.Data)]
			}
			copy(slotData, capFrame.Data)
			slotMeta = capFrame
			slotMeta.Data = slotData
			slotEp = epoch
			hasSlot = true
			slotMu.Unlock()

			select {
			case notifyCh <- struct{}{}:
			default:
			}
		}
	}()
	defer capWG.Wait()

	var (
		workFrame    model.Frame
		workBuf      []byte
		lastEpoch    session.FrameEpoch
		hasLastEpoch bool
		lastExercise model.ExerciseType
		hasLastEx    bool
	)

	for {
		select {
		case <-ctx.Done():
			return
		case <-capDone:
			return
		case <-notifyCh:
		}

		slotMu.Lock()
		if !hasSlot {
			slotMu.Unlock()
			continue
		}
		if cap(workBuf) < len(slotData) {
			workBuf = make([]byte, len(slotData))
		} else {
			workBuf = workBuf[:len(slotData)]
		}
		copy(workBuf, slotData)
		workFrame = slotMeta
		workFrame.Data = workBuf
		epoch := slotEp
		hasSlot = false
		slotMu.Unlock()

		if trackerMode == model.TrackerModeMarkerless && a.markerlessCoord != nil {
			curExercise := a.mgr.Config().Exercise
			if activeCfg, hasActive := a.mgr.ActiveSetConfig(); hasActive {
				curExercise = activeCfg.Exercise
			}
			if !hasLastEpoch || epoch != lastEpoch || (hasLastEx && curExercise != lastExercise) {
				liveSnap := a.mgr.LiveStatus()
				a.markerlessCoord.Reset(liveSnap.SessionID, liveSnap.SetIndex, uint64(epoch))
				if a.personProvider != nil {
					a.personProvider.Reset()
				}
				a.trackerMu.Lock()
				a.tracker.Reset()
				a.trackerMu.Unlock()
				lastEpoch = epoch
				hasLastEpoch = true
				lastExercise = curExercise
				hasLastEx = true
			}

			lastCommittedNS, epochValid := a.mgr.LastCommittedRepEndNS(epoch)
			if !epochValid {
				hasLastEpoch = false
				continue
			}

			dec, decErr := a.markerlessCoord.ProcessFrame(&workFrame, lastCommittedNS)
			if decErr != nil {
				if ctx.Err() != nil {
					return
				}
				continue
			}

			a.stateMu.RLock()
			fps := a.currentFPS
			oldScale := a.scaleCal
			tilt := a.tiltCal
			a.stateMu.RUnlock()

			scaleCopy := oldScale
			accepted := a.mgr.ProcessFrameStep(epoch, fps, func(engine *kinematics.VBTEngine) (vision.TrackSample, *model.RepMetrics, kinematics.VBTState) {
				a.trackerMu.Lock()
				rep, st := markerless.RunPipelineStep(a.tracker, engine, &scaleCopy, tilt, dec, workFrame.TimestampNS)
				a.trackerMu.Unlock()
				sample := vision.TrackSample{
					TimestampNS: workFrame.TimestampNS,
					Valid:       dec.VelocityValid,
					VelocityMPS: model.Vec3{Z: st.InstantVelocityMPS},
				}
				if dec.RealtimeBox != nil && scaleCopy.Valid && scaleCopy.PixelsPerMeter > 0 {
					c := dec.RealtimeBox.Center()
					sample.PositionM = model.Vec3{
						X: c.X / scaleCopy.PixelsPerMeter,
						Z: (float64(workFrame.Height) - c.Y) / scaleCopy.PixelsPerMeter,
					}
				}
				return sample, rep, st
			})
			if !accepted {
				liveSnap := a.mgr.LiveStatus()
				a.markerlessCoord.Reset(liveSnap.SessionID, liveSnap.SetIndex, uint64(a.mgr.FrameEpoch()))
				if a.personProvider != nil {
					a.personProvider.Reset()
				}
				a.trackerMu.Lock()
				a.tracker.Reset()
				a.trackerMu.Unlock()
				hasLastEpoch = false
				continue
			}

			if dec.AutoScale != nil && dec.AutoScale.Valid && (!scaleCopy.Valid || !scaleCopy.Manual) {
				scaleCopy = *dec.AutoScale
			}
			activeScale := oldScale
			if !oldScale.Manual && scaleCopy.Valid && scaleCopy != oldScale {
				a.calMu.Lock()
				a.stateMu.Lock()
				if !a.scaleCal.Manual {
					a.scaleCal = scaleCopy
				}
				activeScale = a.scaleCal
				a.stateMu.Unlock()
				a.calMu.Unlock()

				a.trackerMu.Lock()
				a.tracker.UpdateCalibration(activeScale, tilt)
				a.trackerMu.Unlock()
			}

			if a.mgr.EffectiveEnableROM() {
				var poseRes *model.PoseResult
				if dec.SelectedLifter != nil && dec.SelectedLifter.Pose != nil {
					poseRes = dec.SelectedLifter.Pose
				} else if a.personProvider == nil && a.bundle.NPU != nil {
					a.npuMu.Lock()
					p, poseErr := a.bundle.NPU.InferPose(ctx, &workFrame)
					a.npuMu.Unlock()
					if poseErr == nil {
						poseRes = p
					}
				}
				if poseRes != nil {
					if parsed, parseErr := a.poseParser.Parse(poseRes); parseErr == nil {
						romRes := a.romEngine.Evaluate(parsed, activeScale, tilt)
						_ = a.mgr.ProcessFrameROM(ctx, epoch, romRes)
					}
				}
			}

			if lcdCtrl != nil && workFrame.Format == model.PixelFormatRGB24 {
				var overlayBox ui.OverlayBox
				if dec.RealtimeBox != nil {
					overlayBox = ui.OverlayBox{
						X1:     dec.RealtimeBox.X1,
						Y1:     dec.RealtimeBox.Y1,
						X2:     dec.RealtimeBox.X2,
						Y2:     dec.RealtimeBox.Y2,
						Valid:  true,
						Locked: dec.State == markerless.StateLocked,
					}
				}
				lcdCtrl.UpdateOverlay(overlayBox, activeScale.Valid, activeScale.PixelsPerMeter)
			}

			a.hub.Publish(a.mgr.LiveStatus())
			continue
		}

		a.npuMu.Lock()
		boxes, detErr := a.bundle.NPU.InferDetect(ctx, &workFrame)
		a.npuMu.Unlock()
		if detErr != nil {
			if ctx.Err() != nil {
				return
			}
			continue
		}

		a.stateMu.RLock()
		fps := a.currentFPS
		scale := a.scaleCal
		tilt := a.tiltCal
		a.stateMu.RUnlock()

		a.trackerMu.Lock()
		sample := a.tracker.Update(boxes, workFrame.TimestampNS)
		a.trackerMu.Unlock()

		if !a.mgr.ProcessFrameTrack(epoch, sample, fps) {
			a.trackerMu.Lock()
			a.tracker.Reset()
			a.trackerMu.Unlock()
			continue
		}

		if a.mgr.EffectiveEnableROM() {
			a.npuMu.Lock()
			poseRes, poseErr := a.bundle.NPU.InferPose(ctx, &workFrame)
			a.npuMu.Unlock()
			if poseErr == nil && poseRes != nil {
				if parsed, parseErr := a.poseParser.Parse(poseRes); parseErr == nil {
					romRes := a.romEngine.Evaluate(parsed, scale, tilt)
					_ = a.mgr.ProcessFrameROM(ctx, epoch, romRes)
				}
			}
		}

		if lcdCtrl != nil && workFrame.Format == model.PixelFormatRGB24 {
			var overlayBox ui.OverlayBox
			if len(boxes) > 0 {
				b := boxes[0]
				overlayBox = ui.OverlayBox{
					X1:     b.X1,
					Y1:     b.Y1,
					X2:     b.X2,
					Y2:     b.Y2,
					Valid:  true,
					Locked: sample.Valid,
				}
			}
			lcdCtrl.UpdateOverlay(overlayBox, scale.Valid, scale.PixelsPerMeter)
		}

		a.hub.Publish(a.mgr.LiveStatus())
	}
}

// CalibrateTiltFromIMU averages resting IMU gravity samples to estimate camera pitch and roll.
func (a *App) CalibrateTiltFromIMU(ctx context.Context, sampleCount int) (model.CameraTiltCalibration, error) {
	if a.bundle.IMU == nil {
		return model.CameraTiltCalibration{}, errors.New("assemble: imu is not available")
	}
	if sampleCount <= 0 {
		sampleCount = 30
	}
	samples := make([]model.IMUSample, 0, sampleCount)
	for i := 0; i < sampleCount; i++ {
		if err := ctx.Err(); err != nil {
			return model.CameraTiltCalibration{}, err
		}
		s, err := a.bundle.IMU.ReadSample(ctx)
		if err != nil {
			return model.CameraTiltCalibration{}, err
		}
		samples = append(samples, s)
	}
	return model.EstimateTiltFromGravity(samples, a.clk.NowNS())
}

// Calibrate performs resting IMU gravity tilt estimation and 450mm plate pixel-to-meter scaling
// (or explicit manual scaling when manualPixelsPerMeter > 0). Automatic plate calibration returns
// server.ErrNoPlateDetected when insufficient barbell plate detections are observed instead of
// silently falling back to a default ratio.
func (a *App) Calibrate(ctx context.Context, plateDiameterM float64, imuSampleCount int, manualPixelsPerMeter float64) (server.CalibrationResult, error) {
	a.calMu.Lock()
	defer a.calMu.Unlock()

	if plateDiameterM <= 0 {
		plateDiameterM = model.DefaultPlateDiameterM
	}
	if imuSampleCount <= 0 {
		imuSampleCount = 30
	}

	var tilt model.CameraTiltCalibration
	if a.cfg.EnableIMUTiltCorrection && a.bundle.IMU != nil {
		t, err := a.CalibrateTiltFromIMU(ctx, imuSampleCount)
		if err != nil {
			return server.CalibrationResult{}, err
		}
		tilt = t
	}

	var (
		scale       vision.ScaleCalibration
		scaleSource string
	)

	if manualPixelsPerMeter > 0 {
		var err error
		scale, err = vision.NewManualScaleCalibration(manualPixelsPerMeter, a.clk.NowNS())
		if err != nil {
			return server.CalibrationResult{}, err
		}
		scale.PlateDiameterM = plateDiameterM
		scaleSource = "manual"
	} else if a.cfg.EffectiveTrackerMode() == model.TrackerModeMarkerless && a.markerlessCoord != nil {
		a.stateMu.RLock()
		existingScale := a.scaleCal
		a.stateMu.RUnlock()

		if existingScale.Valid {
			scale = existingScale
			scaleSource = "markerless_auto"
			if existingScale.Manual {
				scaleSource = "manual"
			}
		} else {
			var found vision.ScaleCalibration
			if a.bundle.Camera != nil {
				var frame model.Frame
				for i := 0; i < 30; i++ {
					if ctx.Err() != nil {
						return server.CalibrationResult{}, ctx.Err()
					}
					a.camMu.Lock()
					readErr := a.bundle.Camera.ReadFrame(ctx, &frame)
					a.camMu.Unlock()
					if readErr != nil {
						break
					}
					dec, decErr := a.markerlessCoord.ProcessFrame(&frame, 0)
					if decErr == nil && dec.AutoScale != nil && dec.AutoScale.Valid {
						found = *dec.AutoScale
						break
					}
				}
			}
			if !found.Valid {
				if tilt.Valid {
					a.stateMu.Lock()
					a.tiltCal = tilt
					a.stateMu.Unlock()

					a.trackerMu.Lock()
					a.tracker.UpdateCalibration(existingScale, tilt)
					a.trackerMu.Unlock()
				}
				return server.CalibrationResult{}, fmt.Errorf("%w: markerless auto-scale did not converge within 30 frames", server.ErrNoPlateDetected)
			}
			scale = found
			scaleSource = "markerless_auto"
		}
	} else {
		calibrator := vision.NewScaleCalibrator(plateDiameterM, vision.WithCalibratorTargetSamples(5))
		if a.bundle.Camera != nil && a.bundle.NPU != nil {
			var frame model.Frame
			for i := 0; i < 10 && !calibrator.Ready(); i++ {
				if ctx.Err() != nil {
					return server.CalibrationResult{}, ctx.Err()
				}
				a.camMu.Lock()
				err := a.bundle.Camera.ReadFrame(ctx, &frame)
				a.camMu.Unlock()
				if err != nil {
					break
				}
				a.npuMu.Lock()
				boxes, detErr := a.bundle.NPU.InferDetect(ctx, &frame)
				a.npuMu.Unlock()
				if detErr == nil && len(boxes) > 0 {
					calibrator.AddDetections(boxes, frame.TimestampNS)
				}
			}
		}

		autoScale, err := calibrator.Finalize(a.clk.NowNS())
		if err != nil {
			// Update valid IMU tilt without fabricating an inaccurate pixel-to-meter ratio.
			if tilt.Valid {
				a.stateMu.Lock()
				a.tiltCal = tilt
				existingScale := a.scaleCal
				a.stateMu.Unlock()

				a.trackerMu.Lock()
				a.tracker.UpdateCalibration(existingScale, tilt)
				a.trackerMu.Unlock()
			}
			return server.CalibrationResult{}, fmt.Errorf("%w: %v", server.ErrNoPlateDetected, err)
		}
		scale = autoScale
		scaleSource = "plate_auto"
	}

	a.stateMu.Lock()
	a.scaleCal = scale
	if tilt.Valid {
		a.tiltCal = tilt
	}
	activeTilt := a.tiltCal
	a.stateMu.Unlock()

	a.trackerMu.Lock()
	a.tracker.UpdateCalibration(scale, activeTilt)
	a.trackerMu.Unlock()

	return server.CalibrationResult{
		Scale:           scale,
		Tilt:            activeTilt,
		ScaleCalibrated: scale.Valid,
		ScaleSource:     scaleSource,
	}, nil
}

// SystemStatus returns current hardware mode, live FPS, resident memory, busy lock, and tilt status.
func (a *App) SystemStatus() server.SystemStatusSnapshot {
	a.stateMu.RLock()
	fps := a.currentFPS
	tilt := a.tiltCal
	a.stateMu.RUnlock()
	return server.SystemStatusSnapshot{
		HALMode:             string(a.cfg.HALMode),
		CameraFPS:           fps,
		ResidentMemoryBytes: server.ReadResidentMemoryBytes(),
		BusyLockHeld:        a.lockHeld.Load(),
		Tilt:                tilt,
	}
}

// GRPCAddr returns the bound gRPC listener address once Start has succeeded.
func (a *App) GRPCAddr() string {
	a.runMu.Lock()
	defer a.runMu.Unlock()
	return a.grpcAddr
}

// HTTPAddr returns the bound HTTP listener address once Start has succeeded.
func (a *App) HTTPAddr() string {
	a.runMu.Lock()
	defer a.runMu.Unlock()
	return a.httpAddr
}

// SessionManager returns the underlying session.Manager for diagnostics and integration tests.
func (a *App) SessionManager() *session.Manager {
	return a.mgr
}

// HarnessRegistry returns the Agent Harness tool registry.
func (a *App) HarnessRegistry() *harness.Registry {
	return a.harness
}

// TelemetryHub returns the live telemetry broadcast hub.
func (a *App) TelemetryHub() *server.TelemetryHub {
	return a.hub
}

// FatalErr returns a channel signaled if the gRPC or HTTP server exits unexpectedly.
func (a *App) FatalErr() <-chan error {
	return a.errCh
}

// SetLCDPeripherals injects custom Display and InputReader implementations (primarily for tests)
// and wires them into an LCDController before Start is called.
func (a *App) SetLCDPeripherals(disp hal.Display, input hal.InputReader) {
	a.runMu.Lock()
	defer a.runMu.Unlock()
	if disp == nil {
		a.lcdCtrl = nil
		return
	}
	addr := a.httpAddr
	if addr == "" {
		addr = a.cfg.HTTPAddr
	}
	a.lcdCtrl = NewLCDController(disp, input, a.mgr, DetectLocalDashboardURL(addr), a.RequestExit)
}

// LCDController returns the configured on-device LCDController, or nil when LCD mode is disabled.
func (a *App) LCDController() *LCDController {
	a.runMu.Lock()
	defer a.runMu.Unlock()
	return a.lcdCtrl
}

// RequestExit triggers a clean, non-blocking shutdown signal for App.Run and CLI runners.
func (a *App) RequestExit() {
	select {
	case a.exitCh <- struct{}{}:
	default:
	}
}

// ExitSignal returns a channel signaled when on-device LCD or hardware key exit is requested.
func (a *App) ExitSignal() <-chan struct{} {
	return a.exitCh
}

// StartRecording starts raw frame recording into dir when the active camera supports recording.
func (a *App) StartRecording(dir string) error {
	rec, ok := a.bundle.Camera.(*hal.RecordingCamera)
	if !ok || rec == nil {
		return errors.New("assemble: recording camera unavailable")
	}
	return rec.StartRecording(dir)
}

// StopRecording finalizes any active raw frame recording and returns final recorder statistics.
func (a *App) StopRecording() (hal.RecorderStats, error) {
	rec, ok := a.bundle.Camera.(*hal.RecordingCamera)
	if !ok || rec == nil {
		return hal.RecorderStats{}, errors.New("assemble: recording camera unavailable")
	}
	return rec.StopRecording()
}

// RecorderStats returns the current recording statistics from the camera wrapper.
func (a *App) RecorderStats() hal.RecorderStats {
	rec, ok := a.bundle.Camera.(*hal.RecordingCamera)
	if !ok || rec == nil {
		return hal.RecorderStats{}
	}
	return rec.Stats()
}
