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

	"github.com/ekreke/mini-vbt/internal/audio"
	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/coach"
	"github.com/ekreke/mini-vbt/internal/hal"
	"github.com/ekreke/mini-vbt/internal/harness"
	"github.com/ekreke/mini-vbt/internal/health"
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

	mgr            *session.Manager
	hub            *server.TelemetryHub
	harness        *harness.Registry
	healthSvc      *health.Service
	audioDisp      *audio.Dispatcher
	keyframes      *coach.KeyframeStore
	coachBus       *coach.EventBus
	coachAgent     *coach.CoachAgent
	realtimeBridge *coach.RealtimeBridge

	grpcServer *grpc.Server
	httpServer *http.Server

	stateMu    sync.RWMutex
	scaleCal   vision.ScaleCalibration
	tiltCal    model.CameraTiltCalibration
	currentFPS float64

	liveFrameMu      sync.Mutex
	liveFrameW       int
	liveFrameH       int
	liveFrameTS      int64
	liveFrameRGB     []byte
	lastLiveCopyTime time.Time
	lastOmniKFTime   time.Time

	obsMu              sync.Mutex
	obsSessionID       string
	obsSetIndex        int
	obsCompletedReps   int
	obsStopRecommended bool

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

	healthCfg := cfg.GoogleHealth
	if strings.TrimSpace(cfg.SQLitePath) == ":memory:" && healthCfg.StateFile == model.DefaultGoogleHealthConfig().StateFile {
		// Keep in-memory test instances isolated from the workspace filesystem.
		healthCfg.StateFile = ""
	}
	var healthSvc *health.Service
	if healthCfg.Enabled {
		var hErr error
		healthSvc, hErr = health.NewService(healthCfg)
		if hErr != nil {
			cleanupAll()
			return nil, fmt.Errorf("assemble: init google health service: %w", hErr)
		}
	}

	var hrProvider session.HRProvider
	if healthSvc != nil {
		hrProvider = healthSvc
	}
	advisor := session.NewRecoveryAdvisor(session.DefaultRecoveryConfig(), store, hrProvider, llmProv)
	reporter := session.NewReporter(session.DefaultReporterConfig(), store, llmProv)

	var app *App
	mgr, err := session.NewManager(
		store,
		session.WithClock(clk),
		session.WithRecoveryAdvisor(advisor),
		session.WithReporter(reporter),
		session.WithOnSetStopped(func(sessionID string, summary model.SetSummary) {
			if app != nil {
				app.HandleSetStopped(sessionID, summary)
			}
		}),
		session.WithOnSessionEnded(func(report *model.SessionReport) {
			if app != nil {
				app.HandleSessionEnded(report)
			}
		}),
	)
	if err != nil {
		cleanupAll()
		return nil, fmt.Errorf("assemble: init session manager: %w", err)
	}
	if healthSvc != nil {
		healthSvc.OnHRSample = func(cbCtx context.Context, sample model.HRSample) {
			_ = mgr.RecordHRSample(cbCtx, sample.BPM, sample.Source)
		}
	}

	hub := server.NewTelemetryHub(server.DefaultHubBufferSize)
	reg, err := harness.NewRegistry(mgr, hub)
	if err != nil {
		cleanupAll()
		return nil, fmt.Errorf("assemble: init harness registry: %w", err)
	}

	audioDisp := audio.NewDispatcher(cfg.Audio, llmProv, nil)
	kfQuality := cfg.Agent.KeyframeJPEGQuality
	if kfQuality <= 0 {
		kfQuality = 72
	}
	keyframes := coach.NewKeyframeStore(coach.DefaultMaxKeyframes, kfQuality)
	coachBus := coach.NewEventBus()

	var coachAgent *coach.CoachAgent
	var realtimeBridge *coach.RealtimeBridge
	if cfg.Agent.Enabled {
		coachAgent = coach.NewAgent(coach.AgentDeps{
			Config:         cfg.Agent,
			AudioConfig:    cfg.Audio,
			LLM:            llmProv,
			Registry:       reg,
			SessionManager: mgr,
			Keyframes:      keyframes,
			Bus:            coachBus,
			Audio:          audioDisp,
			Health:         healthSvc,
		})
		realtimeBridge = coach.NewRealtimeBridge(coach.RealtimeBridgeConfig{
			LLMConfig:   cfg.LLM,
			AgentConfig: cfg.Agent,
			APIKey:      apiKey,
			LLM:         llmProv,
			Agent:       coachAgent,
			Registry:    reg,
			Bus:         coachBus,
			Keyframes:   keyframes,
			AudioDisp:   audioDisp,
			OnActiveChange: func(active bool) {
				if app != nil {
					if ctrl := app.LCDController(); ctrl != nil {
						ctrl.SetRealtimeActive(active)
					}
				}
			},
		})
	}

	trackerMode := cfg.EffectiveTrackerMode()
	var initialScale vision.ScaleCalibration
	if trackerMode == model.TrackerModeDetector {
		initialScale, _ = vision.NewManualScaleCalibration(defaultManualPixelsPerMeter, clk.NowNS())
	}

	app = &App{
		cfg:            cfg,
		version:        version,
		clk:            clk,
		store:          store,
		llmProv:        llmProv,
		bundle:         bundle,
		mgr:            mgr,
		hub:            hub,
		harness:        reg,
		healthSvc:      healthSvc,
		audioDisp:      audioDisp,
		keyframes:      keyframes,
		coachBus:       coachBus,
		coachAgent:     coachAgent,
		realtimeBridge: realtimeBridge,
		scaleCal:       initialScale,
		tracker:        vision.NewVBTTracker(initialScale, model.CameraTiltCalibration{}, vision.DefaultTrackerConfig()),
		poseParser:     vision.NewPoseParser(vision.DefaultPoseParserConfig()),
		romEngine:      kinematics.NewROMEngine(kinematics.DefaultROMEngineConfig()),
		errCh:          make(chan error, 2),
		exitCh:         make(chan struct{}, 1),
	}
	app.lockHeld.Store(lockHeld)

	coachBus.SetToastSink(func(ev coach.CoachEvent) {
		if ctrl := app.LCDController(); ctrl != nil && strings.TrimSpace(ev.Toast) != "" {
			ctrl.SetCoachToast(ev.Toast, ev.Urgent, 6*time.Second)
		}
	})

	reg.SetAgentDeps(harness.AgentDeps{
		CaptureSnapshot: func(cbCtx context.Context) (any, error) {
			live := mgr.LiveStatus()
			rec, capErr := app.CaptureLiveKeyframe(coach.KeyframeTagLive, live.SessionID, live.SetIndex, live.CompletedReps)
			if capErr != nil {
				return map[string]any{
					"available": false,
					"message":   capErr.Error(),
				}, nil
			}
			return map[string]any{
				"available":      true,
				"keyframe_id":    rec.ID,
				"width":          rec.Width,
				"height":         rec.Height,
				"captured_at_ns": rec.CapturedAtNS,
				"image_url":      "/v1/agent/keyframes/" + rec.ID,
			}, nil
		},
		PrescribeNextSet: func(cbCtx context.Context, apply bool) (any, error) {
			if coachAgent == nil {
				return nil, errors.New("coach agent is disabled")
			}
			return coachAgent.PrescribeCurrent(cbCtx, apply)
		},
		AnalyzeSetForm: func(cbCtx context.Context, sessionID string, setIndex int) (any, error) {
			if coachAgent == nil {
				return nil, errors.New("coach agent is disabled")
			}
			in := coach.SetReviewInput{
				SessionID: sessionID,
				Config:    mgr.Config(),
				Speak:     true,
			}
			if rep, repErr := mgr.ExportSessionReport(cbCtx, sessionID, false); repErr == nil && rep != nil && len(rep.Sets) > 0 {
				in.SessionID = rep.SessionID
				in.History = rep.Sets
				selected := rep.Sets[len(rep.Sets)-1]
				if setIndex > 0 {
					for _, s := range rep.Sets {
						if s.SetIndex == setIndex {
							selected = s
							break
						}
					}
				}
				in.Summary = selected
			}
			return coachAgent.ReviewSet(cbCtx, in)
		},
		SpeakCue: func(cbCtx context.Context, text string, priority string) (any, error) {
			prio := audio.PriorityNormal
			if strings.EqualFold(strings.TrimSpace(priority), "urgent") {
				prio = audio.PriorityUrgent
			}
			res := audioDisp.Speak(cbCtx, audio.CueRequest{
				Text:     text,
				StyleTag: "干脆、有力量感",
				Priority: prio,
			})
			coachBus.Publish(coach.CoachEvent{
				Kind:    coach.EventCoachReply,
				Text:    text,
				Toast:   TruncateASCIIToast(text),
				Urgent:  prio == audio.PriorityUrgent,
				AudioID: res.AudioID,
			})
			return res, nil
		},
		GetHealthReadiness: func(cbCtx context.Context, refresh bool) (any, error) {
			if healthSvc == nil {
				return map[string]any{
					"enabled": false,
					"message": "Google Health integration is disabled",
				}, nil
			}
			if refresh {
				return healthSvc.SyncReadiness(cbCtx, true), nil
			}
			return healthSvc.Status(), nil
		},
		SyncSessionToGoogleHealth: func(cbCtx context.Context, sessionID string, retryAll bool) (any, error) {
			if healthSvc == nil {
				return map[string]any{
					"enabled": false,
					"message": "Google Health integration is disabled",
				}, nil
			}
			if retryAll {
				return healthSvc.RetryOutbox(cbCtx, true), nil
			}
			rep, repErr := mgr.ExportSessionReport(cbCtx, sessionID, false)
			if repErr != nil {
				// Fall back to retrying pending outbox when no active session report exists.
				return healthSvc.RetryOutbox(cbCtx, true), nil
			}
			return healthSvc.EnqueueAndTrySyncWorkout(cbCtx, rep), nil
		},
	})

	cleanupApp := func() {
		if app.realtimeBridge != nil {
			_ = app.realtimeBridge.Close()
		}
		if app.coachBus != nil {
			app.coachBus.Close()
		}
		if app.audioDisp != nil {
			_ = app.audioDisp.Close()
		}
		if app.markerlessCoord != nil {
			app.markerlessCoord.Close()
		}
		if app.personProvider != nil {
			app.personProvider.Close()
		}
		cleanupAll()
	}

	if trackerMode == model.TrackerModeMarkerless {
		// Only enable multi-person pose gating when a real pose provider is present; unannotated
		// offline replays backed by a no-op MockNPU must not starve single-person tracking, while
		// on-board replays backed by real AX620E NPU enable full multi-person and ROM tracking.
		_, isMockNPU := bundle.NPU.(*hal.MockNPU)
		hasPoseProvider := bundle.NPU != nil &&
			!(cfg.HALMode == model.HALModeReplay && strings.TrimSpace(cfg.ReplayAnnotationsPath) == "" && isMockNPU)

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
			cleanupApp()
			return nil, fmt.Errorf("assemble: init markerless coordinator: %w", coordErr)
		}
		app.markerlessCoord = coord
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

	var agentHTTP http.Handler
	if cfg.Agent.Enabled && coachAgent != nil {
		agentHTTP = coach.NewHTTPHandler(coachAgent, realtimeBridge, coachBus, keyframes, audioDisp)
	}
	var healthHTTP http.Handler
	if healthSvc != nil {
		healthHTTP = health.NewHTTPHandler(healthSvc, func(cbCtx context.Context, sessionID string) (*model.SessionReport, error) {
			return mgr.ExportSessionReport(cbCtx, sessionID, false)
		})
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
		AgentHTTP:   agentHTTP,
		HealthHTTP:  healthHTTP,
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

	if cfg.EnableLCD && (cfg.HALMode == model.HALModeAX620E || cfg.HALMode == model.HALModeReplay) {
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

	// Enforce board busy lock in ax620e mode, replay mode with LCD enabled, or when a custom non-board path is explicitly requested.
	shouldLock := cfg.HALMode == model.HALModeAX620E ||
		(cfg.HALMode == model.HALModeReplay && cfg.EnableLCD) ||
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
		var npu hal.NPU
		annPath := hal.ResolveReplayAnnotationsPath(cfg.ReplayDir, cfg.ReplayAnnotationsPath)
		if annPath != "" {
			loadedNPU, annErr := hal.NewReplayAnnotationNPU(annPath, cam.Meta().FrameCount)
			if annErr != nil {
				releaseOnError()
				return hal.Bundle{}, false, fmt.Errorf("assemble: load replay annotations: %w", annErr)
			}
			if err := loadedNPU.LoadModel(ctx, "replay://annotations-npu"); err != nil {
				releaseOnError()
				return hal.Bundle{}, false, fmt.Errorf("assemble: load replay npu model: %w", err)
			}
			npu = loadedNPU
		} else {
			if strings.TrimSpace(cfg.ReplayAnnotationsPath) != "" {
				releaseOnError()
				return hal.Bundle{}, false, fmt.Errorf("assemble: replay annotations file not found: %q", cfg.ReplayAnnotationsPath)
			}
			// On Songguo AX620E builds, attach the real board NPU when the pose model is present
			// so on-board replays exercise full multi-person YOLO11n-Pose and ROM extraction.
			posePath := strings.TrimSpace(cfg.PoseModelPath)
			if posePath == "" {
				posePath = model.DefaultPoseModelPath
			}
			if info, statErr := os.Stat(posePath); statErr == nil && !info.IsDir() {
				canUseBoardNPU := true
				acquiredForReplayNPU := false
				if !lockHeld && strings.TrimSpace(cfg.BusyLockPath) != "" {
					lock := hal.NewBusyLock(cfg.BusyLockPath)
					if lockErr := lock.Acquire(); lockErr == nil {
						bundle.Lock = lock
						lockHeld = true
						acquiredForReplayNPU = true
					} else {
						// Do not bypass hardware mutual exclusion when another board app holds the busy lock.
						canUseBoardNPU = false
					}
				}
				if canUseBoardNPU {
					axNPU, axErr := hal.NewAX620ENPUOnly(ctx, hal.AX620EConfig{
						Width:             cfg.CameraWidth,
						Height:            cfg.CameraHeight,
						PoseModelPath:     posePath,
						UseVNPU:           true,
						ConfThreshold:     0.25,
						IOUThreshold:      0.45,
						KeypointThreshold: 0.35,
						AsyncPose:         cfg.EnableAsyncPose,
						NPUPoseIntervalMS: cfg.NPUPoseIntervalMS,
					})
					if axErr == nil {
						npu = axNPU
					} else if acquiredForReplayNPU && bundle.Lock != nil {
						_ = bundle.Lock.Release()
						bundle.Lock = nil
						lockHeld = false
					}
				}
			}
			if npu == nil {
				mockNPU := hal.NewMockNPU()
				if err := mockNPU.LoadModel(ctx, "replay://annotations-npu"); err != nil {
					releaseOnError()
					return hal.Bundle{}, false, fmt.Errorf("assemble: load replay npu model: %w", err)
				}
				npu = mockNPU
			}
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

	if a.healthSvc != nil {
		a.healthSvc.StartBackgroundSync(pipelineCtx)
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
	if a.realtimeBridge != nil {
		_ = a.realtimeBridge.Close()
	}
	if a.coachBus != nil {
		a.coachBus.Close()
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
	if a.audioDisp != nil {
		_ = a.audioDisp.Close()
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
			if frame.Format == model.PixelFormatRGB24 {
				a.RecordLiveFrameRGB(frame.Width, frame.Height, frame.TimestampNS, frame.Data)
			}

			live := a.mgr.LiveStatus()
			a.hub.Publish(live)
			a.ObserveTelemetryForCoach(live)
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
		if frame.Format == model.PixelFormatRGB24 {
			a.RecordLiveFrameRGB(frame.Width, frame.Height, frame.TimestampNS, frame.Data)
		}

		live := a.mgr.LiveStatus()
		a.hub.Publish(live)
		a.ObserveTelemetryForCoach(live)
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
			if workFrame.Format == model.PixelFormatRGB24 {
				a.RecordLiveFrameRGB(workFrame.Width, workFrame.Height, workFrame.TimestampNS, workFrame.Data)
			}

			live := a.mgr.LiveStatus()
			a.hub.Publish(live)
			a.ObserveTelemetryForCoach(live)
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
		if workFrame.Format == model.PixelFormatRGB24 {
			a.RecordLiveFrameRGB(workFrame.Width, workFrame.Height, workFrame.TimestampNS, workFrame.Data)
		}

		live := a.mgr.LiveStatus()
		a.hub.Publish(live)
		a.ObserveTelemetryForCoach(live)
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

// HealthService returns the offline-first Google Health bidirectional service, or nil when disabled.
func (a *App) HealthService() *health.Service {
	return a.healthSvc
}

// CoachAgent returns the built-in multimodal VBT Coach Agent, or nil when disabled.
func (a *App) CoachAgent() *coach.CoachAgent {
	return a.coachAgent
}

// CoachBus returns the proactive coaching EventBus.
func (a *App) CoachBus() *coach.EventBus {
	return a.coachBus
}

// RealtimeBridge returns the full-duplex MiniCPM-o-5.5 WebSocket bridge, or nil when disabled.
func (a *App) RealtimeBridge() *coach.RealtimeBridge {
	return a.realtimeBridge
}

// KeyframeStore returns the bounded JPEG keyframe ring buffer.
func (a *App) KeyframeStore() *coach.KeyframeStore {
	return a.keyframes
}

// AudioDispatcher returns the dual-channel coaching audio cue dispatcher.
func (a *App) AudioDispatcher() *audio.Dispatcher {
	return a.audioDisp
}

// RecordLiveFrameRGB retains the latest RGB24 frame in a reusable buffer (throttled to ~5 Hz
// to minimize memory bandwidth on embedded targets) and periodically samples a JPEG frame into
// KeyframeStore when an omni realtime session is active.
func (a *App) RecordLiveFrameRGB(w, h int, tsNS int64, rgb []byte) {
	if w <= 0 || h <= 0 || len(rgb) < w*h*3 {
		return
	}
	needLen := w * h * 3
	now := time.Now()

	var omniCopy []byte
	a.liveFrameMu.Lock()
	if !a.lastLiveCopyTime.IsZero() && now.Sub(a.lastLiveCopyTime) < 200*time.Millisecond {
		a.liveFrameMu.Unlock()
		return
	}
	a.lastLiveCopyTime = now
	if cap(a.liveFrameRGB) < needLen {
		a.liveFrameRGB = make([]byte, needLen)
	} else {
		a.liveFrameRGB = a.liveFrameRGB[:needLen]
	}
	copy(a.liveFrameRGB, rgb[:needLen])
	a.liveFrameW = w
	a.liveFrameH = h
	a.liveFrameTS = tsNS

	if a.realtimeBridge != nil && a.keyframes != nil {
		st := a.realtimeBridge.Status()
		if st.Active && st.Mode == "omni" {
			fps := a.cfg.Agent.RealtimeVideoFPS
			if fps <= 0 {
				fps = 1
			}
			minInterval := time.Second / time.Duration(fps)
			if a.lastOmniKFTime.IsZero() || now.Sub(a.lastOmniKFTime) >= minInterval {
				a.lastOmniKFTime = now
				omniCopy = make([]byte, needLen)
				copy(omniCopy, a.liveFrameRGB)
			}
		}
	}
	a.liveFrameMu.Unlock()

	if len(omniCopy) > 0 {
		go func(buf []byte, fw, fh int, fts int64) {
			_, _ = a.keyframes.StoreRGB24(coach.KeyframeRecord{
				Tag:          coach.KeyframeTagLive,
				CapturedAtNS: fts,
			}, fw, fh, buf)
		}(omniCopy, w, h, tsNS)
	}
}

// CaptureLiveKeyframe encodes the latest captured RGB24 frame into KeyframeStore as a JPEG snapshot.
func (a *App) CaptureLiveKeyframe(tag, sessionID string, setIndex, repIndex int) (coach.KeyframeRecord, error) {
	if a.keyframes == nil {
		return coach.KeyframeRecord{}, errors.New("assemble: keyframe store is not initialized")
	}
	a.liveFrameMu.Lock()
	w := a.liveFrameW
	h := a.liveFrameH
	ts := a.liveFrameTS
	if w <= 0 || h <= 0 || len(a.liveFrameRGB) < w*h*3 {
		a.liveFrameMu.Unlock()
		return coach.KeyframeRecord{}, errors.New("assemble: no live RGB24 frame captured yet")
	}
	buf := make([]byte, w*h*3)
	copy(buf, a.liveFrameRGB[:w*h*3])
	a.liveFrameMu.Unlock()

	return a.keyframes.StoreRGB24(coach.KeyframeRecord{
		SessionID:    sessionID,
		SetIndex:     setIndex,
		RepIndex:     repIndex,
		Tag:          tag,
		CapturedAtNS: ts,
	}, w, h, buf)
}

// ObserveTelemetryForCoach edge-detects completed reps and VL% stop alerts to trigger proactive coaching cues.
func (a *App) ObserveTelemetryForCoach(live model.LiveTelemetry) {
	if a.coachBus == nil {
		return
	}

	var repTriggered, vlTriggered bool
	a.obsMu.Lock()
	if !live.SetActive || live.SessionID != a.obsSessionID || live.SetIndex != a.obsSetIndex {
		a.obsSessionID = live.SessionID
		a.obsSetIndex = live.SetIndex
		a.obsCompletedReps = live.CompletedReps
		a.obsStopRecommended = live.StopRecommended
		a.obsMu.Unlock()
		return
	}
	if live.CompletedReps > a.obsCompletedReps {
		a.obsCompletedReps = live.CompletedReps
		repTriggered = true
	}
	if live.StopRecommended && !a.obsStopRecommended {
		a.obsStopRecommended = true
		vlTriggered = true
	}
	a.obsMu.Unlock()

	if repTriggered {
		go a.HandleRepCompleted(live)
	}
	if vlTriggered {
		go a.HandleVLStopTriggered(live)
	}
}

// HandleRepCompleted captures a rep keyframe, synthesizes a fast-path velocity cue, and publishes EventRepCompleted.
func (a *App) HandleRepCompleted(live model.LiveTelemetry) {
	if a.coachBus == nil {
		return
	}
	var kfIDs []string
	if rec, err := a.CaptureLiveKeyframe(coach.KeyframeTagRepPeak, live.SessionID, live.SetIndex, live.CompletedReps); err == nil {
		kfIDs = append(kfIDs, rec.ID)
	}

	text := fmt.Sprintf("第%d次完成，均速 %.2f 米每秒", live.CompletedReps, live.LatestMeanVelocityMPS)
	if live.VelocityLossPct >= 5.0 {
		text += fmt.Sprintf("，掉速 %.0f%%", live.VelocityLossPct)
	}
	toast := fmt.Sprintf("REP #%d  %.2fm/s  VL %.0f%%", live.CompletedReps, live.LatestMeanVelocityMPS, live.VelocityLossPct)

	audioID := ""
	if a.audioDisp != nil && a.cfg.Audio.SpeakRepVelocity {
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
		res := a.audioDisp.Speak(ctx, audio.CueRequest{
			Text:     text,
			StyleTag: "干脆、有力量感",
			Priority: audio.PriorityNormal,
		})
		cancel()
		audioID = res.AudioID
	}

	a.coachBus.Publish(coach.CoachEvent{
		Kind:        coach.EventRepCompleted,
		SessionID:   live.SessionID,
		SetIndex:    live.SetIndex,
		RepIndex:    live.CompletedReps,
		Text:        text,
		Toast:       toast,
		AudioID:     audioID,
		KeyframeIDs: kfIDs,
		Meta: map[string]any{
			"mean_velocity_mps": live.LatestMeanVelocityMPS,
			"velocity_loss_pct": live.VelocityLossPct,
		},
	})
}

// HandleVLStopTriggered dispatches an urgent velocity-loss stop alert across voice cues, EventBus, and LCD HUD.
func (a *App) HandleVLStopTriggered(live model.LiveTelemetry) {
	if a.coachBus == nil {
		return
	}
	text := fmt.Sprintf("注意！掉速已达 %.0f%%，超过设定阈值，建议立即放回杠铃休息！", live.VelocityLossPct)
	toast := fmt.Sprintf("VL %.0f%% STOP! RACK BAR", live.VelocityLossPct)

	audioID := ""
	if a.audioDisp != nil && a.cfg.Audio.SpeakVLWarning {
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
		res := a.audioDisp.Speak(ctx, audio.CueRequest{
			Text:     text,
			StyleTag: "果断、紧迫提醒",
			Priority: audio.PriorityUrgent,
			CacheKey: fmt.Sprintf("vl-stop-%.0f", live.VelocityLossPct),
		})
		cancel()
		audioID = res.AudioID
	}

	a.coachBus.Publish(coach.CoachEvent{
		Kind:      coach.EventVLStopRecommended,
		SessionID: live.SessionID,
		SetIndex:  live.SetIndex,
		RepIndex:  live.CompletedReps,
		Text:      text,
		Toast:     toast,
		Urgent:    true,
		AudioID:   audioID,
		Meta: map[string]any{
			"velocity_loss_pct": live.VelocityLossPct,
			"mean_velocity_mps": live.LatestMeanVelocityMPS,
		},
	})
}

// HandleSetStopped runs an asynchronous multimodal keyframe review and autoregulation prescription after StopSet.
func (a *App) HandleSetStopped(sessionID string, summary model.SetSummary) {
	if a.coachAgent == nil || !a.cfg.Agent.AutoReviewOnSetStop {
		return
	}
	go func() {
		_, _ = a.CaptureLiveKeyframe(coach.KeyframeTagSetEnd, sessionID, summary.SetIndex, summary.EffectiveReps)
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		_, _ = a.coachAgent.ReviewSet(ctx, coach.SetReviewInput{
			SessionID: sessionID,
			Config:    a.mgr.Config(),
			Summary:   summary,
			Speak:     a.cfg.Audio.SpeakSetReview,
		})
	}()
}

// HandleSessionEnded persists the finished workout to the offline-first Google Health outbox and attempts sync.
func (a *App) HandleSessionEnded(report *model.SessionReport) {
	if report == nil || a.healthSvc == nil || !a.cfg.GoogleHealth.AutoSyncWorkout {
		return
	}
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 12*time.Second)
		defer cancel()
		res := a.healthSvc.EnqueueAndTrySyncWorkout(ctx, report)
		st := a.healthSvc.Status()
		if a.coachBus != nil {
			toast := "HEALTH SYNCED"
			if res.Queued && !res.Synced {
				toast = fmt.Sprintf("HEALTH QUEUED (%d)", st.PendingOutboxCount)
			}
			a.coachBus.Publish(coach.CoachEvent{
				Kind:      coach.EventHealthSync,
				SessionID: report.SessionID,
				Text:      res.Message,
				Toast:     toast,
				Meta: map[string]any{
					"synced":               res.Synced,
					"queued":               res.Queued,
					"pending_outbox_count": st.PendingOutboxCount,
					"network_state":        st.NetworkState,
				},
			})
		}
	}()
}

// TruncateASCIIToast strips non-ASCII runes and bounds a string for zero-alloc LCD HUD toast display.
func TruncateASCIIToast(raw string) string {
	var b strings.Builder
	for _, r := range raw {
		if r >= 0x20 && r <= 0x7E {
			b.WriteRune(r)
			if b.Len() >= 36 {
				break
			}
		}
	}
	out := strings.TrimSpace(b.String())
	if out == "" {
		return "COACH CUE"
	}
	return out
}
