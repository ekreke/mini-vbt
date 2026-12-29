package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"runtime/debug"
	"syscall"
	"time"

	"github.com/ekreke/mini-vbt/internal/assemble"
	"github.com/ekreke/mini-vbt/internal/model"
)

func main() {
	// Keep Go heap RSS well within the 45 MB embedded budget on Songguo (512 MB RAM)
	// unless overridden explicitly by environment variables.
	if os.Getenv("GOGC") == "" {
		debug.SetGCPercent(20)
	}
	if os.Getenv("GOMEMLIMIT") == "" {
		debug.SetMemoryLimit(9 << 20)
	}

	var (
		configPath    = flag.String("config", "", "Path to YAML/JSON runtime configuration file")
		halMode       = flag.String("hal-mode", "", "Override HAL mode (mock | replay | ax620e)")
		trackerMode   = flag.String("tracker-mode", "", "Override barbell tracker mode (auto | detector | markerless)")
		cameraWidth   = flag.Int("camera-width", 0, "Override camera capture width in pixels")
		cameraHeight  = flag.Int("camera-height", 0, "Override camera capture height in pixels")
		cameraFPS     = flag.Float64("camera-fps", 0, "Override nominal camera capture FPS")
		cameraFormat  = flag.String("camera-format", "", "Override camera pixel format (rgb24 | nv12)")
		poseModel     = flag.String("pose-model", "", "Override on-board pose model path")
		npuIntervalMS = flag.Int("npu-interval-ms", 0, "Override NPU pose inference interval in milliseconds")
		asyncPose     = flag.Bool("async-pose", false, "Override asynchronous background pose inference")
		recordDir     = flag.String("record-dir", "", "Override raw frame recording output directory")
		replayDir     = flag.String("replay-dir", "", "Override offline replay directory")
		replayAnn     = flag.String("replay-annotations", "", "Override replay JSONL annotations path")
		enableLCD     = flag.Bool("lcd", false, "Enable on-device 640x480 LCD HUD and touch/key controls")
		boardAudio    = flag.Bool("board-audio", false, "Enable on-device ALSA speaker playback alongside Web audio cues")
		llmProvider   = flag.String("llm-provider", "", "Override LLM provider (mock | map | openai_compat)")
		googleHealth  = flag.String("google-health", "", "Override Google Health mode (off | auto | mock | google_v4)")
		googleProxy   = flag.String("google-proxy", "", "Optional HTTP proxy URL dedicated to Google Health API traffic")
		grpcAddr      = flag.String("grpc-addr", "", "Override gRPC listen address (e.g. :50051)")
		httpAddr      = flag.String("http-addr", "", "Override HTTP gateway/harness/web listen address (e.g. :8080)")
		sqlitePath    = flag.String("sqlite-path", "", "Override SQLite database path")
		busyLockPath  = flag.String("busy-lock-path", "", "Override hardware busy lock PID marker path")
		version       = flag.String("version", "dev", "Build version reported by /v1/health")
	)
	flag.Parse()

	setFlags := make(map[string]bool)
	flag.Visit(func(f *flag.Flag) {
		setFlags[f.Name] = true
	})

	cfg, err := assemble.LoadConfig(*configPath)
	if err != nil {
		log.Fatalf("load config failed: %v", err)
	}
	if setFlags["hal-mode"] {
		cfg.HALMode = model.HALMode(*halMode)
	}
	if setFlags["tracker-mode"] {
		cfg.TrackerMode = model.TrackerMode(*trackerMode)
	}
	if setFlags["camera-width"] {
		cfg.CameraWidth = *cameraWidth
	}
	if setFlags["camera-height"] {
		cfg.CameraHeight = *cameraHeight
	}
	if setFlags["camera-fps"] {
		cfg.CameraFPS = *cameraFPS
	}
	if setFlags["camera-format"] {
		cfg.CameraFormat = model.PixelFormat(*cameraFormat)
	}
	if setFlags["pose-model"] {
		cfg.PoseModelPath = *poseModel
	}
	if setFlags["npu-interval-ms"] {
		cfg.NPUPoseIntervalMS = *npuIntervalMS
	}
	if setFlags["async-pose"] {
		cfg.EnableAsyncPose = *asyncPose
	}
	if setFlags["record-dir"] {
		cfg.RecordDir = *recordDir
	}
	if setFlags["replay-dir"] {
		cfg.ReplayDir = *replayDir
	}
	if setFlags["replay-annotations"] {
		cfg.ReplayAnnotationsPath = *replayAnn
	}
	if setFlags["lcd"] {
		cfg.EnableLCD = *enableLCD
	}
	if setFlags["board-audio"] && *boardAudio {
		cfg.Audio.Mode = model.AudioModeBoth
	}
	if setFlags["llm-provider"] {
		cfg.LLM.Provider = model.LLMProviderKind(*llmProvider)
	}
	if setFlags["google-health"] {
		cfg.GoogleHealth.Provider = model.GoogleHealthProviderKind(*googleHealth)
	}
	if setFlags["google-proxy"] {
		cfg.GoogleHealth.ProxyURL = *googleProxy
	}
	if setFlags["grpc-addr"] {
		cfg.GRPCAddr = *grpcAddr
	}
	if setFlags["http-addr"] {
		cfg.HTTPAddr = *httpAddr
	}
	if setFlags["sqlite-path"] {
		cfg.SQLitePath = *sqlitePath
	}
	if setFlags["busy-lock-path"] {
		cfg.BusyLockPath = *busyLockPath
	}
	if err := cfg.Validate(); err != nil {
		log.Fatalf("invalid runtime configuration: %v", err)
	}

	sigCtx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	app, err := assemble.NewApp(sigCtx, cfg, *version)
	if err != nil {
		log.Fatalf("initialize mini-vbt app failed: %v", err)
	}

	if err := app.Start(sigCtx); err != nil {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		_ = app.Stop(shutdownCtx)
		cancel()
		log.Fatalf("start mini-vbt app failed: %v", err)
	}

	log.Printf("mini-vbt %s started (hal=%s, tracker=%s, grpc=%s, http=%s, sqlite=%s)",
		*version, cfg.HALMode, cfg.EffectiveTrackerMode(), app.GRPCAddr(), app.HTTPAddr(), cfg.SQLitePath)
	fmt.Printf("Dashboard: http://%s/\nHarness:   http://%s/harness/tools\nMCP:       http://%s/mcp\n",
		app.HTTPAddr(), app.HTTPAddr(), app.HTTPAddr())

	var fatalErr error
	select {
	case <-sigCtx.Done():
		log.Printf("shutdown signal received; draining servers and releasing resources...")
	case <-app.ExitSignal():
		log.Printf("on-device exit requested; draining servers and releasing resources...")
	case err := <-app.FatalErr():
		fatalErr = err
		log.Printf("server exited unexpectedly: %v; shutting down...", err)
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := app.Stop(shutdownCtx); err != nil {
		log.Fatalf("graceful shutdown failed: %v", err)
	}
	if fatalErr != nil {
		log.Fatalf("mini-vbt terminated with error: %v", fatalErr)
	}
	log.Printf("mini-vbt stopped cleanly")
}
