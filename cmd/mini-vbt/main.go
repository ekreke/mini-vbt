package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os/signal"
	"syscall"
	"time"

	"github.com/ekreke/mini-vbt/internal/assemble"
	"github.com/ekreke/mini-vbt/internal/model"
)

func main() {
	var (
		configPath   = flag.String("config", "", "Path to YAML/JSON runtime configuration file")
		halMode      = flag.String("hal-mode", "", "Override HAL mode (mock | replay | ax620e)")
		replayDir    = flag.String("replay-dir", "", "Override offline replay directory")
		replayAnn    = flag.String("replay-annotations", "", "Override replay JSONL annotations path")
		grpcAddr     = flag.String("grpc-addr", "", "Override gRPC listen address (e.g. :50051)")
		httpAddr     = flag.String("http-addr", "", "Override HTTP gateway/harness/web listen address (e.g. :8080)")
		sqlitePath   = flag.String("sqlite-path", "", "Override SQLite database path")
		busyLockPath = flag.String("busy-lock-path", "", "Override hardware busy lock PID marker path")
		version      = flag.String("version", "dev", "Build version reported by /v1/health")
	)
	flag.Parse()

	cfg, err := assemble.LoadConfig(*configPath)
	if err != nil {
		log.Fatalf("load config failed: %v", err)
	}
	if *halMode != "" {
		cfg.HALMode = model.HALMode(*halMode)
	}
	if *replayDir != "" {
		cfg.ReplayDir = *replayDir
	}
	if *replayAnn != "" {
		cfg.ReplayAnnotationsPath = *replayAnn
	}
	if *grpcAddr != "" {
		cfg.GRPCAddr = *grpcAddr
	}
	if *httpAddr != "" {
		cfg.HTTPAddr = *httpAddr
	}
	if *sqlitePath != "" {
		cfg.SQLitePath = *sqlitePath
	}
	if *busyLockPath != "" {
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

	log.Printf("mini-vbt %s started (hal=%s, grpc=%s, http=%s, sqlite=%s)",
		*version, cfg.HALMode, app.GRPCAddr(), app.HTTPAddr(), cfg.SQLitePath)
	fmt.Printf("Dashboard: http://%s/\nHarness:   http://%s/harness/tools\nMCP:       http://%s/mcp\n",
		app.HTTPAddr(), app.HTTPAddr(), app.HTTPAddr())

	var fatalErr error
	select {
	case <-sigCtx.Done():
		log.Printf("shutdown signal received; draining servers and releasing resources...")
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
