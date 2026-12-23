package assemble

import (
	"context"
	"encoding/json"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/hal"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/server"
)

func TestLoadConfig_ExampleYAML(t *testing.T) {
	cfgPath := filepath.Join("..", "..", "configs", "mini-vbt.example.yaml")
	cfg, err := LoadConfig(cfgPath)
	if err != nil {
		t.Fatalf("LoadConfig(%s) failed: %v", cfgPath, err)
	}
	if cfg.HALMode != model.HALModeReplay || cfg.CameraWidth != 640 || cfg.CameraHeight != 480 || cfg.LLM.Provider != model.LLMProviderMock {
		t.Fatalf("unexpected loaded example config: %+v", cfg)
	}
}

func TestApp_EndToEndMockLifecycleAndGracefulShutdown(t *testing.T) {
	ctx := context.Background()
	lockPath := filepath.Join(t.TempDir(), "mini-vbt.busy")

	cfg := model.DefaultAppConfig()
	cfg.HALMode = model.HALModeMock
	cfg.CameraFPS = 30
	cfg.GRPCAddr = "127.0.0.1:0"
	cfg.HTTPAddr = "127.0.0.1:0"
	cfg.SQLitePath = ":memory:"
	cfg.BusyLockPath = lockPath

	app, err := NewApp(ctx, cfg, "v0.4.0-e2e")
	if err != nil {
		t.Fatalf("NewApp failed: %v", err)
	}
	if err := app.Start(ctx); err != nil {
		t.Fatalf("App.Start failed: %v", err)
	}

	// Verify explicit local BusyLock was acquired.
	if _, err := os.Stat(lockPath); err != nil {
		t.Fatalf("expected busy lock file at %s, got err: %v", lockPath, err)
	}

	baseURL := "http://" + app.HTTPAddr()
	client := &http.Client{
		Timeout: 3 * time.Second,
		Transport: &http.Transport{
			DisableKeepAlives: true,
		},
	}

	// 1. /v1/health
	resp, err := client.Get(baseURL + "/v1/health")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/health failed: resp=%v err=%v", resp, err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()

	// 2. /v1/system/status
	stResp, err := client.Get(baseURL + "/v1/system/status")
	if err != nil || stResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/system/status failed: resp=%v err=%v", stResp, err)
	}
	var st map[string]any
	_ = json.NewDecoder(stResp.Body).Decode(&st)
	_ = stResp.Body.Close()
	if st["halMode"] != "mock" || st["busyLockHeld"] != true {
		t.Fatalf("unexpected system status: %+v", st)
	}

	// 3. /harness/tools & /harness/tools/set_config
	hResp, err := client.Post(baseURL+"/harness/tools/set_config", "application/json", strings.NewReader(`{"exercise":"squat","load_kg":85}`))
	if err != nil || hResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /harness/tools/set_config failed: resp=%v err=%v", hResp, err)
	}
	_, _ = io.Copy(io.Discard, hResp.Body)
	_ = hResp.Body.Close()

	// 4. /mcp initialize
	mResp, err := client.Post(baseURL+"/mcp", "application/json", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}`))
	if err != nil || mResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /mcp failed: resp=%v err=%v", mResp, err)
	}
	_, _ = io.Copy(io.Discard, mResp.Body)
	_ = mResp.Body.Close()

	// 5. Embedded dashboard at "/"
	webResp, err := client.Get(baseURL + "/")
	if err != nil || webResp.StatusCode != http.StatusOK {
		t.Fatalf("GET / failed: resp=%v err=%v", webResp, err)
	}
	htmlBytes, _ := io.ReadAll(webResp.Body)
	_ = webResp.Body.Close()
	if !strings.Contains(string(htmlBytes), "mini-vbt") {
		t.Fatalf("expected embedded dashboard HTML at /")
	}

	// 6. Exercise concurrent /v1/system/calibrate while RunPipelineLoop is actively running (-race regression for P0-1).
	var calWG sync.WaitGroup
	for i := 0; i < 3; i++ {
		calWG.Add(1)
		go func() {
			defer calWG.Done()
			calResp, calErr := client.Post(baseURL+"/v1/system/calibrate", "application/json", strings.NewReader(`{"plateDiameterM":0.45,"imuSampleCount":5}`))
			if calErr != nil {
				t.Errorf("concurrent POST /v1/system/calibrate failed: %v", calErr)
				return
			}
			_, _ = io.Copy(io.Discard, calResp.Body)
			_ = calResp.Body.Close()
			if calResp.StatusCode != http.StatusOK {
				t.Errorf("concurrent calibrate status got %d, want 200", calResp.StatusCode)
			}
		}()
	}
	calWG.Wait()

	// 7. Verify an active /v1/training/live:stream subscriber does not stall App.Stop.
	streamResp, err := client.Get(baseURL + "/v1/training/live:stream?max_hz=15")
	if err != nil || streamResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/training/live:stream failed: resp=%v err=%v", streamResp, err)
	}
	defer streamResp.Body.Close()

	// 8. Graceful idempotent shutdown must close active streams and release BusyLock cleanly.
	stopCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	if err := app.Stop(stopCtx); err != nil {
		t.Fatalf("App.Stop failed: %v", err)
	}
	if err := app.Stop(stopCtx); err != nil {
		t.Fatalf("second App.Stop must be idempotent, got: %v", err)
	}
	// Starting an already stopped App must fail cleanly instead of running on closed resources.
	if err := app.Start(ctx); err == nil {
		t.Fatalf("expected Start after Stop to fail")
	}
	if _, err := os.Stat(lockPath); !os.IsNotExist(err) {
		t.Fatalf("expected busy lock file to be released after Stop, stat err=%v", err)
	}
}

func TestAssemblePackage_AllFunctionsAndMethodsExported(t *testing.T) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "app.go", nil, 0)
	if err != nil {
		t.Fatalf("parse app.go failed: %v", err)
	}
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok {
			continue
		}
		if !fn.Name.IsExported() {
			t.Fatalf("internal/assemble/app.go contains unexported func/method %q; all methods in assemble must be exported", fn.Name.Name)
		}
	}
}

func TestApp_MockProducesValidMetrics_ActiveROMIsolation_AndHonestCalibration(t *testing.T) {
	ctx := context.Background()
	cfg := model.DefaultAppConfig()
	cfg.HALMode = model.HALModeMock
	cfg.CameraFPS = 60
	cfg.GRPCAddr = "127.0.0.1:0"
	cfg.HTTPAddr = "127.0.0.1:0"
	cfg.SQLitePath = ":memory:"

	app, err := NewApp(ctx, cfg, "v0.4.2-test")
	if err != nil {
		t.Fatalf("NewApp failed: %v", err)
	}
	if err := app.Start(ctx); err != nil {
		t.Fatalf("App.Start failed: %v", err)
	}
	defer func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = app.Stop(stopCtx)
	}()

	// 1. Auto plate calibration on synthetic squat NPU must succeed with ~400 px/m and source "plate_auto".
	calRes, err := app.Calibrate(ctx, 0.45, 5, 0)
	if err != nil {
		t.Fatalf("auto plate calibration failed on synthetic squat NPU: %v", err)
	}
	if !calRes.ScaleCalibrated || calRes.ScaleSource != "plate_auto" || math.Abs(calRes.Scale.PixelsPerMeter-400.0) > 1.0 {
		t.Fatalf("unexpected auto calibration result: %+v", calRes)
	}

	// 2. Start a set with EnableROM=true, then immediately disable EnableROM for the NEXT set.
	// Active set must continue running pose inference and collecting valid ROM measurements.
	enableTrue := true
	enableFalse := false
	if _, _, _, err := app.SessionManager().StartSetWithPatch(ctx, "sess-active-rom", &model.TrainingSetConfigPatch{EnableROM: &enableTrue}); err != nil {
		t.Fatalf("StartSetWithPatch failed: %v", err)
	}
	if _, err := app.SessionManager().PatchConfig(model.TrainingSetConfigPatch{EnableROM: &enableFalse}); err != nil {
		t.Fatalf("mid-set PatchConfig EnableROM=false failed: %v", err)
	}

	// Wait briefly for RunPipelineLoop to process synthetic frames and populate valid velocity + ROM.
	deadline := time.Now().Add(2 * time.Second)
	sawValidROM := false
	sawBarPos := false
	for time.Now().Before(deadline) {
		live := app.SessionManager().LiveStatus()
		if live.LatestROM != nil && live.LatestROM.ValidMask != 0 {
			sawValidROM = true
		}
		if live.BarbellPosition.Z != 0 || live.InstantVelocityMPS != 0 {
			sawBarPos = true
		}
		if sawValidROM && sawBarPos {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if !sawValidROM {
		t.Fatalf("expected active set to continue collecting valid ROM despite next-set EnableROM=false")
	}
	if !sawBarPos {
		t.Fatalf("expected synthetic mock mode to produce non-zero barbell tracking metrics")
	}

	// 3. Verify honest calibration failure when NPU detects no barbell plates (and explicit manual fallback works).
	emptyNPU := hal.NewMockNPU()
	_ = emptyNPU.LoadModel(ctx, "mock://empty")
	var poseCalls atomic.Int32
	emptyNPU.PoseFn = func(frame *model.Frame) (*model.PoseResult, error) {
		poseCalls.Add(1)
		return &model.PoseResult{TimestampNS: frame.TimestampNS}, nil
	}
	app.npuMu.Lock()
	app.bundle.NPU = emptyNPU
	app.npuMu.Unlock()

	if _, err := app.Calibrate(ctx, 0.45, 5, 0); !errors.Is(err, server.ErrNoPlateDetected) {
		t.Fatalf("expected ErrNoPlateDetected when no plate is visible, got %v", err)
	}
	manualRes, err := app.Calibrate(ctx, 0.45, 5, 375.0)
	if err != nil || !manualRes.ScaleCalibrated || manualRes.ScaleSource != "manual" || manualRes.Scale.PixelsPerMeter != 375.0 {
		t.Fatalf("expected explicit manual calibration to succeed, got res=%+v err=%v", manualRes, err)
	}
	// Confirm pose inference was still called while active set remained running with EnableROM=true.
	time.Sleep(80 * time.Millisecond)
	if poseCalls.Load() == 0 {
		t.Fatalf("expected active set with EnableROM=true to keep invoking InferPose even when pending EnableROM=false")
	}
}

func TestPipelineDropsFramesAcrossSessionChange(t *testing.T) {
	for _, stage := range []string{"detection", "pose", "pose-error", "no-pose"} {
		t.Run(stage, func(t *testing.T) {
			ctx := context.Background()
			cfg := model.DefaultAppConfig()
			cfg.SQLitePath = ":memory:"
			cfg.HALMode = model.HALModeMock
			app, err := NewApp(ctx, cfg, "test")
			if err != nil {
				t.Fatal(err)
			}
			defer app.Stop(ctx)
			m := app.mgr
			if _, _, _, err = m.StartSet(ctx, "A", nil); err != nil {
				t.Fatal(err)
			}
			n := app.bundle.NPU.(*hal.MockNPU)
			detect, pose := n.DetectFn, n.PoseFn
			entered, release := make(chan struct{}), make(chan struct{})
			run, cancel := context.WithTimeout(ctx, 2*time.Second)
			defer cancel()
			var seen bool
			n.DetectFn = func(f *model.Frame) ([]model.DetectionBox, error) {
				if seen {
					cancel()
					return nil, context.Canceled
				}
				seen = true
				if stage == "detection" {
					close(entered)
					<-release
				}
				return detect(f)
			}
			n.PoseFn = func(f *model.Frame) (*model.PoseResult, error) {
				if stage != "detection" {
					close(entered)
					<-release
				}
				switch stage {
				case "pose-error":
					return nil, errors.New("pose failed")
				case "no-pose":
					return nil, nil
				}
				return pose(f)
			}
			done := make(chan struct{})
			go func() { defer close(done); app.RunPipelineLoop(run) }()
			defer func() {
				cancel()
				select {
				case <-release:
				default:
					close(release)
				}
				<-done
			}()
			select {
			case <-entered:
			case <-run.Done():
				t.Fatal("inference did not start")
			}
			if _, err = m.EndSession(ctx); err != nil {
				t.Fatal(err)
			}
			if _, _, _, err = m.StartSet(ctx, "B", nil); err != nil {
				t.Fatal(err)
			}
			before := m.LiveStatus()
			app.hub.Publish(before)
			close(release)
			<-done
			if got := m.LiveStatus(); got != before {
				t.Errorf("old frame changed new session: %+v", got)
			}
			if got, ok := app.hub.Latest(); !ok || got != before {
				t.Errorf("hub regressed: %+v", got)
			}
			report, err := m.EndSession(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if len(report.ROMRecords) != 0 {
				t.Fatal("previous session's ROM persisted in B")
			}
		})
	}
}

func TestDashboardStaleCommandsAcrossClients(t *testing.T) {
	ctx := context.Background()
	cfg := model.DefaultAppConfig()
	cfg.HALMode = model.HALModeMock
	cfg.SQLitePath = ":memory:"
	cfg.GRPCAddr = "127.0.0.1:0"
	cfg.HTTPAddr = "127.0.0.1:0"
	app, err := NewApp(ctx, cfg, "test")
	if err != nil {
		t.Fatal(err)
	}
	defer app.Stop(ctx)
	if err = app.Start(ctx); err != nil {
		t.Fatal(err)
	}
	mgr := app.SessionManager()
	dashboard := &http.Client{Timeout: 3 * time.Second}
	harness := &http.Client{Timeout: 3 * time.Second}
	base := "http://" + app.HTTPAddr()
	post := func(path, body string, want int) {
		t.Helper()
		resp, err := dashboard.Post(base+"/v1/training/"+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != want {
			msg, _ := io.ReadAll(resp.Body)
			t.Fatalf("%s %s got %d: %s", path, body, resp.StatusCode, msg)
		}
	}
	start := func(id string) {
		t.Helper()
		resp, err := harness.Post(base+"/harness/tools/start_set", "application/json", strings.NewReader(`{"session_id":"`+id+`"}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("start %s: %s", id, resp.Status)
		}
	}
	start("A")
	const first = `{"sessionId":"A","expectedSetIndex":1}`
	post("sets:stop", first, 200)
	start("A")
	before := mgr.FrameEpoch()
	for _, action := range []string{"sets:stop", "sessions:end"} {
		post(action, first, 409)
		post(action, `{"sessionId":"A","expectedSetIndex":0}`, 400)
		post(action, `{"expectedSetIndex":2}`, 400)
	}
	if mgr.FrameEpoch() != before || !mgr.LiveStatus().SetActive {
		t.Fatal("stale or invalid request modified set 2")
	}
	post("sessions:end", `{"sessionId":"A","expectedSetIndex":2}`, 200)
	start("B")
	before = mgr.FrameEpoch()
	post("sets:stop", first, 400)
	post("sessions:end", first, 400)
	if mgr.FrameEpoch() != before || !mgr.LiveStatus().SetActive {
		t.Fatal("stale request modified session B")
	}
	post("sets:stop", `{"sessionId":"B"}`, 200)
	post("sessions:end", `{"sessionId":"B","expectedSetIndex":1}`, 200)
	if mgr.LiveStatus().SessionID != "" {
		t.Fatal("session still active")
	}
}
