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
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/hal"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/server"
	"github.com/ekreke/mini-vbt/internal/ui"
	"github.com/ekreke/mini-vbt/internal/vision"
	"github.com/ekreke/mini-vbt/internal/vision/markerless"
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
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("ReadDir failed: %v", err)
	}
	fset := token.NewFileSet()
	checked := 0
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s failed: %v", name, err)
		}
		checked++
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok {
				continue
			}
			if !fn.Name.IsExported() {
				t.Fatalf("internal/assemble/%s contains unexported func/method %q; all methods in assemble must be exported", name, fn.Name.Name)
			}
		}
	}
	if checked < 2 {
		t.Fatalf("expected at least 2 production Go files in internal/assemble, checked %d", checked)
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

type scriptedCamera struct {
	mu       sync.Mutex
	info     hal.CameraInfo
	frameIdx int
	renderFn func(idx int, dst *model.Frame) error
}

func (c *scriptedCamera) Open(_ context.Context) error { return nil }
func (c *scriptedCamera) Info() hal.CameraInfo         { return c.info }
func (c *scriptedCamera) Close() error                 { return nil }
func (c *scriptedCamera) ReadFrame(ctx context.Context, dst *model.Frame) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	c.mu.Lock()
	idx := c.frameIdx
	c.frameIdx++
	fn := c.renderFn
	c.mu.Unlock()
	return fn(idx, dst)
}

type countingMultiPoseNPU struct {
	multiCalls  atomic.Int32
	poseCalls   atomic.Int32
	detectCalls atomic.Int32
	multiFn     func(frame *model.Frame) ([]hal.PersonPose, error)
	poseFn      func(frame *model.Frame) (*model.PoseResult, error)
}

func (n *countingMultiPoseNPU) LoadModel(_ context.Context, _ string) error { return nil }
func (n *countingMultiPoseNPU) Close() error                                { return nil }
func (n *countingMultiPoseNPU) InferDetect(_ context.Context, _ *model.Frame) ([]model.DetectionBox, error) {
	n.detectCalls.Add(1)
	return nil, nil
}
func (n *countingMultiPoseNPU) InferPose(_ context.Context, frame *model.Frame) (*model.PoseResult, error) {
	n.poseCalls.Add(1)
	if n.poseFn != nil {
		return n.poseFn(frame)
	}
	return nil, nil
}
func (n *countingMultiPoseNPU) InferMultiPose(_ context.Context, frame *model.Frame) ([]hal.PersonPose, error) {
	n.multiCalls.Add(1)
	if n.multiFn != nil {
		return n.multiFn(frame)
	}
	return nil, nil
}

func drawTestPlateFrame(dst *model.Frame, seq uint64, tsNS int64, w, h int, cx, cy, r float64) {
	stride := w * 3
	need := stride * h
	if cap(dst.Data) < need {
		dst.Data = make([]byte, need)
	} else {
		dst.Data = dst.Data[:need]
	}
	dst.Seq = seq
	dst.SourceIndex = int(seq - 1)
	dst.HasSourceIndex = true
	dst.TimestampNS = tsNS
	dst.Width = w
	dst.Height = h
	dst.Stride = stride
	dst.Format = model.PixelFormatRGB24

	// Fill textured light-gray gym wall background for stable ROI and contrast.
	for y := 0; y < h; y++ {
		row := y * stride
		for x := 0; x < w; x++ {
			tex := 0
			if ((x/24)+(y/24))%2 == 0 {
				tex = 12
			}
			v := uint8(192 + tex)
			off := row + x*3
			dst.Data[off] = v
			dst.Data[off+1] = v
			dst.Data[off+2] = v
		}
	}

	// Draw high-contrast dark circular plate with bright metallic center hub.
	r2 := r * r
	hubR2 := (0.18 * r) * (0.18 * r)
	ringR2 := (0.28 * r) * (0.28 * r)
	x0 := int(math.Max(0, math.Floor(cx-r-2)))
	x1 := int(math.Min(float64(w-1), math.Ceil(cx+r+2)))
	y0 := int(math.Max(0, math.Floor(cy-r-2)))
	y1 := int(math.Min(float64(h-1), math.Ceil(cy+r+2)))
	for y := y0; y <= y1; y++ {
		dy := float64(y) - cy
		row := y * stride
		for x := x0; x <= x1; x++ {
			dx := float64(x) - cx
			d2 := dx*dx + dy*dy
			if d2 > r2 {
				continue
			}
			off := row + x*3
			switch {
			case d2 <= hubR2:
				dst.Data[off] = 225
				dst.Data[off+1] = 225
				dst.Data[off+2] = 230
			case d2 <= ringR2:
				dst.Data[off] = 95
				dst.Data[off+1] = 95
				dst.Data[off+2] = 100
			default:
				dst.Data[off] = 28
				dst.Data[off+1] = 30
				dst.Data[off+2] = 34
			}
		}
	}
}

func makeValidSquatPose(tsNS int64, w, h int) *model.PoseResult {
	sf := float64(h) / 480.0
	baseX := float64(w) * 0.50
	kps := make([]model.Keypoint, 26)
	for i := range kps {
		kps[i] = model.Keypoint{ID: i, X: baseX, Y: 100 * sf, Confidence: 0.92}
	}
	setKP := func(id int, x, y float64) {
		kps[id] = model.Keypoint{ID: id, X: x, Y: y, Confidence: 0.95}
	}
	setKP(vision.KPLeftShoulder, baseX-18*sf, 130*sf)
	setKP(vision.KPRightShoulder, baseX+18*sf, 130*sf)
	setKP(vision.KPLeftElbow, baseX-24*sf, 185*sf)
	setKP(vision.KPRightElbow, baseX+24*sf, 185*sf)
	setKP(vision.KPLeftWrist, baseX-20*sf, 145*sf)
	setKP(vision.KPRightWrist, baseX+20*sf, 145*sf)
	setKP(vision.KPLeftHip, baseX-16*sf, 240*sf)
	setKP(vision.KPRightHip, baseX+16*sf, 240*sf)
	setKP(vision.KPLeftKnee, baseX-14*sf, 340*sf)
	setKP(vision.KPRightKnee, baseX+14*sf, 340*sf)
	setKP(vision.KPLeftAnkle, baseX-12*sf, 435*sf)
	setKP(vision.KPRightAnkle, baseX+12*sf, 435*sf)
	setKP(vision.KPLeftBigToe, baseX+14*sf, 442*sf)
	setKP(vision.KPRightBigToe, baseX+16*sf, 442*sf)
	return &model.PoseResult{
		TimestampNS: tsNS,
		Topology:    model.PoseTopologyHalpe26,
		Keypoints:   kps,
		Score:       0.95,
	}
}

func TestNPUPersonProvider_MultiPoseFallbackThrottleAndAsync(t *testing.T) {
	ctx := context.Background()
	var npuMu sync.Mutex

	// 1. MultiPoseNPU path + NPUPoseIntervalMS throttling.
	mp := &countingMultiPoseNPU{
		multiFn: func(frame *model.Frame) ([]hal.PersonPose, error) {
			pose := makeValidSquatPose(frame.TimestampNS, frame.Width, frame.Height)
			return []hal.PersonPose{
				{
					PersonID: 42,
					Box:      model.DetectionBox{Label: "person", X1: 220, Y1: 70, X2: 420, Y2: 450, Confidence: 0.94},
					Score:    0.94,
					Pose:     pose,
				},
			}, nil
		},
	}
	var currentNPU hal.NPU = mp
	prov := NewNPUPersonProvider(&npuMu, func() hal.NPU { return currentNPU }, NPUPersonProviderConfig{
		NPUPoseIntervalMS: 50,
		EnableAsyncPose:   false,
	})
	defer prov.Close()

	f1 := &model.Frame{Width: 640, Height: 480, TimestampNS: 100_000_000}
	people, err := prov.DetectPeople(f1)
	if err != nil || len(people) != 1 || people[0].ID != 42 || people[0].Pose == nil || people[0].LeftShoulder.Confidence <= 0 {
		t.Fatalf("unexpected MultiPose conversion: people=%+v err=%v", people, err)
	}
	if mp.multiCalls.Load() != 1 || mp.poseCalls.Load() != 0 {
		t.Fatalf("expected 1 InferMultiPose and 0 InferPose calls, got multi=%d pose=%d", mp.multiCalls.Load(), mp.poseCalls.Load())
	}

	// Within 50ms throttle window: cached people returned without extra NPU call.
	f2 := &model.Frame{Width: 640, Height: 480, TimestampNS: 120_000_000}
	cached, err := prov.DetectPeople(f2)
	if err != nil || len(cached) != 1 || cached[0].ID != 42 {
		t.Fatalf("expected cached person within throttle window, got %+v err=%v", cached, err)
	}
	if mp.multiCalls.Load() != 1 {
		t.Fatalf("expected throttle to suppress second NPU call, got %d", mp.multiCalls.Load())
	}

	// 2. Fallback to single-pose NPU.InferPose (bounding box computed from keypoints).
	single := hal.NewMockNPU()
	_ = single.LoadModel(ctx, "mock://single")
	single.PoseFn = func(frame *model.Frame) (*model.PoseResult, error) {
		return makeValidSquatPose(frame.TimestampNS, frame.Width, frame.Height), nil
	}
	npuMu.Lock()
	currentNPU = single
	npuMu.Unlock()
	prov.Reset()

	f3 := &model.Frame{Width: 640, Height: 480, TimestampNS: 200_000_000}
	fbPeople, err := prov.DetectPeople(f3)
	if err != nil || len(fbPeople) != 1 || fbPeople[0].Box.Width() <= 0 || fbPeople[0].Box.Height() <= 0 || fbPeople[0].Pose == nil {
		t.Fatalf("expected InferPose fallback with computed box, got %+v err=%v", fbPeople, err)
	}

	// 3. Async background worker populates cache without blocking and shuts down cleanly.
	asyncProv := NewNPUPersonProvider(&npuMu, func() hal.NPU { return mp }, NPUPersonProviderConfig{
		NPUPoseIntervalMS: 0,
		EnableAsyncPose:   true,
	})
	defer asyncProv.Close()

	frameData := make([]byte, 640*480*3)
	fAsync := &model.Frame{Width: 640, Height: 480, Stride: 640 * 3, Format: model.PixelFormatRGB24, TimestampNS: 300_000_000, Data: frameData}
	_, _ = asyncProv.DetectPeople(fAsync)
	deadline := time.Now().Add(2 * time.Second)
	var gotAsync []markerless.PersonCandidate
	for time.Now().Before(deadline) {
		fAsync.TimestampNS += 33_000_000
		gotAsync, _ = asyncProv.DetectPeople(fAsync)
		if len(gotAsync) == 1 && gotAsync[0].ID == 42 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if len(gotAsync) != 1 || gotAsync[0].ID != 42 {
		t.Fatalf("expected async pose provider to populate cached lifter, got %+v", gotAsync)
	}
	asyncProv.Reset()
	asyncProv.Close()
}

func TestApp_MarkerlessAutoScale_RepCommit_AndHubPublish(t *testing.T) {
	ctx := context.Background()
	cfg := model.DefaultAppConfig()
	cfg.HALMode = model.HALModeMock
	cfg.TrackerMode = model.TrackerModeMarkerless
	cfg.CameraWidth = 640
	cfg.CameraHeight = 480
	cfg.CameraFPS = 30
	cfg.EnableAsyncPose = false
	cfg.NPUPoseIntervalMS = 0
	cfg.EnableIMUTiltCorrection = false
	cfg.SQLitePath = ":memory:"
	cfg.GRPCAddr = "127.0.0.1:0"
	cfg.HTTPAddr = "127.0.0.1:0"

	app, err := NewApp(ctx, cfg, "v0.5.0-markerless-test")
	if err != nil {
		t.Fatalf("NewApp failed: %v", err)
	}
	defer app.Stop(ctx)

	// CRITICAL invariant: markerless mode must NOT initialize scaleCal with Manual: true.
	app.stateMu.RLock()
	initScale := app.scaleCal
	app.stateMu.RUnlock()
	if initScale.Valid || initScale.Manual {
		t.Fatalf("markerless mode must start with zero scaleCal (Valid=false, Manual=false), got %+v", initScale)
	}

	// Disable mock wall-clock ticker so RunPipelineLoop runs at full CPU speed for a deterministic squat clip.
	app.cfg.HALMode = model.HALModeReplay

	const (
		w      = 640
		h      = 480
		plateR = 45.0
		topY   = 140.0
		ampPx  = 110.0
		dtNS   = int64(time.Second) / 30
		totalF = 115 // ~3.83s: idle + full descent + concentric ascent + lockout
	)
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	cam := &scriptedCamera{
		info: hal.CameraInfo{Name: "synth-plate", Width: w, Height: h, FPS: 30, Format: model.PixelFormatRGB24},
		renderFn: func(idx int, dst *model.Frame) error {
			if idx >= totalF {
				cancel()
				return context.Canceled
			}
			tSec := float64(idx) / 30.0
			var cy float64
			switch {
			case tSec < 0.40:
				cy = topY
			case tSec < 1.35:
				p := (tSec - 0.40) / 0.95
				cy = topY + ampPx*0.5*(1.0-math.Cos(math.Pi*p))
			case tSec < 2.20:
				p := (tSec - 1.35) / 0.85
				cy = topY + ampPx*0.5*(1.0+math.Cos(math.Pi*p))
			default:
				cy = topY
			}
			drawTestPlateFrame(dst, uint64(idx+1), int64(idx+1)*dtNS, w, h, 320, cy, plateR)
			return nil
		},
	}

	// Replace camera and disable multi-person NPU dependency so pure markerless plate tracking is exercised.
	app.camMu.Lock()
	app.bundle.Camera = hal.NewRecordingCamera(cam, hal.RecorderConfig{Source: "test"})
	app.camMu.Unlock()
	coordCfg := markerless.DefaultConfig()
	coordCfg.EnableMultiPerson = false
	coord, err := markerless.NewCoordinator(coordCfg, w, h, nil)
	if err != nil {
		t.Fatalf("NewCoordinator failed: %v", err)
	}
	app.markerlessCoord.Close()
	app.markerlessCoord = coord

	enableROM := false
	if _, _, _, err := app.SessionManager().StartSetWithPatch(ctx, "sess-markerless-rep", &model.TrainingSetConfigPatch{EnableROM: &enableROM}); err != nil {
		t.Fatalf("StartSetWithPatch failed: %v", err)
	}

	app.RunPipelineLoop(runCtx)

	app.stateMu.RLock()
	autoScale := app.scaleCal
	app.stateMu.RUnlock()
	expectedPPM := (2.0 * plateR) / model.DefaultPlateDiameterM
	if !autoScale.Valid || autoScale.Manual || math.Abs(autoScale.PixelsPerMeter-expectedPPM) > 25.0 {
		t.Fatalf("expected markerless AutoScale ~%.1f px/m with Manual=false, got %+v", expectedPPM, autoScale)
	}

	// Verify ProcessFrameStep committed the rep and published live telemetry to TelemetryHub.
	live := app.SessionManager().LiveStatus()
	if live.CompletedReps < 1 || live.LatestMeanVelocityMPS <= 0 {
		t.Fatalf("expected at least 1 committed rep via ProcessFrameStep, got live=%+v", live)
	}
	hubSnap, ok := app.TelemetryHub().Latest()
	if !ok || hubSnap.CompletedReps < 1 {
		t.Fatalf("expected TelemetryHub to publish committed rep telemetry, got ok=%v snap=%+v", ok, hubSnap)
	}

	// Verify App.Calibrate returns the converged markerless auto-scale when manualPixelsPerMeter <= 0.
	calRes, err := app.Calibrate(ctx, 0.45, 5, 0)
	if err != nil || !calRes.ScaleCalibrated || calRes.ScaleSource != "markerless_auto" {
		t.Fatalf("expected markerless App.Calibrate to return markerless_auto, got res=%+v err=%v", calRes, err)
	}

	// Verify manual calibration pins Manual=true.
	manRes, err := app.Calibrate(ctx, 0.45, 5, 345.0)
	if err != nil || !manRes.Scale.Manual || manRes.Scale.PixelsPerMeter != 345.0 {
		t.Fatalf("expected manual calibration override to pin Manual=true, got res=%+v err=%v", manRes, err)
	}
}

func TestApp_MarkerlessSinglePassMultiPoseReuse(t *testing.T) {
	ctx := context.Background()
	cfg := model.DefaultAppConfig()
	cfg.HALMode = model.HALModeMock
	cfg.TrackerMode = model.TrackerModeMarkerless
	cfg.CameraWidth = 640
	cfg.CameraHeight = 480
	cfg.CameraFPS = 30
	cfg.EnableAsyncPose = false
	cfg.NPUPoseIntervalMS = 0
	cfg.EnableIMUTiltCorrection = false
	cfg.SQLitePath = ":memory:"
	cfg.GRPCAddr = "127.0.0.1:0"
	cfg.HTTPAddr = "127.0.0.1:0"

	app, err := NewApp(ctx, cfg, "v0.5.0-single-pass")
	if err != nil {
		t.Fatalf("NewApp failed: %v", err)
	}
	defer app.Stop(ctx)
	app.cfg.HALMode = model.HALModeReplay

	const (
		w       = 640
		h       = 480
		dtNS    = int64(time.Second) / 30
		warmupF = 18 // 600ms > 400ms CenterSelectWindowNS so LifterSelector locks cleanly
		checkF  = 12
	)

	mp := &countingMultiPoseNPU{
		multiFn: func(frame *model.Frame) ([]hal.PersonPose, error) {
			pose := makeValidSquatPose(frame.TimestampNS, frame.Width, frame.Height)
			return []hal.PersonPose{
				{
					PersonID: 1,
					Box:      model.DetectionBox{Label: "person", X1: 220, Y1: 70, X2: 420, Y2: 450, Confidence: 0.96},
					Score:    0.96,
					Pose:     pose,
				},
			}, nil
		},
	}
	app.npuMu.Lock()
	app.bundle.NPU = mp
	app.npuMu.Unlock()

	var (
		multiBefore int32
		poseBefore  int32
		snapTaken   bool
	)
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	cam := &scriptedCamera{
		info: hal.CameraInfo{Name: "single-pass", Width: w, Height: h, FPS: 30, Format: model.PixelFormatRGB24},
		renderFn: func(idx int, dst *model.Frame) error {
			if idx == warmupF && !snapTaken {
				multiBefore = mp.multiCalls.Load()
				poseBefore = mp.poseCalls.Load()
				snapTaken = true
			}
			if idx >= warmupF+checkF {
				cancel()
				return context.Canceled
			}
			drawTestPlateFrame(dst, uint64(idx+1), int64(idx+1)*dtNS, w, h, 320, 150, 42)
			return nil
		},
	}
	app.camMu.Lock()
	app.bundle.Camera = hal.NewRecordingCamera(cam, hal.RecorderConfig{Source: "test"})
	app.camMu.Unlock()

	enableROM := true
	if _, _, _, err := app.SessionManager().StartSetWithPatch(ctx, "sess-single-pass", &model.TrainingSetConfigPatch{EnableROM: &enableROM}); err != nil {
		t.Fatalf("StartSetWithPatch failed: %v", err)
	}

	app.RunPipelineLoop(runCtx)

	if !snapTaken {
		t.Fatalf("warmup snapshot was never reached")
	}
	multiDelta := mp.multiCalls.Load() - multiBefore
	poseDelta := mp.poseCalls.Load() - poseBefore
	if multiDelta != checkF {
		t.Fatalf("expected InferMultiPose called exactly once per post-lock frame (%d), got %d", checkF, multiDelta)
	}
	if poseDelta != 0 {
		t.Fatalf("expected InferPose called 0 times while SelectedLifter.Pose != nil, got %d", poseDelta)
	}
	live := app.SessionManager().LiveStatus()
	if live.LatestROM == nil || live.LatestROM.ValidMask == 0 {
		t.Fatalf("expected ROMEngine to produce valid ROM from reused SelectedLifter.Pose, got %+v", live.LatestROM)
	}
}

func TestApp_MarkerlessEpochChangeResetsCoordinator(t *testing.T) {
	ctx := context.Background()
	cfg := model.DefaultAppConfig()
	cfg.HALMode = model.HALModeMock
	cfg.TrackerMode = model.TrackerModeMarkerless
	cfg.CameraWidth = 640
	cfg.CameraHeight = 480
	cfg.CameraFPS = 30
	cfg.EnableAsyncPose = false
	cfg.NPUPoseIntervalMS = 0
	cfg.EnableIMUTiltCorrection = false
	cfg.SQLitePath = ":memory:"
	cfg.GRPCAddr = "127.0.0.1:0"
	cfg.HTTPAddr = "127.0.0.1:0"

	app, err := NewApp(ctx, cfg, "v0.5.0-epoch-reset")
	if err != nil {
		t.Fatalf("NewApp failed: %v", err)
	}
	defer app.Stop(ctx)
	app.cfg.HALMode = model.HALModeReplay

	const (
		w    = 640
		h    = 480
		dtNS = int64(time.Second) / 30
	)
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	frame2Processed := make(chan struct{})
	resumeAfterEpoch := make(chan struct{})
	var genAfterFirst uint64
	var once sync.Once

	cam := &scriptedCamera{
		info: hal.CameraInfo{Name: "epoch-reset", Width: w, Height: h, FPS: 30, Format: model.PixelFormatRGB24},
		renderFn: func(idx int, dst *model.Frame) error {
			if idx == 3 {
				once.Do(func() {
					genAfterFirst = app.markerlessCoord.LastDiagnostics().Generation
					close(frame2Processed)
				})
				select {
				case <-resumeAfterEpoch:
				case <-runCtx.Done():
					return runCtx.Err()
				}
			}
			if idx >= 6 {
				cancel()
				return context.Canceled
			}
			drawTestPlateFrame(dst, uint64(idx+1), int64(idx+1)*dtNS, w, h, 320, 150, 42)
			return nil
		},
	}
	app.camMu.Lock()
	app.bundle.Camera = hal.NewRecordingCamera(cam, hal.RecorderConfig{Source: "test"})
	app.camMu.Unlock()

	if _, _, _, err := app.SessionManager().StartSet(ctx, "sess-epoch", nil); err != nil {
		t.Fatalf("StartSet 1 failed: %v", err)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		app.RunPipelineLoop(runCtx)
	}()

	select {
	case <-frame2Processed:
	case <-time.After(3 * time.Second):
		cancel()
		t.Fatalf("timed out waiting for initial markerless frames")
	}

	if _, err := app.SessionManager().StopSet(ctx); err != nil {
		t.Fatalf("StopSet 1 failed: %v", err)
	}
	if _, _, _, err := app.SessionManager().StartSet(ctx, "sess-epoch", nil); err != nil {
		t.Fatalf("StartSet 2 failed: %v", err)
	}
	close(resumeAfterEpoch)

	select {
	case <-done:
	case <-time.After(3 * time.Second):
		cancel()
		t.Fatalf("timed out waiting for pipeline loop exit")
	}

	genAfterSecond := app.markerlessCoord.LastDiagnostics().Generation
	if genAfterSecond <= genAfterFirst {
		t.Fatalf("expected Coordinator.Reset to increment generation on epoch change: before=%d after=%d", genAfterFirst, genAfterSecond)
	}
}

func TestApp_BuildHALBundleAX620EAndRecordingHelpers(t *testing.T) {
	ctx := context.Background()
	clk := clock.NewMonotonicClock()

	// Non-AX620E build must route HALModeAX620E through hal.NewAX620EBundle and clean up its busy lock on error.
	axCfg := model.DefaultAppConfig()
	axCfg.HALMode = model.HALModeAX620E
	axCfg.BusyLockPath = filepath.Join(t.TempDir(), "ax620e.busy")
	if _, _, err := BuildHALBundle(ctx, axCfg, clk); err == nil || !strings.Contains(err.Error(), "ax620e") {
		t.Fatalf("expected ax620e build-tag error on host build, got: %v", err)
	}
	if _, err := os.Stat(axCfg.BusyLockPath); !os.IsNotExist(err) {
		t.Fatalf("expected failed AX620E BuildHALBundle to release busy lock, stat err=%v", err)
	}

	// Verify RecordingCamera wrapper methods are wired on App.
	mockCfg := model.DefaultAppConfig()
	mockCfg.HALMode = model.HALModeMock
	mockCfg.SQLitePath = ":memory:"
	mockCfg.GRPCAddr = "127.0.0.1:0"
	mockCfg.HTTPAddr = "127.0.0.1:0"
	app, err := NewApp(ctx, mockCfg, "v0.5.0-rec")
	if err != nil {
		t.Fatalf("NewApp failed: %v", err)
	}
	defer app.Stop(ctx)

	if _, ok := app.bundle.Camera.(*hal.RecordingCamera); !ok {
		t.Fatalf("expected BuildHALBundle to wrap Camera in *hal.RecordingCamera, got %T", app.bundle.Camera)
	}
	_ = app.RecorderStats()
	_, _ = app.StopRecording()
	_ = app.StartRecording(filepath.Join(t.TempDir(), "rec"))
}

type mockLCDDisplay struct {
	mu           sync.Mutex
	opened       bool
	closed       bool
	frameCount   int
	invalidCount int
	lastW        int
	lastH        int
	lastBytes    int
	firstFrame   chan struct{}
	firstOnce    sync.Once
}

func newMockLCDDisplay() *mockLCDDisplay {
	return &mockLCDDisplay{
		firstFrame: make(chan struct{}),
	}
}

func (d *mockLCDDisplay) Open(_ context.Context) error {
	d.mu.Lock()
	d.opened = true
	d.mu.Unlock()
	return nil
}

func (d *mockLCDDisplay) ShowRGB24(width, height int, rgb []byte) error {
	d.mu.Lock()
	d.frameCount++
	d.lastW = width
	d.lastH = height
	d.lastBytes = len(rgb)
	if width != ui.DefaultHUDWidth || height != ui.DefaultHUDHeight || len(rgb) != ui.DefaultHUDWidth*ui.DefaultHUDHeight*3 {
		d.invalidCount++
	}
	d.mu.Unlock()
	d.firstOnce.Do(func() { close(d.firstFrame) })
	return nil
}

func (d *mockLCDDisplay) Info() hal.DisplayInfo {
	return hal.DisplayInfo{
		Name:   "mock-lcd-640x480",
		Width:  ui.DefaultHUDWidth,
		Height: ui.DefaultHUDHeight,
		Format: model.PixelFormatRGB24,
	}
}

func (d *mockLCDDisplay) Close() error {
	d.mu.Lock()
	d.closed = true
	d.mu.Unlock()
	return nil
}

type mockLCDInput struct {
	mu        sync.Mutex
	opened    bool
	closed    bool
	ch        chan hal.InputEvent
	closeOnce sync.Once
}

func newMockLCDInput() *mockLCDInput {
	return &mockLCDInput{
		ch: make(chan hal.InputEvent, 32),
	}
}

func (in *mockLCDInput) Open(_ context.Context) error {
	in.mu.Lock()
	in.opened = true
	in.mu.Unlock()
	return nil
}

func (in *mockLCDInput) Events() <-chan hal.InputEvent {
	return in.ch
}

func (in *mockLCDInput) Close() error {
	in.mu.Lock()
	in.closed = true
	in.mu.Unlock()
	in.closeOnce.Do(func() { close(in.ch) })
	return nil
}

func TestLCDController_TouchButtonsAndExit(t *testing.T) {
	// Verify LAN Wi-Fi address ranking prefers 10.66.* / 192.168.* / 172.16.* over USB 10.43.*.
	if ScoreIPv4Address(net.ParseIP("10.66.1.25")) >= ScoreIPv4Address(net.ParseIP("10.43.0.1")) {
		t.Fatalf("expected Wi-Fi 10.66.x.x to rank ahead of USB 10.43.x.x")
	}
	if ScoreIPv4Address(net.ParseIP("192.168.1.50")) >= ScoreIPv4Address(net.ParseIP("10.43.0.1")) {
		t.Fatalf("expected LAN 192.168.x.x to rank ahead of USB 10.43.x.x")
	}
	if u := DetectLocalDashboardURL(":8080"); !strings.HasPrefix(u, "http://") || !strings.HasSuffix(u, ":8080/") {
		t.Fatalf("unexpected dashboard URL: %q", u)
	}

	waitCond := func(t *testing.T, desc string, cond func() bool) {
		t.Helper()
		deadline := time.Now().Add(3 * time.Second)
		for time.Now().Before(deadline) {
			if cond() {
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
		t.Fatalf("timed out waiting for %s", desc)
	}

	tapButton := func(in *mockLCDInput, r *ui.HUDRenderer, id ui.ButtonID) {
		rect := r.ButtonRect(id)
		in.ch <- hal.InputEvent{
			Kind:        hal.InputEventTouchDown,
			X:           rect.X + rect.W/2,
			Y:           rect.Y + rect.H/2,
			TimestampNS: time.Now().UnixNano(),
		}
	}

	// Part 1: Verify RGB24 rendering, debounce, touch buttons (StartStop, Exercise, QR), and ButtonExit clean shutdown.
	ctx := context.Background()
	cfg := model.DefaultAppConfig()
	cfg.HALMode = model.HALModeMock
	cfg.CameraFPS = 30
	cfg.GRPCAddr = "127.0.0.1:0"
	cfg.HTTPAddr = "127.0.0.1:0"
	cfg.SQLitePath = ":memory:"

	app, err := NewApp(ctx, cfg, "v0.6.0-lcd-test")
	if err != nil {
		t.Fatalf("NewApp failed: %v", err)
	}

	disp := newMockLCDDisplay()
	input := newMockLCDInput()
	app.SetLCDPeripherals(disp, input)
	ctrl := app.LCDController()
	if ctrl == nil {
		t.Fatalf("expected non-nil LCDController after SetLCDPeripherals")
	}

	runCtx, cancelRun := context.WithTimeout(ctx, 10*time.Second)
	defer cancelRun()
	runDone := make(chan error, 1)
	go func() {
		runDone <- app.Run(runCtx)
	}()

	select {
	case <-disp.firstFrame:
	case <-time.After(3 * time.Second):
		cancelRun()
		t.Fatalf("timed out waiting for first rendered 640x480 RGB24 frame")
	}

	disp.mu.Lock()
	if !disp.opened || disp.frameCount == 0 || disp.invalidCount != 0 || disp.lastW != 640 || disp.lastH != 480 || disp.lastBytes != 640*480*3 {
		t.Fatalf("unexpected display render stats: opened=%v frames=%d invalid=%d last=%dx%d (%d bytes)",
			disp.opened, disp.frameCount, disp.invalidCount, disp.lastW, disp.lastH, disp.lastBytes)
	}
	disp.mu.Unlock()

	renderer := ctrl.Renderer()

	// Verify default 250ms touch debounce suppresses immediate double-tap on QR button.
	tapButton(input, renderer, ui.ButtonQR)
	tapButton(input, renderer, ui.ButtonQR)
	waitCond(t, "QR toggled on once despite rapid double-tap", func() bool {
		return ctrl.ShowQR()
	})
	time.Sleep(40 * time.Millisecond)
	if !ctrl.ShowQR() {
		t.Fatalf("expected default 250ms touch debounce to suppress second rapid QR tap")
	}

	// Disable debounce for rapid deterministic verification of all remaining button flows.
	ctrl.SetTouchDebounce(0)

	// Toggle QR back off.
	tapButton(input, renderer, ui.ButtonQR)
	waitCond(t, "QR toggled off", func() bool {
		return !ctrl.ShowQR()
	})

	// Cycle Exercise: squat -> deadlift -> bench_press -> overhead_press -> squat.
	expectedOrder := []model.ExerciseType{
		model.ExerciseDeadlift,
		model.ExerciseBenchPress,
		model.ExerciseOverheadPress,
		model.ExerciseSquat,
	}
	for _, wantEx := range expectedOrder {
		tapButton(input, renderer, ui.ButtonExercise)
		waitCond(t, "exercise cycled to "+string(wantEx), func() bool {
			return app.SessionManager().Config().Exercise == wantEx
		})
	}

	// Touch ButtonStartStop to start a set, then touch again to stop it.
	tapButton(input, renderer, ui.ButtonStartStop)
	waitCond(t, "set started via ButtonStartStop", func() bool {
		return app.SessionManager().LiveStatus().SetActive
	})
	tapButton(input, renderer, ui.ButtonStartStop)
	waitCond(t, "set stopped via ButtonStartStop", func() bool {
		return !app.SessionManager().LiveStatus().SetActive
	})

	// Touch ButtonExit and confirm App.Run exits cleanly with nil error.
	tapButton(input, renderer, ui.ButtonExit)
	select {
	case err := <-runDone:
		if err != nil {
			t.Fatalf("expected clean nil exit from App.Run on ButtonExit, got: %v", err)
		}
	case <-time.After(3 * time.Second):
		cancelRun()
		t.Fatalf("timed out waiting for App.Run to exit after ButtonExit")
	}

	disp.mu.Lock()
	dispClosed := disp.closed
	disp.mu.Unlock()
	input.mu.Lock()
	inputClosed := input.closed
	input.mu.Unlock()
	if !dispClosed || !inputClosed {
		t.Fatalf("expected display and input to close cleanly on exit: dispClosed=%v inputClosed=%v", dispClosed, inputClosed)
	}

	// Part 2: Verify hardware side key InputEventKeyExit triggers App.RequestExit and clean App.Run exit.
	app2, err := NewApp(ctx, cfg, "v0.6.0-lcd-key-test")
	if err != nil {
		t.Fatalf("NewApp (key exit) failed: %v", err)
	}
	disp2 := newMockLCDDisplay()
	input2 := newMockLCDInput()
	app2.SetLCDPeripherals(disp2, input2)

	runCtx2, cancelRun2 := context.WithTimeout(ctx, 10*time.Second)
	defer cancelRun2()
	runDone2 := make(chan error, 1)
	go func() {
		runDone2 <- app2.Run(runCtx2)
	}()

	select {
	case <-disp2.firstFrame:
	case <-time.After(3 * time.Second):
		cancelRun2()
		t.Fatalf("timed out waiting for first rendered frame on app2")
	}

	input2.ch <- hal.InputEvent{
		Kind:        hal.InputEventKeyExit,
		TimestampNS: time.Now().UnixNano(),
	}
	select {
	case err := <-runDone2:
		if err != nil {
			t.Fatalf("expected clean nil exit from App.Run on InputEventKeyExit, got: %v", err)
		}
	case <-time.After(3 * time.Second):
		cancelRun2()
		t.Fatalf("timed out waiting for App.Run to exit after InputEventKeyExit")
	}

	disp2.mu.Lock()
	disp2Closed := disp2.closed
	disp2.mu.Unlock()
	input2.mu.Lock()
	input2Closed := input2.closed
	input2.mu.Unlock()
	if !disp2Closed || !input2Closed {
		t.Fatalf("expected app2 display and input to close cleanly on key exit: dispClosed=%v inputClosed=%v", disp2Closed, input2Closed)
	}
}

func TestApp_CoachAgentAndGoogleHealthOfflineResilience(t *testing.T) {
	ctx := context.Background()
	cfg := model.DefaultAppConfig()
	cfg.HALMode = model.HALModeMock
	cfg.SQLitePath = ":memory:"
	cfg.GRPCAddr = "127.0.0.1:0"
	cfg.HTTPAddr = "127.0.0.1:0"
	cfg.GoogleHealth.Provider = model.GoogleHealthProviderAuto
	cfg.GoogleHealth.StateFile = filepath.Join(t.TempDir(), "gh_state.json")

	app, err := NewApp(ctx, cfg, "v0.7.0-agent-health-test")
	if err != nil {
		t.Fatalf("NewApp failed: %v", err)
	}
	if err := app.Start(ctx); err != nil {
		t.Fatalf("App.Start failed: %v", err)
	}
	defer func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = app.Stop(stopCtx)
	}()

	base := "http://" + app.HTTPAddr()
	client := &http.Client{Timeout: 5 * time.Second}

	// 1. Existing /v1/health liveness endpoint remains intact alongside /v1/health/google/*.
	resp, err := client.Get(base + "/v1/health")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/health failed: resp=%v err=%v", resp, err)
	}
	_ = resp.Body.Close()

	// 2. /harness/tools exposes all 14 tools (8 core + 4 coach/vision + 2 Google Health).
	toolsResp, err := client.Get(base + "/harness/tools")
	if err != nil || toolsResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /harness/tools failed: resp=%v err=%v", toolsResp, err)
	}
	var toolsPayload struct {
		Tools []map[string]any `json:"tools"`
	}
	if err := json.NewDecoder(toolsResp.Body).Decode(&toolsPayload); err != nil {
		t.Fatalf("decode /harness/tools failed: %v", err)
	}
	_ = toolsResp.Body.Close()
	if len(toolsPayload.Tools) != 14 {
		t.Fatalf("expected 14 harness tools, got %d", len(toolsPayload.Tools))
	}

	// 3. Local Google Health ingest feeds both ReadinessSnapshot and session.HRProvider (RecoveryAdvisor).
	ingestResp, err := client.Post(base+"/v1/health/ingest", "application/json", strings.NewReader(`{
		"latest_hr_bpm": 124,
		"resting_hr_bpm": 56,
		"hrv_rmssd_ms": 62,
		"sleep_duration_min": 420,
		"source": "test_companion"
	}`))
	if err != nil || ingestResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/health/ingest failed: resp=%v err=%v", ingestResp, err)
	}
	_ = ingestResp.Body.Close()

	// 4. REST /v1/agent/chat works offline/mock and executes real harness tools.
	chatResp, err := client.Post(base+"/v1/agent/chat", "application/json", strings.NewReader(`{
		"message": "帮我把深蹲重量调到 95kg"
	}`))
	if err != nil || chatResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/agent/chat failed: resp=%v err=%v", chatResp, err)
	}
	var chatResult struct {
		Reply         string           `json:"reply"`
		ExecutedTools []map[string]any `json:"executed_tools"`
	}
	if err := json.NewDecoder(chatResp.Body).Decode(&chatResult); err != nil {
		t.Fatalf("decode /v1/agent/chat failed: %v", err)
	}
	_ = chatResp.Body.Close()
	if strings.TrimSpace(chatResult.Reply) == "" || len(chatResult.ExecutedTools) == 0 {
		t.Fatalf("expected non-empty reply and executed tool traces, got %+v", chatResult)
	}

	// 5. Completing a session without Google OAuth queues the workout safely in the persistent outbox.
	startResp, err := client.Post(base+"/v1/training/sets:start", "application/json", strings.NewReader(`{"session_id":"sess-gh-outbox"}`))
	if err != nil || startResp.StatusCode != http.StatusOK {
		t.Fatalf("start set failed: resp=%v err=%v", startResp, err)
	}
	_ = startResp.Body.Close()

	stopResp, err := client.Post(base+"/v1/training/sets:stop", "application/json", strings.NewReader(`{"session_id":"sess-gh-outbox"}`))
	if err != nil || stopResp.StatusCode != http.StatusOK {
		t.Fatalf("stop set failed: resp=%v err=%v", stopResp, err)
	}
	_ = stopResp.Body.Close()

	endResp, err := client.Post(base+"/v1/training/sessions:end", "application/json", strings.NewReader(`{"session_id":"sess-gh-outbox"}`))
	if err != nil || endResp.StatusCode != http.StatusOK {
		t.Fatalf("end session failed: resp=%v err=%v", endResp, err)
	}
	_ = endResp.Body.Close()

	deadline := time.Now().Add(3 * time.Second)
	pending := 0
	for time.Now().Before(deadline) {
		stResp, err := client.Get(base + "/v1/health/google/status")
		if err == nil && stResp.StatusCode == http.StatusOK {
			var st struct {
				PendingOutboxCount int `json:"pending_outbox_count"`
			}
			_ = json.NewDecoder(stResp.Body).Decode(&st)
			_ = stResp.Body.Close()
			if st.PendingOutboxCount >= 1 {
				pending = st.PendingOutboxCount
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if pending < 1 {
		t.Fatalf("expected ended session to be queued in persistent Google Health outbox, got pending=%d", pending)
	}

	// 6. Realtime status endpoint responds cleanly.
	rtResp, err := client.Get(base + "/v1/agent/realtime/status")
	if err != nil || rtResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/agent/realtime/status failed: resp=%v err=%v", rtResp, err)
	}
	_ = rtResp.Body.Close()
}
