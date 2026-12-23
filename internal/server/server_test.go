package server

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	minivbtv1 "github.com/ekreke/mini-vbt/gen/go/minivbt/v1"
	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
	"github.com/ekreke/mini-vbt/internal/vision"
	"github.com/ekreke/mini-vbt/web"
)

func TestTelemetryHub_NonBlockingDropOldestAndMaxHz(t *testing.T) {
	hub := NewTelemetryHub(2)

	// Slow subscriber that never drains until after rapid publishing.
	slowCh, slowUnsub := hub.Subscribe("", 60)
	defer slowUnsub()

	// Publish 20 frames spaced by 20ms (50Hz) -> buffer size 2 must evict oldest without blocking.
	for i := 1; i <= 20; i++ {
		hub.Publish(model.LiveTelemetry{
			SessionID:     "sess-hub",
			CompletedReps: i,
			TimestampNS:   int64(i) * int64(20*time.Millisecond),
		})
	}

	got1 := <-slowCh
	got2 := <-slowCh
	if got1.CompletedReps != 19 || got2.CompletedReps != 20 {
		t.Fatalf("expected drop-oldest to keep latest frames 19 & 20, got %d & %d", got1.CompletedReps, got2.CompletedReps)
	}

	// Verify max_hz=10 (100ms min interval) throttles 50ms-spaced frames using a non-evicting buffer.
	throttleHub := NewTelemetryHub(8)
	throttledCh, throttledUnsub := throttleHub.Subscribe("sess-throttle", 10)
	defer throttledUnsub()

	baseNS := int64(10 * time.Second)
	for i := 0; i < 6; i++ {
		throttleHub.Publish(model.LiveTelemetry{
			SessionID:          "sess-throttle",
			InstantVelocityMPS: float64(i) * 0.1,
			TimestampNS:        baseNS + int64(i)*int64(50*time.Millisecond),
		})
	}
	count := 0
	for {
		select {
		case <-throttledCh:
			count++
		default:
			goto doneDrain
		}
	}
doneDrain:
	if count != 3 {
		t.Fatalf("expected 10Hz throttle over 250ms span to accept 3 frames (0ms, 100ms, 200ms), got %d", count)
	}

	slowUnsub()
	throttledUnsub()
	if hub.SubscriberCount() != 0 || throttleHub.SubscriberCount() != 0 {
		t.Fatalf("expected 0 subscribers after unsubscribe, got %d / %d", hub.SubscriberCount(), throttleHub.SubscriberCount())
	}
}

func TestRouter_GRPC_Gateway_Stream_And_EmbeddedWeb(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := session.NewManager(store, session.WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}
	hub := NewTelemetryHub(8)

	webFS, err := web.DistFS()
	if err != nil {
		t.Fatalf("web.DistFS failed: %v", err)
	}

	routerCfg := RouterConfig{
		Training: NewTrainingService(mgr, hub),
		Report:   NewReportService(mgr),
		System: NewSystemService(
			"v0.4.0-test",
			clk,
			WithSystemStatusProvider(func() SystemStatusSnapshot {
				return SystemStatusSnapshot{
					HALMode:      "mock",
					CameraFPS:    60.0,
					BusyLockHeld: false,
					Tilt: model.CameraTiltCalibration{
						PitchRad: 0.1,
						Valid:    true,
					},
				}
			}),
			WithCalibrationRunner(func(_ context.Context, plateDiameterM float64, _ int, _ float64) (CalibrationResult, error) {
				sc, err := vision.NewManualScaleCalibration(420.0, clk.NowNS())
				sc.PlateDiameterM = plateDiameterM
				return CalibrationResult{
					Scale:           sc,
					Tilt:            model.CameraTiltCalibration{PitchRad: 0.05, Valid: true, CalibratedAtNS: clk.NowNS()},
					ScaleCalibrated: true,
					ScaleSource:     "plate_auto",
				}, err
			}),
		),
		WebFS: webFS,
	}

	httpHandler, err := NewHTTPHandler(ctx, routerCfg)
	if err != nil {
		t.Fatalf("NewHTTPHandler failed: %v", err)
	}
	httpSrv := httptest.NewServer(httpHandler)
	defer httpSrv.Close()

	// 1. Embedded Web UI at "/".
	resp, err := http.Get(httpSrv.URL + "/")
	if err != nil {
		t.Fatalf("GET / failed: %v", err)
	}
	bodyBuf := new(bytes.Buffer)
	_, _ = bodyBuf.ReadFrom(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(bodyBuf.String(), "window.MiniVBT") {
		t.Fatalf("unexpected GET / response: status=%d len=%d", resp.StatusCode, bodyBuf.Len())
	}

	// 2. System status & calibration via grpc-gateway.
	stResp, err := http.Get(httpSrv.URL + "/v1/system/status")
	if err != nil || stResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/system/status failed: resp=%v err=%v", stResp, err)
	}
	var stPayload map[string]any
	_ = json.NewDecoder(stResp.Body).Decode(&stPayload)
	_ = stResp.Body.Close()
	if stPayload["halMode"] != "mock" {
		t.Fatalf("unexpected system status payload: %+v", stPayload)
	}

	calResp, err := http.Post(httpSrv.URL+"/v1/system/calibrate", "application/json", strings.NewReader(`{"plateDiameterM":0.45,"imuSampleCount":10}`))
	if err != nil || calResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/system/calibrate failed: resp=%v err=%v", calResp, err)
	}
	_ = calResp.Body.Close()

	// 3. Full training lifecycle over grpc-gateway: SetConfig -> StartSet -> RecordHRSample -> Stream -> StopSet -> Recovery -> EndSession -> Report -> History.
	cfgResp, err := http.Post(httpSrv.URL+"/v1/training/config", "application/json", strings.NewReader(`{
		"config": {"exercise":"EXERCISE_TYPE_SQUAT","loadKg":100,"velocityLossThresholdPct":20,"enableRom":true}
	}`))
	if err != nil || cfgResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/training/config failed: resp=%v err=%v", cfgResp, err)
	}
	_ = cfgResp.Body.Close()

	startResp, err := http.Post(httpSrv.URL+"/v1/training/sets:start", "application/json", strings.NewReader(`{"sessionId":"sess-gw-1"}`))
	if err != nil || startResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/training/sets:start failed: resp=%v err=%v", startResp, err)
	}
	_ = startResp.Body.Close()

	// StreamLiveTelemetry over HTTP NDJSON.
	streamCtx, cancelStream := context.WithTimeout(ctx, 2*time.Second)
	defer cancelStream()
	streamReq, _ := http.NewRequestWithContext(streamCtx, http.MethodGet, httpSrv.URL+"/v1/training/live:stream?session_id=sess-gw-1&max_hz=30", nil)
	streamResp, err := http.DefaultClient.Do(streamReq)
	if err != nil || streamResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/training/live:stream failed: resp=%v err=%v", streamResp, err)
	}
	scanner := bufio.NewScanner(streamResp.Body)
	if !scanner.Scan() {
		t.Fatalf("expected at least 1 NDJSON telemetry frame from live:stream")
	}
	if !strings.Contains(scanner.Text(), "sess-gw-1") {
		t.Fatalf("unexpected live:stream frame: %s", scanner.Text())
	}
	cancelStream()
	_ = streamResp.Body.Close()

	hrResp, err := http.Post(httpSrv.URL+"/v1/training/hr", "application/json", strings.NewReader(`{"bpm":135,"source":"fitbit_air"}`))
	if err != nil || hrResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/training/hr failed: resp=%v err=%v", hrResp, err)
	}
	_ = hrResp.Body.Close()

	stopResp, err := http.Post(httpSrv.URL+"/v1/training/sets:stop", "application/json", strings.NewReader(`{"sessionId":"sess-gw-1"}`))
	if err != nil || stopResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/training/sets:stop failed: resp=%v err=%v", stopResp, err)
	}
	_ = stopResp.Body.Close()

	recResp, err := http.Get(httpSrv.URL + "/v1/training/recovery-advice")
	if err != nil || recResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/training/recovery-advice failed: resp=%v err=%v", recResp, err)
	}
	var recPayload map[string]any
	_ = json.NewDecoder(recResp.Body).Decode(&recPayload)
	_ = recResp.Body.Close()
	if recPayload["hrSource"] != "stored" {
		t.Fatalf("expected stored HR metadata in recovery advice, got %+v", recPayload)
	}

	endResp, err := http.Post(httpSrv.URL+"/v1/training/sessions:end", "application/json", strings.NewReader(`{"sessionId":"sess-gw-1"}`))
	if err != nil || endResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/training/sessions:end failed: resp=%v err=%v", endResp, err)
	}
	_ = endResp.Body.Close()

	// 4. Native gRPC verification against ReportService & SystemService.
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen grpc failed: %v", err)
	}
	grpcSrv := NewGRPCServer(routerCfg)
	go func() { _ = grpcSrv.Serve(lis) }()
	defer grpcSrv.Stop()

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("grpc dial failed: %v", err)
	}
	defer conn.Close()

	repClient := minivbtv1.NewReportServiceClient(conn)
	expResp, err := repClient.ExportSessionReport(ctx, &minivbtv1.ExportSessionReportRequest{
		SessionId:       "sess-gw-1",
		IncludeMarkdown: true,
	})
	if err != nil || expResp.GetReport().GetSessionId() != "sess-gw-1" || expResp.GetReport().GetMarkdownSummary() == "" {
		t.Fatalf("gRPC ExportSessionReport failed: resp=%+v err=%v", expResp, err)
	}
	histResp, err := repClient.QueryHistory(ctx, &minivbtv1.QueryHistoryRequest{
		Exercise: minivbtv1.ExerciseType_EXERCISE_TYPE_SQUAT,
		Limit:    10,
	})
	if err != nil || len(histResp.GetSets()) != 1 {
		t.Fatalf("gRPC QueryHistory failed: sets=%d err=%v", len(histResp.GetSets()), err)
	}
}

func TestTrainingService_PartialConfigPreservesEnableROMAndRejectsInvalid(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	mgr, err := session.NewManager(store)
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}
	hub := NewTelemetryHub(8)
	httpHandler, err := NewHTTPHandler(ctx, RouterConfig{
		Training: NewTrainingService(mgr, hub),
		Report:   NewReportService(mgr),
		System: NewSystemService("v0.4.0", nil, WithCalibrationRunner(func(_ context.Context, _ float64, _ int, manualPPM float64) (CalibrationResult, error) {
			if manualPPM > 0 {
				return CalibrationResult{
					Scale:           vision.ScaleCalibration{PixelsPerMeter: manualPPM, Valid: true},
					ScaleCalibrated: true,
					ScaleSource:     "manual",
				}, nil
			}
			return CalibrationResult{}, ErrNoPlateDetected
		})),
	})
	if err != nil {
		t.Fatalf("NewHTTPHandler failed: %v", err)
	}
	srv := httptest.NewServer(httpHandler)
	defer srv.Close()

	// 1. Set custom exercise with EnableROM=true via patch.
	r1, err := http.Post(srv.URL+"/v1/training/config", "application/json", strings.NewReader(`{
		"patch":{"exercise":"EXERCISE_TYPE_CUSTOM","customExerciseName":"bicep_curl","loadKg":30,"enableRom":true}
	}`))
	if err != nil || r1.StatusCode != http.StatusOK {
		t.Fatalf("initial custom SetConfig patch failed: resp=%v err=%v", r1, err)
	}
	_ = r1.Body.Close()

	// 2. Partial patch changing only loadKg must preserve EnableROM=true and customExerciseName="bicep_curl".
	r2, err := http.Post(srv.URL+"/v1/training/config", "application/json", strings.NewReader(`{
		"patch":{"loadKg":35}
	}`))
	if err != nil || r2.StatusCode != http.StatusOK {
		t.Fatalf("partial loadKg patch failed: resp=%v err=%v", r2, err)
	}
	_ = r2.Body.Close()
	got := mgr.Config()
	if !got.EnableROM || got.CustomExerciseName != "bicep_curl" || got.LoadKg != 35 {
		t.Fatalf("partial patch corrupted config: %+v", got)
	}

	// 3. Explicit loadKg=0 (bodyweight) must be allowed; negative loadKg or <=0 VL% must return 400.
	rZero, err := http.Post(srv.URL+"/v1/training/config", "application/json", strings.NewReader(`{"patch":{"loadKg":0}}`))
	if err != nil || rZero.StatusCode != http.StatusOK || mgr.Config().LoadKg != 0 {
		t.Fatalf("bodyweight loadKg=0 failed: resp=%v cfg=%+v err=%v", rZero, mgr.Config(), err)
	}
	_ = rZero.Body.Close()

	rNeg, err := http.Post(srv.URL+"/v1/training/config", "application/json", strings.NewReader(`{"patch":{"loadKg":-10}}`))
	if err != nil || rNeg.StatusCode != http.StatusBadRequest {
		t.Fatalf("negative loadKg expected 400, got resp=%v err=%v", rNeg, err)
	}
	_ = rNeg.Body.Close()

	rZeroVL, err := http.Post(srv.URL+"/v1/training/config", "application/json", strings.NewReader(`{"patch":{"velocityLossThresholdPct":0}}`))
	if err != nil || rZeroVL.StatusCode != http.StatusBadRequest {
		t.Fatalf("zero velocityLossThresholdPct expected 400, got resp=%v err=%v", rZeroVL, err)
	}
	_ = rZeroVL.Body.Close()

	// 4. Reserved session_id "current" and invalid StartSet patches must be rejected with 400 (never 500).
	rReserved, err := http.Post(srv.URL+"/v1/training/sets:start", "application/json", strings.NewReader(`{"sessionId":"current"}`))
	if err != nil || rReserved.StatusCode != http.StatusBadRequest {
		t.Fatalf("reserved sessionId 'current' expected 400, got resp=%v err=%v", rReserved, err)
	}
	_ = rReserved.Body.Close()

	rStartNegLoad, err := http.Post(srv.URL+"/v1/training/sets:start", "application/json", strings.NewReader(`{"patch":{"loadKg":-1}}`))
	if err != nil || rStartNegLoad.StatusCode != http.StatusBadRequest {
		t.Fatalf("StartSet with negative loadKg expected 400, got resp=%v err=%v", rStartNegLoad, err)
	}
	_ = rStartNegLoad.Body.Close()

	rStartBadVel, err := http.Post(srv.URL+"/v1/training/sets:start", "application/json", strings.NewReader(`{"patch":{"targetMinVelocityMps":0.9,"targetMaxVelocityMps":0.4}}`))
	if err != nil || rStartBadVel.StatusCode != http.StatusBadRequest {
		t.Fatalf("StartSet with reversed velocity range expected 400, got resp=%v err=%v", rStartBadVel, err)
	}
	_ = rStartBadVel.Body.Close()

	// 5. Oversized /v1/* payload must return 413 Request Entity Too Large.
	bigBody := `{"patch":{"customExerciseName":"` + strings.Repeat("a", DefaultMaxHTTPBodyBytes+1024) + `"}}`
	rBig, err := http.Post(srv.URL+"/v1/training/config", "application/json", strings.NewReader(bigBody))
	if err != nil || rBig.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized /v1/* payload expected 413, got resp=%v err=%v", rBig, err)
	}
	_ = rBig.Body.Close()

	// 6. Idle GetLiveStatus with unknown session_id -> 404; negative HR in GetRecoveryAdvice -> 400; negative/no-plate calibration -> 400.
	rLive, err := http.Get(srv.URL + "/v1/training/live?session_id=non-existent")
	if err != nil || rLive.StatusCode != http.StatusNotFound {
		t.Fatalf("idle GetLiveStatus with session_id expected 404, got resp=%v err=%v", rLive, err)
	}
	_ = rLive.Body.Close()

	rRecNeg, err := http.Get(srv.URL + "/v1/training/recovery-advice?current_hr_bpm=-50")
	if err != nil || rRecNeg.StatusCode != http.StatusBadRequest {
		t.Fatalf("negative current_hr_bpm expected 400, got resp=%v err=%v", rRecNeg, err)
	}
	_ = rRecNeg.Body.Close()

	rCalNeg, err := http.Post(srv.URL+"/v1/system/calibrate", "application/json", strings.NewReader(`{"plateDiameterM":-0.5}`))
	if err != nil || rCalNeg.StatusCode != http.StatusBadRequest {
		t.Fatalf("negative plateDiameterM expected 400, got resp=%v err=%v", rCalNeg, err)
	}
	_ = rCalNeg.Body.Close()

	rCalNoPlate, err := http.Post(srv.URL+"/v1/system/calibrate", "application/json", strings.NewReader(`{"plateDiameterM":0.45}`))
	if err != nil || rCalNoPlate.StatusCode != http.StatusBadRequest {
		t.Fatalf("no-plate auto calibration expected 400 FailedPrecondition, got resp=%v err=%v", rCalNoPlate, err)
	}
	_ = rCalNoPlate.Body.Close()

	rCalManual, err := http.Post(srv.URL+"/v1/system/calibrate", "application/json", strings.NewReader(`{"plateDiameterM":0.45,"manualPixelsPerMeter":380}`))
	if err != nil || rCalManual.StatusCode != http.StatusOK {
		t.Fatalf("explicit manual calibration expected 200, got resp=%v err=%v", rCalManual, err)
	}
	_ = rCalManual.Body.Close()
}

func TestTelemetryHub_StateTransitionsBypassThrottleAndMaxSubscribers(t *testing.T) {
	hub := NewTelemetryHub(8)
	hub.SetMaxSubscribers(2)

	ch1, unsub1, err := hub.TrySubscribe("", 1) // 1 Hz strict throttle
	if err != nil {
		t.Fatalf("TrySubscribe 1 failed: %v", err)
	}
	defer unsub1()
	_, unsub2, err := hub.TrySubscribe("", 1)
	if err != nil {
		t.Fatalf("TrySubscribe 2 failed: %v", err)
	}
	defer unsub2()

	if _, _, err := hub.TrySubscribe("", 1); err != ErrTooManySubscribers {
		t.Fatalf("3rd subscriber expected ErrTooManySubscribers, got %v", err)
	}

	// Publish frame at t=1s, then immediately publish state transition (SetActive=true) at identical t=1s (delta==0).
	hub.Publish(model.LiveTelemetry{SessionID: "s1", SetActive: false, TimestampNS: int64(time.Second)})
	hub.Publish(model.LiveTelemetry{SessionID: "s1", SetActive: true, SetIndex: 1, TimestampNS: int64(time.Second)})
	hub.Publish(model.LiveTelemetry{SessionID: "", SetActive: false, TimestampNS: 0}) // EndSession reset

	got := make([]model.LiveTelemetry, 0, 3)
	for len(got) < 3 {
		select {
		case msg := <-ch1:
			got = append(got, msg)
		case <-time.After(200 * time.Millisecond):
			t.Fatalf("expected all 3 state-transition frames to bypass 1Hz throttle, got %d: %+v", len(got), got)
		}
	}
	if !got[1].SetActive || got[2].SessionID != "" {
		t.Fatalf("unexpected state transition delivery order: %+v", got)
	}
}

func TestHubOrdersSnapshotsAcrossTransitions(t *testing.T) {
	hub := NewTelemetryHub(8)
	defer hub.Close()
	ch, off := hub.Subscribe("", 1)
	defer off()
	a := model.LiveTelemetry{Revision: 5, SessionID: "A", TimestampNS: 100}
	b := model.LiveTelemetry{Revision: 6, SessionID: "B", TimestampNS: 10}
	idle := model.LiveTelemetry{Revision: 7}
	for _, v := range []model.LiveTelemetry{b, a, b, {SessionID: "legacy"}} {
		hub.Publish(v)
	}
	if got, ok := hub.Latest(); !ok || got != b {
		t.Fatalf("cache regressed: %+v", got)
	}
	late, cancel := hub.Subscribe("", 1)
	defer cancel()
	hub.Publish(idle)
	hub.Publish(b)
	for _, c := range []<-chan model.LiveTelemetry{ch, late} {
		for _, want := range []model.LiveTelemetry{b, idle} {
			select {
			case got := <-c:
				if got != want {
					t.Fatalf("got %+v want %+v", got, want)
				}
			default:
				t.Fatal("missing snapshot")
			}
		}
		if len(c) != 0 {
			t.Fatal("stale or duplicate snapshot queued")
		}
	}
}
