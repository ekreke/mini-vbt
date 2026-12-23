package session

import (
	"context"
	"errors"
	"math"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/kinematics"
	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/storage"
	"github.com/ekreke/mini-vbt/internal/vision"
)

// feedSyntheticSquatSet drives Manager.ProcessTrackSample with analytic raised-cosine squat reps.
func feedSyntheticSquatSet(
	t *testing.T,
	mgr *Manager,
	clk *clock.FakeClock,
	conDurationsSec []float64,
) (stopTriggered bool) {
	t.Helper()
	const (
		fps     = 60.0
		ampM    = 0.65
		eccDur  = 1.0
		holdDur = 0.45
	)
	dt := time.Duration(math.Round(float64(time.Second) / fps))

	feed := func(z, vz, az float64) {
		clk.Advance(dt)
		_, tel := mgr.ProcessTrackSample(vision.TrackSample{
			TimestampNS:      clk.NowNS(),
			TrackID:          1,
			Valid:            true,
			Locked:           true,
			PositionM:        model.Vec3{Z: z},
			VelocityMPS:      model.Vec3{Z: vz},
			AccelerationMPS2: model.Vec3{Z: az},
		}, fps)
		if tel.StopRecommended {
			stopTriggered = true
		}
	}

	// Initial rest.
	for i := 0; i < 15; i++ {
		feed(0, 0, 0)
	}
	for _, conDur := range conDurationsSec {
		eccSteps := int(math.Round(eccDur * fps))
		wE := math.Pi / eccDur
		for i := 1; i <= eccSteps; i++ {
			sec := float64(i) / fps
			z := -0.5 * ampM * (1.0 - math.Cos(wE*sec))
			vz := -0.5 * ampM * wE * math.Sin(wE*sec)
			az := -0.5 * ampM * wE * wE * math.Cos(wE*sec)
			feed(z, vz, az)
		}
		conSteps := int(math.Round(conDur * fps))
		wC := math.Pi / conDur
		for i := 1; i <= conSteps; i++ {
			sec := float64(i) / fps
			z := -ampM + 0.5*ampM*(1.0-math.Cos(wC*sec))
			vz := 0.5 * ampM * wC * math.Sin(wC*sec)
			az := 0.5 * ampM * wC * wC * math.Cos(wC*sec)
			feed(z, vz, az)
		}
		holdSteps := int(math.Round(holdDur * fps))
		for i := 0; i < holdSteps; i++ {
			feed(0, 0, 0)
		}
	}
	return stopTriggered
}

func TestSessionEndToEnd_MockLLM_SQLite_CrossWeekReportAndRecovery(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "session_e2e.db")
	store, err := storage.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	// Seed last week's squat session (7 days prior): 2 sets @ 100kg x 4 reps (total volume = 800kg),
	// weighted mean velocity = 0.650 m/s, 1 VL-compliant set.
	thisWeekWall := time.Date(2026, 12, 22, 14, 0, 0, 0, time.UTC)
	lastWeekWall := thisWeekWall.Add(-7 * 24 * time.Hour)

	if err := store.CreateSession(ctx, storage.SessionRecord{
		SessionID:        "sess-last-week",
		StartedAtNS:      100,
		EndedAtNS:        500,
		StartedAtUnixSec: lastWeekWall.Unix(),
		EndedAtUnixSec:   lastWeekWall.Add(30 * time.Minute).Unix(),
	}); err != nil {
		t.Fatalf("seed last-week session failed: %v", err)
	}
	for idx, set := range []model.SetSummary{
		{SetIndex: 1, Exercise: model.ExerciseSquat, LoadKg: 100, EffectiveReps: 4, MeanVelocityMPS: 0.68, PeakVelocityMPS: 1.05, VelocityLossPct: 14.0, VLTargetMet: true},
		{SetIndex: 2, Exercise: model.ExerciseSquat, LoadKg: 100, EffectiveReps: 4, MeanVelocityMPS: 0.62, PeakVelocityMPS: 0.98, VelocityLossPct: 24.0, VLTargetMet: false},
	} {
		if err := store.SaveSet(ctx, "sess-last-week", lastWeekWall.Unix()+int64(idx*300), lastWeekWall.Unix()+int64(idx*300+40), set); err != nil {
			t.Fatalf("seed last-week set %d failed: %v", idx+1, err)
		}
	}

	clk := clock.NewFakeClock(1_000_000)
	mockLLM := llm.NewMockClient()
	advisor := NewRecoveryAdvisor(DefaultRecoveryConfig(), store, nil, mockLLM)
	reporter := NewReporter(DefaultReporterConfig(), store, mockLLM)

	mgr, err := NewManager(
		store,
		WithClock(clk),
		WithWallClock(func() time.Time { return thisWeekWall }),
		WithRecoveryAdvisor(advisor),
		WithReporter(reporter),
	)
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	cfg := model.DefaultTrainingSetConfig()
	cfg.Exercise = model.ExerciseSquat
	cfg.LoadKg = 100.0
	cfg.VelocityLossThresholdPct = 20.0

	// Set 1: 3 reps with mild velocity loss (~11% <= 20% -> VLTargetMet = true, no stop alert).
	sessID, setIdx, _, err := mgr.StartSet(ctx, "sess-this-week", &cfg)
	if err != nil || sessID != "sess-this-week" || setIdx != 1 {
		t.Fatalf("StartSet 1 failed: sess=%q idx=%d err=%v", sessID, setIdx, err)
	}
	if stopTriggered := feedSyntheticSquatSet(t, mgr, clk, []float64{0.80, 0.85, 0.90}); stopTriggered {
		t.Fatalf("did not expect VL stop alert on set 1 (VL ~11%% < 20%%)")
	}
	if err := mgr.ProcessROM(ctx, kinematics.ROMResult{
		Measurement: model.ROMMeasurement{
			LeftKneeDeg:   76.0,
			RightKneeDeg:  78.0,
			LeftAnkleDeg:  66.0,
			RightAnkleDeg: 67.0,
			SquatDepthM:   -0.07,
			SymmetryScore: 96.0,
			TimestampNS:   clk.NowNS(),
		},
		Valid: kinematics.ROMValidity{LeftKnee: true, RightKnee: true, SquatDepth: true, Symmetry: true},
	}); err != nil {
		t.Fatalf("ProcessROM failed: %v", err)
	}

	sum1, err := mgr.StopSet(ctx)
	if err != nil {
		t.Fatalf("StopSet 1 failed: %v", err)
	}
	if sum1.EffectiveReps != 3 || !sum1.VLTargetMet {
		t.Fatalf("unexpected set 1 summary: %+v", sum1)
	}

	// Simulate Fitbit Air heart-rate reading right after set 1 (elevated HR 142 BPM -> not ready yet).
	if err := mgr.RecordHRSample(ctx, 142, "fitbit_air"); err != nil {
		t.Fatalf("RecordHRSample failed: %v", err)
	}
	advHot, err := mgr.GetRecoveryAdvice(ctx, 0)
	if err != nil {
		t.Fatalf("GetRecoveryAdvice (elevated HR) failed: %v", err)
	}
	if advHot.ReadyForNextSet || advHot.CurrentHRBPM != 142 || advHot.RecommendedRestSeconds <= 150 {
		t.Fatalf("expected unready advice with extended rest at 142 BPM, got %+v", advHot)
	}

	// Rest 240s and heart rate drops to 112 BPM -> ready for set 2.
	clk.Advance(240 * time.Second)
	advReady, err := mgr.GetRecoveryAdvice(ctx, 112)
	if err != nil {
		t.Fatalf("GetRecoveryAdvice (recovered HR) failed: %v", err)
	}
	if !advReady.ReadyForNextSet || advReady.CurrentHRBPM != 112 {
		t.Fatalf("expected ready advice after rest & 112 BPM, got %+v", advReady)
	}

	// Set 2: 3 reps pushing into fatigue (rep 3 conDur=1.08s -> VL ~26% >= 20% -> stop alert triggered!).
	_, setIdx2, _, err := mgr.StartSet(ctx, "sess-this-week", &cfg)
	if err != nil || setIdx2 != 2 {
		t.Fatalf("StartSet 2 failed: idx=%d err=%v", setIdx2, err)
	}
	if stopTriggered := feedSyntheticSquatSet(t, mgr, clk, []float64{0.80, 0.90, 1.08}); !stopTriggered {
		t.Fatalf("expected VL%% stop recommendation on set 2 when rep 3 VL >= 20%%")
	}
	sum2, err := mgr.StopSet(ctx)
	if err != nil {
		t.Fatalf("StopSet 2 failed: %v", err)
	}
	if sum2.EffectiveReps != 3 || sum2.VLTargetMet {
		t.Fatalf("expected set 2 to exceed VL threshold (VLTargetMet=false), got %+v", sum2)
	}

	// Set 3: 4 reps @ 105kg well within VL threshold -> total this-week volume = 300 + 300 + 420 = 1020kg (+27.5% vs 800kg),
	// VL-compliant sets = 2 (+1 vs last week's 1).
	cfg3 := cfg
	cfg3.LoadKg = 105.0
	if _, _, _, err := mgr.StartSet(ctx, "sess-this-week", &cfg3); err != nil {
		t.Fatalf("StartSet 3 failed: %v", err)
	}
	feedSyntheticSquatSet(t, mgr, clk, []float64{0.82, 0.85, 0.88, 0.91})
	sum3, err := mgr.StopSet(ctx)
	if err != nil || !sum3.VLTargetMet {
		t.Fatalf("StopSet 3 failed or not VL compliant: sum=%+v err=%v", sum3, err)
	}

	// End session and verify cross-week comparison & Markdown report card.
	report, err := mgr.EndSession(ctx)
	if err != nil {
		t.Fatalf("EndSession failed: %v", err)
	}
	if report.Comparison == nil {
		t.Fatalf("expected non-nil last-week PeriodComparison")
	}
	// Effective volume delta: (1020 - 800) / 800 = +27.5%.
	if math.Abs(report.Comparison.EffectiveVolumeDeltaPct-27.5) > 0.1 {
		t.Fatalf("EffectiveVolumeDeltaPct got %.2f%%, want +27.5%%", report.Comparison.EffectiveVolumeDeltaPct)
	}
	// Mean velocity improved relative to last week's 0.650 m/s (this week ~0.73+ m/s).
	if report.Comparison.MeanVelocityDeltaMPS <= 0.05 {
		t.Fatalf("expected positive MeanVelocityDeltaMPS > 0.05, got %.4f", report.Comparison.MeanVelocityDeltaMPS)
	}
	// VL-compliant sets delta: 2 - 1 = +1.
	if report.Comparison.VLCompliantSetsDelta != 1 {
		t.Fatalf("VLCompliantSetsDelta got %d, want +1", report.Comparison.VLCompliantSetsDelta)
	}

	md := report.MarkdownSummary
	for _, snippet := range []string{"训练战报", "跨周期趋势对比", "+27.5%", "+1 组", "ROM 关节活动度摘要", "教练点评"} {
		if !strings.Contains(md, snippet) {
			t.Fatalf("expected Markdown report to contain %q, got:\n%s", snippet, md)
		}
	}
	if len(mockLLM.ChatHistory()) == 0 {
		t.Fatalf("expected MockLLM to be invoked for coaching polish/summary")
	}
}

func TestRecoveryAndReporter_GracefulFallbackWhenLLMFails(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	failingLLM := llm.NewMockClient()
	failingLLM.ChatFn = func(_ context.Context, _ llm.ChatRequest) (llm.ChatResponse, error) {
		return llm.ChatResponse{}, errors.New("upstream 503 unavailable")
	}

	advisor := NewRecoveryAdvisor(DefaultRecoveryConfig(), store, nil, failingLLM)
	adv, err := advisor.Advise(ctx, RecoveryInput{
		LastSet:        &model.SetSummary{LoadKg: 80, VelocityLossPct: 22.0},
		CompletedSets:  2,
		ElapsedRestSec: 30,
	})
	if err != nil {
		t.Fatalf("expected graceful fallback on LLM failure, got err: %v", err)
	}
	if adv.RecommendedRestSeconds != 180 || adv.AdviceText == "" {
		t.Fatalf("unexpected fallback advice: %+v", adv)
	}

	now := time.Now().UTC().Unix()
	_ = store.CreateSession(ctx, storage.SessionRecord{SessionID: "sess-fallback", StartedAtNS: 1, StartedAtUnixSec: now})
	_ = store.SaveSet(ctx, "sess-fallback", now, now+30, model.SetSummary{
		SetIndex: 1, Exercise: model.ExerciseBenchPress, LoadKg: 80, EffectiveReps: 5,
		MeanVelocityMPS: 0.55, PeakVelocityMPS: 0.82, VelocityLossPct: 15.0, VLTargetMet: true,
	})

	reporter := NewReporter(DefaultReporterConfig(), store, failingLLM)
	rep, err := reporter.Generate(ctx, "sess-fallback", true)
	if err != nil {
		t.Fatalf("Reporter.Generate failed when LLM errored: %v", err)
	}
	if !strings.Contains(rep.MarkdownSummary, "本场数据已归档") {
		t.Fatalf("expected deterministic fallback coaching note in Markdown:\n%s", rep.MarkdownSummary)
	}
}

type hookStore struct {
	storage.Store
	onSaveSet          func(ctx context.Context, sessionID string, startedAtUnixSec, endedAtUnixSec int64, summary model.SetSummary) error
	onSaveROMRecord    func(ctx context.Context, sessionID string, recordedAtUnixSec int64, rom model.ROMMeasurement) error
	onSaveHRSample     func(ctx context.Context, sample model.HRSample) error
	onListSessionROM   func(ctx context.Context, sessionID string) ([]model.ROMMeasurement, error)
	onQueryHistorySets func(ctx context.Context, filter storage.HistoryFilter) ([]model.SetSummary, error)
}

func (h *hookStore) SaveSet(ctx context.Context, sessionID string, startedAtUnixSec, endedAtUnixSec int64, summary model.SetSummary) error {
	if h.onSaveSet != nil {
		return h.onSaveSet(ctx, sessionID, startedAtUnixSec, endedAtUnixSec, summary)
	}
	return h.Store.SaveSet(ctx, sessionID, startedAtUnixSec, endedAtUnixSec, summary)
}

func (h *hookStore) SaveROMRecord(ctx context.Context, sessionID string, recordedAtUnixSec int64, rom model.ROMMeasurement) error {
	if h.onSaveROMRecord != nil {
		return h.onSaveROMRecord(ctx, sessionID, recordedAtUnixSec, rom)
	}
	return h.Store.SaveROMRecord(ctx, sessionID, recordedAtUnixSec, rom)
}

func (h *hookStore) SaveHRSample(ctx context.Context, sample model.HRSample) error {
	if h.onSaveHRSample != nil {
		return h.onSaveHRSample(ctx, sample)
	}
	return h.Store.SaveHRSample(ctx, sample)
}

func (h *hookStore) ListSessionROM(ctx context.Context, sessionID string) ([]model.ROMMeasurement, error) {
	if h.onListSessionROM != nil {
		return h.onListSessionROM(ctx, sessionID)
	}
	return h.Store.ListSessionROM(ctx, sessionID)
}

func (h *hookStore) QueryHistorySets(ctx context.Context, filter storage.HistoryFilter) ([]model.SetSummary, error) {
	if h.onQueryHistorySets != nil {
		return h.onQueryHistorySets(ctx, filter)
	}
	return h.Store.QueryHistorySets(ctx, filter)
}

func TestManager_ConcurrentStopSetAndRetryOnSaveError(t *testing.T) {
	ctx := context.Background()
	baseStore, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer baseStore.Close()

	enteredSave := make(chan struct{})
	releaseSave := make(chan struct{})
	var saveCalls atomic.Int32
	var failNext atomic.Bool

	wrapped := &hookStore{
		Store: baseStore,
		onSaveSet: func(ctx context.Context, sessionID string, startedAtUnixSec, endedAtUnixSec int64, summary model.SetSummary) error {
			callNum := saveCalls.Add(1)
			if callNum == 1 {
				close(enteredSave)
				<-releaseSave
			}
			if failNext.Load() {
				return errors.New("simulated sqlite busy error")
			}
			return baseStore.SaveSet(ctx, sessionID, startedAtUnixSec, endedAtUnixSec, summary)
		},
	}

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := NewManager(wrapped, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	cfg := model.DefaultTrainingSetConfig()
	if _, _, _, err := mgr.StartSet(ctx, "sess-concurrent", &cfg); err != nil {
		t.Fatalf("StartSet failed: %v", err)
	}
	feedSyntheticSquatSet(t, mgr, clk, []float64{0.85})
	firstEpoch := mgr.FrameEpoch()

	var (
		wg   sync.WaitGroup
		errA error
		errB error
	)
	wg.Add(1)
	go func() {
		defer wg.Done()
		_, errA = mgr.StopSet(ctx)
	}()

	<-enteredSave
	// While StopSet A is persisting, concurrent StopSet B must be rejected and tracking samples ignored.
	_, errB = mgr.StopSet(ctx)
	repDuringStop, _ := mgr.ProcessTrackSample(vision.TrackSample{
		TimestampNS: clk.NowNS() + 1000,
		TrackID:     1,
		Valid:       true,
		Locked:      true,
	}, 60)
	if repDuringStop != nil {
		t.Fatalf("expected nil rep while set is stopping")
	}
	close(releaseSave)
	wg.Wait()

	if errA != nil {
		t.Fatalf("expected StopSet A to succeed, got %v", errA)
	}
	if !errors.Is(errB, ErrSetStopping) {
		t.Fatalf("expected StopSet B to fail with ErrSetStopping, got %v", errB)
	}
	if saveCalls.Load() != 1 {
		t.Fatalf("expected SaveSet to be invoked exactly once, got %d", saveCalls.Load())
	}
	sets, err := baseStore.ListSessionSets(ctx, "sess-concurrent")
	if err != nil || len(sets) != 1 || sets[0].SetIndex != 1 {
		t.Fatalf("expected exactly 1 persisted set_index=1, got sets=%+v err=%v", sets, err)
	}

	// Verify SaveSet error restores retryable SetActive state and subsequent StopSet succeeds.
	if _, idx2, _, err := mgr.StartSet(ctx, "sess-concurrent", &cfg); err != nil || idx2 != 2 {
		t.Fatalf("StartSet 2 failed: idx=%d err=%v", idx2, err)
	}
	assertRejected := func(old FrameEpoch) {
		t.Helper()
		before := mgr.LiveStatus()
		if mgr.ProcessFrameTrack(old, vision.TrackSample{TimestampNS: 123}, 10) {
			t.Fatal("old detection accepted")
		}
		if err := mgr.ProcessFrameROM(ctx, old, kinematics.ROMResult{Measurement: model.ROMMeasurement{ValidMask: 1, TimestampNS: 123}}); err != nil {
			t.Fatal(err)
		}
		if before != mgr.LiveStatus() {
			t.Fatal("stale frame modified active set")
		}
	}
	assertRejected(firstEpoch)
	feedSyntheticSquatSet(t, mgr, clk, []float64{0.82})
	secondEpoch := mgr.FrameEpoch()
	failNext.Store(true)
	if _, err := mgr.StopSet(ctx); err == nil {
		t.Fatalf("expected StopSet 2 to fail on simulated DB error")
	}
	failNext.Store(false)
	assertRejected(secondEpoch)
	sum2, err := mgr.StopSet(ctx)
	if err != nil || sum2.SetIndex != 2 || sum2.EffectiveReps != 1 {
		t.Fatalf("expected retry StopSet 2 to succeed with 1 rep, got sum=%+v err=%v", sum2, err)
	}
	sets, err = baseStore.ListSessionSets(ctx, "sess-concurrent")
	if err != nil || len(sets) != 2 {
		t.Fatalf("expected 2 persisted sets after retry, got %d err=%v", len(sets), err)
	}
}

func TestManager_SessionLifecycleGuardsAndEndSessionReset(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := NewManager(store, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	cfg := model.DefaultTrainingSetConfig()
	sess1, idx1, _, err := mgr.StartSet(ctx, "first", &cfg)
	if err != nil || sess1 != "first" || idx1 != 1 {
		t.Fatalf("StartSet first failed: sess=%q idx=%d err=%v", sess1, idx1, err)
	}
	feedSyntheticSquatSet(t, mgr, clk, []float64{0.85})

	// Overwriting an active set with StartSession must be rejected without dropping reps.
	if _, err := mgr.StartSession(ctx, "overwrite"); !errors.Is(err, ErrSetAlreadyActive) {
		t.Fatalf("expected ErrSetAlreadyActive on StartSession during active set, got %v", err)
	}
	sum1, err := mgr.StopSet(ctx)
	if err != nil || sum1.EffectiveReps != 1 {
		t.Fatalf("StopSet after rejected StartSession failed: sum=%+v err=%v", sum1, err)
	}

	// While session is active (between sets), StartSession and mismatched StartSet must be rejected.
	if _, err := mgr.StartSession(ctx, "second"); !errors.Is(err, ErrSessionAlreadyActive) {
		t.Fatalf("expected ErrSessionAlreadyActive, got %v", err)
	}
	if _, _, _, err := mgr.StartSet(ctx, "other-session", &cfg); !errors.Is(err, ErrSessionMismatch) {
		t.Fatalf("expected ErrSessionMismatch, got %v", err)
	}

	if _, err := mgr.EndSession(ctx); err != nil {
		t.Fatalf("EndSession failed: %v", err)
	}

	// After EndSession, runtime session state must be cleared to Idle.
	if err := mgr.RecordHRSample(ctx, 130, "fitbit_air"); !errors.Is(err, ErrNoActiveSession) {
		t.Fatalf("expected ErrNoActiveSession on RecordHRSample after EndSession, got %v", err)
	}
	if _, err := mgr.EndSession(ctx); !errors.Is(err, ErrNoActiveSession) {
		t.Fatalf("expected ErrNoActiveSession on second EndSession, got %v", err)
	}

	// Starting a set with empty sessionID must create a new session instead of appending to "first".
	clk.Advance(time.Second)
	sess2, idx2, _, err := mgr.StartSet(ctx, "", &cfg)
	if err != nil {
		t.Fatalf("StartSet after EndSession failed: %v", err)
	}
	if sess2 == "first" || idx2 != 1 {
		t.Fatalf("expected brand new session with set_index=1 after EndSession, got sess=%q idx=%d", sess2, idx2)
	}
	if _, err := mgr.StopSet(ctx); err != nil {
		t.Fatalf("StopSet on new session failed: %v", err)
	}

	firstSets, err := store.ListSessionSets(ctx, "first")
	if err != nil || len(firstSets) != 1 {
		t.Fatalf("expected ended session 'first' to remain immutable with 1 set, got %d err=%v", len(firstSets), err)
	}
}

func TestManager_MidSetConfigChangeDoesNotCorruptActiveSet(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := NewManager(store, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	squat60 := model.DefaultTrainingSetConfig()
	squat60.Exercise = model.ExerciseSquat
	squat60.LoadKg = 60.0

	if _, _, _, err := mgr.StartSet(ctx, "sess-cfg", &squat60); err != nil {
		t.Fatalf("StartSet failed: %v", err)
	}
	feedSyntheticSquatSet(t, mgr, clk, []float64{0.85})

	// Change config mid-set to 120kg deadlift; it must only affect pendingConfig, not the active set.
	deadlift120 := model.DefaultTrainingSetConfig()
	deadlift120.Exercise = model.ExerciseDeadlift
	deadlift120.LoadKg = 120.0
	if err := mgr.SetConfig(deadlift120); err != nil {
		t.Fatalf("SetConfig mid-set failed: %v", err)
	}
	if got := mgr.Config(); got.Exercise != model.ExerciseDeadlift || got.LoadKg != 120.0 {
		t.Fatalf("expected pending Config to be 120kg deadlift, got %+v", got)
	}
	if activeCfg, ok := mgr.ActiveSetConfig(); !ok || activeCfg.Exercise != model.ExerciseSquat || activeCfg.LoadKg != 60.0 {
		t.Fatalf("expected ActiveSetConfig to remain 60kg squat, got (%+v, %v)", activeCfg, ok)
	}

	sum1, err := mgr.StopSet(ctx)
	if err != nil {
		t.Fatalf("StopSet failed: %v", err)
	}
	if sum1.Exercise != model.ExerciseSquat || sum1.LoadKg != 60.0 || sum1.EffectiveReps != 1 {
		t.Fatalf("expected persisted set 1 to match 60kg squat, got %+v", sum1)
	}
	// Verify stored SQLite set matches the power scale of 60kg, not 120kg.
	sets, err := store.ListSessionSets(ctx, "sess-cfg")
	if err != nil || len(sets) != 1 || sets[0].Exercise != model.ExerciseSquat || sets[0].LoadKg != 60.0 {
		t.Fatalf("unexpected persisted set 1 in sqlite: sets=%+v err=%v", sets, err)
	}

	// Next set started without explicit config must pick up pendingConfig (120kg deadlift).
	if _, idx2, _, err := mgr.StartSet(ctx, "sess-cfg", nil); err != nil || idx2 != 2 {
		t.Fatalf("StartSet 2 failed: idx=%d err=%v", idx2, err)
	}
	sum2, err := mgr.StopSet(ctx)
	if err != nil {
		t.Fatalf("StopSet 2 failed: %v", err)
	}
	if sum2.Exercise != model.ExerciseDeadlift || sum2.LoadKg != 120.0 {
		t.Fatalf("expected set 2 to use pending 120kg deadlift config, got %+v", sum2)
	}
}

func TestReporter_LastCalendarWeekWindowAccuracy(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	seedSession := func(id string, when time.Time, loadKg float64) {
		t.Helper()
		if err := store.CreateSession(ctx, storage.SessionRecord{
			SessionID:        id,
			StartedAtNS:      10,
			StartedAtUnixSec: when.Unix(),
		}); err != nil {
			t.Fatalf("CreateSession %s failed: %v", id, err)
		}
		if err := store.SaveSet(ctx, id, when.Unix(), when.Unix()+30, model.SetSummary{
			SetIndex:        1,
			Exercise:        model.ExerciseSquat,
			LoadKg:          loadKg,
			EffectiveReps:   1,
			MeanVelocityMPS: 0.70,
			PeakVelocityMPS: 1.00,
			VelocityLossPct: 5.0,
			VLTargetMet:     true,
		}); err != nil {
			t.Fatalf("SaveSet %s failed: %v", id, err)
		}
	}

	// Current session: Tuesday 2026-12-22 -> calendar last week is [2026-12-14 00:00, 2026-12-21 00:00).
	seedSession("sess-two-weeks-ago-sun", time.Date(2026, 12, 13, 18, 0, 0, 0, time.UTC), 50) // excluded
	seedSession("sess-last-week-sun", time.Date(2026, 12, 20, 18, 0, 0, 0, time.UTC), 100)    // included
	seedSession("sess-this-week-mon", time.Date(2026, 12, 21, 9, 0, 0, 0, time.UTC), 200)     // excluded
	seedSession("sess-current-tue", time.Date(2026, 12, 22, 14, 0, 0, 0, time.UTC), 100)      // current

	rep := NewReporter(ReporterConfig{Location: time.UTC}, store, nil)
	report, err := rep.Generate(ctx, "sess-current-tue", false)
	if err != nil {
		t.Fatalf("Reporter.Generate failed: %v", err)
	}
	if report.Comparison == nil {
		t.Fatalf("expected non-nil last-week comparison")
	}
	// Current volume 100kg vs last calendar week volume 100kg (12-20 Sun) => 0.0% delta.
	if math.Abs(report.Comparison.EffectiveVolumeDeltaPct) > 1e-6 {
		t.Fatalf("EffectiveVolumeDeltaPct got %.2f%%, want 0.0%% (last calendar week only)", report.Comparison.EffectiveVolumeDeltaPct)
	}
}

func TestReporter_ROMValidityFilteringAndZeroSymmetry(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := NewManager(store, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	if _, err := mgr.StartSession(ctx, "sess-rom-valid"); err != nil {
		t.Fatalf("StartSession failed: %v", err)
	}

	// Knee valid and symmetry valid with legitimate 0.0 score, while squat depth is invalid (0.0 default).
	if err := mgr.ProcessROM(ctx, kinematics.ROMResult{
		Measurement: model.ROMMeasurement{
			LeftKneeDeg:   72.5,
			RightKneeDeg:  125.0,
			SquatDepthM:   0.0,
			SymmetryScore: 0.0,
			TimestampNS:   clk.NowNS(),
		},
		Valid: kinematics.ROMValidity{
			LeftKnee:   true,
			RightKnee:  true,
			SquatDepth: false,
			Symmetry:   true,
		},
	}); err != nil {
		t.Fatalf("ProcessROM failed: %v", err)
	}

	report, err := mgr.EndSession(ctx)
	if err != nil {
		t.Fatalf("EndSession failed: %v", err)
	}
	md := report.MarkdownSummary
	if strings.Contains(md, "最深深蹲深度") {
		t.Fatalf("expected invalid squat depth to be omitted from report, got:\n%s", md)
	}
	if !strings.Contains(md, "最小膝关节角度**：72.5°") {
		t.Fatalf("expected valid min knee angle in report, got:\n%s", md)
	}
	if !strings.Contains(md, "平均左右对称性**：0.0 / 100") {
		t.Fatalf("expected valid 0.0 symmetry score to be preserved in report, got:\n%s", md)
	}
}

type stubHRProvider struct {
	sample model.HRSample
	ok     bool
}

func (s stubHRProvider) LatestHR(_ context.Context, _ string) (model.HRSample, bool, error) {
	return s.sample, s.ok, nil
}

func TestRecoveryAdvisor_HRStalenessAndSourceMetadata(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	wall := time.Date(2026, 12, 22, 14, 0, 0, 0, time.UTC)
	clk := clock.NewFakeClock(10_000_000_000)

	cfg := DefaultRecoveryConfig()
	cfg.HRMaxAge = 60 * time.Second
	advisor := NewRecoveryAdvisor(cfg, store, nil, nil)

	mgr, err := NewManager(
		store,
		WithClock(clk),
		WithWallClock(func() time.Time { return wall }),
		WithRecoveryAdvisor(advisor),
	)
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	setCfg := model.DefaultTrainingSetConfig()
	if _, _, _, err := mgr.StartSet(ctx, "sess-hr-stale", &setCfg); err != nil {
		t.Fatalf("StartSet failed: %v", err)
	}
	if _, err := mgr.StopSet(ctx); err != nil {
		t.Fatalf("StopSet failed: %v", err)
	}
	if err := mgr.RecordHRSample(ctx, 150, "fitbit_air"); err != nil {
		t.Fatalf("RecordHRSample failed: %v", err)
	}

	// Within HRMaxAge (30s elapsed): stored high HR blocks readiness and is tagged as non-live stored data.
	clk.Advance(30 * time.Second)
	wall = wall.Add(30 * time.Second)
	advFresh, err := mgr.GetRecoveryAdvice(ctx, 0)
	if err != nil {
		t.Fatalf("GetRecoveryAdvice fresh failed: %v", err)
	}
	if advFresh.ReadyForNextSet || advFresh.CurrentHRBPM != 150 || advFresh.HRSource != "stored" || advFresh.HRIsLive || advFresh.HRAgeSeconds != 30 {
		t.Fatalf("unexpected fresh stored HR advice: %+v", advFresh)
	}

	// Beyond HRMaxAge (120s total elapsed, > 90s base rest): stale stored HR is ignored so readiness recovers.
	clk.Advance(90 * time.Second)
	wall = wall.Add(90 * time.Second)
	advStale, err := mgr.GetRecoveryAdvice(ctx, 0)
	if err != nil {
		t.Fatalf("GetRecoveryAdvice stale failed: %v", err)
	}
	if !advStale.ReadyForNextSet || advStale.CurrentHRBPM != 0 || advStale.HRSource != "" {
		t.Fatalf("expected stale HR to be ignored and ReadyForNextSet=true, got %+v", advStale)
	}

	// Verify live HRProvider metadata vs explicit HR metadata.
	liveAdvisor := NewRecoveryAdvisor(cfg, store, stubHRProvider{
		sample: model.HRSample{
			SessionID:         "sess-hr-stale",
			BPM:               110,
			TimestampNS:       clk.NowNS() - int64(5*time.Second),
			RecordedAtUnixSec: wall.Unix() - 5,
		},
		ok: true,
	}, nil)
	advLive, err := liveAdvisor.Advise(ctx, RecoveryInput{
		SessionID:      "sess-hr-stale",
		ElapsedRestSec: 120,
		NowNS:          clk.NowNS(),
		NowUnixSec:     wall.Unix(),
	})
	if err != nil {
		t.Fatalf("liveAdvisor.Advise failed: %v", err)
	}
	if !advLive.ReadyForNextSet || advLive.CurrentHRBPM != 110 || advLive.HRSource != "live_provider" || !advLive.HRIsLive || advLive.HRAgeSeconds != 5 {
		t.Fatalf("unexpected live provider advice: %+v", advLive)
	}
}

func TestManager_EndSessionFailureLeavesDBAndMemoryConsistent(t *testing.T) {
	ctx := context.Background()
	baseStore, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer baseStore.Close()

	var failROMRead atomic.Bool
	failROMRead.Store(true)
	wrapped := &hookStore{
		Store: baseStore,
		onListSessionROM: func(ctx context.Context, sessionID string) ([]model.ROMMeasurement, error) {
			if failROMRead.Load() {
				return nil, errors.New("simulated rom read failure")
			}
			return baseStore.ListSessionROM(ctx, sessionID)
		},
	}

	clk := clock.NewFakeClock(10_000_000)
	mgr, err := NewManager(wrapped, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	cfg := model.DefaultTrainingSetConfig()
	if _, _, _, err := mgr.StartSet(ctx, "sess-atomic-end", &cfg); err != nil {
		t.Fatalf("StartSet failed: %v", err)
	}
	if _, err := mgr.StopSet(ctx); err != nil {
		t.Fatalf("StopSet failed: %v", err)
	}

	clk.Advance(5 * time.Second)
	if _, err := mgr.EndSession(ctx); err == nil {
		t.Fatalf("expected EndSession to fail when report generation fails")
	}

	// Database session must still be un-ended so DB and in-memory state stay consistent.
	sess, err := baseStore.GetSession(ctx, "sess-atomic-end")
	if err != nil {
		t.Fatalf("GetSession failed: %v", err)
	}
	if sess.EndedAtNS != 0 || sess.EndedAtUnixSec != 0 {
		t.Fatalf("expected DB session to remain un-ended after failed EndSession, got %+v", sess)
	}

	// Recover fault and retry EndSession: single commit must succeed cleanly.
	failROMRead.Store(false)
	report, err := mgr.EndSession(ctx)
	if err != nil {
		t.Fatalf("retry EndSession failed: %v", err)
	}
	if report.EndedAtNS == 0 || report.MarkdownSummary == "" {
		t.Fatalf("expected complete report on retry EndSession, got %+v", report)
	}
	sessAfter, err := baseStore.GetSession(ctx, "sess-atomic-end")
	if err != nil || sessAfter.EndedAtNS != report.EndedAtNS || sessAfter.MarkdownSummary == "" {
		t.Fatalf("unexpected persisted session after retry EndSession: sess=%+v err=%v", sessAfter, err)
	}
}

func TestManager_EndSessionWaitsForInflightROMAndHRWrites(t *testing.T) {
	ctx := context.Background()
	baseStore, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer baseStore.Close()

	romEntered := make(chan struct{})
	romRelease := make(chan struct{})
	wrapped := &hookStore{
		Store: baseStore,
		onSaveROMRecord: func(ctx context.Context, sessionID string, recordedAtUnixSec int64, rom model.ROMMeasurement) error {
			close(romEntered)
			<-romRelease
			return baseStore.SaveROMRecord(ctx, sessionID, recordedAtUnixSec, rom)
		},
	}

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := NewManager(wrapped, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	if _, err := mgr.StartSession(ctx, "sess-drain"); err != nil {
		t.Fatalf("StartSession failed: %v", err)
	}

	romDone := make(chan error, 1)
	go func() {
		romDone <- mgr.ProcessROM(ctx, kinematics.ROMResult{
			Measurement: model.ROMMeasurement{
				LeftKneeDeg: 78.0,
				SquatDepthM: -0.04,
				TimestampNS: clk.NowNS(),
			},
			Valid: kinematics.ROMValidity{LeftKnee: true, SquatDepth: true},
		})
	}()

	<-romEntered

	endDone := make(chan struct {
		report *model.SessionReport
		err    error
	}, 1)
	go func() {
		rep, err := mgr.EndSession(ctx)
		endDone <- struct {
			report *model.SessionReport
			err    error
		}{report: rep, err: err}
	}()

	// Wait until EndSession has moved state into stateSessionEnding and blocks new HR writes.
	deadline := time.Now().Add(2 * time.Second)
	for {
		if err := mgr.RecordHRSample(ctx, 130, "fitbit_air"); errors.Is(err, ErrSessionBusy) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for EndSession to enter stateSessionEnding")
		}
		time.Sleep(5 * time.Millisecond)
	}

	// EndSession must still be waiting for the in-flight ROM write to finish.
	select {
	case res := <-endDone:
		t.Fatalf("EndSession returned prematurely before in-flight ROM write finished: rep=%+v err=%v", res.report, res.err)
	default:
	}

	close(romRelease)
	if err := <-romDone; err != nil {
		t.Fatalf("ProcessROM failed: %v", err)
	}
	res := <-endDone
	if res.err != nil {
		t.Fatalf("EndSession failed: %v", res.err)
	}

	dbROMs, err := baseStore.ListSessionROM(ctx, "sess-drain")
	if err != nil {
		t.Fatalf("ListSessionROM failed: %v", err)
	}
	if len(res.report.ROMRecords) != 1 || len(dbROMs) != 1 {
		t.Fatalf("expected final report and SQLite to both contain 1 ROM record, got report=%d db=%d", len(res.report.ROMRecords), len(dbROMs))
	}
}

func TestManager_ZeroTimestampSetEndRecoveryTiming(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	// Start FakeClock at 0 ns so StopSet records lastSetEndN == 0.
	clk := clock.NewFakeClock(0)
	mgr, err := NewManager(store, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	cfg := model.DefaultTrainingSetConfig()
	if _, _, _, err := mgr.StartSet(ctx, "sess-zero-ts", &cfg); err != nil {
		t.Fatalf("StartSet failed: %v", err)
	}
	if _, err := mgr.StopSet(ctx); err != nil {
		t.Fatalf("StopSet at 0 ns failed: %v", err)
	}

	clk.Advance(200 * time.Second)
	adv, err := mgr.GetRecoveryAdvice(ctx, 0)
	if err != nil {
		t.Fatalf("GetRecoveryAdvice failed: %v", err)
	}
	if !adv.ReadyForNextSet {
		t.Fatalf("expected ReadyForNextSet=true after 200s rest from 0 ns set end (recommended %ds), got %+v", adv.RecommendedRestSeconds, adv)
	}
}

func TestReporter_HistoryQueryFailureDistinguishedFromNoHistory(t *testing.T) {
	ctx := context.Background()
	baseStore, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer baseStore.Close()

	now := time.Date(2026, 12, 22, 14, 0, 0, 0, time.UTC).Unix()
	if err := baseStore.CreateSession(ctx, storage.SessionRecord{
		SessionID:        "sess-hist-err",
		StartedAtNS:      10,
		StartedAtUnixSec: now,
	}); err != nil {
		t.Fatalf("CreateSession failed: %v", err)
	}
	if err := baseStore.SaveSet(ctx, "sess-hist-err", now, now+30, model.SetSummary{
		SetIndex:        1,
		Exercise:        model.ExerciseSquat,
		LoadKg:          100,
		EffectiveReps:   5,
		MeanVelocityMPS: 0.70,
		PeakVelocityMPS: 1.00,
		VelocityLossPct: 12.0,
		VLTargetMet:     true,
	}); err != nil {
		t.Fatalf("SaveSet failed: %v", err)
	}

	wrapped := &hookStore{
		Store: baseStore,
		onQueryHistorySets: func(_ context.Context, _ storage.HistoryFilter) ([]model.SetSummary, error) {
			return nil, errors.New("sqlite disk I/O error")
		},
	}

	rep := NewReporter(ReporterConfig{Location: time.UTC}, wrapped, nil)
	report, err := rep.Generate(ctx, "sess-hist-err", true)
	if err != nil {
		t.Fatalf("Reporter.Generate should degrade gracefully on history error, got err: %v", err)
	}
	if report.Comparison != nil {
		t.Fatalf("expected nil Comparison on history error, got %+v", report.Comparison)
	}
	if report.ComparisonError != "history_unavailable" {
		t.Fatalf("expected public history error code, got %q", report.ComparisonError)
	}
	if !strings.Contains(report.MarkdownSummary, "历史对比暂不可用") {
		t.Fatalf("expected Markdown to report unavailable comparison, got:\n%s", report.MarkdownSummary)
	}
	if strings.Contains(report.MarkdownSummary, "暂无上周同动作") {
		t.Fatalf("Markdown must not misreport history query failure as no history:\n%s", report.MarkdownSummary)
	}
}

func TestManager_ProcessROMFailureAllowsImmediateRetry(t *testing.T) {
	ctx := context.Background()
	baseStore, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer baseStore.Close()

	var failOnce atomic.Bool
	failOnce.Store(true)
	wrapped := &hookStore{
		Store: baseStore,
		onSaveROMRecord: func(ctx context.Context, sessionID string, recordedAtUnixSec int64, rom model.ROMMeasurement) error {
			if failOnce.CompareAndSwap(true, false) {
				return errors.New("simulated sqlite write failure")
			}
			return baseStore.SaveROMRecord(ctx, sessionID, recordedAtUnixSec, rom)
		},
	}

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := NewManager(wrapped, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}
	if _, err := mgr.StartSession(ctx, "sess-rom-retry"); err != nil {
		t.Fatalf("StartSession failed: %v", err)
	}

	romSample := kinematics.ROMResult{
		Measurement: model.ROMMeasurement{
			LeftKneeDeg: 80.0,
			SquatDepthM: -0.05,
			TimestampNS: clk.NowNS(),
		},
		Valid: kinematics.ROMValidity{LeftKnee: true, SquatDepth: true},
	}

	// First attempt fails -> throttle timestamp must NOT advance.
	if err := mgr.ProcessROM(ctx, romSample); err == nil {
		t.Fatalf("expected first ProcessROM to return simulated write error")
	}
	// Immediate retry at identical timestamp must actually persist to SQLite.
	if err := mgr.ProcessROM(ctx, romSample); err != nil {
		t.Fatalf("expected immediate retry ProcessROM to succeed, got %v", err)
	}
	// Subsequent frame within 250ms throttle window should be throttled normally.
	romSample.Measurement.TimestampNS += int64(50 * time.Millisecond)
	if err := mgr.ProcessROM(ctx, romSample); err != nil {
		t.Fatalf("throttled ProcessROM failed: %v", err)
	}

	roms, err := baseStore.ListSessionROM(ctx, "sess-rom-retry")
	if err != nil || len(roms) != 1 {
		t.Fatalf("expected exactly 1 persisted ROM record after retry+throttle, got %d err=%v", len(roms), err)
	}
}

func TestReporter_CustomExerciseHistoryIsolation(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	lastWeek := time.Date(2026, 12, 16, 10, 0, 0, 0, time.UTC)
	thisWeek := time.Date(2026, 12, 22, 10, 0, 0, 0, time.UTC)

	// Last week: custom "barbell_row" (80kg x 5).
	if err := store.CreateSession(ctx, storage.SessionRecord{SessionID: "sess-lw-row", StartedAtNS: 10, StartedAtUnixSec: lastWeek.Unix()}); err != nil {
		t.Fatalf("CreateSession failed: %v", err)
	}
	if err := store.SaveSet(ctx, "sess-lw-row", lastWeek.Unix(), lastWeek.Unix()+30, model.SetSummary{
		SetIndex: 1, Exercise: model.ExerciseCustom, CustomExerciseName: "barbell_row",
		LoadKg: 80, EffectiveReps: 5, MeanVelocityMPS: 0.70, PeakVelocityMPS: 1.0, VelocityLossPct: 10, VLTargetMet: true,
	}); err != nil {
		t.Fatalf("SaveSet barbell_row failed: %v", err)
	}

	// This week: custom "bicep_curl" (30kg x 5) via Manager to verify summarizeSet preserves CustomExerciseName.
	clk := clock.NewFakeClock(1_000_000)
	rep := NewReporter(ReporterConfig{Location: time.UTC}, store, nil)
	mgr, err := NewManager(store, WithClock(clk), WithWallClock(func() time.Time { return thisWeek }), WithReporter(rep))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}
	curlCfg := model.DefaultTrainingSetConfig()
	curlCfg.Exercise = model.ExerciseCustom
	curlCfg.CustomExerciseName = "bicep_curl"
	curlCfg.LoadKg = 30.0
	if _, _, _, err := mgr.StartSet(ctx, "sess-tw-curl", &curlCfg); err != nil {
		t.Fatalf("StartSet bicep_curl failed: %v", err)
	}
	feedSyntheticSquatSet(t, mgr, clk, []float64{0.85})
	sum, err := mgr.StopSet(ctx)
	if err != nil || sum.CustomExerciseName != "bicep_curl" {
		t.Fatalf("expected bicep_curl custom name in SetSummary, got sum=%+v err=%v", sum, err)
	}

	report, err := mgr.EndSession(ctx)
	if err != nil {
		t.Fatalf("EndSession failed: %v", err)
	}
	if report.Comparison != nil {
		t.Fatalf("bicep_curl must NOT be compared against last week's barbell_row, got %+v", report.Comparison)
	}
	if !strings.Contains(report.MarkdownSummary, "custom:bicep_curl") {
		t.Fatalf("expected custom:bicep_curl label in report:\n%s", report.MarkdownSummary)
	}

	// Now seed last week's matching "bicep_curl" (25kg x 1) and regenerate report: must compare only against bicep_curl.
	if err := store.CreateSession(ctx, storage.SessionRecord{SessionID: "sess-lw-curl", StartedAtNS: 20, StartedAtUnixSec: lastWeek.Add(time.Hour).Unix()}); err != nil {
		t.Fatalf("CreateSession lw curl failed: %v", err)
	}
	if err := store.SaveSet(ctx, "sess-lw-curl", lastWeek.Add(time.Hour).Unix(), lastWeek.Add(time.Hour+30*time.Second).Unix(), model.SetSummary{
		SetIndex: 1, Exercise: model.ExerciseCustom, CustomExerciseName: "bicep_curl",
		LoadKg: 25, EffectiveReps: 1, MeanVelocityMPS: 0.70, PeakVelocityMPS: 1.0, VelocityLossPct: 5, VLTargetMet: true,
	}); err != nil {
		t.Fatalf("SaveSet lw curl failed: %v", err)
	}
	report2, err := rep.Generate(ctx, "sess-tw-curl", false)
	if err != nil || report2.Comparison == nil {
		t.Fatalf("expected valid comparison against last week's bicep_curl, got comp=%+v err=%v", report2.Comparison, err)
	}
	// 30kg vs 25kg -> +20.0%.
	if math.Abs(report2.Comparison.EffectiveVolumeDeltaPct-20.0) > 1e-6 {
		t.Fatalf("EffectiveVolumeDeltaPct got %.2f%%, want +20.0%%", report2.Comparison.EffectiveVolumeDeltaPct)
	}
}

func TestReporter_ZeroEffectiveRepsAndZeroVolumeBaseline(t *testing.T) {
	ctx := context.Background()
	lastWeek := time.Date(2026, 12, 16, 10, 0, 0, 0, time.UTC)
	thisWeek := time.Date(2026, 12, 22, 10, 0, 0, 0, time.UTC)

	t.Run("last_week_zero_effective_reps_filtered_out", func(t *testing.T) {
		store, err := storage.NewSQLiteStore(ctx, ":memory:")
		if err != nil {
			t.Fatalf("NewSQLiteStore failed: %v", err)
		}
		defer store.Close()

		_ = store.CreateSession(ctx, storage.SessionRecord{SessionID: "lw-zero", StartedAtNS: 1, StartedAtUnixSec: lastWeek.Unix()})
		_ = store.SaveSet(ctx, "lw-zero", lastWeek.Unix(), lastWeek.Unix()+20, model.SetSummary{
			SetIndex: 1, Exercise: model.ExerciseSquat, LoadKg: 60, EffectiveReps: 0,
		})

		_ = store.CreateSession(ctx, storage.SessionRecord{SessionID: "tw-one", StartedAtNS: 2, StartedAtUnixSec: thisWeek.Unix()})
		_ = store.SaveSet(ctx, "tw-one", thisWeek.Unix(), thisWeek.Unix()+20, model.SetSummary{
			SetIndex: 1, Exercise: model.ExerciseSquat, LoadKg: 60, EffectiveReps: 1,
			MeanVelocityMPS: 0.812, PeakVelocityMPS: 1.10, VelocityLossPct: 0, VLTargetMet: true,
		})

		mockLLM := llm.NewMockClient()
		rep := NewReporter(ReporterConfig{Location: time.UTC}, store, mockLLM)
		report, err := rep.Generate(ctx, "tw-one", true)
		if err != nil {
			t.Fatalf("Generate failed: %v", err)
		}
		if report.Comparison != nil {
			t.Fatalf("expected nil Comparison when last week has only 0-rep sets, got %+v", report.Comparison)
		}
		if strings.Contains(report.MarkdownSummary, "+0.0%") || strings.Contains(report.MarkdownSummary, "+0.812 m/s") {
			t.Fatalf("Markdown must not display misleading +0.0%% or +0.812 m/s without valid baseline:\n%s", report.MarkdownSummary)
		}
		history := mockLLM.ChatHistory()
		if len(history) != 1 || strings.Contains(history[0].Messages[1].Content[0].Text, "对比上周") {
			t.Fatalf("LLM prompt must not receive baseless comparison trend: %+v", history)
		}
	})

	t.Run("last_week_bodyweight_zero_volume_shows_absolute_delta", func(t *testing.T) {
		store, err := storage.NewSQLiteStore(ctx, ":memory:")
		if err != nil {
			t.Fatalf("NewSQLiteStore failed: %v", err)
		}
		defer store.Close()

		_ = store.CreateSession(ctx, storage.SessionRecord{SessionID: "lw-bw", StartedAtNS: 1, StartedAtUnixSec: lastWeek.Unix()})
		_ = store.SaveSet(ctx, "lw-bw", lastWeek.Unix(), lastWeek.Unix()+20, model.SetSummary{
			SetIndex: 1, Exercise: model.ExerciseSquat, LoadKg: 0, EffectiveReps: 5,
			MeanVelocityMPS: 0.80, PeakVelocityMPS: 1.15, VelocityLossPct: 8, VLTargetMet: true,
		})

		_ = store.CreateSession(ctx, storage.SessionRecord{SessionID: "tw-loaded", StartedAtNS: 2, StartedAtUnixSec: thisWeek.Unix()})
		_ = store.SaveSet(ctx, "tw-loaded", thisWeek.Unix(), thisWeek.Unix()+20, model.SetSummary{
			SetIndex: 1, Exercise: model.ExerciseSquat, LoadKg: 60, EffectiveReps: 1,
			MeanVelocityMPS: 0.70, PeakVelocityMPS: 1.00, VelocityLossPct: 0, VLTargetMet: true,
		})

		rep := NewReporter(ReporterConfig{Location: time.UTC}, store, nil)
		report, err := rep.Generate(ctx, "tw-loaded", true)
		if err != nil || report.Comparison == nil {
			t.Fatalf("expected comparison against bodyweight baseline, got comp=%+v err=%v", report.Comparison, err)
		}
		if report.Comparison.HasVolumeDeltaPct || math.Abs(report.Comparison.EffectiveVolumeDeltaKg-60.0) > 1e-6 {
			t.Fatalf("expected absolute +60kg volume delta without pct, got %+v", report.Comparison)
		}
		if !report.Comparison.HasMeanVelocityDelta || math.Abs(report.Comparison.MeanVelocityDeltaMPS-(-0.10)) > 1e-6 {
			t.Fatalf("expected valid -0.10 m/s velocity delta, got %+v", report.Comparison)
		}
		if !strings.Contains(report.MarkdownSummary, "+60.0 kg") || strings.Contains(report.MarkdownSummary, "+0.0%") {
			t.Fatalf("expected +60.0 kg absolute delta in Markdown:\n%s", report.MarkdownSummary)
		}
	})

	t.Run("current_zero_reps_marks_velocity_unavailable", func(t *testing.T) {
		store, err := storage.NewSQLiteStore(ctx, ":memory:")
		if err != nil {
			t.Fatalf("NewSQLiteStore failed: %v", err)
		}
		defer store.Close()

		_ = store.CreateSession(ctx, storage.SessionRecord{SessionID: "lw-valid", StartedAtNS: 1, StartedAtUnixSec: lastWeek.Unix()})
		_ = store.SaveSet(ctx, "lw-valid", lastWeek.Unix(), lastWeek.Unix()+20, model.SetSummary{
			SetIndex: 1, Exercise: model.ExerciseSquat, LoadKg: 60, EffectiveReps: 5,
			MeanVelocityMPS: 0.75, PeakVelocityMPS: 1.05, VelocityLossPct: 10, VLTargetMet: true,
		})

		_ = store.CreateSession(ctx, storage.SessionRecord{SessionID: "tw-zero", StartedAtNS: 2, StartedAtUnixSec: thisWeek.Unix()})
		_ = store.SaveSet(ctx, "tw-zero", thisWeek.Unix(), thisWeek.Unix()+20, model.SetSummary{
			SetIndex: 1, Exercise: model.ExerciseSquat, LoadKg: 60, EffectiveReps: 0,
		})

		rep := NewReporter(ReporterConfig{Location: time.UTC}, store, nil)
		report, err := rep.Generate(ctx, "tw-zero", true)
		if err != nil || report.Comparison == nil {
			t.Fatalf("expected comparison with unavailable velocity, got comp=%+v err=%v", report.Comparison, err)
		}
		if report.Comparison.HasMeanVelocityDelta {
			t.Fatalf("expected HasMeanVelocityDelta=false when current session has 0 reps, got %+v", report.Comparison)
		}
		if !strings.Contains(report.MarkdownSummary, "平均向心速度趋势**：暂无可比数据") {
			t.Fatalf("expected velocity unavailable notice in Markdown:\n%s", report.MarkdownSummary)
		}
	})
}

func TestManager_ConcurrentPatchConfigNoLostUpdatesAndReservedCurrentID(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	mgr, err := NewManager(store)
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	// Reserved "current" session ID must be rejected across both StartSession and StartSet.
	if _, err := mgr.StartSession(ctx, "current"); !errors.Is(err, ErrInvalidSessionID) {
		t.Fatalf("StartSession('current') expected ErrInvalidSessionID, got %v", err)
	}
	if _, _, _, err := mgr.StartSet(ctx, "CURRENT", nil); !errors.Is(err, ErrInvalidSessionID) {
		t.Fatalf("StartSet('CURRENT') expected ErrInvalidSessionID, got %v", err)
	}

	// Concurrent partial patches touching disjoint fields must not overwrite each other.
	load := 107.5
	disableROM := false
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		if _, err := mgr.PatchConfig(model.TrainingSetConfigPatch{LoadKg: &load}); err != nil {
			t.Errorf("PatchConfig load failed: %v", err)
		}
	}()
	go func() {
		defer wg.Done()
		if _, err := mgr.PatchConfig(model.TrainingSetConfigPatch{EnableROM: &disableROM}); err != nil {
			t.Errorf("PatchConfig enable_rom failed: %v", err)
		}
	}()
	wg.Wait()

	got := mgr.Config()
	if got.LoadKg != 107.5 || got.EnableROM != false {
		t.Fatalf("concurrent PatchConfig lost an update: %+v", got)
	}

	// Active set with EnableROM=true must keep EffectiveEnableROM() == true even when next set disables ROM.
	enableROM := true
	if _, _, _, err := mgr.StartSetWithPatch(ctx, "sess-rom-iso", &model.TrainingSetConfigPatch{EnableROM: &enableROM}); err != nil {
		t.Fatalf("StartSetWithPatch failed: %v", err)
	}
	if _, err := mgr.PatchConfig(model.TrainingSetConfigPatch{EnableROM: &disableROM}); err != nil {
		t.Fatalf("mid-set PatchConfig failed: %v", err)
	}
	if !mgr.EffectiveEnableROM() {
		t.Fatalf("expected EffectiveEnableROM() to remain true for active set")
	}
	if mgr.Config().EnableROM {
		t.Fatalf("expected pending Config().EnableROM to be false for next set")
	}
}

func TestCustomNameValidationBeforeSessionCreation(t *testing.T) {
	ctx := context.Background()
	db, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mgr, err := NewManager(db)
	if err != nil {
		t.Fatal(err)
	}
	original := mgr.Config()
	cfg := original
	cfg.Exercise = model.ExerciseCustom
	for _, name := range []string{"", "   ", "\t", "\n", "\u3000"} {
		cfg.CustomExerciseName = name
		if mgr.SetConfig(cfg) == nil || mgr.Config() != original {
			t.Fatalf("SetConfig accepted %q or changed config", name)
		}
		if _, _, _, err := mgr.StartSet(ctx, "custom", &cfg); err == nil {
			t.Fatalf("StartSet accepted %q", name)
		}
	}
	if _, err := db.GetSession(ctx, "custom"); !errors.Is(err, storage.ErrNotFound) {
		t.Fatalf("unexpected session lookup: %v", err)
	}
	cfg.CustomExerciseName = "  Barbell Row\t"
	if _, _, _, err := mgr.StartSet(ctx, "custom", &cfg); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.StopSet(ctx); err != nil {
		t.Fatal(err)
	}
	sets, err := mgr.QueryHistory(ctx, storage.HistoryFilter{Exercise: model.ExerciseCustom, CustomExerciseName: "Barbell Row"})
	if err != nil || len(sets) != 1 || sets[0].CustomExerciseName != "Barbell Row" {
		t.Fatalf("history: %+v, %v", sets, err)
	}
}

type createSessionHookStore struct {
	storage.Store
	onCreate func(ctx context.Context, rec storage.SessionRecord) error
}

func (s *createSessionHookStore) CreateSession(ctx context.Context, rec storage.SessionRecord) error {
	if s.onCreate != nil {
		if err := s.onCreate(ctx, rec); err != nil {
			return err
		}
	}
	return s.Store.CreateSession(ctx, rec)
}

func TestManager_StartSetWithPatchConcurrentConfigChangeDoesNotLeakSession(t *testing.T) {
	ctx := context.Background()
	baseStore, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer baseStore.Close()

	enteredCreate := make(chan struct{})
	releaseCreate := make(chan struct{})
	hooked := &createSessionHookStore{
		Store: baseStore,
		onCreate: func(_ context.Context, _ storage.SessionRecord) error {
			close(enteredCreate)
			<-releaseCreate
			return nil
		},
	}

	mgr, err := NewManager(hooked)
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}
	initCfg := model.DefaultTrainingSetConfig()
	initCfg.TargetMinVelocityMPS = 0.50
	initCfg.TargetMaxVelocityMPS = 0.75
	if err := mgr.SetConfig(initCfg); err != nil {
		t.Fatalf("SetConfig failed: %v", err)
	}

	// Request A starts a set with TargetMinVelocityMPS=0.70 (valid against 0.75).
	minV := 0.70
	type startRes struct {
		sid string
		idx int
		err error
	}
	resCh := make(chan startRes, 1)
	go func() {
		sid, idx, _, sErr := mgr.StartSetWithPatch(ctx, "sess-frozen", &model.TrainingSetConfigPatch{
			TargetMinVelocityMPS: &minV,
		})
		resCh <- startRes{sid: sid, idx: idx, err: sErr}
	}()

	<-enteredCreate
	// While CreateSession is in flight, Request B lowers pending TargetMaxVelocityMPS to 0.60.
	maxV := 0.60
	if _, err := mgr.PatchConfig(model.TrainingSetConfigPatch{TargetMaxVelocityMPS: &maxV}); err != nil {
		t.Fatalf("concurrent PatchConfig failed: %v", err)
	}
	close(releaseCreate)

	res := <-resCh
	if res.err != nil {
		t.Fatalf("StartSetWithPatch must succeed with pre-validated frozen snapshot, got err=%v", res.err)
	}
	if res.sid != "sess-frozen" || res.idx != 1 {
		t.Fatalf("unexpected start result: sid=%q idx=%d", res.sid, res.idx)
	}
	activeCfg, ok := mgr.ActiveSetConfig()
	if !ok {
		t.Fatalf("expected active set to be running")
	}
	if activeCfg.TargetMinVelocityMPS != 0.70 || activeCfg.TargetMaxVelocityMPS != 0.75 {
		t.Fatalf("active set config should use frozen 0.70~0.75 snapshot, got %+v", activeCfg)
	}
	// Concurrent update from Request B must be preserved in pendingCfg for subsequent sets.
	if got := mgr.Config(); got.TargetMaxVelocityMPS != 0.60 {
		t.Fatalf("pendingCfg lost concurrent TargetMaxVelocityMPS=0.60 update: %+v", got)
	}

	// Invalid StartSetWithPatch must wrap ErrInvalidTrainingConfig and keep session clean.
	negLoad := -5.0
	if _, _, _, err := mgr.StartSetWithPatch(ctx, "sess-frozen", &model.TrainingSetConfigPatch{LoadKg: &negLoad}); err == nil {
		t.Fatalf("expected error while set active or invalid load")
	}
	if _, err := mgr.StopSet(ctx); err != nil {
		t.Fatalf("StopSet failed: %v", err)
	}
	if _, _, _, err := mgr.StartSetWithPatch(ctx, "sess-frozen", &model.TrainingSetConfigPatch{LoadKg: &negLoad}); !errors.Is(err, ErrInvalidTrainingConfig) {
		t.Fatalf("StartSetWithPatch(load=-5) expected ErrInvalidTrainingConfig, got %v", err)
	}
}

func TestManager_ROMClearedWhenNextSetDisablesROM(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := NewManager(store, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	enableROM := true
	if _, _, _, err := mgr.StartSetWithPatch(ctx, "sess-rom-clear", &model.TrainingSetConfigPatch{EnableROM: &enableROM}); err != nil {
		t.Fatalf("StartSet 1 failed: %v", err)
	}
	if err := mgr.ProcessROM(ctx, kinematics.ROMResult{
		Measurement: model.ROMMeasurement{
			LeftKneeDeg:   75.0,
			RightKneeDeg:  76.0,
			SquatDepthM:   -0.06,
			SymmetryScore: 95.0,
			TimestampNS:   clk.NowNS(),
		},
		Valid: kinematics.ROMValidity{LeftKnee: true, RightKnee: true, SquatDepth: true, Symmetry: true},
	}); err != nil {
		t.Fatalf("ProcessROM set 1 failed: %v", err)
	}
	if mgr.LiveStatus().LatestROM == nil {
		t.Fatalf("expected non-nil LatestROM during set 1")
	}
	if _, err := mgr.StopSet(ctx); err != nil {
		t.Fatalf("StopSet 1 failed: %v", err)
	}

	// Start set 2 with EnableROM=false; cached ROM from set 1 must be cleared immediately and stay nil.
	disableROM := false
	if _, _, _, err := mgr.StartSetWithPatch(ctx, "sess-rom-clear", &model.TrainingSetConfigPatch{EnableROM: &disableROM}); err != nil {
		t.Fatalf("StartSet 2 failed: %v", err)
	}
	if tel := mgr.LiveStatus(); tel.LatestROM != nil {
		t.Fatalf("expected LatestROM=nil right after starting ROM-disabled set 2, got %+v", tel.LatestROM)
	}

	clk.Advance(33 * time.Millisecond)
	_, tel := mgr.ProcessTrackSample(vision.TrackSample{
		TimestampNS: clk.NowNS(),
		TrackID:     1,
		Valid:       true,
		Locked:      true,
		PositionM:   model.Vec3{Z: -0.1},
	}, 30)
	if tel.LatestROM != nil {
		t.Fatalf("expected ProcessTrackSample telemetry LatestROM=nil when ROM disabled, got %+v", tel.LatestROM)
	}

	// Even if ProcessROM is invoked while set 2 has EnableROM=false, it must not leak into LiveStatus.
	if err := mgr.ProcessROM(ctx, kinematics.ROMResult{
		Measurement: model.ROMMeasurement{
			LeftKneeDeg: 80.0,
			TimestampNS: clk.NowNS(),
		},
		Valid: kinematics.ROMValidity{LeftKnee: true},
	}); err != nil {
		t.Fatalf("ProcessROM during disabled set failed: %v", err)
	}
	if got := mgr.LiveStatus(); got.LatestROM != nil {
		t.Fatalf("expected LiveStatus.LatestROM=nil when ROM disabled, got %+v", got.LatestROM)
	}
}
