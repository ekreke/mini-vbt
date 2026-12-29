package health

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/session"
)

// Compile-time check ensuring Service implements session.HRProvider.
var _ session.HRProvider = (*Service)(nil)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(t time.Time) *fakeClock {
	return &fakeClock{now: t.UTC()}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

func sampleSessionReport(sessionID string) *model.SessionReport {
	return &model.SessionReport{
		SessionID:   sessionID,
		StartedAtNS: 1_000_000_000,
		EndedAtNS:   601_000_000_000,
		Sets: []model.SetSummary{
			{
				SetIndex:      1,
				Exercise:      model.ExerciseSquat,
				LoadKg:        100,
				EffectiveReps: 5,
			},
			{
				SetIndex:      2,
				Exercise:      model.ExerciseSquat,
				LoadKg:        100,
				EffectiveReps: 5,
			},
		},
		RecoveryAdvice: "状态稳定，保持动作节奏。",
	}
}

func TestOAuthFlowAndAutomaticTokenRefresh(t *testing.T) {
	clk := newFakeClock(time.Date(2026, 12, 29, 8, 0, 0, 0, time.UTC))

	var (
		exchangeCalls atomic.Int32
		refreshCalls  atomic.Int32
		hrCalls       atomic.Int32
		exerciseCalls atomic.Int32
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/oauth/token":
			_ = r.ParseForm()
			switch r.Form.Get("grant_type") {
			case "authorization_code":
				exchangeCalls.Add(1)
				if r.Form.Get("code") != "test-auth-code" {
					w.WriteHeader(http.StatusBadRequest)
					_ = json.NewEncoder(w).Encode(map[string]any{"error": "invalid_grant"})
					return
				}
				_ = json.NewEncoder(w).Encode(map[string]any{
					"access_token":  "tok-initial",
					"refresh_token": "ref-persistent",
					"token_type":    "Bearer",
					"expires_in":    3600,
					"scope":         strings.Join(DefaultGoogleHealthScopes(), " "),
				})
			case "refresh_token":
				refreshCalls.Add(1)
				if r.Form.Get("refresh_token") != "ref-persistent" {
					w.WriteHeader(http.StatusBadRequest)
					_ = json.NewEncoder(w).Encode(map[string]any{"error": "invalid_grant"})
					return
				}
				_ = json.NewEncoder(w).Encode(map[string]any{
					"access_token": "tok-refreshed",
					"token_type":   "Bearer",
					"expires_in":   3600,
				})
			default:
				w.WriteHeader(http.StatusBadRequest)
			}

		case "/v4/users/me/dataTypes/heart-rate/dataPoints":
			n := hrCalls.Add(1)
			// Verify query window <= 14 days and pageSize <= 25.
			assertQueryConstraints(t, r)
			if n == 2 && r.Header.Get("Authorization") == "Bearer tok-initial" {
				// Simulate revoked/expired access token to trigger single refresh + retry.
				w.WriteHeader(http.StatusUnauthorized)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"error": map[string]any{"status": "UNAUTHENTICATED", "message": "token expired"},
				})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{
						"heartRate": map[string]any{
							"beatsPerMinute": 68,
							"sampleTime":     clk.Now().Add(-20 * time.Second).Format(time.RFC3339),
						},
					},
				},
			})

		case "/v4/users/me/dataTypes/daily-resting-heart-rate/dataPoints":
			assertQueryConstraints(t, r)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"dailyRestingHeartRate": map[string]any{"beatsPerMinute": 54}},
				},
			})

		case "/v4/users/me/dataTypes/daily-heart-rate-variability/dataPoints":
			assertQueryConstraints(t, r)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"dailyHeartRateVariability": map[string]any{"rmssdMilliseconds": 72.5}},
				},
			})

		case "/v4/users/me/dataTypes/sleep/dataPoints":
			assertQueryConstraints(t, r)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"sleep": map[string]any{"durationMinutes": 470}},
				},
			})

		case "/v4/users/me/dataTypes/exercise/dataPoints":
			exerciseCalls.Add(1)
			if r.Header.Get("Authorization") != "Bearer tok-refreshed" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"name": "users/me/dataTypes/exercise/dataPoints/dp-101",
			})

		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	cfg := model.DefaultGoogleHealthConfig()
	cfg.Provider = model.GoogleHealthProviderGoogleV4
	cfg.BaseURL = srv.URL + "/v4"
	cfg.StateFile = ""

	svc, err := NewService(cfg,
		WithClock(clk.Now),
		WithCredentials("test-client-id", "test-client-secret"),
		WithAuthEndpoints(srv.URL+"/oauth/auth", srv.URL+"/oauth/token"),
	)
	if err != nil {
		t.Fatalf("NewService failed: %v", err)
	}

	if st := svc.Status(); st.NetworkState != NetworkStateAuthRequired {
		t.Fatalf("expected initial state auth_required, got %s", st.NetworkState)
	}

	authURL, configured, _, err := svc.BeginAuth(context.Background())
	if err != nil || !configured {
		t.Fatalf("BeginAuth failed: configured=%v err=%v", configured, err)
	}
	parsedAuth, err := url.Parse(authURL)
	if err != nil {
		t.Fatalf("parse authURL: %v", err)
	}
	state := parsedAuth.Query().Get("state")
	if state == "" {
		t.Fatalf("missing state in authURL: %s", authURL)
	}
	for _, scope := range DefaultGoogleHealthScopes() {
		if !strings.Contains(parsedAuth.Query().Get("scope"), scope) {
			t.Fatalf("missing scope %s in authURL", scope)
		}
	}

	// Reject forged state.
	if err := svc.CompleteAuth(context.Background(), "wrong-state", "test-auth-code"); !errors.Is(err, ErrInvalidOAuthState) {
		t.Fatalf("expected ErrInvalidOAuthState, got %v", err)
	}

	// Complete valid auth -> exchanges code and performs initial sync.
	if err := svc.CompleteAuth(context.Background(), state, "test-auth-code"); err != nil {
		t.Fatalf("CompleteAuth failed: %v", err)
	}
	if exchangeCalls.Load() != 1 {
		t.Fatalf("expected 1 code exchange, got %d", exchangeCalls.Load())
	}

	// Trigger a second sync where server returns 401 for tok-initial, forcing refresh + retry.
	snap := svc.SyncReadiness(context.Background(), true)
	if refreshCalls.Load() != 1 {
		t.Fatalf("expected 1 token refresh after 401, got %d", refreshCalls.Load())
	}
	if snap.NetworkState != NetworkStateOnline || !snap.Reachable || snap.IsStale {
		t.Fatalf("expected fresh online snapshot after refresh, got %+v", snap)
	}
	if snap.LatestHRBPM != 68 || snap.RestingHRBPM != 54 || snap.HRVRMSSDMS != 72.5 || snap.SleepDurationMin != 470 {
		t.Fatalf("unexpected readiness metrics: %+v", snap)
	}
	if snap.ReadinessLevel != ReadinessLevelHigh || snap.ReadinessScore < 75 {
		t.Fatalf("expected high readiness score, got score=%d level=%s", snap.ReadinessScore, snap.ReadinessLevel)
	}

	// Verify refreshed token is reused for workout export.
	res := svc.EnqueueAndTrySyncWorkout(context.Background(), sampleSessionReport("sess-refresh-1"))
	if !res.Synced || res.ExternalDataPointID != "users/me/dataTypes/exercise/dataPoints/dp-101" {
		t.Fatalf("expected synced workout with external id, got %+v", res)
	}
	if exerciseCalls.Load() != 1 {
		t.Fatalf("expected 1 exercise POST, got %d", exerciseCalls.Load())
	}

	// Disconnect clears token but retains outbox history.
	if err := svc.Disconnect(context.Background()); err != nil {
		t.Fatalf("Disconnect failed: %v", err)
	}
	stAfter := svc.Status()
	if stAfter.Authorized || stAfter.NetworkState != NetworkStateAuthRequired {
		t.Fatalf("expected auth_required after disconnect, got %+v", stAfter)
	}
	if stAfter.SyncedOutboxCount != 1 {
		t.Fatalf("expected synced outbox record preserved after disconnect, got %d", stAfter.SyncedOutboxCount)
	}
}

func TestPartialConsent403Degradation(t *testing.T) {
	clk := newFakeClock(time.Date(2026, 12, 29, 9, 0, 0, 0, time.UTC))

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assertQueryConstraints(t, r)
		switch r.URL.Path {
		case "/v4/users/me/dataTypes/heart-rate/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"heartRate": map[string]any{"beatsPerMinute": 74, "sampleTime": clk.Now().Format(time.RFC3339)}},
				},
			})
		case "/v4/users/me/dataTypes/daily-resting-heart-rate/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"dailyRestingHeartRate": map[string]any{"beatsPerMinute": 58}},
				},
			})
		case "/v4/users/me/dataTypes/daily-heart-rate-variability/dataPoints":
			w.WriteHeader(http.StatusForbidden)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{"status": "PERMISSION_DENIED", "message": "scope not granted"},
			})
		case "/v4/users/me/dataTypes/sleep/dataPoints":
			w.WriteHeader(http.StatusForbidden)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{"status": "PERMISSION_DENIED", "message": "sleep scope not granted"},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	cfg := model.DefaultGoogleHealthConfig()
	cfg.Provider = model.GoogleHealthProviderGoogleV4
	cfg.BaseURL = srv.URL + "/v4"
	cfg.StateFile = ""

	svc, err := NewService(cfg,
		WithClock(clk.Now),
		WithCredentials("cid", "csec"),
	)
	if err != nil {
		t.Fatalf("NewService failed: %v", err)
	}
	if err := svc.store.SetToken(OAuthToken{
		AccessToken:   "tok-partial",
		ExpiryUnixSec: clk.Now().Add(time.Hour).Unix(),
		Scope:         ScopeActivityRead + " " + ScopeMetricsRead,
	}); err != nil {
		t.Fatalf("SetToken failed: %v", err)
	}

	snap := svc.SyncReadiness(context.Background(), true)
	if snap.NetworkState != NetworkStateOnline || !snap.Reachable || snap.IsStale {
		t.Fatalf("partial consent should still succeed online, got %+v", snap)
	}
	if snap.LatestHRBPM != 74 || snap.RestingHRBPM != 58 {
		t.Fatalf("expected permitted metrics populated, got %+v", snap)
	}
	if snap.HRVRMSSDMS != 0 || snap.SleepDurationMin != 0 {
		t.Fatalf("expected forbidden metrics omitted, got hrv=%v sleep=%d", snap.HRVRMSSDMS, snap.SleepDurationMin)
	}
	if len(snap.Warnings) != 2 {
		t.Fatalf("expected 2 partial-consent warnings, got %d: %v", len(snap.Warnings), snap.Warnings)
	}
	if snap.ReadinessScore <= 0 || snap.ReadinessLevel == "" {
		t.Fatalf("expected computed readiness score despite partial consent, got %+v", snap)
	}
}

func TestFastTimeoutCircuitBreakerAndCooldownSkip(t *testing.T) {
	clk := newFakeClock(time.Date(2026, 12, 29, 10, 0, 0, 0, time.UTC))

	var reqCount atomic.Int32
	var failMode atomic.Bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqCount.Add(1)
		if failMode.Load() {
			// Stall longer than client timeout (1s) to trigger fast timeout.
			select {
			case <-r.Context().Done():
			case <-time.After(3 * time.Second):
			}
			return
		}
		switch r.URL.Path {
		case "/v4/users/me/dataTypes/heart-rate/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"heartRate": map[string]any{"beatsPerMinute": 64, "sampleTime": clk.Now().Format(time.RFC3339)}},
				},
			})
		case "/v4/users/me/dataTypes/daily-resting-heart-rate/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"dailyRestingHeartRate": map[string]any{"beatsPerMinute": 56}},
				},
			})
		case "/v4/users/me/dataTypes/daily-heart-rate-variability/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"dailyHeartRateVariability": map[string]any{"rmssdMilliseconds": 65}},
				},
			})
		case "/v4/users/me/dataTypes/sleep/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"sleep": map[string]any{"durationMinutes": 460}},
				},
			})
		default:
			w.WriteHeader(http.StatusOK)
		}
	}))
	defer srv.Close()

	cfg := model.DefaultGoogleHealthConfig()
	cfg.Provider = model.GoogleHealthProviderGoogleV4
	cfg.BaseURL = srv.URL + "/v4"
	cfg.StateFile = ""
	cfg.DialTimeoutMS = 300
	cfg.TimeoutSec = 1
	cfg.RetryBaseSec = 30
	cfg.RetryMaxSec = 120

	svc, err := NewService(cfg,
		WithClock(clk.Now),
		WithCredentials("cid", "csec"),
	)
	if err != nil {
		t.Fatalf("NewService failed: %v", err)
	}
	_ = svc.store.SetToken(OAuthToken{
		AccessToken:   "tok-live",
		ExpiryUnixSec: clk.Now().Add(2 * time.Hour).Unix(),
	})

	// 1. Initial healthy sync populates cache.
	fresh := svc.SyncReadiness(context.Background(), false)
	if fresh.IsStale || fresh.RestingHRBPM != 56 {
		t.Fatalf("expected fresh cached snapshot, got %+v", fresh)
	}

	// 2. Network becomes blackholed; advance clock by 120s and sync -> times out quickly & degrades gracefully.
	failMode.Store(true)
	clk.Advance(120 * time.Second)
	beforeTimeoutCalls := reqCount.Load()

	start := time.Now()
	degraded := svc.SyncReadiness(context.Background(), false)
	elapsed := time.Since(start)
	if elapsed > 2500*time.Millisecond {
		t.Fatalf("expected fast timeout <= 2.5s, took %v", elapsed)
	}
	if degraded.NetworkState != NetworkStateDegradedUnreachable || !degraded.IsStale {
		t.Fatalf("expected degraded_unreachable stale snapshot, got %+v", degraded)
	}
	if degraded.RestingHRBPM != 56 || degraded.AgeSec != 120 {
		t.Fatalf("expected cached RHR=56 AgeSec=120 preserved, got rhr=%d age=%d", degraded.RestingHRBPM, degraded.AgeSec)
	}
	// Fail-fast: should only have dialed the first endpoint, not all 4.
	if delta := reqCount.Load() - beforeTimeoutCalls; delta != 1 {
		t.Fatalf("expected fail-fast single dial on outage, got %d calls", delta)
	}

	// 3. Subsequent non-forced sync during cooldown MUST skip all network dials.
	callsInCooldownBefore := reqCount.Load()
	clk.Advance(10 * time.Second) // Still within 30s cooldown.
	cachedAgain := svc.SyncReadiness(context.Background(), false)
	if reqCount.Load() != callsInCooldownBefore {
		t.Fatalf("expected 0 network dials during cooldown, got %d", reqCount.Load()-callsInCooldownBefore)
	}
	if cachedAgain.NetworkState != NetworkStateDegradedUnreachable || !cachedAgain.IsStale || cachedAgain.AgeSec != 130 {
		t.Fatalf("unexpected cached snapshot during cooldown: %+v", cachedAgain)
	}

	// Check exponential backoff calculation directly.
	if b1 := computeBackoffSeconds(30, 120, 1); b1 != 30 {
		t.Fatalf("expected 30s backoff for 1st failure, got %d", b1)
	}
	if b2 := computeBackoffSeconds(30, 120, 2); b2 != 60 {
		t.Fatalf("expected 60s backoff for 2nd failure, got %d", b2)
	}
	if b4 := computeBackoffSeconds(30, 120, 4); b4 != 120 {
		t.Fatalf("expected capped 120s backoff for 4th failure, got %d", b4)
	}

	// 4. Network recovers; force == true bypasses cooldown and succeeds immediately.
	failMode.Store(false)
	recovered := svc.SyncReadiness(context.Background(), true)
	if recovered.NetworkState != NetworkStateOnline || !recovered.Reachable || recovered.IsStale {
		t.Fatalf("expected forced sync to recover online state, got %+v", recovered)
	}
	if st := svc.Status(); st.InCooldown || st.ConsecutiveFailures != 0 {
		t.Fatalf("expected cooldown cleared after recovery, got %+v", st)
	}
}

func TestOfflineOutboxPersistenceReloadAndIdempotentFlush(t *testing.T) {
	clk := newFakeClock(time.Date(2026, 12, 29, 11, 0, 0, 0, time.UTC))
	tmpDir := t.TempDir()
	stateFile := filepath.Join(tmpDir, "nested", "google_health_state.json")

	// 1. Start completely offline / unconfigured -> enqueue workout must still persist safely.
	cfgOffline := model.DefaultGoogleHealthConfig()
	cfgOffline.Provider = model.GoogleHealthProviderAuto
	cfgOffline.StateFile = stateFile
	cfgOffline.MaxOutboxItems = 3

	svc1, err := NewService(cfgOffline, WithClock(clk.Now), WithCredentials("", ""))
	if err != nil {
		t.Fatalf("NewService offline failed: %v", err)
	}

	r1 := svc1.EnqueueAndTrySyncWorkout(context.Background(), sampleSessionReport("sess-offline-1"))
	if r1.Synced || !r1.Queued || r1.Status != OutboxStatusPending {
		t.Fatalf("expected pending queued result while unconfigured, got %+v", r1)
	}

	// Verify 0600 file permissions on persisted state file.
	fi, err := os.Stat(stateFile)
	if err != nil {
		t.Fatalf("stat state file failed: %v", err)
	}
	if perm := fi.Mode().Perm(); perm != 0o600 {
		t.Fatalf("expected 0600 permissions on state file, got %o", perm)
	}

	// 2. Restart service pointing to a now-reachable mock Google Health v4 server and credentials.
	var postCount atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/v4/users/me/dataTypes/exercise/dataPoints" {
			postCount.Add(1)
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"name": "users/me/dataTypes/exercise/dataPoints/dp-offline-1",
			})
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	cfgOnline := cfgOffline
	cfgOnline.Provider = model.GoogleHealthProviderGoogleV4
	cfgOnline.BaseURL = srv.URL + "/v4"

	svc2, err := NewService(cfgOnline, WithClock(clk.Now), WithCredentials("cid", "csec"))
	if err != nil {
		t.Fatalf("NewService reload failed: %v", err)
	}
	if st := svc2.Status(); st.PendingOutboxCount != 1 {
		t.Fatalf("expected 1 persisted pending item after reload, got %d", st.PendingOutboxCount)
	}

	// Authorize and flush pending outbox.
	_ = svc2.store.SetToken(OAuthToken{
		AccessToken:   "tok-online",
		ExpiryUnixSec: clk.Now().Add(time.Hour).Unix(),
	})

	flushed := svc2.RetryOutbox(context.Background(), true)
	if len(flushed) != 1 || !flushed[0].Synced || flushed[0].ExternalDataPointID != "users/me/dataTypes/exercise/dataPoints/dp-offline-1" {
		t.Fatalf("expected flushed workout synced, got %+v", flushed)
	}
	if postCount.Load() != 1 {
		t.Fatalf("expected 1 exercise POST, got %d", postCount.Load())
	}

	// 3. Re-enqueue same sessionID -> strictly idempotent (0 extra POST calls).
	dup := svc2.EnqueueAndTrySyncWorkout(context.Background(), sampleSessionReport("sess-offline-1"))
	if !dup.Synced || dup.ExternalDataPointID != "users/me/dataTypes/exercise/dataPoints/dp-offline-1" {
		t.Fatalf("expected idempotent synced result, got %+v", dup)
	}
	if postCount.Load() != 1 {
		t.Fatalf("expected no duplicate POST on already-synced session, got %d", postCount.Load())
	}

	// 4. Verify bounded outbox evicts synced items before pending items.
	_ = svc2.Disconnect(context.Background())
	for _, id := range []string{"sess-p1", "sess-p2", "sess-p3"} {
		_ = svc2.EnqueueAndTrySyncWorkout(context.Background(), sampleSessionReport(id))
	}
	outbox := svc2.Status().Outbox
	if len(outbox) != 3 {
		t.Fatalf("expected outbox capped at 3, got %d", len(outbox))
	}
	for _, item := range outbox {
		if item.Status != OutboxStatusPending {
			t.Fatalf("expected synced item evicted first so all 3 pending items remain, got %+v", outbox)
		}
	}
}

func TestHRProviderIntegrationAndLocalIngest(t *testing.T) {
	clk := newFakeClock(time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC))

	var (
		mu       sync.Mutex
		received []model.HRSample
	)

	cfg := model.DefaultGoogleHealthConfig()
	cfg.Provider = model.GoogleHealthProviderAuto
	cfg.StateFile = ""

	svc, err := NewService(cfg,
		WithClock(clk.Now),
		WithCredentials("", ""),
		WithOnHRSample(func(_ context.Context, sample model.HRSample) {
			mu.Lock()
			received = append(received, sample)
			mu.Unlock()
		}),
	)
	if err != nil {
		t.Fatalf("NewService failed: %v", err)
	}

	// No HR ingested yet.
	if _, ok, err := svc.LatestHR(context.Background(), "s-1"); err != nil || ok {
		t.Fatalf("expected no HR sample initially, got ok=%v err=%v", ok, err)
	}

	// Local companion ingest updates readiness and emits OnHRSample.
	snap := svc.IngestLocalSnapshot(context.Background(), LocalIngestRequest{
		SessionID:        "s-1",
		Source:           "health_connect_android",
		LatestHRBPM:      134,
		RestingHRBPM:     55,
		HRVRMSSDMS:       68,
		SleepDurationMin: 465,
	})
	if snap.LatestHRBPM != 134 || snap.RestingHRBPM != 55 || snap.ReadinessScore <= 0 {
		t.Fatalf("unexpected local ingest snapshot: %+v", snap)
	}

	mu.Lock()
	if len(received) != 1 || received[0].BPM != 134 || received[0].Source != "health_connect_android" {
		mu.Unlock()
		t.Fatalf("expected OnHRSample callback with BPM=134, got %+v", received)
	}
	mu.Unlock()

	// Verify session.RecoveryAdvisor consumes Service directly as session.HRProvider.
	advisor := session.NewRecoveryAdvisor(session.DefaultRecoveryConfig(), nil, svc, nil)
	advice, err := advisor.Advise(context.Background(), session.RecoveryInput{
		SessionID:      "s-1",
		LastSet:        &model.SetSummary{LoadKg: 100, VelocityLossPct: 18},
		CompletedSets:  2,
		ElapsedRestSec: 180,
		NowUnixSec:     clk.Now().Add(20 * time.Second).Unix(),
	})
	if err != nil {
		t.Fatalf("RecoveryAdvisor.Advise failed: %v", err)
	}
	if advice.CurrentHRBPM != 134 || !advice.HRIsLive || advice.ReadyForNextSet {
		t.Fatalf("expected live HR=134 blocking readiness until recovery, got %+v", advice)
	}

	// Advance past HR freshness window (10m) -> LatestHR returns false.
	clk.Advance(11 * time.Minute)
	if _, ok, err := svc.LatestHR(context.Background(), "s-1"); err != nil || ok {
		t.Fatalf("expected stale HR ignored after 11m, got ok=%v err=%v", ok, err)
	}
}

func TestMockModeAndIsolatedProxyTransport(t *testing.T) {
	clk := newFakeClock(time.Date(2026, 12, 29, 13, 0, 0, 0, time.UTC))

	cfg := model.DefaultGoogleHealthConfig()
	cfg.Provider = model.GoogleHealthProviderMock
	cfg.StateFile = ""

	svc, err := NewService(cfg, WithClock(clk.Now))
	if err != nil {
		t.Fatalf("NewService mock failed: %v", err)
	}

	probe := svc.Probe(context.Background())
	if !probe.Reachable || probe.NetworkState != NetworkStateMock {
		t.Fatalf("expected mock probe reachable, got %+v", probe)
	}

	snap := svc.SyncReadiness(context.Background(), true)
	if snap.NetworkState != NetworkStateMock || !snap.Reachable || snap.IsStale || snap.LatestHRBPM <= 0 {
		t.Fatalf("expected mock readiness populated, got %+v", snap)
	}

	res := svc.EnqueueAndTrySyncWorkout(context.Background(), sampleSessionReport("sess-mock-1"))
	if !res.Synced || res.Status != OutboxStatusSynced || !strings.HasPrefix(res.ExternalDataPointID, "mock-exercise-") {
		t.Fatalf("expected instant mock workout sync, got %+v", res)
	}

	// Verify isolated proxy does NOT touch http.DefaultTransport.
	origDefault := http.DefaultTransport
	t.Setenv(GoogleHealthProxyEnv, "http://127.0.0.1:17890")
	client, err := NewGoogleClient(GoogleClientConfig{
		BaseURL: "https://health.googleapis.com/v4",
	})
	if err != nil {
		t.Fatalf("NewGoogleClient with proxy failed: %v", err)
	}
	if !client.ProxyConfigured() {
		t.Fatalf("expected ProxyConfigured() == true")
	}
	if http.DefaultTransport != origDefault {
		t.Fatalf("http.DefaultTransport must never be mutated")
	}
}

func TestHTTPHandlerAllRoutesAndBackgroundSync(t *testing.T) {
	clk := newFakeClock(time.Date(2026, 12, 29, 14, 0, 0, 0, time.UTC))

	var outage atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if outage.Load() {
			// Immediately drop or fail via 503 for quick degradation test.
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		switch r.URL.Path {
		case "/v4":
			w.WriteHeader(http.StatusNotFound) // Any HTTP response proves reachability on probe.
		case "/oauth/token":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"access_token":  "tok-http",
				"refresh_token": "ref-http",
				"expires_in":    3600,
				"scope":         strings.Join(DefaultGoogleHealthScopes(), " "),
			})
		case "/v4/users/me/dataTypes/heart-rate/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"heartRate": map[string]any{"beatsPerMinute": 70, "sampleTime": clk.Now().Format(time.RFC3339)}},
				},
			})
		case "/v4/users/me/dataTypes/daily-resting-heart-rate/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"dailyRestingHeartRate": map[string]any{"beatsPerMinute": 57}},
				},
			})
		case "/v4/users/me/dataTypes/daily-heart-rate-variability/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"dailyHeartRateVariability": map[string]any{"rmssdMilliseconds": 66}},
				},
			})
		case "/v4/users/me/dataTypes/sleep/dataPoints":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"dataPoints": []map[string]any{
					{"sleep": map[string]any{"durationMinutes": 450}},
				},
			})
		case "/v4/users/me/dataTypes/exercise/dataPoints":
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "ext-http-1"})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	// 1. Unconfigured GET /v1/health/google/auth returns graceful 200 JSON {configured: false}.
	unconfCfg := model.DefaultGoogleHealthConfig()
	unconfCfg.Provider = model.GoogleHealthProviderAuto
	unconfCfg.StateFile = ""
	unconfSvc, err := NewService(unconfCfg, WithCredentials("", ""))
	if err != nil {
		t.Fatalf("NewService unconfigured failed: %v", err)
	}
	unconfHandler := NewHTTPHandler(unconfSvc, nil)
	rec := httptest.NewRecorder()
	unconfHandler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/health/google/auth", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on unconfigured auth, got %d: %s", rec.Code, rec.Body.String())
	}
	var unconfResp map[string]any
	_ = json.Unmarshal(rec.Body.Bytes(), &unconfResp)
	if unconfResp["configured"] != false || unconfResp["message"] == "" {
		t.Fatalf("unexpected unconfigured auth response: %+v", unconfResp)
	}

	// 2. Full configured handler exercising all routes.
	cfg := model.DefaultGoogleHealthConfig()
	cfg.Provider = model.GoogleHealthProviderGoogleV4
	cfg.BaseURL = srv.URL + "/v4"
	cfg.StateFile = ""
	cfg.PollIntervalSec = 1

	svc, err := NewService(cfg,
		WithClock(clk.Now),
		WithCredentials("cid", "csec"),
		WithAuthEndpoints(srv.URL+"/oauth/auth", srv.URL+"/oauth/token"),
	)
	if err != nil {
		t.Fatalf("NewService failed: %v", err)
	}

	bgCtx, bgCancel := context.WithCancel(context.Background())
	svc.StartBackgroundSync(bgCtx)
	defer bgCancel()

	handler := NewHTTPHandler(svc, func(_ context.Context, sessionID string) (*model.SessionReport, error) {
		if sessionID == "" {
			sessionID = "sess-latest"
		}
		if sessionID == "missing" {
			return nil, errors.New("not found")
		}
		return sampleSessionReport(sessionID), nil
	})

	// POST /v1/health/google/probe -> 200 reachable (even though /v4 returns 404).
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/health/google/probe", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("probe status=%d", rec.Code)
	}
	var probeResp ProbeResult
	_ = json.Unmarshal(rec.Body.Bytes(), &probeResp)
	if !probeResp.Reachable || probeResp.HTTPStatus != http.StatusNotFound {
		t.Fatalf("expected probe reachable with HTTP 404, got %+v", probeResp)
	}

	// GET /v1/health/google/auth -> returns auth_url JSON.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/health/google/auth", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("auth status=%d", rec.Code)
	}
	var authResp struct {
		Configured bool   `json:"configured"`
		AuthURL    string `json:"auth_url"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &authResp)
	if !authResp.Configured || authResp.AuthURL == "" {
		t.Fatalf("expected configured auth_url, got %+v", authResp)
	}
	parsedAuthURL, _ := url.Parse(authResp.AuthURL)
	state := parsedAuthURL.Query().Get("state")

	// GET /v1/health/google/auth?redirect=1 -> 302 redirect.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/health/google/auth?redirect=1", nil))
	if rec.Code != http.StatusFound || rec.Header().Get("Location") == "" {
		t.Fatalf("expected 302 redirect on ?redirect=1, got %d", rec.Code)
	}

	// GET /v1/health/google/callback -> exchanges code & redirects to /?google_health=connected.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/health/google/callback?state="+url.QueryEscape(state)+"&code=ok-code", nil))
	if rec.Code != http.StatusFound || rec.Header().Get("Location") != "/?google_health=connected" {
		t.Fatalf("expected callback redirect to /?google_health=connected, got %d %q", rec.Code, rec.Header().Get("Location"))
	}

	// GET /v1/health/google/status -> authorized & online.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/health/google/status", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status route code=%d", rec.Code)
	}
	var st SyncStatus
	_ = json.Unmarshal(rec.Body.Bytes(), &st)
	if !st.Authorized || st.NetworkState != NetworkStateOnline {
		t.Fatalf("expected authorized online status, got %+v", st)
	}

	// POST /v1/health/google/sync during outage MUST still return 200 (never 500) with stale cache.
	outage.Store(true)
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/health/google/sync", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("sync must never return 500 on outage, got %d", rec.Code)
	}
	var degradedSnap ReadinessSnapshot
	_ = json.Unmarshal(rec.Body.Bytes(), &degradedSnap)
	if degradedSnap.NetworkState != NetworkStateDegradedUnreachable || !degradedSnap.IsStale {
		t.Fatalf("expected degraded stale snapshot during outage, got %+v", degradedSnap)
	}

	// POST /v1/health/google/export during outage queues offline.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/health/google/export", bytes.NewBufferString(`{"session_id":"sess-http-1"}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("export status=%d body=%s", rec.Code, rec.Body.String())
	}
	var exportRes WorkoutSyncResult
	_ = json.Unmarshal(rec.Body.Bytes(), &exportRes)
	if exportRes.Synced || !exportRes.Queued || exportRes.Status != OutboxStatusPending {
		t.Fatalf("expected queued pending workout during outage, got %+v", exportRes)
	}

	// Recover network and call POST /v1/health/google/retry-outbox -> flushes queued workout.
	outage.Store(false)
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/health/google/retry-outbox", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("retry-outbox status=%d", rec.Code)
	}
	var retryResp struct {
		Results []WorkoutSyncResult `json:"results"`
		Status  SyncStatus          `json:"status"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &retryResp)
	if len(retryResp.Results) != 1 || !retryResp.Results[0].Synced || retryResp.Status.SyncedOutboxCount != 1 {
		t.Fatalf("expected outbox flushed on retry, got %+v", retryResp)
	}

	// POST /v1/health/ingest -> updates local physiological snapshot.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/health/ingest", bytes.NewBufferString(`{"latest_hr_bpm":82,"sleep_duration_min":440}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("ingest status=%d body=%s", rec.Code, rec.Body.String())
	}

	// POST /v1/health/google/disconnect -> disconnects cleanly.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/health/google/disconnect", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("disconnect status=%d", rec.Code)
	}

	// Wrong HTTP method -> 405.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/health/google/status", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("expected 405 on POST /status, got %d", rec.Code)
	}

	// Cancel background sync cleanly.
	bgCancel()
}

func assertQueryConstraints(t *testing.T, r *http.Request) {
	t.Helper()
	q := r.URL.Query()
	if ps := q.Get("pageSize"); ps != "" {
		n, err := strconv.Atoi(ps)
		if err != nil || n <= 0 || n > 25 {
			t.Errorf("pageSize must be in (0, 25], got %q on %s", ps, r.URL.Path)
		}
	}
	startStr, endStr := q.Get("startTime"), q.Get("endTime")
	if startStr != "" && endStr != "" {
		st, err1 := time.Parse(time.RFC3339, startStr)
		et, err2 := time.Parse(time.RFC3339, endStr)
		if err1 != nil || err2 != nil {
			t.Errorf("invalid RFC3339 startTime/endTime: %q / %q", startStr, endStr)
			return
		}
		if et.Sub(st) > 14*24*time.Hour {
			t.Errorf("query window %v exceeds 14-day limit on %s", et.Sub(st), r.URL.Path)
		}
	}
}
