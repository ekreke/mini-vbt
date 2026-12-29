package health

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	defaultReadinessStaleSec = 1800
	defaultHRFreshMaxAge     = 10 * time.Minute
	defaultOAuthStateTTL     = 10 * time.Minute
	maxPendingOAuthStates    = 32
	tokenRefreshSkew         = 60 * time.Second
	unixEpochNSThreshold     = int64(1_000_000_000_000_000_000)
)

// ServiceOption customizes a Service during construction.
type ServiceOption func(*serviceOptions)

type serviceOptions struct {
	client           *GoogleClient
	onHRSample       func(ctx context.Context, sample model.HRSample)
	now              func() time.Time
	clientID         string
	clientSecret     string
	hasExplicitCreds bool
	authURL          string
	tokenURL         string
	hrFreshMaxAge    time.Duration
}

// WithClient injects a preconfigured GoogleClient (useful for testing or custom transports).
func WithClient(client *GoogleClient) ServiceOption {
	return func(o *serviceOptions) {
		o.client = client
	}
}

// WithOnHRSample registers an optional callback invoked whenever a fresh HR reading is ingested or synced.
func WithOnHRSample(fn func(ctx context.Context, sample model.HRSample)) ServiceOption {
	return func(o *serviceOptions) {
		o.onHRSample = fn
	}
}

// WithClock overrides the wall-clock source for deterministic testing.
func WithClock(now func() time.Time) ServiceOption {
	return func(o *serviceOptions) {
		o.now = now
	}
}

// WithCredentials explicitly provides OAuth client credentials instead of reading environment variables.
func WithCredentials(clientID, clientSecret string) ServiceOption {
	return func(o *serviceOptions) {
		o.clientID = clientID
		o.clientSecret = clientSecret
		o.hasExplicitCreds = true
	}
}

// WithAuthEndpoints overrides OAuth authorization and token endpoint URLs (useful with httptest.Server).
func WithAuthEndpoints(authURL, tokenURL string) ServiceOption {
	return func(o *serviceOptions) {
		o.authURL = authURL
		o.tokenURL = tokenURL
	}
}

// WithHRFreshMaxAge overrides the maximum HR sample age returned by LatestHR.
func WithHRFreshMaxAge(d time.Duration) ServiceOption {
	return func(o *serviceOptions) {
		o.hrFreshMaxAge = d
	}
}

// Service coordinates offline-first Google Health bidirectional sync, local physiological ingestion,
// circuit-breaker backoff, and session.HRProvider heart-rate serving.
type Service struct {
	cfg           model.GoogleHealthConfig
	provider      model.GoogleHealthProviderKind
	store         *StateStore
	client        *GoogleClient
	now           func() time.Time
	hrFreshMaxAge time.Duration

	// OnHRSample is an optional callback triggered when fresh HR readings arrive via ingest or sync.
	OnHRSample func(ctx context.Context, sample model.HRSample)

	mu                  sync.RWMutex
	refreshMu           sync.Mutex
	reachable           bool
	consecutiveFailures int
	cooldownUntil       time.Time
	lastError           string
	lastProbeUnixSec    int64
	lastSyncUnixSec     int64
	lastHRSource        string
	lastEmittedHRKey    string
	pendingStates       map[string]time.Time
	bgStarted           bool
}

// NewService creates an offline-first Google Health Service.
func NewService(cfg model.GoogleHealthConfig, opts ...ServiceOption) (*Service, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	def := model.DefaultGoogleHealthConfig()
	if strings.TrimSpace(cfg.BaseURL) == "" {
		cfg.BaseURL = def.BaseURL
	}
	if strings.TrimSpace(cfg.ClientIDEnv) == "" {
		cfg.ClientIDEnv = def.ClientIDEnv
	}
	if strings.TrimSpace(cfg.ClientSecretEnv) == "" {
		cfg.ClientSecretEnv = def.ClientSecretEnv
	}
	if strings.TrimSpace(cfg.RedirectURL) == "" {
		cfg.RedirectURL = def.RedirectURL
	}
	if cfg.DialTimeoutMS <= 0 {
		cfg.DialTimeoutMS = def.DialTimeoutMS
	}
	if cfg.TimeoutSec <= 0 {
		cfg.TimeoutSec = def.TimeoutSec
	}
	if cfg.RetryBaseSec <= 0 {
		cfg.RetryBaseSec = def.RetryBaseSec
	}
	if cfg.RetryMaxSec <= 0 {
		cfg.RetryMaxSec = def.RetryMaxSec
	}
	if cfg.RetryMaxSec < cfg.RetryBaseSec {
		cfg.RetryMaxSec = cfg.RetryBaseSec
	}
	if cfg.PollIntervalSec <= 0 {
		cfg.PollIntervalSec = def.PollIntervalSec
	}
	if cfg.MaxOutboxItems <= 0 {
		cfg.MaxOutboxItems = def.MaxOutboxItems
	}

	var opt serviceOptions
	for _, fn := range opts {
		if fn != nil {
			fn(&opt)
		}
	}

	nowFn := opt.now
	if nowFn == nil {
		nowFn = func() time.Time { return time.Now().UTC() }
	}
	hrMaxAge := opt.hrFreshMaxAge
	if hrMaxAge <= 0 {
		hrMaxAge = defaultHRFreshMaxAge
	}

	store, err := NewStateStore(cfg.StateFile, cfg.MaxOutboxItems)
	if err != nil {
		return nil, err
	}

	provider := resolveProvider(cfg)

	client := opt.client
	if client == nil {
		clientID := strings.TrimSpace(os.Getenv(cfg.ClientIDEnv))
		clientSecret := strings.TrimSpace(os.Getenv(cfg.ClientSecretEnv))
		if opt.hasExplicitCreds {
			clientID = opt.clientID
			clientSecret = opt.clientSecret
		}
		client, err = NewGoogleClient(GoogleClientConfig{
			BaseURL:       cfg.BaseURL,
			AuthURL:       opt.authURL,
			TokenURL:      opt.tokenURL,
			ClientID:      clientID,
			ClientSecret:  clientSecret,
			RedirectURL:   cfg.RedirectURL,
			ProxyURL:      cfg.ProxyURL,
			DialTimeoutMS: cfg.DialTimeoutMS,
			TimeoutSec:    cfg.TimeoutSec,
			Now:           nowFn,
		})
		if err != nil {
			return nil, err
		}
	}

	svc := &Service{
		cfg:           cfg,
		provider:      provider,
		store:         store,
		client:        client,
		now:           nowFn,
		hrFreshMaxAge: hrMaxAge,
		OnHRSample:    opt.onHRSample,
		reachable:     provider == model.GoogleHealthProviderMock,
		pendingStates: make(map[string]time.Time),
	}

	if snap := store.Readiness(); snap.SyncedAtUnixSec > 0 {
		svc.lastSyncUnixSec = snap.SyncedAtUnixSec
	}
	return svc, nil
}

func resolveProvider(cfg model.GoogleHealthConfig) model.GoogleHealthProviderKind {
	if !cfg.Enabled || cfg.Provider == model.GoogleHealthProviderOff {
		return model.GoogleHealthProviderOff
	}
	if cfg.Provider == model.GoogleHealthProviderMock {
		return model.GoogleHealthProviderMock
	}
	return model.GoogleHealthProviderGoogleV4
}

// SetOnHRSample updates the HR ingestion callback in a concurrency-safe manner.
func (s *Service) SetOnHRSample(fn func(ctx context.Context, sample model.HRSample)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.OnHRSample = fn
}

// AutoSyncWorkout reports whether completed training sessions should automatically be queued and synced.
func (s *Service) AutoSyncWorkout() bool {
	return s.cfg.Enabled && s.cfg.AutoSyncWorkout
}

// LatestHR implements session.HRProvider by returning the latest fresh cached or locally ingested heart rate.
func (s *Service) LatestHR(_ context.Context, sessionID string) (model.HRSample, bool, error) {
	snap := s.store.Readiness()
	if snap.LatestHRBPM <= 0 || snap.LatestHRTimeUnixSec <= 0 {
		return model.HRSample{}, false, nil
	}

	nowUnix := s.now().UTC().Unix()
	ageSec := nowUnix - snap.LatestHRTimeUnixSec
	if ageSec < -5 {
		return model.HRSample{}, false, nil
	}
	if ageSec < 0 {
		ageSec = 0
	}
	if time.Duration(ageSec)*time.Second > s.hrFreshMaxAge {
		return model.HRSample{}, false, nil
	}

	s.mu.RLock()
	source := s.lastHRSource
	s.mu.RUnlock()
	if source == "" {
		source = string(s.provider)
	}

	return model.HRSample{
		SessionID:         sessionID,
		BPM:               snap.LatestHRBPM,
		Source:            source,
		RecordedAtUnixSec: snap.LatestHRTimeUnixSec,
	}, true, nil
}

// Status returns a complete, lock-safe view of configuration, connectivity, outbox, and readiness.
func (s *Service) Status() SyncStatus {
	st := s.store.Snapshot()
	now := s.now().UTC()
	nowUnix := now.Unix()

	s.mu.RLock()
	reachable := s.reachable
	failures := s.consecutiveFailures
	cooldownUntil := s.cooldownUntil
	lastErr := s.lastError
	lastProbe := s.lastProbeUnixSec
	lastSync := s.lastSyncUnixSec
	s.mu.RUnlock()

	inCooldown := !cooldownUntil.IsZero() && now.Before(cooldownUntil)
	configured := s.client != nil && s.client.Configured()
	authorized := st.Token.HasCredentials()
	netState := s.computeNetworkState(configured, authorized, inCooldown, reachable)

	readiness := s.decorateReadiness(st.Readiness, netState, reachable, st.Token.GrantedScopes(), nowUnix)

	var pendingCount, syncedCount, failedCount int
	for _, item := range st.Outbox {
		switch item.Status {
		case OutboxStatusPending:
			pendingCount++
		case OutboxStatusSynced:
			syncedCount++
		case OutboxStatusFailedPermanent:
			failedCount++
		}
	}

	var cooldownUnix int64
	if inCooldown {
		cooldownUnix = cooldownUntil.Unix()
	}

	return SyncStatus{
		Enabled:              s.cfg.Enabled && s.provider != model.GoogleHealthProviderOff,
		Provider:             string(s.provider),
		Configured:           configured || s.provider == model.GoogleHealthProviderMock,
		Authorized:           authorized || s.provider == model.GoogleHealthProviderMock,
		NetworkState:         netState,
		Reachable:            reachable,
		ProxyConfigured:      s.client != nil && s.client.ProxyConfigured(),
		AutoSyncWorkout:      s.cfg.AutoSyncWorkout,
		InCooldown:           inCooldown,
		CooldownUntilUnixSec: cooldownUnix,
		ConsecutiveFailures:  failures,
		LastError:            lastErr,
		LastProbeUnixSec:     lastProbe,
		LastSyncUnixSec:      lastSync,
		GrantedScopes:        st.Token.GrantedScopes(),
		PendingOutboxCount:   pendingCount,
		SyncedOutboxCount:    syncedCount,
		FailedOutboxCount:    failedCount,
		Outbox:               st.Outbox,
		Readiness:            readiness,
	}
}

// GetReadiness returns the cached readiness snapshot with up-to-date age/staleness without network I/O.
func (s *Service) GetReadiness() ReadinessSnapshot {
	return s.Status().Readiness
}

// BeginAuth initiates the OAuth 2.0 consent flow and returns an authorization URL or graceful unconfigured status.
func (s *Service) BeginAuth(_ context.Context) (authURL string, configured bool, message string, err error) {
	if s.provider == model.GoogleHealthProviderOff {
		return "", false, "Google Health 集成已关闭（provider=off）。", nil
	}
	if s.provider == model.GoogleHealthProviderMock {
		return "", true, "当前为 mock 模拟模式，无需 Google OAuth 授权，可直接同步与导出。", nil
	}
	if s.client == nil || !s.client.Configured() {
		return "", false, fmt.Sprintf(
			"尚未配置 Google Health OAuth 凭据，请先设置环境变量 %s 与 %s（可选 %s 代理），或使用本地 /v1/health/ingest 接口。",
			s.cfg.ClientIDEnv, s.cfg.ClientSecretEnv, GoogleHealthProxyEnv,
		), nil
	}

	state, err := generateOAuthState()
	if err != nil {
		return "", true, "", fmt.Errorf("generate oauth state: %w", err)
	}
	authURL, err = s.client.BuildAuthURL(state)
	if err != nil {
		return "", true, "", err
	}

	now := s.now().UTC()
	s.mu.Lock()
	for k, exp := range s.pendingStates {
		if now.After(exp) {
			delete(s.pendingStates, k)
		}
	}
	if len(s.pendingStates) >= maxPendingOAuthStates {
		// Evict one arbitrary state to keep map bounded.
		for k := range s.pendingStates {
			delete(s.pendingStates, k)
			break
		}
	}
	s.pendingStates[state] = now.Add(defaultOAuthStateTTL)
	s.mu.Unlock()

	return authURL, true, "请前往授权页面完成 Google Health 权限授予。", nil
}

// ErrInvalidOAuthState indicates a missing, unknown, or expired OAuth CSRF state parameter.
var ErrInvalidOAuthState = errors.New("invalid or expired oauth state")

// CompleteAuth validates the OAuth state, exchanges the authorization code for tokens,
// persists the credentials, and triggers best-effort initial readiness sync and outbox flush.
func (s *Service) CompleteAuth(ctx context.Context, state, code string) error {
	state = strings.TrimSpace(state)
	code = strings.TrimSpace(code)
	if state == "" || code == "" {
		return ErrInvalidOAuthState
	}

	now := s.now().UTC()
	s.mu.Lock()
	exp, ok := s.pendingStates[state]
	if ok {
		delete(s.pendingStates, state)
	}
	s.mu.Unlock()
	if !ok || now.After(exp) {
		return ErrInvalidOAuthState
	}

	tok, err := s.client.ExchangeCode(ctx, code)
	if err != nil {
		if IsNetworkOrTransientError(err) {
			s.recordFailure(err)
		}
		return err
	}

	if err := s.store.SetToken(tok); err != nil {
		return err
	}
	s.recordSuccess()

	// Trigger initial sync and pending outbox flush best-effort without failing the OAuth callback.
	_ = s.SyncReadiness(ctx, true)
	_ = s.RetryOutbox(ctx, true)
	return nil
}

// Disconnect revokes local OAuth token state while preserving offline workout outbox history.
func (s *Service) Disconnect(_ context.Context) error {
	s.mu.Lock()
	s.pendingStates = make(map[string]time.Time)
	s.lastError = ""
	if s.provider != model.GoogleHealthProviderMock {
		s.reachable = false
	}
	s.mu.Unlock()
	return s.store.ClearToken()
}

// Probe checks fast network reachability against the configured Google Health endpoint and updates circuit state.
func (s *Service) Probe(ctx context.Context) ProbeResult {
	nowUnix := s.now().UTC().Unix()
	if s.provider == model.GoogleHealthProviderOff {
		return ProbeResult{
			Reachable:        false,
			NetworkState:     NetworkStateOff,
			CheckedAtUnixSec: nowUnix,
			Message:          "Google Health 集成当前已关闭。",
		}
	}
	if s.provider == model.GoogleHealthProviderMock {
		s.mu.Lock()
		s.lastProbeUnixSec = nowUnix
		s.reachable = true
		s.mu.Unlock()
		return ProbeResult{
			Reachable:        true,
			NetworkState:     NetworkStateMock,
			HTTPStatus:       200,
			LatencyMS:        1,
			CheckedAtUnixSec: nowUnix,
			Message:          "Google Health 运行在本地 mock 模式，连接正常。",
		}
	}

	res := s.client.Probe(ctx)
	res.CheckedAtUnixSec = nowUnix

	s.mu.Lock()
	s.lastProbeUnixSec = nowUnix
	s.mu.Unlock()

	if res.Reachable {
		s.recordSuccess()
		configured := s.client.Configured()
		authorized := s.store.Token().HasCredentials()
		res.NetworkState = s.computeNetworkState(configured, authorized, false, true)
	} else {
		s.recordFailure(errors.New(res.Error))
		res.NetworkState = NetworkStateDegradedUnreachable
	}
	return res
}

// SyncReadiness implements Stale-While-Revalidate readiness sync. It always returns a valid ReadinessSnapshot
// (returning cached stale data when offline/unreachable or in circuit-breaker cooldown) and never fails hard.
func (s *Service) SyncReadiness(ctx context.Context, force bool) ReadinessSnapshot {
	now := s.now().UTC()
	nowUnix := now.Unix()
	st := s.store.Snapshot()

	switch s.provider {
	case model.GoogleHealthProviderOff:
		return s.decorateReadiness(st.Readiness, NetworkStateOff, false, nil, nowUnix)

	case model.GoogleHealthProviderMock:
		snap := st.Readiness.Clone()
		if snap.RestingHRBPM <= 0 {
			snap.RestingHRBPM = 58
		}
		if snap.HRVRMSSDMS <= 0 {
			snap.HRVRMSSDMS = 64.0
		}
		if snap.SleepDurationMin <= 0 {
			snap.SleepDurationMin = 455
		}
		if snap.LatestHRBPM <= 0 || force {
			if snap.LatestHRBPM <= 0 {
				snap.LatestHRBPM = 72
			}
			snap.LatestHRTimeUnixSec = nowUnix
		}
		score, level, guidance := ComputeReadinessScore(snap.RestingHRBPM, snap.HRVRMSSDMS, snap.SleepDurationMin, snap.LatestHRBPM)
		snap.Provider = string(model.GoogleHealthProviderMock)
		snap.NetworkState = NetworkStateMock
		snap.Reachable = true
		snap.SyncedAtUnixSec = nowUnix
		snap.AgeSec = 0
		snap.IsStale = false
		snap.ReadinessScore = score
		snap.ReadinessLevel = level
		snap.Guidance = guidance
		snap.GrantedScopes = DefaultGoogleHealthScopes()

		_ = s.store.SetReadiness(snap)
		s.mu.Lock()
		s.lastSyncUnixSec = nowUnix
		s.reachable = true
		s.mu.Unlock()
		s.emitHRSample(ctx, "", snap.LatestHRBPM, snap.LatestHRTimeUnixSec, "mock")
		return snap
	}

	configured := s.client != nil && s.client.Configured()
	if !configured {
		return s.decorateReadiness(st.Readiness, NetworkStateUnconfigured, false, nil, nowUnix)
	}
	if !st.Token.HasCredentials() {
		return s.decorateReadiness(st.Readiness, NetworkStateAuthRequired, false, nil, nowUnix)
	}

	if !force && s.inCooldown(now) {
		snap := s.decorateReadiness(st.Readiness, NetworkStateDegradedUnreachable, false, st.Token.GrantedScopes(), nowUnix)
		snap.IsStale = true
		snap.Warnings = appendUniqueString(snap.Warnings, "当前处于弱网退避冷却期，已返回本地缓存数据（可强制刷新或等待自动恢复）。")
		return snap
	}

	tok, err := s.ensureAccessToken(ctx, false)
	if err != nil {
		return s.degradedReadinessAfterErr(st, err, nowUnix)
	}

	fetched, err := s.client.FetchReadiness(ctx, tok.AccessToken)
	if err != nil && IsUnauthorized(err) {
		// Refresh once on HTTP 401 and retry.
		refreshed, rErr := s.ensureAccessToken(ctx, true)
		if rErr != nil {
			return s.degradedReadinessAfterErr(st, rErr, nowUnix)
		}
		tok = refreshed
		fetched, err = s.client.FetchReadiness(ctx, tok.AccessToken)
	}
	if err != nil {
		return s.degradedReadinessAfterErr(st, err, nowUnix)
	}

	s.recordSuccess()

	snap := ReadinessSnapshot{
		Provider:            string(s.provider),
		NetworkState:        NetworkStateOnline,
		Reachable:           true,
		SyncedAtUnixSec:     nowUnix,
		AgeSec:              0,
		IsStale:             false,
		LatestHRBPM:         fetched.LatestHRBPM,
		LatestHRTimeUnixSec: fetched.LatestHRTimeUnixSec,
		RestingHRBPM:        fetched.RestingHRBPM,
		HRVRMSSDMS:          fetched.HRVRMSSDMS,
		SleepDurationMin:    fetched.SleepDurationMin,
		GrantedScopes:       tok.GrantedScopes(),
		Warnings:            fetched.Warnings,
	}
	if snap.LatestHRBPM > 0 && snap.LatestHRTimeUnixSec <= 0 {
		snap.LatestHRTimeUnixSec = nowUnix
	}
	score, level, guidance := ComputeReadinessScore(snap.RestingHRBPM, snap.HRVRMSSDMS, snap.SleepDurationMin, snap.LatestHRBPM)
	snap.ReadinessScore = score
	snap.ReadinessLevel = level
	snap.Guidance = guidance

	_ = s.store.SetReadiness(snap)
	s.mu.Lock()
	s.lastSyncUnixSec = nowUnix
	s.lastHRSource = "google_health"
	s.mu.Unlock()

	if snap.LatestHRBPM > 0 {
		s.emitHRSample(ctx, "", snap.LatestHRBPM, snap.LatestHRTimeUnixSec, "google_health")
	}
	return snap
}

func (s *Service) degradedReadinessAfterErr(st PersistedState, err error, nowUnix int64) ReadinessSnapshot {
	if IsUnauthorized(err) {
		s.mu.Lock()
		s.lastError = err.Error()
		s.mu.Unlock()
		snap := s.decorateReadiness(st.Readiness, NetworkStateAuthRequired, false, st.Token.GrantedScopes(), nowUnix)
		snap.IsStale = true
		snap.Warnings = appendUniqueString(snap.Warnings, "Google Health 授权已过期，请重新连接授权；当前展示本地缓存数据。")
		return snap
	}
	s.recordFailure(err)
	snap := s.decorateReadiness(st.Readiness, NetworkStateDegradedUnreachable, false, st.Token.GrantedScopes(), nowUnix)
	snap.IsStale = true
	snap.Warnings = appendUniqueString(snap.Warnings, "Google Health 网络不可达或同步超时，已降级返回本地缓存数据。")
	return snap
}

// IngestLocalSnapshot updates the local readiness cache from a companion app or wearable bridge
// and emits OnHRSample when heart rate is included.
func (s *Service) IngestLocalSnapshot(ctx context.Context, req LocalIngestRequest) ReadinessSnapshot {
	nowUnix := s.now().UTC().Unix()
	st := s.store.Snapshot()
	snap := st.Readiness.Clone()

	if req.LatestHRBPM > 0 {
		snap.LatestHRBPM = req.LatestHRBPM
		if req.LatestHRTimeUnixSec > 0 {
			snap.LatestHRTimeUnixSec = req.LatestHRTimeUnixSec
		} else {
			snap.LatestHRTimeUnixSec = nowUnix
		}
	}
	if req.RestingHRBPM > 0 {
		snap.RestingHRBPM = req.RestingHRBPM
	}
	if req.HRVRMSSDMS > 0 {
		snap.HRVRMSSDMS = req.HRVRMSSDMS
	}
	if req.SleepDurationMin > 0 {
		snap.SleepDurationMin = req.SleepDurationMin
	}
	for _, w := range req.Warnings {
		if trimmed := strings.TrimSpace(w); trimmed != "" {
			snap.Warnings = appendUniqueString(snap.Warnings, trimmed)
		}
	}

	source := strings.TrimSpace(req.Source)
	if source == "" {
		source = "local_ingest"
	}

	score, level, guidance := ComputeReadinessScore(snap.RestingHRBPM, snap.HRVRMSSDMS, snap.SleepDurationMin, snap.LatestHRBPM)
	snap.Provider = string(s.provider)
	snap.SyncedAtUnixSec = nowUnix
	snap.AgeSec = 0
	snap.IsStale = false
	snap.ReadinessScore = score
	snap.ReadinessLevel = level
	snap.Guidance = guidance

	s.mu.RLock()
	reachable := s.reachable
	inCooldown := !s.cooldownUntil.IsZero() && s.now().UTC().Before(s.cooldownUntil)
	s.mu.RUnlock()
	configured := s.client != nil && s.client.Configured()
	snap.NetworkState = s.computeNetworkState(configured, st.Token.HasCredentials(), inCooldown, reachable)
	snap.Reachable = reachable
	snap.GrantedScopes = st.Token.GrantedScopes()

	_ = s.store.SetReadiness(snap)
	s.mu.Lock()
	s.lastSyncUnixSec = nowUnix
	if req.LatestHRBPM > 0 {
		s.lastHRSource = source
	}
	s.mu.Unlock()

	if req.LatestHRBPM > 0 {
		s.emitHRSample(ctx, req.SessionID, snap.LatestHRBPM, snap.LatestHRTimeUnixSec, source)
	}
	return snap
}

// EnqueueAndTrySyncWorkout persists the workout idempotently in the local outbox first,
// then attempts immediate delivery if online, authorized, and not in circuit-breaker cooldown.
func (s *Service) EnqueueAndTrySyncWorkout(ctx context.Context, report *model.SessionReport) WorkoutSyncResult {
	if report == nil || strings.TrimSpace(report.SessionID) == "" {
		return WorkoutSyncResult{
			Status:  OutboxStatusFailedPermanent,
			Message: "无效的训练报告：缺少 session_id。",
		}
	}

	now := s.now().UTC()
	sessionID := strings.TrimSpace(report.SessionID)

	// Idempotent check: return immediately if already synced.
	if existing, ok := s.store.GetOutboxItem(sessionID); ok && existing.Status == OutboxStatusSynced {
		return WorkoutSyncResult{
			SessionID:           existing.SessionID,
			Status:              existing.Status,
			Synced:              true,
			Queued:              false,
			ExternalDataPointID: existing.ExternalDataPointID,
			Message:             "该训练记录已同步至 Google Health（幂等跳过重复写入）。",
		}
	}

	item := buildOutboxItem(report, now)
	if existing, ok := s.store.GetOutboxItem(sessionID); ok {
		item.CreatedAtUnixSec = existing.CreatedAtUnixSec
		item.Attempts = existing.Attempts
		item.LastAttemptUnixSec = existing.LastAttemptUnixSec
		item.NextRetryUnixSec = existing.NextRetryUnixSec
		item.LastError = existing.LastError
	}

	// ALWAYS persist to outbox before any network attempt so workouts are never lost.
	saved, err := s.store.UpsertOutboxItem(item)
	if err != nil {
		return WorkoutSyncResult{
			SessionID: sessionID,
			Status:    OutboxStatusPending,
			Synced:    false,
			Queued:    false,
			LastError: err.Error(),
			Message:   "写入本地离线同步队列失败。",
		}
	}

	return s.deliverOutboxItem(ctx, saved, false)
}

// RetryOutbox attempts to flush pending outbox items. When force is false, items in backoff
// or while the circuit breaker is in cooldown are skipped without network dials.
func (s *Service) RetryOutbox(ctx context.Context, force bool) []WorkoutSyncResult {
	items := s.store.Outbox()
	if len(items) == 0 {
		return nil
	}

	now := s.now().UTC()
	nowUnix := now.Unix()
	results := make([]WorkoutSyncResult, 0, len(items))

	for _, item := range items {
		if item.Status != OutboxStatusPending {
			continue
		}
		if !force {
			if item.NextRetryUnixSec > nowUnix || s.inCooldown(now) {
				results = append(results, WorkoutSyncResult{
					SessionID:        item.SessionID,
					Status:           item.Status,
					Synced:           false,
					Queued:           true,
					LastError:        item.LastError,
					NextRetryUnixSec: item.NextRetryUnixSec,
					Message:          "训练记录处于退避等待期，暂未拨号重试。",
				})
				continue
			}
		}
		res := s.deliverOutboxItem(ctx, item, force)
		results = append(results, res)

		// If this attempt just hit a network outage, stop dialing remaining items in this pass.
		if !res.Synced && s.inCooldown(s.now().UTC()) {
			break
		}
	}
	return results
}

func (s *Service) deliverOutboxItem(ctx context.Context, item OutboxItem, force bool) WorkoutSyncResult {
	now := s.now().UTC()
	nowUnix := now.Unix()

	switch s.provider {
	case model.GoogleHealthProviderMock:
		item.Status = OutboxStatusSynced
		item.Attempts++
		item.LastAttemptUnixSec = nowUnix
		item.NextRetryUnixSec = 0
		item.LastError = ""
		item.ExternalDataPointID = "mock-exercise-" + item.SessionID
		_, _ = s.store.UpsertOutboxItem(item)
		return WorkoutSyncResult{
			SessionID:           item.SessionID,
			Status:              item.Status,
			Synced:              true,
			Queued:              false,
			ExternalDataPointID: item.ExternalDataPointID,
			Message:             "训练记录已模拟同步至 Google Health（mock 模式）。",
		}

	case model.GoogleHealthProviderOff:
		return WorkoutSyncResult{
			SessionID: item.SessionID,
			Status:    OutboxStatusPending,
			Synced:    false,
			Queued:    true,
			Message:   "Google Health 同步当前已关闭，训练记录已安全保存在本地离线队列。",
		}
	}

	if s.client == nil || !s.client.Configured() {
		return WorkoutSyncResult{
			SessionID: item.SessionID,
			Status:    OutboxStatusPending,
			Synced:    false,
			Queued:    true,
			Message:   "尚未配置 Google Health OAuth 凭据，训练记录已保存在本地离线队列，配置后可自动补传。",
		}
	}
	if !s.store.Token().HasCredentials() {
		return WorkoutSyncResult{
			SessionID: item.SessionID,
			Status:    OutboxStatusPending,
			Synced:    false,
			Queued:    true,
			Message:   "尚未授权 Google Health，训练记录已保存在本地离线队列，完成授权后将自动补传。",
		}
	}

	if !force && s.inCooldown(now) {
		cooldownUnix := s.cooldownUntilUnix()
		item.NextRetryUnixSec = cooldownUnix
		_, _ = s.store.UpsertOutboxItem(item)
		return WorkoutSyncResult{
			SessionID:        item.SessionID,
			Status:           OutboxStatusPending,
			Synced:           false,
			Queued:           true,
			NextRetryUnixSec: cooldownUnix,
			Message:          "Google Health 当前处于弱网退避冷却期，训练记录已安全加入本地离线队列，网络恢复后自动补传。",
		}
	}

	item.Attempts++
	item.LastAttemptUnixSec = nowUnix

	tok, err := s.ensureAccessToken(ctx, false)
	if err != nil {
		return s.handleOutboxPushError(item, err)
	}

	extID, err := s.client.CreateExercise(ctx, tok.AccessToken, item)
	if err != nil && IsUnauthorized(err) {
		refreshed, rErr := s.ensureAccessToken(ctx, true)
		if rErr != nil {
			return s.handleOutboxPushError(item, rErr)
		}
		extID, err = s.client.CreateExercise(ctx, refreshed.AccessToken, item)
	}
	if err != nil {
		return s.handleOutboxPushError(item, err)
	}

	s.recordSuccess()
	item.Status = OutboxStatusSynced
	item.ExternalDataPointID = extID
	item.LastError = ""
	item.NextRetryUnixSec = 0
	_, _ = s.store.UpsertOutboxItem(item)

	return WorkoutSyncResult{
		SessionID:           item.SessionID,
		Status:              OutboxStatusSynced,
		Synced:              true,
		Queued:              false,
		ExternalDataPointID: extID,
		Message:             "训练记录已成功同步至 Google Health。",
	}
}

func (s *Service) handleOutboxPushError(item OutboxItem, err error) WorkoutSyncResult {
	item.LastError = err.Error()

	if IsPermanentClientError(err) {
		item.Status = OutboxStatusFailedPermanent
		item.NextRetryUnixSec = 0
		_, _ = s.store.UpsertOutboxItem(item)
		return WorkoutSyncResult{
			SessionID: item.SessionID,
			Status:    OutboxStatusFailedPermanent,
			Synced:    false,
			Queued:    false,
			LastError: item.LastError,
			Message:   "Google Health 拒绝了该训练记录的数据格式（永久失败），请检查记录内容。",
		}
	}

	if IsUnauthorized(err) {
		s.mu.Lock()
		s.lastError = err.Error()
		s.mu.Unlock()
		item.Status = OutboxStatusPending
		item.NextRetryUnixSec = s.now().UTC().Add(time.Duration(s.cfg.RetryBaseSec) * time.Second).Unix()
		_, _ = s.store.UpsertOutboxItem(item)
		return WorkoutSyncResult{
			SessionID:        item.SessionID,
			Status:           OutboxStatusPending,
			Synced:           false,
			Queued:           true,
			LastError:        item.LastError,
			NextRetryUnixSec: item.NextRetryUnixSec,
			Message:          "Google Health 授权已失效，训练记录已保存在本地离线队列，重新授权后将自动补传。",
		}
	}

	if IsForbidden(err) {
		item.Status = OutboxStatusPending
		item.NextRetryUnixSec = s.now().UTC().Add(time.Duration(s.cfg.RetryBaseSec) * time.Second).Unix()
		_, _ = s.store.UpsertOutboxItem(item)
		return WorkoutSyncResult{
			SessionID:        item.SessionID,
			Status:           OutboxStatusPending,
			Synced:           false,
			Queued:           true,
			LastError:        item.LastError,
			NextRetryUnixSec: item.NextRetryUnixSec,
			Message:          "Google Health 未授予训练写入权限（HTTP 403），训练记录已保存在本地离线队列。",
		}
	}

	cooldownUntil := s.recordFailure(err)
	item.Status = OutboxStatusPending
	item.NextRetryUnixSec = cooldownUntil.Unix()
	_, _ = s.store.UpsertOutboxItem(item)

	return WorkoutSyncResult{
		SessionID:        item.SessionID,
		Status:           OutboxStatusPending,
		Synced:           false,
		Queued:           true,
		LastError:        item.LastError,
		NextRetryUnixSec: item.NextRetryUnixSec,
		Message:          "当前网络无法连接 Google Health，训练记录已安全保存在本地离线队列，网络恢复后将自动补传。",
	}
}

// StartBackgroundSync launches a non-blocking periodic sync loop that flushes pending outbox items
// and refreshes readiness when authorized and outside cooldown. It exits cleanly when ctx is cancelled.
func (s *Service) StartBackgroundSync(ctx context.Context) {
	if s.provider != model.GoogleHealthProviderGoogleV4 {
		return
	}
	s.mu.Lock()
	if s.bgStarted {
		s.mu.Unlock()
		return
	}
	s.bgStarted = true
	s.mu.Unlock()

	interval := time.Duration(s.cfg.PollIntervalSec) * time.Second
	if interval <= 0 {
		interval = 120 * time.Second
	}

	go func() {
		defer func() {
			s.mu.Lock()
			s.bgStarted = false
			s.mu.Unlock()
		}()

		ticker := time.NewTicker(interval)
		defer ticker.Stop()

		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				if ctx.Err() != nil {
					return
				}
				if s.client == nil || !s.client.Configured() || !s.store.Token().HasCredentials() {
					continue
				}
				if s.inCooldown(s.now().UTC()) {
					continue
				}
				_ = s.RetryOutbox(ctx, false)
				if !s.inCooldown(s.now().UTC()) {
					_ = s.SyncReadiness(ctx, false)
				}
			}
		}
	}()
}

// ComputeReadinessScore computes a deterministic 0..100 physiological readiness score,
// level ("high"|"moderate"|"low"), and concise Chinese training guidance.
func ComputeReadinessScore(rhr int, hrv float64, sleepMin int, latestHR int) (int, string, string) {
	var weightedSum float64
	var totalWeight float64

	if rhr > 0 {
		// Lower resting heart rate indicates better autonomic recovery.
		rhrScore := clampFloat(100.0-float64(rhr-48)*1.8, 15.0, 100.0)
		weightedSum += rhrScore * 30.0
		totalWeight += 30.0
	}
	if hrv > 0 {
		// Higher HRV RMSSD (ms) indicates stronger parasympathetic recovery.
		hrvScore := clampFloat(20.0+(hrv-20.0)*1.15, 15.0, 100.0)
		weightedSum += hrvScore * 35.0
		totalWeight += 35.0
	}
	if sleepMin > 0 {
		var sleepScore float64
		switch {
		case sleepMin >= 450 && sleepMin <= 540:
			sleepScore = 96.0
		case sleepMin > 540:
			sleepScore = 88.0
		default:
			// Scale smoothly from 180 min (15 pts) to 450 min (96 pts).
			sleepScore = clampFloat(15.0+float64(sleepMin-180)*(81.0/270.0), 15.0, 96.0)
		}
		weightedSum += sleepScore * 35.0
		totalWeight += 35.0
	}

	if totalWeight == 0 {
		if latestHR > 0 {
			score := int(math.Round(clampFloat(92.0-float64(latestHR-60)*0.8, 30.0, 90.0)))
			return score, readinessLevelFromScore(score), readinessGuidanceFromScore(score, rhr, hrv, sleepMin)
		}
		return 60, ReadinessLevelModerate, "暂无最新生理恢复指标，建议充分热身并依据首组杠铃速度动态调整负荷。"
	}

	scoreFloat := weightedSum / totalWeight
	if latestHR >= 110 {
		scoreFloat -= 8.0
	} else if latestHR >= 95 {
		scoreFloat -= 4.0
	}
	score := int(math.Round(clampFloat(scoreFloat, 0.0, 100.0)))
	level := readinessLevelFromScore(score)
	guidance := readinessGuidanceFromScore(score, rhr, hrv, sleepMin)
	return score, level, guidance
}

func readinessLevelFromScore(score int) string {
	switch {
	case score >= 75:
		return ReadinessLevelHigh
	case score >= 50:
		return ReadinessLevelModerate
	default:
		return ReadinessLevelLow
	}
}

func readinessGuidanceFromScore(score, rhr int, hrv float64, sleepMin int) string {
	switch readinessLevelFromScore(score) {
	case ReadinessLevelHigh:
		return fmt.Sprintf("恢复状态良好（就绪度 %d/100），可按计划执行高强度或爆发力 VBT 训练。", score)
	case ReadinessLevelModerate:
		if sleepMin > 0 && sleepMin < 390 {
			return fmt.Sprintf("恢复中等（就绪度 %d/100，睡眠偏短 %d 分钟），建议将速度流失阈值收紧至 15%%-20%% 并延长组间休息。", score, sleepMin)
		}
		return fmt.Sprintf("恢复中等（就绪度 %d/100），建议按常规负荷训练并密切关注杠铃速度衰减。", score)
	default:
		if rhr > 0 || hrv > 0 || sleepMin > 0 {
			return fmt.Sprintf("恢复偏低（就绪度 %d/100），建议下调训练负荷 10%%-15%%、减少有效组数或改为技术与主动恢复。", score)
		}
		return fmt.Sprintf("恢复偏低（就绪度 %d/100），建议降低训练强度并优先保证恢复。", score)
	}
}

func (s *Service) ensureAccessToken(ctx context.Context, forceRefresh bool) (OAuthToken, error) {
	s.refreshMu.Lock()
	defer s.refreshMu.Unlock()

	tok := s.store.Token()
	if !tok.HasCredentials() {
		return OAuthToken{}, &APIError{
			StatusCode: http.StatusUnauthorized,
			Code:       "not_authorized",
			Message:    "no oauth token available",
		}
	}

	if !forceRefresh && !tok.IsExpired(s.now().UTC(), tokenRefreshSkew) {
		return tok, nil
	}
	if strings.TrimSpace(tok.RefreshToken) == "" {
		return OAuthToken{}, &APIError{
			StatusCode: http.StatusUnauthorized,
			Code:       "refresh_token_missing",
			Message:    "access token expired and no refresh token is stored",
		}
	}

	refreshed, err := s.client.RefreshToken(ctx, tok.RefreshToken)
	if err != nil {
		// If Google rejects the refresh token permanently, clear stale access token.
		var apiErr *APIError
		if errors.As(err, &apiErr) && (apiErr.StatusCode == http.StatusBadRequest || apiErr.StatusCode == http.StatusUnauthorized) {
			if apiErr.Code == "invalid_grant" || apiErr.StatusCode == http.StatusUnauthorized {
				_ = s.store.ClearToken()
				return OAuthToken{}, &APIError{
					StatusCode: http.StatusUnauthorized,
					Code:       "invalid_grant",
					Message:    "refresh token revoked or expired",
				}
			}
		}
		return OAuthToken{}, err
	}
	if refreshed.Scope == "" {
		refreshed.Scope = tok.Scope
	}
	if err := s.store.SetToken(refreshed); err != nil {
		return OAuthToken{}, err
	}
	return refreshed, nil
}

func (s *Service) recordSuccess() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.reachable = true
	s.consecutiveFailures = 0
	s.cooldownUntil = time.Time{}
	s.lastError = ""
}

func (s *Service) recordFailure(err error) time.Time {
	now := s.now().UTC()
	s.mu.Lock()
	defer s.mu.Unlock()

	s.reachable = false
	s.consecutiveFailures++
	if err != nil {
		s.lastError = err.Error()
	}

	backoffSec := computeBackoffSeconds(s.cfg.RetryBaseSec, s.cfg.RetryMaxSec, s.consecutiveFailures)
	s.cooldownUntil = now.Add(time.Duration(backoffSec) * time.Second)
	return s.cooldownUntil
}

func computeBackoffSeconds(baseSec, maxSec, failures int) int {
	if baseSec <= 0 {
		baseSec = 30
	}
	if maxSec < baseSec {
		maxSec = baseSec
	}
	if failures <= 1 {
		return baseSec
	}
	shift := failures - 1
	if shift > 16 {
		shift = 16
	}
	delay := baseSec << shift
	if delay <= 0 || delay > maxSec {
		return maxSec
	}
	return delay
}

func (s *Service) inCooldown(now time.Time) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return !s.cooldownUntil.IsZero() && now.Before(s.cooldownUntil)
}

func (s *Service) cooldownUntilUnix() int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.cooldownUntil.IsZero() {
		return 0
	}
	return s.cooldownUntil.Unix()
}

func (s *Service) computeNetworkState(configured, authorized, inCooldown, reachable bool) NetworkState {
	switch s.provider {
	case model.GoogleHealthProviderOff:
		return NetworkStateOff
	case model.GoogleHealthProviderMock:
		return NetworkStateMock
	default:
		if !configured {
			return NetworkStateUnconfigured
		}
		if !authorized {
			return NetworkStateAuthRequired
		}
		if inCooldown {
			return NetworkStateDegradedUnreachable
		}
		if reachable {
			return NetworkStateOnline
		}
		return NetworkStateOnline
	}
}

func (s *Service) decorateReadiness(
	cached ReadinessSnapshot,
	netState NetworkState,
	reachable bool,
	grantedScopes []string,
	nowUnix int64,
) ReadinessSnapshot {
	snap := cached.Clone()
	snap.Provider = string(s.provider)
	snap.NetworkState = netState
	snap.Reachable = reachable
	if len(grantedScopes) > 0 {
		snap.GrantedScopes = append([]string(nil), grantedScopes...)
	}

	if snap.SyncedAtUnixSec > 0 {
		age := nowUnix - snap.SyncedAtUnixSec
		if age < 0 {
			age = 0
		}
		snap.AgeSec = age
		snap.IsStale = age > defaultReadinessStaleSec || netState == NetworkStateDegradedUnreachable
	} else {
		snap.AgeSec = 0
		snap.IsStale = true
	}

	if snap.ReadinessLevel == "" {
		score, level, guidance := ComputeReadinessScore(snap.RestingHRBPM, snap.HRVRMSSDMS, snap.SleepDurationMin, snap.LatestHRBPM)
		snap.ReadinessScore = score
		snap.ReadinessLevel = level
		snap.Guidance = guidance
	}
	return snap
}

func (s *Service) emitHRSample(ctx context.Context, sessionID string, bpm int, tsUnix int64, source string) {
	if bpm <= 0 {
		return
	}
	if tsUnix <= 0 {
		tsUnix = s.now().UTC().Unix()
	}
	key := fmt.Sprintf("%s:%d:%d:%s", sessionID, bpm, tsUnix, source)

	s.mu.Lock()
	cb := s.OnHRSample
	if cb == nil || s.lastEmittedHRKey == key {
		s.mu.Unlock()
		return
	}
	s.lastEmittedHRKey = key
	s.mu.Unlock()

	cb(ctx, model.HRSample{
		SessionID:         sessionID,
		BPM:               bpm,
		Source:            source,
		RecordedAtUnixSec: tsUnix,
	})
}

func buildOutboxItem(report *model.SessionReport, now time.Time) OutboxItem {
	var totalReps int
	var totalVolumeKg float64
	var primaryExercise model.ExerciseType

	for i, set := range report.Sets {
		if i == 0 && set.Exercise != "" {
			primaryExercise = set.Exercise
		}
		reps := set.EffectiveReps
		if reps <= 0 {
			reps = len(set.Reps)
		}
		totalReps += reps
		totalVolumeKg += set.LoadKg * float64(reps)
	}
	if primaryExercise == "" {
		primaryExercise = model.ExerciseCustom
	}

	startTime, endTime := resolveSessionInterval(report.StartedAtNS, report.EndedAtNS, now)

	notes := fmt.Sprintf(
		"Mini-VBT %s: %d sets, %d reps, %.1f kg total volume",
		primaryExercise, len(report.Sets), totalReps, totalVolumeKg,
	)
	if adv := strings.TrimSpace(report.RecoveryAdvice); adv != "" {
		notes += " | " + adv
	}

	return OutboxItem{
		SessionID:        strings.TrimSpace(report.SessionID),
		Status:           OutboxStatusPending,
		CreatedAtUnixSec: now.Unix(),
		ExerciseType:     primaryExercise,
		StartTimeRFC3339: startTime.UTC().Format(time.RFC3339),
		EndTimeRFC3339:   endTime.UTC().Format(time.RFC3339),
		TotalSets:        len(report.Sets),
		TotalReps:        totalReps,
		TotalVolumeKg:    math.Round(totalVolumeKg*10) / 10,
		Notes:            notes,
	}
}

func resolveSessionInterval(startedAtNS, endedAtNS int64, now time.Time) (time.Time, time.Time) {
	if startedAtNS >= unixEpochNSThreshold && endedAtNS >= startedAtNS {
		start := time.Unix(0, startedAtNS).UTC()
		end := time.Unix(0, endedAtNS).UTC()
		if !end.After(start) {
			end = start.Add(time.Minute)
		}
		return start, end
	}

	end := now.UTC()
	var dur time.Duration
	if startedAtNS > 0 && endedAtNS > startedAtNS {
		dur = time.Duration(endedAtNS - startedAtNS)
	}
	if dur < time.Minute {
		dur = time.Minute
	}
	if dur > 6*time.Hour {
		dur = 6 * time.Hour
	}
	return end.Add(-dur), end
}

func generateOAuthState() (string, error) {
	buf := make([]byte, 16)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return hex.EncodeToString(buf), nil
}

func clampFloat(v, minVal, maxVal float64) float64 {
	if v < minVal {
		return minVal
	}
	if v > maxVal {
		return maxVal
	}
	return v
}

func appendUniqueString(slice []string, item string) []string {
	for _, existing := range slice {
		if existing == item {
			return slice
		}
	}
	return append(slice, item)
}
