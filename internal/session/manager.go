package session

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/kinematics"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/storage"
	"github.com/ekreke/mini-vbt/internal/vision"
)

var (
	// ErrNoActiveSession indicates an operation requires an active session.
	ErrNoActiveSession = errors.New("session: no active session")
	// ErrSessionAlreadyActive indicates StartSession was called while a session is already active.
	ErrSessionAlreadyActive = errors.New("session: a training session is already active")
	// ErrSessionMismatch indicates StartSet requested a different session ID while another session is active.
	ErrSessionMismatch = errors.New("session: requested session id does not match active session")
	// ErrSessionBusy indicates a concurrent lifecycle transition (starting, stopping, or ending) is in progress.
	ErrSessionBusy = errors.New("session: lifecycle transition already in progress")
	// ErrSetAlreadyActive indicates an operation cannot proceed while a training set is running.
	ErrSetAlreadyActive = errors.New("session: a training set is already active")
	// ErrSetStopping indicates StopSet was called while the active set is already being persisted.
	ErrSetStopping = errors.New("session: training set is currently stopping")
	// ErrNoActiveSet indicates StopSet was called when no set is running.
	ErrNoActiveSet = errors.New("session: no active training set")
)

const defaultROMSaveIntervalNS = int64(250 * time.Millisecond)

type sessionState uint8

const (
	stateIdle sessionState = iota
	stateSessionStarting
	stateSessionActive
	stateSetActive
	stateSetStopping
	stateSessionEnding
)

// ManagerOption configures optional Manager dependencies (clocks, persistence throttling, advisor/reporter).
type ManagerOption func(*Manager)

// WithClock injects a monotonic Clock (defaults to clock.NewMonotonicClock()).
func WithClock(clk clock.Clock) ManagerOption {
	return func(m *Manager) {
		if clk != nil {
			m.clk = clk
		}
	}
}

// WithWallClock injects a wall-clock time source for deterministic cross-week history tests.
func WithWallClock(fn func() time.Time) ManagerOption {
	return func(m *Manager) {
		if fn != nil {
			m.wallNow = fn
		}
	}
}

// WithROMSaveInterval sets the minimum monotonic interval between persisted rom_records rows.
func WithROMSaveInterval(d time.Duration) ManagerOption {
	return func(m *Manager) {
		if d > 0 {
			m.romSaveIntervalNS = d.Nanoseconds()
		}
	}
}

// WithRecoveryAdvisor injects a custom RecoveryAdvisor.
func WithRecoveryAdvisor(adv *RecoveryAdvisor) ManagerOption {
	return func(m *Manager) {
		if adv != nil {
			m.advisor = adv
		}
	}
}

// WithReporter injects a custom Reporter.
func WithReporter(rep *Reporter) ManagerOption {
	return func(m *Manager) {
		if rep != nil {
			m.reporter = rep
		}
	}
}

// Manager orchestrates live VBT/ROM training sessions, VL% stop alerts, SQLite persistence,
// inter-set recovery recommendations, and cross-period session reports.
type Manager struct {
	mu      sync.RWMutex
	store   storage.Store
	clk     clock.Clock
	wallNow func() time.Time

	advisor  *RecoveryAdvisor
	reporter *Reporter

	state            sessionState
	sessionID        string
	sessionStartNS   int64
	sessionStartUnix int64

	pendingCfg   model.TrainingSetConfig
	activeSetCfg model.TrainingSetConfig
	vbtEngine    *kinematics.VBTEngine
	setIndex     int
	setStartNS   int64
	setStartU    int64
	completed    int
	lastSet      *model.SetSummary
	lastSetEndN  int64

	latestTelemetry   model.LiveTelemetry
	latestROM         *model.ROMMeasurement
	lastROMSaveNS     int64
	hasROMSave        bool
	romSaveInFlight   bool
	romSaveIntervalNS int64
	latestHRBPM       int

	inflightWrites int
	writeDrainCh   chan struct{}
}

// NewManager constructs a session Manager backed by store.
func NewManager(store storage.Store, opts ...ManagerOption) (*Manager, error) {
	if store == nil {
		return nil, errors.New("session: store must not be nil")
	}
	cfg := model.DefaultTrainingSetConfig()
	m := &Manager{
		store:             store,
		clk:               clock.NewMonotonicClock(),
		wallNow:           time.Now,
		state:             stateIdle,
		pendingCfg:        cfg,
		vbtEngine:         kinematics.NewVBTEngine(cfg, kinematics.DefaultVBTEngineConfig()),
		romSaveIntervalNS: defaultROMSaveIntervalNS,
		latestTelemetry: model.LiveTelemetry{
			Phase: model.PhaseIdle,
		},
	}
	for _, opt := range opts {
		opt(m)
	}
	if m.advisor == nil {
		m.advisor = NewRecoveryAdvisor(DefaultRecoveryConfig(), store, nil, nil)
	}
	if m.reporter == nil {
		m.reporter = NewReporter(DefaultReporterConfig(), store, nil)
	}
	return m, nil
}

// StartSession opens a new training session and persists its header row in SQLite.
// It rejects overwriting an already active session or running training set.
func (m *Manager) StartSession(ctx context.Context, sessionID string) (string, error) {
	m.mu.Lock()
	switch m.state {
	case stateIdle:
		m.state = stateSessionStarting
	case stateSetActive, stateSetStopping:
		m.mu.Unlock()
		return "", ErrSetAlreadyActive
	case stateSessionActive:
		m.mu.Unlock()
		return "", ErrSessionAlreadyActive
	default:
		m.mu.Unlock()
		return "", ErrSessionBusy
	}
	m.mu.Unlock()

	nowNS := m.clk.NowNS()
	nowUnix := m.wallNow().UTC().Unix()
	if sessionID == "" {
		sessionID = fmt.Sprintf("sess-%d-%d", nowUnix, nowNS)
	}

	if err := m.store.CreateSession(ctx, storage.SessionRecord{
		SessionID:        sessionID,
		StartedAtNS:      nowNS,
		StartedAtUnixSec: nowUnix,
	}); err != nil {
		m.mu.Lock()
		if m.state == stateSessionStarting {
			m.state = stateIdle
		}
		m.mu.Unlock()
		return "", err
	}

	m.mu.Lock()
	m.initSessionStateLocked(sessionID, nowNS, nowUnix)
	m.state = stateSessionActive
	m.mu.Unlock()

	return sessionID, nil
}

// SetConfig validates and stores the pending configuration for subsequent training sets.
// While a set is active or stopping, activeSetCfg and the running VBTEngine remain immutable.
func (m *Manager) SetConfig(cfg model.TrainingSetConfig) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	m.mu.Lock()
	m.pendingCfg = cfg
	if m.state != stateSetActive && m.state != stateSetStopping && m.state != stateSessionEnding {
		m.vbtEngine.Reset(cfg)
	}
	m.mu.Unlock()
	return nil
}

// Config returns the pending TrainingSetConfig used for the next training set.
func (m *Manager) Config() model.TrainingSetConfig {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.pendingCfg
}

// ActiveSetConfig returns the immutable config snapshot bound to the currently active or stopping set.
func (m *Manager) ActiveSetConfig() (model.TrainingSetConfig, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.state == stateSetActive || m.state == stateSetStopping {
		return m.activeSetCfg, true
	}
	return model.TrainingSetConfig{}, false
}

// StartSet begins recording a new training set, auto-creating a session when idle.
func (m *Manager) StartSet(ctx context.Context, sessionID string, cfg *model.TrainingSetConfig) (string, int, int64, error) {
	if cfg != nil {
		if err := cfg.Validate(); err != nil {
			return "", 0, 0, err
		}
	}

	m.mu.Lock()
	switch m.state {
	case stateIdle:
		m.state = stateSessionStarting
		m.mu.Unlock()

		sessStartNS := m.clk.NowNS()
		sessStartUnix := m.wallNow().UTC().Unix()
		newSessionID := sessionID
		if newSessionID == "" {
			newSessionID = fmt.Sprintf("sess-%d-%d", sessStartUnix, sessStartNS)
		}
		if err := m.store.CreateSession(ctx, storage.SessionRecord{
			SessionID:        newSessionID,
			StartedAtNS:      sessStartNS,
			StartedAtUnixSec: sessStartUnix,
		}); err != nil {
			m.mu.Lock()
			if m.state == stateSessionStarting {
				m.state = stateIdle
			}
			m.mu.Unlock()
			return "", 0, 0, err
		}

		setStartNS := m.clk.NowNS()
		setStartUnix := m.wallNow().UTC().Unix()
		m.mu.Lock()
		defer m.mu.Unlock()
		m.initSessionStateLocked(newSessionID, sessStartNS, sessStartUnix)
		return m.activateSetLocked(cfg, setStartNS, setStartUnix)

	case stateSessionActive:
		if sessionID != "" && sessionID != m.sessionID {
			m.mu.Unlock()
			return "", 0, 0, ErrSessionMismatch
		}
		setStartNS := m.clk.NowNS()
		setStartUnix := m.wallNow().UTC().Unix()
		defer m.mu.Unlock()
		return m.activateSetLocked(cfg, setStartNS, setStartUnix)

	case stateSetActive:
		m.mu.Unlock()
		return "", 0, 0, ErrSetAlreadyActive
	case stateSetStopping:
		m.mu.Unlock()
		return "", 0, 0, ErrSetStopping
	default:
		m.mu.Unlock()
		return "", 0, 0, ErrSessionBusy
	}
}

// ProcessTrackSample feeds one barbell TrackSample into the active VBTEngine and updates LiveTelemetry,
// including real-time VL% stop recommendations.
func (m *Manager) ProcessTrackSample(sample vision.TrackSample, cameraFPS float64) (*model.RepMetrics, model.LiveTelemetry) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.state != stateSetActive {
		m.latestTelemetry.CameraFPS = cameraFPS
		m.latestTelemetry.TimestampNS = sample.TimestampNS
		return nil, cloneTelemetry(m.latestTelemetry)
	}

	rep, st := m.vbtEngine.Update(sample)
	m.latestTelemetry = model.LiveTelemetry{
		SessionID:             m.sessionID,
		SetIndex:              m.setIndex,
		SetActive:             true,
		Phase:                 st.Phase,
		CompletedReps:         st.CompletedReps,
		InstantVelocityMPS:    st.InstantVelocityMPS,
		LatestMeanVelocityMPS: st.LatestMeanVelocityMPS,
		VelocityLossPct:       st.VelocityLossPct,
		StopRecommended:       st.StopRecommended,
		BarbellPosition:       st.BarbellPosition,
		LatestROM:             cloneROM(m.latestROM),
		CameraFPS:             cameraFPS,
		TimestampNS:           st.TimestampNS,
	}
	return rep, cloneTelemetry(m.latestTelemetry)
}

// ProcessROM updates live ROM telemetry and throttles persistence into rom_records
// while preserving per-metric validity flags.
func (m *Manager) ProcessROM(ctx context.Context, romRes kinematics.ROMResult) error {
	validMask := romRes.Valid.Mask()
	if validMask == 0 {
		validMask = romRes.Measurement.ValidMask
	}
	if validMask == 0 {
		return nil
	}

	rom := romRes.Measurement
	rom.ValidMask = validMask

	m.mu.Lock()
	sessionID := m.sessionID
	canPersistState := m.state == stateSessionActive || m.state == stateSetActive
	enableROM := m.pendingCfg.EnableROM
	if m.state == stateSetActive {
		enableROM = m.activeSetCfg.EnableROM
	}
	romCopy := rom
	m.latestROM = &romCopy
	m.latestTelemetry.LatestROM = cloneROM(m.latestROM)

	shouldPersist := canPersistState && sessionID != "" && enableROM && !m.romSaveInFlight &&
		(!m.hasROMSave || rom.TimestampNS-m.lastROMSaveNS >= m.romSaveIntervalNS)
	if shouldPersist {
		m.romSaveInFlight = true
		m.inflightWrites++
	}
	m.mu.Unlock()

	if shouldPersist {
		saveErr := m.store.SaveROMRecord(ctx, sessionID, m.wallNow().UTC().Unix(), rom)
		m.mu.Lock()
		m.romSaveInFlight = false
		if saveErr == nil && m.sessionID == sessionID {
			m.hasROMSave = true
			m.lastROMSaveNS = rom.TimestampNS
		}
		m.inflightWrites--
		if m.inflightWrites == 0 && m.writeDrainCh != nil {
			close(m.writeDrainCh)
			m.writeDrainCh = nil
		}
		m.mu.Unlock()
		return saveErr
	}
	return nil
}

// RecordHRSample persists a heart-rate sample (e.g. from Fitbit Air) and caches the latest BPM.
func (m *Manager) RecordHRSample(ctx context.Context, bpm int, source string) error {
	if bpm <= 0 {
		return fmt.Errorf("session: bpm must be > 0, got %d", bpm)
	}
	m.mu.Lock()
	state := m.state
	sessionID := m.sessionID
	switch state {
	case stateIdle:
		m.mu.Unlock()
		return ErrNoActiveSession
	case stateSessionActive, stateSetActive:
		m.inflightWrites++
		m.mu.Unlock()
	default:
		m.mu.Unlock()
		return ErrSessionBusy
	}
	defer m.finishInflightWrite()

	sample := model.HRSample{
		SessionID:         sessionID,
		BPM:               bpm,
		Source:            source,
		TimestampNS:       m.clk.NowNS(),
		RecordedAtUnixSec: m.wallNow().UTC().Unix(),
	}
	if err := m.store.SaveHRSample(ctx, sample); err != nil {
		return err
	}

	m.mu.Lock()
	if m.sessionID == sessionID && (m.state == stateSessionActive || m.state == stateSetActive) {
		m.latestHRBPM = bpm
	}
	m.mu.Unlock()
	return nil
}

// StopSet flushes any finalized lockout repetition, summarizes the set using its immutable
// start-time config snapshot, and persists it atomically.
func (m *Manager) StopSet(ctx context.Context) (*model.SetSummary, error) {
	nowNS := m.clk.NowNS()
	nowUnix := m.wallNow().UTC().Unix()

	m.mu.Lock()
	switch m.state {
	case stateSetActive:
		m.state = stateSetStopping
	case stateSetStopping:
		m.mu.Unlock()
		return nil, ErrSetStopping
	case stateSessionEnding:
		m.mu.Unlock()
		return nil, ErrSessionBusy
	default:
		m.mu.Unlock()
		return nil, ErrNoActiveSet
	}

	m.vbtEngine.Flush()
	reps := m.vbtEngine.Reps()
	summary := summarizeSet(m.setIndex, m.activeSetCfg, reps, m.setStartNS, nowNS)
	sessionID := m.sessionID
	setStartUnix := m.setStartU
	m.mu.Unlock()

	// Persist atomically before advancing completion state; restore retryable state on error.
	if err := m.store.SaveSet(ctx, sessionID, setStartUnix, nowUnix, summary); err != nil {
		m.mu.Lock()
		if m.state == stateSetStopping {
			m.state = stateSetActive
		}
		m.mu.Unlock()
		return nil, err
	}

	m.mu.Lock()
	m.applyCompletedSetLocked(summary, nowNS)
	m.state = stateSessionActive
	m.mu.Unlock()

	return &summary, nil
}

// LiveStatus returns a thread-safe snapshot of the current LiveTelemetry.
func (m *Manager) LiveStatus() model.LiveTelemetry {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return cloneTelemetry(m.latestTelemetry)
}

// GetRecoveryAdvice computes inter-set recovery readiness using the last completed set,
// elapsed rest duration, and optional heart-rate reading (explicit or stored Fitbit Air samples).
func (m *Manager) GetRecoveryAdvice(ctx context.Context, currentHRBPM int) (*model.RecoveryAdvice, error) {
	m.mu.RLock()
	in := m.buildRecoveryInputLocked(currentHRBPM)
	m.mu.RUnlock()
	return m.advisor.Advise(ctx, in)
}

// ExportSessionReport generates the structured and optional Markdown report for sessionID
// (defaulting to the active session when sessionID is empty).
func (m *Manager) ExportSessionReport(ctx context.Context, sessionID string, includeMarkdown bool) (*model.SessionReport, error) {
	if sessionID == "" {
		m.mu.RLock()
		sessionID = m.sessionID
		m.mu.RUnlock()
	}
	if sessionID == "" {
		return nil, ErrNoActiveSession
	}
	return m.reporter.Generate(ctx, sessionID, includeMarkdown)
}

// QueryHistory retrieves historical training sets matching filter.
func (m *Manager) QueryHistory(ctx context.Context, filter storage.HistoryFilter) ([]model.SetSummary, error) {
	return m.store.QueryHistorySets(ctx, filter)
}

// EndSession finishes any active set, persists final recovery/report summaries, clears runtime
// session state back to idle, and returns the SessionReport.
func (m *Manager) EndSession(ctx context.Context) (*model.SessionReport, error) {
	setEndNS := m.clk.NowNS()
	setEndUnix := m.wallNow().UTC().Unix()

	var (
		sessionID    string
		needSaveSet  bool
		setSummary   model.SetSummary
		setStartUnix int64
	)

	m.mu.Lock()
	switch m.state {
	case stateIdle:
		m.mu.Unlock()
		return nil, ErrNoActiveSession
	case stateSessionActive:
		m.state = stateSessionEnding
		sessionID = m.sessionID
	case stateSetActive:
		m.state = stateSessionEnding
		needSaveSet = true
		sessionID = m.sessionID
		setStartUnix = m.setStartU
		m.vbtEngine.Flush()
		reps := m.vbtEngine.Reps()
		setSummary = summarizeSet(m.setIndex, m.activeSetCfg, reps, m.setStartNS, setEndNS)
	default:
		m.mu.Unlock()
		return nil, ErrSessionBusy
	}
	m.mu.Unlock()

	if needSaveSet {
		if err := m.store.SaveSet(ctx, sessionID, setStartUnix, setEndUnix, setSummary); err != nil {
			m.mu.Lock()
			if m.state == stateSessionEnding {
				m.state = stateSetActive
			}
			m.mu.Unlock()
			return nil, err
		}
		m.mu.Lock()
		m.applyCompletedSetLocked(setSummary, setEndNS)
		m.mu.Unlock()
	}

	// Drain all accepted in-flight ROM/HR writes before computing final recovery advice and report.
	if err := m.waitInflightWrites(ctx); err != nil {
		m.mu.Lock()
		if m.state == stateSessionEnding {
			m.state = stateSessionActive
		}
		m.mu.Unlock()
		return nil, err
	}

	m.mu.RLock()
	recInput := m.buildRecoveryInputLocked(0)
	m.mu.RUnlock()

	advice, err := m.advisor.Advise(ctx, recInput)
	adviceText := ""
	if err == nil && advice != nil {
		adviceText = advice.AdviceText
	}

	nowNS := m.clk.NowNS()
	nowUnix := m.wallNow().UTC().Unix()
	// Build the complete report before committing session closure in a single DB write so any
	// report generation or DB failure leaves both SQLite and in-memory state cleanly active.
	report, err := m.reporter.generateWithOverrides(ctx, sessionID, true, reportOverrides{
		hasEndedAt:        true,
		endedAtNS:         nowNS,
		hasRecoveryAdvice: true,
		recoveryAdvice:    adviceText,
	})
	if err != nil {
		m.mu.Lock()
		if m.state == stateSessionEnding {
			m.state = stateSessionActive
		}
		m.mu.Unlock()
		return nil, err
	}
	if err := m.store.EndSession(ctx, sessionID, nowNS, nowUnix, adviceText, report.MarkdownSummary); err != nil {
		m.mu.Lock()
		if m.state == stateSessionEnding {
			m.state = stateSessionActive
		}
		m.mu.Unlock()
		return nil, err
	}

	m.mu.Lock()
	m.resetSessionStateLocked()
	m.mu.Unlock()
	return report, nil
}

func (m *Manager) finishInflightWrite() {
	m.mu.Lock()
	m.inflightWrites--
	if m.inflightWrites == 0 && m.writeDrainCh != nil {
		close(m.writeDrainCh)
		m.writeDrainCh = nil
	}
	m.mu.Unlock()
}

func (m *Manager) waitInflightWrites(ctx context.Context) error {
	for {
		m.mu.Lock()
		if m.inflightWrites == 0 {
			m.mu.Unlock()
			return nil
		}
		if m.writeDrainCh == nil {
			m.writeDrainCh = make(chan struct{})
		}
		ch := m.writeDrainCh
		m.mu.Unlock()

		select {
		case <-ch:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (m *Manager) initSessionStateLocked(sessionID string, nowNS, nowUnix int64) {
	m.sessionID = sessionID
	m.sessionStartNS = nowNS
	m.sessionStartUnix = nowUnix
	m.activeSetCfg = model.TrainingSetConfig{}
	m.setIndex = 0
	m.setStartNS = 0
	m.setStartU = 0
	m.completed = 0
	m.lastSet = nil
	m.lastSetEndN = 0
	m.latestROM = nil
	m.lastROMSaveNS = 0
	m.hasROMSave = false
	m.romSaveInFlight = false
	m.latestHRBPM = 0
	m.latestTelemetry = model.LiveTelemetry{
		SessionID:   sessionID,
		Phase:       model.PhaseIdle,
		TimestampNS: nowNS,
	}
}

func (m *Manager) resetSessionStateLocked() {
	m.state = stateIdle
	m.sessionID = ""
	m.sessionStartNS = 0
	m.sessionStartUnix = 0
	m.activeSetCfg = model.TrainingSetConfig{}
	m.setIndex = 0
	m.setStartNS = 0
	m.setStartU = 0
	m.completed = 0
	m.lastSet = nil
	m.lastSetEndN = 0
	m.latestROM = nil
	m.lastROMSaveNS = 0
	m.hasROMSave = false
	m.romSaveInFlight = false
	m.latestHRBPM = 0
	m.vbtEngine.Reset(m.pendingCfg)
	m.latestTelemetry = model.LiveTelemetry{
		Phase: model.PhaseIdle,
	}
}

func (m *Manager) activateSetLocked(cfg *model.TrainingSetConfig, nowNS, nowUnix int64) (string, int, int64, error) {
	nextCfg := m.pendingCfg
	if cfg != nil {
		nextCfg = *cfg
		m.pendingCfg = nextCfg
	}
	m.activeSetCfg = nextCfg
	m.vbtEngine.Reset(nextCfg)
	m.setIndex++
	m.state = stateSetActive
	m.setStartNS = nowNS
	m.setStartU = nowUnix
	m.latestTelemetry = model.LiveTelemetry{
		SessionID:   m.sessionID,
		SetIndex:    m.setIndex,
		SetActive:   true,
		Phase:       model.PhaseIdle,
		LatestROM:   cloneROM(m.latestROM),
		TimestampNS: nowNS,
	}
	return m.sessionID, m.setIndex, nowNS, nil
}

func (m *Manager) applyCompletedSetLocked(summary model.SetSummary, nowNS int64) {
	m.completed++
	summaryCopy := summary
	m.lastSet = &summaryCopy
	m.lastSetEndN = nowNS
	m.activeSetCfg = model.TrainingSetConfig{}
	m.latestTelemetry.SetActive = false
	m.latestTelemetry.Phase = model.PhaseIdle
	m.latestTelemetry.CompletedReps = summary.EffectiveReps
	m.latestTelemetry.LatestMeanVelocityMPS = summary.MeanVelocityMPS
	m.latestTelemetry.VelocityLossPct = summary.VelocityLossPct
	m.latestTelemetry.TimestampNS = nowNS
}

func (m *Manager) buildRecoveryInputLocked(currentHRBPM int) RecoveryInput {
	var lastSetCopy *model.SetSummary
	if m.lastSet != nil {
		cp := *m.lastSet
		lastSetCopy = &cp
	}
	nowNS := m.clk.NowNS()
	nowUnix := m.wallNow().UTC().Unix()
	elapsedSec := 0
	if m.lastSet != nil {
		if d := nowNS - m.lastSetEndN; d > 0 {
			elapsedSec = int(d / int64(time.Second))
		}
	}
	return RecoveryInput{
		SessionID:      m.sessionID,
		LastSet:        lastSetCopy,
		CompletedSets:  m.completed,
		ElapsedRestSec: elapsedSec,
		CurrentHRBPM:   currentHRBPM,
		NowNS:          nowNS,
		NowUnixSec:     nowUnix,
	}
}

func summarizeSet(setIndex int, cfg model.TrainingSetConfig, reps []model.RepMetrics, startedAtNS, endedAtNS int64) model.SetSummary {
	customName := ""
	if cfg.Exercise == model.ExerciseCustom {
		customName = strings.TrimSpace(cfg.CustomExerciseName)
	}
	summary := model.SetSummary{
		SetIndex:           setIndex,
		Exercise:           cfg.Exercise,
		CustomExerciseName: customName,
		LoadKg:             cfg.LoadKg,
		EffectiveReps:      len(reps),
		Reps:               reps,
		StartedAtNS:        startedAtNS,
		EndedAtNS:          endedAtNS,
	}
	if len(reps) == 0 {
		return summary
	}

	mvSum := 0.0
	peakV := 0.0
	maxVL := 0.0
	for _, r := range reps {
		mvSum += r.MeanVelocityMPS
		if r.PeakVelocityMPS > peakV {
			peakV = r.PeakVelocityMPS
		}
		if r.VelocityLossPct > maxVL {
			maxVL = r.VelocityLossPct
		}
	}
	summary.MeanVelocityMPS = mvSum / float64(len(reps))
	summary.PeakVelocityMPS = peakV
	summary.VelocityLossPct = maxVL
	// VLTargetMet is true when at least one valid rep was completed and velocity loss stayed within threshold.
	summary.VLTargetMet = maxVL <= cfg.VelocityLossThresholdPct
	return summary
}

func cloneROM(r *model.ROMMeasurement) *model.ROMMeasurement {
	if r == nil {
		return nil
	}
	cp := *r
	return &cp
}

func cloneTelemetry(t model.LiveTelemetry) model.LiveTelemetry {
	t.LatestROM = cloneROM(t.LatestROM)
	return t
}
