package kinematics

import (
	"math"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

// VBTEngineConfig configures repetition phase segmentation, sticking-point tolerance,
// bounded active buffers, and trajectory downsampling.
type VBTEngineConfig struct {
	// StartVelocityMPS is the vertical speed threshold (m/s) required to enter an active movement phase.
	StartVelocityMPS float64
	// StopVelocityMPS is the vertical speed deadband (m/s) entering candidate lockout / sticking-point watch.
	StopVelocityMPS float64
	// MinROMMeters is the minimum concentric vertical displacement (m) required to accept a valid rep.
	MinROMMeters float64
	// MinConcentricDurationNS is the minimum concentric duration to reject impulse noise.
	MinConcentricDurationNS int64
	// MaxBarPathPoints caps the number of Vec3 points retained per completed rep to respect memory budgets.
	MaxBarPathPoints int

	// LockoutReturnRatio distinguishes sticking zone vs lockout zone for eccentric-first exercises
	// (conROM / eccDrop >= LockoutReturnRatio enters the lockout zone).
	LockoutReturnRatio float64
	// LockoutConfirmNS is the dwell time required at low speed in the lockout zone to confirm completion.
	LockoutConfirmNS int64
	// ConcentricFirstConfirmNS is the low-speed dwell time for concentric-first exercises (e.g. deadlift).
	ConcentricFirstConfirmNS int64
	// StickingPointTimeoutNS is the maximum continuous low-speed grind tolerated in the sticking zone.
	StickingPointTimeoutNS int64
	// ReversalDropM is the downward drop from concentric peak Z that immediately confirms phase reversal.
	ReversalDropM float64

	// EccentricIdleTimeoutNS resets a stale eccentric phase that stalls without reaching valid depth.
	EccentricIdleTimeoutNS int64
	// MaxPhaseDurationNS caps any single active phase to avoid unbounded hangs.
	MaxPhaseDurationNS int64
	// MaxActiveSamples bounds in-flight sample buffers to protect the 45 MB board RAM ceiling.
	MaxActiveSamples int
}

// DefaultVBTEngineConfig returns tuned defaults suitable for squat, bench press, overhead press, and deadlift.
func DefaultVBTEngineConfig() VBTEngineConfig {
	return VBTEngineConfig{
		StartVelocityMPS:         0.08,
		StopVelocityMPS:          0.04,
		MinROMMeters:             0.15,
		MinConcentricDurationNS:  int64(150 * time.Millisecond),
		MaxBarPathPoints:         60,
		LockoutReturnRatio:       0.80,
		LockoutConfirmNS:         int64(350 * time.Millisecond),
		ConcentricFirstConfirmNS: int64(600 * time.Millisecond),
		StickingPointTimeoutNS:   int64(4000 * time.Millisecond),
		ReversalDropM:            0.06,
		EccentricIdleTimeoutNS:   int64(3000 * time.Millisecond),
		MaxPhaseDurationNS:       int64(12000 * time.Millisecond),
		MaxActiveSamples:         1800,
	}
}

// VBTState is a real-time kinematic snapshot emitted on each processed tracking sample.
type VBTState struct {
	Phase                 model.RepPhase
	CompletedReps         int
	InstantVelocityMPS    float64
	LatestMeanVelocityMPS float64
	BestMeanVelocityMPS   float64
	VelocityLossPct       float64
	StopRecommended       bool
	BarbellPosition       model.Vec3
	TimestampNS           int64
}

type kinSample struct {
	tsNS int64
	pos  model.Vec3
	velZ float64
	accZ float64
}

const (
	freshStartMinLowSpeedFrames = 2
	freshStartMinDwellNS        = int64(60 * time.Millisecond)
)

// VBTEngine segments barbell tracking streams into repetitions and computes MV, PV, dynamic power,
// downsampled bar path, and intra-set velocity loss percentage (VL%).
type VBTEngine struct {
	setCfg          model.TrainingSetConfig
	cfg             VBTEngineConfig
	concentricFirst bool

	phase         model.RepPhase
	reps          []model.RepMetrics
	bestMeanVel   float64
	latestMeanVel float64
	latestVLPct   float64
	stopRec       bool

	// Commit guard and fresh-start gating state for target verification and retroactive replay.
	commitHold                bool
	pendingRep                *model.RepMetrics
	lastCommittedEndNS        int64
	awaitFreshStart           bool
	freshStartLowSpeedFrames  int
	hasFreshStartLowSpeed     bool
	freshStartLowSpeedSinceNS int64

	// Active repetition buffers (strictly bounded by cfg.MaxActiveSamples).
	repPath    []model.Vec3
	eccSamples []kinSample
	conSamples []kinSample

	// Phase anchor tracking to align exact turnaround points despite deadband thresholds.
	idleHistory []kinSample

	hasEccStart        bool
	eccStartNS         int64
	eccDropM           float64
	eccMinIdx          int
	hasEccLowSpeed     bool
	eccLowSpeedSinceNS int64
	hasEccPosVel       bool
	eccPosVelSinceNS   int64

	conStartNS         int64
	conPeakIdx         int
	conPeakZ           float64
	hasConLowSpeed     bool
	conLowSpeedSinceNS int64

	lastValidPos  model.Vec3
	lastVelZ      float64
	lastValidTSNS int64
	activeTrackID uint64
}

// NewVBTEngine constructs a VBTEngine for the given training set configuration.
func NewVBTEngine(setCfg model.TrainingSetConfig, cfg VBTEngineConfig) *VBTEngine {
	def := DefaultVBTEngineConfig()
	if cfg.StartVelocityMPS <= 0 {
		cfg.StartVelocityMPS = def.StartVelocityMPS
	}
	if cfg.StopVelocityMPS <= 0 {
		cfg.StopVelocityMPS = def.StopVelocityMPS
	}
	if cfg.MinROMMeters <= 0 {
		cfg.MinROMMeters = def.MinROMMeters
	}
	if cfg.MinConcentricDurationNS <= 0 {
		cfg.MinConcentricDurationNS = def.MinConcentricDurationNS
	}
	if cfg.MaxBarPathPoints <= 0 {
		cfg.MaxBarPathPoints = def.MaxBarPathPoints
	}
	if cfg.LockoutReturnRatio <= 0 || cfg.LockoutReturnRatio > 1.0 {
		cfg.LockoutReturnRatio = def.LockoutReturnRatio
	}
	if cfg.LockoutConfirmNS <= 0 {
		cfg.LockoutConfirmNS = def.LockoutConfirmNS
	}
	if cfg.ConcentricFirstConfirmNS <= 0 {
		cfg.ConcentricFirstConfirmNS = def.ConcentricFirstConfirmNS
	}
	if cfg.StickingPointTimeoutNS <= 0 {
		cfg.StickingPointTimeoutNS = def.StickingPointTimeoutNS
	}
	if cfg.ReversalDropM <= 0 {
		cfg.ReversalDropM = def.ReversalDropM
	}
	if cfg.EccentricIdleTimeoutNS <= 0 {
		cfg.EccentricIdleTimeoutNS = def.EccentricIdleTimeoutNS
	}
	if cfg.MaxPhaseDurationNS <= 0 {
		cfg.MaxPhaseDurationNS = def.MaxPhaseDurationNS
	}
	if cfg.MaxActiveSamples <= 0 {
		cfg.MaxActiveSamples = def.MaxActiveSamples
	}

	e := &VBTEngine{
		cfg:         cfg,
		repPath:     make([]model.Vec3, 0, 256),
		eccSamples:  make([]kinSample, 0, 256),
		conSamples:  make([]kinSample, 0, 256),
		idleHistory: make([]kinSample, 0, 16),
	}
	e.Reset(setCfg)
	return e
}

// Reset clears set state and configures the engine for a new training set.
func (e *VBTEngine) Reset(setCfg model.TrainingSetConfig) {
	e.setCfg = setCfg
	e.concentricFirst = setCfg.Exercise == model.ExerciseDeadlift
	e.phase = model.PhaseIdle
	e.reps = e.reps[:0]
	e.bestMeanVel = 0
	e.latestMeanVel = 0
	e.latestVLPct = 0
	e.stopRec = false
	e.idleHistory = e.idleHistory[:0]
	e.lastValidPos = model.Vec3{}
	e.lastVelZ = 0
	e.lastValidTSNS = 0
	e.activeTrackID = 0
	e.commitHold = false
	e.pendingRep = nil
	e.lastCommittedEndNS = 0
	e.awaitFreshStart = false
	e.resetFreshStartWatch()
	e.clearActiveRep()
}

func (e *VBTEngine) resetFreshStartWatch() {
	e.freshStartLowSpeedFrames = 0
	e.hasFreshStartLowSpeed = false
	e.freshStartLowSpeedSinceNS = 0
}

func (e *VBTEngine) clearActiveRep() {
	e.repPath = e.repPath[:0]
	e.eccSamples = e.eccSamples[:0]
	e.conSamples = e.conSamples[:0]
	e.hasEccStart = false
	e.eccStartNS = 0
	e.eccDropM = 0
	e.eccMinIdx = 0
	e.hasEccLowSpeed = false
	e.eccLowSpeedSinceNS = 0
	e.hasEccPosVel = false
	e.eccPosVelSinceNS = 0
	e.conStartNS = 0
	e.conPeakIdx = 0
	e.conPeakZ = 0
	e.hasConLowSpeed = false
	e.conLowSpeedSinceNS = 0
}

// Reps returns a copy of all completed repetition metrics in the current set.
func (e *VBTEngine) Reps() []model.RepMetrics {
	out := make([]model.RepMetrics, len(e.reps))
	for i, rep := range e.reps {
		out[i] = cloneRepMetrics(rep)
	}
	return out
}

// SetCommitHold enables or disables commit holding for unverified repetitions.
// Clearing commit hold via SetCommitHold(false) does not automatically commit a staged
// pending repetition; callers must call ReleaseCommitHold to commit it explicitly.
func (e *VBTEngine) SetCommitHold(hold bool) {
	e.commitHold = hold
}

// CommitHeld reports whether repetition commits are currently frozen pending verification.
func (e *VBTEngine) CommitHeld() bool {
	return e.commitHold
}

// ReleaseCommitHold disables commit holding and commits any staged pending repetition
// that passes duplicate-commit protection.
func (e *VBTEngine) ReleaseCommitHold() (*model.RepMetrics, VBTState) {
	e.commitHold = false
	if e.pendingRep == nil {
		return nil, e.State()
	}
	pending := *e.pendingRep
	e.pendingRep = nil
	committed := e.commitRep(pending)
	return committed, e.State()
}

// DiscardActiveRep clears all in-flight and pending repetition state while preserving
// previously committed repetitions and set statistics. It enables fresh-start gating so
// partial motion remnants on a newly locked target cannot trigger spurious rep counts.
func (e *VBTEngine) DiscardActiveRep() {
	e.clearActiveRep()
	e.idleHistory = e.idleHistory[:0]
	e.pendingRep = nil
	e.phase = model.PhaseIdle
	e.commitHold = false
	e.lastVelZ = 0
	e.activeTrackID = 0
	e.awaitFreshStart = true
	e.resetFreshStartWatch()
}

// ReplayActiveRep validates and replays a single-target chronological sample buffer to
// retroactively recompute the active repetition while preserving all previously committed reps.
// Only the newly committed repetition (if any) and the final frame's VBTState are returned.
func (e *VBTEngine) ReplayActiveRep(samples []vision.TrackSample) (*model.RepMetrics, VBTState) {
	if len(samples) == 0 {
		return nil, e.State()
	}

	// Enforce single non-zero TrackID across valid samples and strictly increasing timestamps
	// so cross-target splices or out-of-order buffers are rejected cleanly.
	var expectedTrackID uint64
	validCount := 0
	var prevTS int64
	for i, s := range samples {
		if i > 0 && s.TimestampNS <= prevTS {
			e.DiscardActiveRep()
			return nil, e.State()
		}
		prevTS = s.TimestampNS
		if !s.Valid {
			continue
		}
		if s.TrackID == 0 {
			e.DiscardActiveRep()
			return nil, e.State()
		}
		if expectedTrackID == 0 {
			expectedTrackID = s.TrackID
		} else if s.TrackID != expectedTrackID {
			e.DiscardActiveRep()
			return nil, e.State()
		}
		validCount++
	}
	if validCount == 0 {
		e.DiscardActiveRep()
		return nil, e.State()
	}

	// Clear only in-flight state; preserve committed reps, bestMeanVel, and lastCommittedEndNS.
	e.clearActiveRep()
	e.idleHistory = e.idleHistory[:0]
	e.pendingRep = nil
	e.phase = model.PhaseIdle
	e.commitHold = false
	e.awaitFreshStart = false
	e.resetFreshStartWatch()
	e.lastVelZ = 0
	e.activeTrackID = 0

	var committed *model.RepMetrics
	var finalState VBTState
	for _, s := range samples {
		rep, st := e.Update(s)
		if rep != nil {
			committed = rep
		}
		finalState = st
	}
	return committed, finalState
}

// LastCommittedAtNS returns the completion timestamp (ns) of the last committed repetition,
// or 0 if no repetition has been committed in the current set.
func (e *VBTEngine) LastCommittedAtNS() int64 {
	return e.lastCommittedEndNS
}

// State returns the latest live VBT telemetry snapshot consistent with the last Update call.
func (e *VBTEngine) State() VBTState {
	return e.buildState(e.lastValidTSNS)
}

func (e *VBTEngine) buildState(tsNS int64) VBTState {
	return VBTState{
		Phase:                 e.phase,
		CompletedReps:         len(e.reps),
		InstantVelocityMPS:    e.lastVelZ,
		LatestMeanVelocityMPS: e.latestMeanVel,
		BestMeanVelocityMPS:   e.bestMeanVel,
		VelocityLossPct:       e.latestVLPct,
		StopRecommended:       e.stopRec,
		BarbellPosition:       e.lastValidPos,
		TimestampNS:           tsNS,
	}
}

// Flush finalizes an in-flight concentric repetition that already reached valid ROM and entered
// candidate lockout when the stream ends (e.g. StopSet or replay EOF).
func (e *VBTEngine) Flush() *model.RepMetrics {
	if e.phase != model.PhaseConcentric || !e.hasConLowSpeed {
		return nil
	}
	rep, finalized := e.finalizeConcentric()
	e.clearActiveRep()
	if finalized {
		e.phase = model.PhaseLockout
	} else {
		e.phase = model.PhaseIdle
	}
	return rep
}

// Update ingests one world-frame TrackSample and advances the repetition state machine.
// If a repetition finishes on this sample, the completed RepMetrics is returned alongside live state.
func (e *VBTEngine) Update(sample vision.TrackSample) (*model.RepMetrics, VBTState) {
	if !sample.Valid {
		// If tracking lock was completely lost, abort any incomplete phase cleanly.
		if !sample.Locked {
			e.lastVelZ = 0
			e.activeTrackID = 0
			e.resetFreshStartWatch()
			if e.phase != model.PhaseIdle {
				e.phase = model.PhaseIdle
				e.clearActiveRep()
				e.idleHistory = e.idleHistory[:0]
			}
		}
		return nil, e.buildState(sample.TimestampNS)
	}

	// TrackID change signals a tracker reset (timeout or recalibration): abort any in-flight phase
	// so metrics never bridge across disconnected coordinate frames or stalls.
	if sample.TrackID != 0 {
		if e.activeTrackID != 0 && sample.TrackID != e.activeTrackID {
			e.phase = model.PhaseIdle
			e.clearActiveRep()
			e.idleHistory = e.idleHistory[:0]
			e.lastVelZ = 0
			e.resetFreshStartWatch()
		}
		e.activeTrackID = sample.TrackID
	}

	ks := kinSample{
		tsNS: sample.TimestampNS,
		pos:  sample.PositionM,
		velZ: sample.VelocityMPS.Z,
		accZ: sample.AccelerationMPS2.Z,
	}
	e.lastValidPos = ks.pos
	e.lastVelZ = ks.velZ
	e.lastValidTSNS = ks.tsNS

	var completed *model.RepMetrics

	switch e.phase {
	case model.PhaseIdle, model.PhaseLockout:
		e.phase = model.PhaseIdle
		if e.awaitFreshStart {
			// Require consecutive stationary frames before arming the next repetition so
			// mid-rep remnants after DiscardActiveRep cannot produce spurious counts.
			if math.Abs(ks.velZ) <= e.cfg.StopVelocityMPS {
				if !e.hasFreshStartLowSpeed {
					e.hasFreshStartLowSpeed = true
					e.freshStartLowSpeedSinceNS = ks.tsNS
					e.freshStartLowSpeedFrames = 1
				} else {
					e.freshStartLowSpeedFrames++
				}
				e.pushIdleHistory(ks)
				if e.freshStartLowSpeedFrames >= freshStartMinLowSpeedFrames ||
					ks.tsNS-e.freshStartLowSpeedSinceNS >= freshStartMinDwellNS {
					e.awaitFreshStart = false
					e.resetFreshStartWatch()
				}
			} else {
				e.resetFreshStartWatch()
				e.idleHistory = e.idleHistory[:0]
			}
			break
		}
		if e.concentricFirst {
			if ks.velZ > e.cfg.StartVelocityMPS {
				e.beginConcentricFromIdle(ks)
			} else {
				e.pushIdleHistory(ks)
			}
		} else {
			if ks.velZ < -e.cfg.StartVelocityMPS {
				e.beginEccentric(ks)
			} else {
				e.pushIdleHistory(ks)
			}
		}

	case model.PhaseEccentric:
		e.appendBoundedPath(ks.pos)
		e.appendBoundedEcc(ks)
		if ks.pos.Z <= e.eccSamples[e.eccMinIdx].pos.Z {
			e.eccMinIdx = len(e.eccSamples) - 1
		}

		eccDrop := e.eccSamples[0].pos.Z - e.eccSamples[e.eccMinIdx].pos.Z

		// Abort if the phase exceeds hard max duration or stalls at low speed without sufficient descent.
		if e.hasEccStart && ks.tsNS-e.eccStartNS > e.cfg.MaxPhaseDurationNS {
			e.resetToIdle(ks)
			break
		}
		if math.Abs(ks.velZ) <= e.cfg.StopVelocityMPS {
			if !e.hasEccLowSpeed {
				e.hasEccLowSpeed = true
				e.eccLowSpeedSinceNS = ks.tsNS
			} else if eccDrop < e.cfg.MinROMMeters*0.5 && ks.tsNS-e.eccLowSpeedSinceNS >= e.cfg.EccentricIdleTimeoutNS {
				e.resetToIdle(ks)
				break
			}
		} else {
			e.hasEccLowSpeed = false
		}

		// Transition to concentric once sustained upward motion is confirmed (filtering out
		// 1-2 frame high-FPS pixel/velocity spikes during eccentric descent).
		if ks.velZ > e.cfg.StartVelocityMPS {
			if !e.hasEccPosVel {
				e.hasEccPosVel = true
				e.eccPosVelSinceNS = ks.tsNS
			}
			upDwellNS := ks.tsNS - e.eccPosVelSinceNS
			riseFromMin := ks.pos.Z - e.eccSamples[e.eccMinIdx].pos.Z
			confirmedUp := (upDwellNS >= int64(50*time.Millisecond) && riseFromMin >= 0.015) ||
				upDwellNS >= int64(85*time.Millisecond)
			if confirmedUp {
				if eccDrop >= e.cfg.MinROMMeters*0.5 {
					e.eccDropM = eccDrop
					e.transitionEccentricToConcentric()
				} else {
					// Minor downward jitter followed by sustained upward return: abort to idle.
					e.resetToIdle(ks)
				}
			}
		} else {
			e.hasEccPosVel = false
			e.eccPosVelSinceNS = 0
		}

	case model.PhaseConcentric:
		e.appendBoundedPath(ks.pos)
		e.appendBoundedCon(ks)
		idx := len(e.conSamples) - 1
		// Advance peak anchor only during active upward motion (velZ > StopVelocityMPS)
		// so low-pass exponential tail during lockout hold never drags conPeakIdx forward.
		if ks.velZ > e.cfg.StopVelocityMPS && ks.pos.Z >= e.conPeakZ {
			e.conPeakZ = ks.pos.Z
			e.conPeakIdx = idx
		}

		conROM := e.conPeakZ - e.conSamples[0].pos.Z
		dropFromPeak := e.conPeakZ - ks.pos.Z
		inLockoutZone := e.isInLockoutZone(conROM)

		// Hard safety timeout for an abnormally long concentric phase.
		if ks.tsNS-e.conStartNS > e.cfg.MaxPhaseDurationNS {
			var finalized bool
			completed, finalized = e.finalizeConcentric()
			e.finishConcentricPhase(finalized, ks, false)
			break
		}

		// If the lifter breaks through a sticking point and accelerates upward again, stay in concentric.
		if ks.velZ > e.cfg.StartVelocityMPS {
			e.hasConLowSpeed = false
			break
		}

		// Immediate reversal detection: significant drop from peak, small-wobble return, or active descent in lockout zone.
		smallWobbleReturned := conROM < e.cfg.MinROMMeters && conROM > 0 && dropFromPeak >= 0.5*conROM
		if dropFromPeak >= e.cfg.ReversalDropM || smallWobbleReturned || (inLockoutZone && ks.velZ < -e.cfg.StartVelocityMPS) {
			// During a paused squat/bench bottom, a tiny micro-bounce (<45% MinROMMeters) that
			// re-settles downward before the real drive should resume PhaseEccentric preserving
			// the observed eccentric descent instead of wiping the rep to idle.
			if !e.concentricFirst &&
				e.eccDropM >= e.cfg.MinROMMeters*0.5 &&
				conROM < e.cfg.MinROMMeters*0.45 &&
				smallWobbleReturned {
				e.phase = model.PhaseEccentric
				e.conSamples = e.conSamples[:0]
				e.conStartNS = 0
				e.conPeakIdx = 0
				e.conPeakZ = 0
				e.hasConLowSpeed = false
				e.conLowSpeedSinceNS = 0
				e.hasEccPosVel = false
				e.eccPosVelSinceNS = 0
				e.hasEccLowSpeed = false
				e.eccLowSpeedSinceNS = 0
				e.appendBoundedEcc(ks)
				if ks.pos.Z <= e.eccSamples[e.eccMinIdx].pos.Z {
					e.eccMinIdx = len(e.eccSamples) - 1
				}
				break
			}
			var finalized bool
			completed, finalized = e.finalizeConcentric()
			// Only chain directly into the next eccentric descent when a complete rep was finalized;
			// failed partial lifts reset cleanly to idle.
			chainNextEcc := finalized && !e.concentricFirst && ks.velZ < -e.cfg.StartVelocityMPS
			e.finishConcentricPhase(finalized, ks, chainNextEcc)
			break
		}

		// Track low-speed dwell time separately for lockout zone, sticking zone, and sub-threshold wobble.
		if ks.velZ <= e.cfg.StopVelocityMPS {
			if !e.hasConLowSpeed {
				e.hasConLowSpeed = true
				e.conLowSpeedSinceNS = ks.tsNS
			}
			dwellNS := ks.tsNS - e.conLowSpeedSinceNS
			confirmNS := e.cfg.LockoutConfirmNS
			if e.concentricFirst {
				confirmNS = e.cfg.ConcentricFirstConfirmNS
			}

			if inLockoutZone && dwellNS >= confirmNS {
				var finalized bool
				completed, finalized = e.finalizeConcentric()
				e.finishConcentricPhase(finalized, ks, false)
			} else if conROM < e.cfg.MinROMMeters*0.5 && dwellNS >= e.cfg.LockoutConfirmNS {
				// Tiny sub-threshold jitter that stalled without real travel: abort cleanly to idle.
				e.resetToIdle(ks)
			} else if !inLockoutZone && dwellNS >= e.cfg.StickingPointTimeoutNS {
				// Sticking-point grind exceeded maximum timeout: finalize if valid ROM else reset.
				var finalized bool
				completed, finalized = e.finalizeConcentric()
				e.finishConcentricPhase(finalized, ks, false)
			}
		} else {
			e.hasConLowSpeed = false
		}
	}

	return completed, e.buildState(ks.tsNS)
}

func (e *VBTEngine) isInLockoutZone(conROM float64) bool {
	if conROM < e.cfg.MinROMMeters {
		return false
	}
	if e.concentricFirst || e.eccDropM <= 0 {
		return true
	}
	return conROM >= e.cfg.LockoutReturnRatio*e.eccDropM
}

func (e *VBTEngine) resetToIdle(ks kinSample) {
	e.phase = model.PhaseIdle
	e.clearActiveRep()
	e.idleHistory = e.idleHistory[:0]
	e.pushIdleHistory(ks)
}

func (e *VBTEngine) finishConcentricPhase(finalized bool, ks kinSample, chainNextEcc bool) {
	// Capture the peak sample before clearing active buffers if chaining immediately into the next descent.
	var peakAnchor kinSample
	hasPeakAnchor := false
	if chainNextEcc && e.conPeakIdx >= 0 && e.conPeakIdx < len(e.conSamples) {
		peakAnchor = e.conSamples[e.conPeakIdx]
		hasPeakAnchor = true
	}

	e.clearActiveRep()
	e.idleHistory = e.idleHistory[:0]

	if chainNextEcc {
		if hasPeakAnchor {
			e.pushIdleHistory(peakAnchor)
		}
		e.beginEccentric(ks)
		return
	}

	if finalized {
		e.phase = model.PhaseLockout
	} else {
		e.phase = model.PhaseIdle
	}
	e.pushIdleHistory(ks)
}

func (e *VBTEngine) appendBoundedPath(p model.Vec3) {
	if len(e.repPath) >= e.cfg.MaxActiveSamples {
		// Compact path in place by keeping every second point while preserving the latest tail.
		n := len(e.repPath)
		w := 0
		for i := 0; i < n; i += 2 {
			e.repPath[w] = e.repPath[i]
			w++
		}
		e.repPath = e.repPath[:w]
	}
	e.repPath = append(e.repPath, p)
}

func (e *VBTEngine) appendBoundedEcc(s kinSample) {
	if len(e.eccSamples) >= e.cfg.MaxActiveSamples {
		// Preserve index 0 (eccentric start anchor) and shift window forward, keeping eccMinIdx valid.
		drop := e.cfg.MaxActiveSamples / 4
		if drop < 1 {
			drop = 1
		}
		if e.eccMinIdx > 0 && e.eccMinIdx <= drop {
			// Keep the minimum sample right after index 0 if it would otherwise be evicted.
			e.eccSamples[1] = e.eccSamples[e.eccMinIdx]
			copy(e.eccSamples[2:], e.eccSamples[drop+1:])
			e.eccSamples = e.eccSamples[:len(e.eccSamples)-drop+1]
			e.eccMinIdx = 1
		} else {
			copy(e.eccSamples[1:], e.eccSamples[1+drop:])
			e.eccSamples = e.eccSamples[:len(e.eccSamples)-drop]
			if e.eccMinIdx > drop {
				e.eccMinIdx -= drop
			}
		}
	}
	e.eccSamples = append(e.eccSamples, s)
}

func (e *VBTEngine) appendBoundedCon(s kinSample) {
	if len(e.conSamples) >= e.cfg.MaxActiveSamples {
		// Compaction fallback if a concentric grind approaches the buffer ceiling.
		n := len(e.conSamples)
		w := 0
		newPeakIdx := 0
		newPeakZ := -math.Inf(1)
		for i := 0; i < n; i += 2 {
			e.conSamples[w] = e.conSamples[i]
			if e.conSamples[w].pos.Z >= newPeakZ {
				newPeakZ = e.conSamples[w].pos.Z
				newPeakIdx = w
			}
			w++
		}
		e.conSamples = e.conSamples[:w]
		e.conPeakIdx = newPeakIdx
		e.conPeakZ = newPeakZ
	}
	e.conSamples = append(e.conSamples, s)
}

func (e *VBTEngine) pushIdleHistory(ks kinSample) {
	const maxIdleHistory = 12
	if len(e.idleHistory) >= maxIdleHistory {
		copy(e.idleHistory, e.idleHistory[1:])
		e.idleHistory[maxIdleHistory-1] = ks
		return
	}
	e.idleHistory = append(e.idleHistory, ks)
}

func (e *VBTEngine) beginEccentric(ks kinSample) {
	e.clearActiveRep()
	e.phase = model.PhaseEccentric
	e.hasEccStart = true
	if n := len(e.idleHistory); n > 0 {
		anchor := e.idleHistory[n-1]
		e.eccStartNS = anchor.tsNS
		e.appendBoundedPath(anchor.pos)
		e.appendBoundedEcc(anchor)
	} else {
		e.eccStartNS = ks.tsNS
	}
	e.appendBoundedPath(ks.pos)
	e.appendBoundedEcc(ks)
	e.eccMinIdx = len(e.eccSamples) - 1
}

func (e *VBTEngine) beginConcentricFromIdle(ks kinSample) {
	e.clearActiveRep()
	e.phase = model.PhaseConcentric
	e.hasEccStart = false
	e.eccStartNS = 0

	// Walk back through recent idle samples to locate the last stationary sample (velZ <= 0).
	startIdx := len(e.idleHistory)
	for i := len(e.idleHistory) - 1; i >= 0; i-- {
		startIdx = i
		if e.idleHistory[i].velZ <= 1e-4 {
			break
		}
	}
	for i := startIdx; i < len(e.idleHistory); i++ {
		s := e.idleHistory[i]
		if len(e.conSamples) == 0 {
			e.conStartNS = s.tsNS
		}
		e.appendBoundedPath(s.pos)
		e.appendBoundedCon(s)
	}
	if len(e.conSamples) == 0 {
		e.conStartNS = ks.tsNS
	}
	e.appendBoundedPath(ks.pos)
	e.appendBoundedCon(ks)
	e.conPeakIdx = len(e.conSamples) - 1
	e.conPeakZ = ks.pos.Z
}

func (e *VBTEngine) transitionEccentricToConcentric() {
	e.phase = model.PhaseConcentric
	// Include two pre-bottom samples (when available) so both endpoints of the bottom velocity
	// zero-crossing interval have true zero-phase central-difference velocities.
	fromIdx := e.eccMinIdx - 2
	if fromIdx < 0 {
		fromIdx = 0
	}
	bottom := e.eccSamples[e.eccMinIdx]
	e.conStartNS = bottom.tsNS
	e.conSamples = append(e.conSamples[:0], e.eccSamples[fromIdx:]...)
	e.conPeakIdx = len(e.conSamples) - 1
	e.conPeakZ = e.conSamples[e.conPeakIdx].pos.Z
	for i := 0; i < len(e.conSamples); i++ {
		if e.conSamples[i].pos.Z >= e.conPeakZ {
			e.conPeakZ = e.conSamples[i].pos.Z
			e.conPeakIdx = i
		}
	}
	e.hasEccPosVel = false
	e.eccPosVelSinceNS = 0
	for i := range e.conSamples {
		if e.conSamples[i].pos.Z >= e.conPeakZ {
			e.conPeakZ = e.conSamples[i].pos.Z
			e.conPeakIdx = i
		}
	}
}

func (e *VBTEngine) finalizeConcentric() (*model.RepMetrics, bool) {
	if len(e.conSamples) < 2 || e.conPeakIdx <= 0 {
		return nil, false
	}

	// Build a zero-phase velocity view via central differences of filtered position when sufficient
	// samples exist, eliminating backward-difference half-frame lag and second-stage filter tail bias at 30 FPS.
	work := make([]kinSample, len(e.conSamples))
	copy(work, e.conSamples)
	if len(work) >= 3 {
		for i := 1; i < len(work)-1; i++ {
			dt := float64(work[i+1].tsNS-work[i-1].tsNS) / float64(time.Second)
			if dt > 0 {
				work[i].velZ = (work[i+1].pos.Z - work[i-1].pos.Z) / dt
			}
		}
	}

	// Re-locate peak index in work using active upward motion (velZ > StopVelocityMPS)
	// while also recording the true maximum Z reached across the entire buffer (including hold settle).
	peakIdx := e.conPeakIdx
	if peakIdx >= len(work) {
		peakIdx = len(work) - 1
	}
	zMaxObserved := work[peakIdx].pos.Z
	for i := peakIdx; i < len(work); i++ {
		if work[i].pos.Z > zMaxObserved {
			zMaxObserved = work[i].pos.Z
		}
		if work[i].velZ <= e.cfg.StopVelocityMPS && i > peakIdx+3 {
			break
		}
	}

	// 1. Interpolate exact bottom start boundary (tStartNS, zStart, firstPosIdx).
	tStartNS, zStart, firstPosIdx := interpolateConcentricStart(work, peakIdx, e.concentricFirst)

	// 2. Interpolate exact top stopping boundary (tEndNS, zEnd, lastPosIdx).
	tEndNS, zEnd, lastPosIdx := interpolateConcentricEnd(work, peakIdx, zMaxObserved, e.cfg.StopVelocityMPS)

	romM := zEnd - zStart
	conDurNS := int64(math.Round(tEndNS - tStartNS))
	if romM < e.cfg.MinROMMeters || conDurNS < e.cfg.MinConcentricDurationNS || lastPosIdx < firstPosIdx {
		return nil, false
	}
	// Enforce unified full-rep completion criteria across all exit paths (lockout confirm, reversal,
	// sticking timeout, max-phase timeout, and Flush): failed partial eccentric-first lifts are rejected.
	if !e.isInLockoutZone(romM) {
		return nil, false
	}

	conDurSec := (tEndNS - tStartNS) / float64(time.Second)
	meanVel := romM / conDurSec

	// 3. Compute peak velocity, peak power, and work-energy consistent mean power strictly over [tStartNS, tEndNS].
	// Using interval displacement dZ with midpoint acceleration a_mid = (v_i - v_{i-1})/dt preserves exact
	// work-energy conservation across 30/60/120 FPS without trapezoidal or sinc attenuation bias.
	loadKg := e.setCfg.LoadKg
	peakVel := 0.0
	peakPower := 0.0
	totalWorkJ := 0.0

	updatePeaks := func(idx int) {
		v := work[idx].velZ
		if v > peakVel {
			peakVel = v
		}
		accZ := centralDiffAccelZ(work, idx)
		if p := instantDynamicPowerW(loadKg, v, accZ); p > peakPower {
			peakPower = p
		}
	}

	updatePeaks(firstPosIdx)
	// Leading partial segment [tStartNS, work[firstPosIdx].tsNS] starting from v=0 at zStart.
	if dtLead := (float64(work[firstPosIdx].tsNS) - tStartNS) / float64(time.Second); dtLead > 0 {
		dzLead := work[firstPosIdx].pos.Z - zStart
		if dzLead > 0 && loadKg > 0 {
			accMid := work[firstPosIdx].velZ / dtLead
			if f := model.GravityMPS2 + accMid; f > 0 {
				totalWorkJ += loadKg * f * dzLead
			}
		}
	}

	// Interior intervals [firstPosIdx .. lastPosIdx].
	for i := firstPosIdx + 1; i <= lastPosIdx; i++ {
		updatePeaks(i)
		dt := float64(work[i].tsNS-work[i-1].tsNS) / float64(time.Second)
		dz := work[i].pos.Z - work[i-1].pos.Z
		if dt > 0 && dz > 0 && loadKg > 0 {
			accMid := (work[i].velZ - work[i-1].velZ) / dt
			if f := model.GravityMPS2 + accMid; f > 0 {
				totalWorkJ += loadKg * f * dz
			}
		}
	}

	// Trailing partial segment [work[lastPosIdx].tsNS, tEndNS] decelerating to v=0 at zEnd.
	if dtTrail := (tEndNS - float64(work[lastPosIdx].tsNS)) / float64(time.Second); dtTrail > 0 {
		dzTrail := zEnd - work[lastPosIdx].pos.Z
		if dzTrail > 0 && loadKg > 0 {
			accMid := -work[lastPosIdx].velZ / dtTrail
			if f := model.GravityMPS2 + accMid; f > 0 {
				totalWorkJ += loadKg * f * dzTrail
			}
		}
	}

	meanPower := 0.0
	if conDurSec > 0 {
		meanPower = totalWorkJ / conDurSec
	}

	var eccDurNS int64
	if !e.concentricFirst && e.hasEccStart {
		tStartInt := int64(math.Round(tStartNS))
		if tStartInt > e.eccStartNS {
			eccDurNS = tStartInt - e.eccStartNS
		}
	}

	rep := model.RepMetrics{
		MeanVelocityMPS:      meanVel,
		PeakVelocityMPS:      peakVel,
		MeanPowerW:           meanPower,
		PeakPowerW:           peakPower,
		ROMMeters:            romM,
		ConcentricDurationNS: conDurNS,
		EccentricDurationNS:  eccDurNS,
		BarPath:              downsampleVec3(e.repPath, e.cfg.MaxBarPathPoints),
		CompletedAtNS:        int64(math.Round(tEndNS)),
	}

	// Ignore duplicate repetitions whose completion timestamp does not advance past the last commit.
	if e.lastCommittedEndNS > 0 && rep.CompletedAtNS <= e.lastCommittedEndNS {
		return nil, true
	}

	// Hold unverified repetitions in pendingRep without mutating committed set statistics.
	if e.commitHold {
		if e.pendingRep == nil {
			staged := cloneRepMetrics(rep)
			e.pendingRep = &staged
		}
		return nil, true
	}

	committed := e.commitRep(rep)
	return committed, committed != nil
}

func (e *VBTEngine) commitRep(rep model.RepMetrics) *model.RepMetrics {
	if e.lastCommittedEndNS > 0 && rep.CompletedAtNS <= e.lastCommittedEndNS {
		return nil
	}

	if rep.MeanVelocityMPS > e.bestMeanVel {
		e.bestMeanVel = rep.MeanVelocityMPS
	}
	vlPct := 0.0
	if e.bestMeanVel > 0 && rep.MeanVelocityMPS < e.bestMeanVel {
		vlPct = (e.bestMeanVel - rep.MeanVelocityMPS) / e.bestMeanVel * 100.0
	}

	rep = cloneRepMetrics(rep)
	rep.RepIndex = len(e.reps) + 1
	rep.VelocityLossPct = vlPct

	e.reps = append(e.reps, rep)
	e.latestMeanVel = rep.MeanVelocityMPS
	e.latestVLPct = vlPct
	if len(e.reps) >= 2 && e.setCfg.VelocityLossThresholdPct > 0 && vlPct >= e.setCfg.VelocityLossThresholdPct {
		e.stopRec = true
	}
	e.lastCommittedEndNS = rep.CompletedAtNS

	out := cloneRepMetrics(rep)
	return &out
}

func cloneRepMetrics(rep model.RepMetrics) model.RepMetrics {
	if len(rep.BarPath) > 0 {
		path := make([]model.Vec3, len(rep.BarPath))
		copy(path, rep.BarPath)
		rep.BarPath = path
	}
	return rep
}

// interpolateConcentricStart locates the exact sub-frame bottom turnaround (v=0) and true minimum Z.
func interpolateConcentricStart(samples []kinSample, peakIdx int, concentricFirst bool) (tStartNS, zStart float64, firstPosIdx int) {
	// Locate the actual bottom minimum Z before peakIdx.
	minIdx := 0
	for i := 1; i < peakIdx; i++ {
		if samples[i].pos.Z <= samples[minIdx].pos.Z {
			minIdx = i
		}
	}

	// Find the velocity sign change (v <= 0 -> v > 0) near the bottom.
	crossIdx := -1
	for i := 0; i < peakIdx; i++ {
		if samples[i].velZ <= 0 && samples[i+1].velZ > 0 {
			crossIdx = i
			break
		}
	}

	// For eccentric->concentric reversals, eccentric and concentric accelerations are often asymmetric
	// (e.g. slow 1.2s descent followed by explosive 0.8s ascent), which biases a straddling central-difference
	// zero crossing into the slower eccentric side. Extrapolating v=0 backward from the first two purely
	// concentric accelerating samples (after minIdx) eliminates asymmetry bias and symmetrically cancels
	// filter group delay against the top deceleration extrapolation.
	if !concentricFirst && minIdx+2 <= peakIdx {
		s1 := samples[minIdx+1]
		s2 := samples[minIdx+2]
		dt12Sec := float64(s2.tsNS-s1.tsNS) / float64(time.Second)
		if dt12Sec > 0 && s1.velZ > 0 && s2.velZ > s1.velZ {
			accel := (s2.velZ - s1.velZ) / dt12Sec
			dtBackSec := s1.velZ / accel
			dtMin1Sec := float64(s1.tsNS-samples[minIdx].tsNS) / float64(time.Second)
			if dtBackSec >= 0 && dtBackSec <= 2.0*dtMin1Sec {
				tStartNS = float64(s1.tsNS) - dtBackSec*float64(time.Second)
				zStart = samples[minIdx].pos.Z
				return tStartNS, zStart, minIdx + 1
			}
		}
	}

	if crossIdx >= 0 {
		a := samples[crossIdx]
		b := samples[crossIdx+1]
		dtNS := float64(b.tsNS - a.tsNS)
		dtSec := dtNS / float64(time.Second)

		if concentricFirst && a.velZ == 0 && dtSec > 0 && b.velZ > 0 {
			// Starting from rest on the floor: z(t) ~ 0.5 * a * t^2 => dt_eff = 2 * dz / v_b.
			dz := b.pos.Z - a.pos.Z
			dtEff := dtSec
			if dz > 0 {
				if est := 2.0 * dz / b.velZ; est > 0 && est < dtSec {
					dtEff = est
				}
			}
			return float64(b.tsNS) - dtEff*float64(time.Second), a.pos.Z, crossIdx + 1
		}

		denom := b.velZ - a.velZ
		alpha := 0.0
		if denom > 0 {
			alpha = (-a.velZ) / denom
			if alpha < 0 {
				alpha = 0
			} else if alpha > 1 {
				alpha = 1
			}
		}
		tStartNS = float64(a.tsNS) + alpha*dtNS
		zFromA := a.pos.Z + 0.5*a.velZ*(alpha*dtSec)
		zFromB := b.pos.Z - 0.5*b.velZ*((1.0-alpha)*dtSec)
		zStart = math.Min(math.Min(a.pos.Z, b.pos.Z), 0.5*(zFromA+zFromB))
		return tStartNS, zStart, crossIdx + 1
	}

	// Fallback if all samples already have positive velocity.
	return float64(samples[0].tsNS), samples[0].pos.Z, 0
}

// interpolateConcentricEnd locates the exact sub-frame top stopping point (v=0) and peak Z.
func interpolateConcentricEnd(samples []kinSample, peakIdx int, zMaxObserved, stopVelMPS float64) (tEndNS, zEnd float64, lastPosIdx int) {
	// Walk back past samples that have already reached static hold (either zero-phase velocity <= stopVelMPS
	// or forward step velocity to the next frame <= stopVelMPS), stopping at the last genuinely ascending sample.
	idx := peakIdx
	for idx > 0 {
		if samples[idx].velZ <= stopVelMPS {
			idx--
			continue
		}
		if idx+1 < len(samples) {
			dtNext := float64(samples[idx+1].tsNS-samples[idx].tsNS) / float64(time.Second)
			if dtNext > 0 && (samples[idx+1].pos.Z-samples[idx].pos.Z)/dtNext <= stopVelMPS {
				idx--
				continue
			}
		}
		break
	}
	peak := samples[idx]

	if peak.velZ > 0 && idx+1 < len(samples) {
		after := samples[idx+1]
		dtNS := float64(after.tsNS - peak.tsNS)
		dtSec := dtNS / float64(time.Second)

		// Case 1: Clean velocity zero-crossing (v > 0 -> v <= 0), e.g. immediate reversal into next eccentric.
		if after.velZ <= 0 && dtSec > 0 {
			beta := peak.velZ / (peak.velZ - after.velZ)
			if beta < 0 {
				beta = 0
			} else if beta > 1 {
				beta = 1
			}
			tEndNS = float64(peak.tsNS) + beta*dtNS
			zEst := peak.pos.Z + 0.5*peak.velZ*(beta*dtSec)
			zEnd = math.Max(zMaxObserved, math.Max(peak.pos.Z, zEst))
			return tEndNS, zEnd, idx
		}

		// Case 2: Decelerating into a static hold (positive filter exponential tail).
		// Extrapolate v=0 along the pre-hold deceleration slope so filter group delay at the top
		// symmetrically cancels the matching group delay at the bottom turnaround.
		// If after.velZ is already <= stopVelMPS, peak's central difference straddles the hold kink,
		// so step back one frame (when available) to use purely pre-kink velocities.
		if dtSec > 0 {
			refIdx := idx
			if after.velZ <= stopVelMPS && refIdx >= 2 && samples[refIdx-2].velZ > samples[refIdx-1].velZ {
				refIdx--
			}
			if refIdx > 0 {
				ref := samples[refIdx]
				prev := samples[refIdx-1]
				dtPrevSec := float64(ref.tsNS-prev.tsNS) / float64(time.Second)
				if dtPrevSec > 0 && prev.velZ > ref.velZ {
					decel := (prev.velZ - ref.velZ) / dtPrevSec
					dtZeroSec := ref.velZ / decel
					maxDt := 2.5 * dtSec
					if dtZeroSec > maxDt {
						dtZeroSec = maxDt
					} else if dtZeroSec < 0 {
						dtZeroSec = 0
					}
					tEndNS = float64(ref.tsNS) + dtZeroSec*float64(time.Second)
					zEnd = math.Max(zMaxObserved, peak.pos.Z)
					return tEndNS, zEnd, refIdx
				}
			}

			remZ := zMaxObserved - peak.pos.Z
			if remZ < 0 {
				remZ = 0
			}
			dtRemSec := 2.0 * remZ / peak.velZ
			if dtRemSec > 1.5*dtSec {
				dtRemSec = 1.5 * dtSec
			}
			tEndNS = float64(peak.tsNS) + dtRemSec*float64(time.Second)
			zEnd = math.Max(zMaxObserved, peak.pos.Z)
			return tEndNS, zEnd, idx
		}
	}

	return float64(peak.tsNS), math.Max(zMaxObserved, peak.pos.Z), idx
}

// centralDiffAccelZ estimates vertical acceleration at samples[idx] with zero phase lag.
func centralDiffAccelZ(samples []kinSample, idx int) float64 {
	n := len(samples)
	if n < 2 {
		return samples[idx].accZ
	}
	if idx > 0 && idx < n-1 {
		dt := float64(samples[idx+1].tsNS-samples[idx-1].tsNS) / float64(time.Second)
		if dt > 0 {
			return (samples[idx+1].velZ - samples[idx-1].velZ) / dt
		}
	}
	if idx == 0 {
		dt := float64(samples[1].tsNS-samples[0].tsNS) / float64(time.Second)
		if dt > 0 {
			return (samples[1].velZ - samples[0].velZ) / dt
		}
	}
	if idx == n-1 {
		dt := float64(samples[n-1].tsNS-samples[n-2].tsNS) / float64(time.Second)
		if dt > 0 {
			return (samples[n-1].velZ - samples[n-2].velZ) / dt
		}
	}
	return samples[idx].accZ
}

// instantDynamicPowerW computes P = m * max(0, g + a_z) * max(0, v_z) in Watts.
func instantDynamicPowerW(loadKg, velZ, accZ float64) float64 {
	if loadKg <= 0 || velZ <= 0 {
		return 0
	}
	accel := model.GravityMPS2 + accZ
	if accel <= 0 {
		return 0
	}
	return loadKg * accel * velZ
}

// downsampleVec3 uniformly reduces a trajectory to at most maxPoints while preserving endpoints.
func downsampleVec3(src []model.Vec3, maxPoints int) []model.Vec3 {
	n := len(src)
	if n == 0 || maxPoints <= 0 {
		return nil
	}
	if n <= maxPoints {
		out := make([]model.Vec3, n)
		copy(out, src)
		return out
	}
	if maxPoints == 1 {
		return []model.Vec3{src[0]}
	}
	out := make([]model.Vec3, maxPoints)
	step := float64(n-1) / float64(maxPoints-1)
	for i := 0; i < maxPoints; i++ {
		idx := int(math.Round(float64(i) * step))
		if idx >= n {
			idx = n - 1
		}
		out[i] = src[idx]
	}
	return out
}
