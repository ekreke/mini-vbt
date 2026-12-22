package vision

import (
	"math"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

// OneEuroFilter implements the adaptive 1-Euro low-pass filter (Casiez et al., CHI 2012)
// with zero heap allocations on the hot path and dynamic dt support across 30-120 FPS streams.
type OneEuroFilter struct {
	MinCutoff float64
	Beta      float64
	DCutoff   float64

	xPrev       float64
	dxPrev      float64
	tPrevNS     int64
	initialized bool
}

// NewOneEuroFilter creates a OneEuroFilter with the given cutoff frequencies (Hz) and speed slope beta.
func NewOneEuroFilter(minCutoff, beta, dCutoff float64) OneEuroFilter {
	if minCutoff <= 0 {
		minCutoff = 4.0
	}
	if beta < 0 {
		beta = 0
	}
	if dCutoff <= 0 {
		dCutoff = 4.0
	}
	return OneEuroFilter{
		MinCutoff: minCutoff,
		Beta:      beta,
		DCutoff:   dCutoff,
	}
}

// Reset clears the filter state so the next sample re-initializes it.
func (f *OneEuroFilter) Reset() {
	f.xPrev = 0
	f.dxPrev = 0
	f.tPrevNS = 0
	f.initialized = false
}

// Filter processes a new scalar sample at monotonic timestampNS and returns the filtered value
// along with its physically consistent first derivative (xHat - prevXHat) / dt (units per second).
func (f *OneEuroFilter) Filter(x float64, timestampNS int64) (filtered, deriv float64) {
	if !f.initialized {
		f.xPrev = x
		f.dxPrev = 0
		f.tPrevNS = timestampNS
		f.initialized = true
		return x, 0
	}
	if timestampNS <= f.tPrevNS {
		return f.xPrev, f.dxPrev
	}

	dt := float64(timestampNS-f.tPrevNS) / float64(time.Second)
	// Use smoothed-state increment for derivative estimation to avoid lag/dt amplification at high FPS.
	rawDeriv := (x - f.xPrev) / dt
	alphaD := oneEuroAlpha(dt, f.DCutoff)
	dxEst := alphaD*rawDeriv + (1.0-alphaD)*f.dxPrev

	cutoff := f.MinCutoff + f.Beta*math.Abs(dxEst)
	alpha := oneEuroAlpha(dt, cutoff)
	xHat := alpha*x + (1.0-alpha)*f.xPrev

	// Physically consistent derivative derived strictly from filtered states.
	physDeriv := (xHat - f.xPrev) / dt

	f.xPrev = xHat
	f.dxPrev = physDeriv
	f.tPrevNS = timestampNS
	return xHat, physDeriv
}

func oneEuroAlpha(dt, cutoff float64) float64 {
	if dt <= 0 || cutoff <= 0 {
		return 1.0
	}
	r := 2.0 * math.Pi * cutoff * dt
	return r / (r + 1.0)
}

// TrackerConfig configures barbell plate target association, missing-frame tolerance, and 1-Euro filtering.
type TrackerConfig struct {
	MinConfidence float64
	// MaxGateDistanceM is the base nearest-neighbor association gate radius in meters.
	MaxGateDistanceM float64
	// MaxGateExpansionSpeedMPS widens the gate proportionally to missing-frame duration (m/s).
	MaxGateExpansionSpeedMPS float64
	// MaxDynamicGateDistanceM caps the expanded gate radius (m) to prevent locking distant rack plates.
	MaxDynamicGateDistanceM float64
	MaxMissingDurationNS    int64
	TargetLabels            []string

	// Position 1-Euro filter parameters (world meters).
	PosMinCutoff float64
	PosBeta      float64
	PosDCutoff   float64

	// Velocity 1-Euro filter parameters (world m/s -> smooth velocity and acceleration).
	VelMinCutoff float64
	VelBeta      float64
	VelDCutoff   float64
}

// DefaultTrackerConfig returns tuned defaults balancing jitter suppression and <1% peak-velocity fidelity
// across both 30 FPS offline replay and 120 FPS live camera streams.
func DefaultTrackerConfig() TrackerConfig {
	return TrackerConfig{
		MinConfidence:            0.4,
		MaxGateDistanceM:         0.35,
		MaxGateExpansionSpeedMPS: 2.0,
		MaxDynamicGateDistanceM:  0.75,
		MaxMissingDurationNS:     int64(250 * time.Millisecond),
		PosMinCutoff:             15.0,
		PosBeta:                  4.0,
		PosDCutoff:               15.0,
		VelMinCutoff:             22.0,
		VelBeta:                  5.0,
		VelDCutoff:               22.0,
	}
}

// TrackSample represents one timestamped barbell kinematic observation in world coordinates (+Z up).
type TrackSample struct {
	TimestampNS      int64
	// TrackID monotonically increments on every fresh target lock (0 when unlocked) so downstream
	// kinematics engines can detect recalibration or timeout resets even if re-locked on the same frame.
	TrackID          uint64
	Valid            bool
	Locked           bool
	RawPixelCenter   model.Vec2
	PositionM        model.Vec3
	VelocityMPS      model.Vec3
	AccelerationMPS2 model.Vec3
	Confidence       float64
}

// VBTTracker tracks a single barbell plate across frames using nearest-neighbor gating
// and dual-stage 1-Euro filtering with zero per-frame heap allocations.
type VBTTracker struct {
	cfg   TrackerConfig
	scale ScaleCalibration
	tilt  model.CameraTiltCalibration

	locked         bool
	trackID        uint64
	originPx       model.Vec2
	lastPx         model.Vec2
	lastVelPx      model.Vec2
	lastSeenNS     int64
	lastSamplePosM model.Vec3

	posFilterX OneEuroFilter
	posFilterZ OneEuroFilter
	velFilterX OneEuroFilter
	velFilterZ OneEuroFilter
}

// NewVBTTracker creates a barbell tracker bound to the given scale and IMU tilt calibration.
func NewVBTTracker(scale ScaleCalibration, tilt model.CameraTiltCalibration, cfg TrackerConfig) *VBTTracker {
	def := DefaultTrackerConfig()
	if cfg.MinConfidence <= 0 {
		cfg.MinConfidence = def.MinConfidence
	}
	if cfg.MaxGateDistanceM <= 0 {
		cfg.MaxGateDistanceM = def.MaxGateDistanceM
	}
	if cfg.MaxGateExpansionSpeedMPS <= 0 {
		cfg.MaxGateExpansionSpeedMPS = def.MaxGateExpansionSpeedMPS
	}
	if cfg.MaxDynamicGateDistanceM <= 0 {
		cfg.MaxDynamicGateDistanceM = def.MaxDynamicGateDistanceM
	}
	if cfg.MaxDynamicGateDistanceM < cfg.MaxGateDistanceM {
		cfg.MaxDynamicGateDistanceM = cfg.MaxGateDistanceM
	}
	if cfg.MaxMissingDurationNS <= 0 {
		cfg.MaxMissingDurationNS = def.MaxMissingDurationNS
	}
	if cfg.PosMinCutoff <= 0 {
		cfg.PosMinCutoff = def.PosMinCutoff
	}
	if cfg.PosBeta <= 0 {
		cfg.PosBeta = def.PosBeta
	}
	if cfg.PosDCutoff <= 0 {
		cfg.PosDCutoff = def.PosDCutoff
	}
	if cfg.VelMinCutoff <= 0 {
		cfg.VelMinCutoff = def.VelMinCutoff
	}
	if cfg.VelBeta <= 0 {
		cfg.VelBeta = def.VelBeta
	}
	if cfg.VelDCutoff <= 0 {
		cfg.VelDCutoff = def.VelDCutoff
	}

	return &VBTTracker{
		cfg:        cfg,
		scale:      scale,
		tilt:       tilt,
		posFilterX: NewOneEuroFilter(cfg.PosMinCutoff, cfg.PosBeta, cfg.PosDCutoff),
		posFilterZ: NewOneEuroFilter(cfg.PosMinCutoff, cfg.PosBeta, cfg.PosDCutoff),
		velFilterX: NewOneEuroFilter(cfg.VelMinCutoff, cfg.VelBeta, cfg.VelDCutoff),
		velFilterZ: NewOneEuroFilter(cfg.VelMinCutoff, cfg.VelBeta, cfg.VelDCutoff),
	}
}

// UpdateCalibration updates the active pixel-to-meter scale and IMU gravity tilt calibration.
// When calibration parameters change, active tracking and filter histories are reset to avoid
// spurious velocity/acceleration spikes caused by coordinate-frame jumps.
func (t *VBTTracker) UpdateCalibration(scale ScaleCalibration, tilt model.CameraTiltCalibration) {
	changed := scale.Valid != t.scale.Valid ||
		scale.PixelsPerMeter != t.scale.PixelsPerMeter ||
		tilt.Valid != t.tilt.Valid ||
		tilt.PitchRad != t.tilt.PitchRad ||
		tilt.RollRad != t.tilt.RollRad
	t.scale = scale
	t.tilt = tilt
	if changed {
		t.Reset()
	}
}

// Reset unlocks the current target and resets all internal filters.
func (t *VBTTracker) Reset() {
	t.locked = false
	t.originPx = model.Vec2{}
	t.lastPx = model.Vec2{}
	t.lastVelPx = model.Vec2{}
	t.lastSeenNS = 0
	t.lastSamplePosM = model.Vec3{}
	t.posFilterX.Reset()
	t.posFilterZ.Reset()
	t.velFilterX.Reset()
	t.velFilterZ.Reset()
}

// Locked reports whether the tracker currently holds a target lock.
func (t *VBTTracker) Locked() bool {
	return t.locked
}

func (t *VBTTracker) activeTrackID() uint64 {
	if !t.locked {
		return 0
	}
	return t.trackID
}

// Update associates the frame's detection boxes with the tracked barbell plate and returns
// the filtered world-frame position, velocity, and acceleration (+Z vertically up).
func (t *VBTTracker) Update(boxes []model.DetectionBox, timestampNS int64) TrackSample {
	if !t.scale.Valid || t.scale.PixelsPerMeter <= 0 {
		t.Reset()
		return TrackSample{TimestampNS: timestampNS}
	}

	// Enforce missing-frame timeout before candidate association so a target reappearing
	// after MaxMissingDurationNS cannot reuse stale lock/filter history.
	if t.locked && timestampNS > t.lastSeenNS && timestampNS-t.lastSeenNS > t.cfg.MaxMissingDurationNS {
		t.Reset()
	}

	bestIdx := t.selectCandidate(boxes, timestampNS)
	if bestIdx < 0 {
		return TrackSample{
			TimestampNS: timestampNS,
			TrackID:     t.activeTrackID(),
			Valid:       false,
			Locked:      t.locked,
			PositionM:   t.lastSamplePosM,
		}
	}

	box := boxes[bestIdx]
	center := box.Center()

	if !t.locked {
		t.locked = true
		t.trackID++
		t.originPx = center
		t.lastPx = center
		t.lastVelPx = model.Vec2{}
		t.lastSeenNS = timestampNS
		t.posFilterX.Reset()
		t.posFilterZ.Reset()
		t.velFilterX.Reset()
		t.velFilterZ.Reset()

		t.posFilterX.Filter(0, timestampNS)
		t.posFilterZ.Filter(0, timestampNS)
		t.velFilterX.Filter(0, timestampNS)
		t.velFilterZ.Filter(0, timestampNS)
		t.lastSamplePosM = model.Vec3{}

		return TrackSample{
			TimestampNS:    timestampNS,
			TrackID:        t.trackID,
			Valid:          true,
			Locked:         true,
			RawPixelCenter: center,
			PositionM:      model.Vec3{},
			Confidence:     box.Confidence,
		}
	}

	// Ignore non-monotonic duplicate timestamps without corrupting filter derivatives.
	if timestampNS <= t.lastSeenNS {
		return TrackSample{
			TimestampNS:    timestampNS,
			TrackID:        t.trackID,
			Valid:          false,
			Locked:         true,
			RawPixelCenter: center,
			PositionM:      t.lastSamplePosM,
			Confidence:     box.Confidence,
		}
	}

	dxPx := center.X - t.originPx.X
	dyPxDown := center.Y - t.originPx.Y
	rawX, rawZ := t.scale.ImageDeltaToWorldMeters(dxPx, dyPxDown, t.tilt)

	posX, rawVelX := t.posFilterX.Filter(rawX, timestampNS)
	posZ, rawVelZ := t.posFilterZ.Filter(rawZ, timestampNS)

	velX, accX := t.velFilterX.Filter(rawVelX, timestampNS)
	velZ, accZ := t.velFilterZ.Filter(rawVelZ, timestampNS)

	dtSec := float64(timestampNS-t.lastSeenNS) / float64(time.Second)
	if dtSec > 0 {
		instVx := (center.X - t.lastPx.X) / dtSec
		instVy := (center.Y - t.lastPx.Y) / dtSec
		// Clamp pixel velocity estimate to a realistic 3.5 m/s ceiling to prevent wild extrapolation.
		maxVelPx := t.scale.MetersToPixels(3.5)
		if spd := math.Hypot(instVx, instVy); spd > maxVelPx && spd > 0 {
			s := maxVelPx / spd
			instVx *= s
			instVy *= s
		}
		t.lastVelPx.X = 0.6*instVx + 0.4*t.lastVelPx.X
		t.lastVelPx.Y = 0.6*instVy + 0.4*t.lastVelPx.Y
	}

	t.lastPx = center
	t.lastSeenNS = timestampNS
	t.lastSamplePosM = model.Vec3{X: posX, Y: 0, Z: posZ}

	return TrackSample{
		TimestampNS:      timestampNS,
		TrackID:          t.trackID,
		Valid:            true,
		Locked:           true,
		RawPixelCenter:   center,
		PositionM:        t.lastSamplePosM,
		VelocityMPS:      model.Vec3{X: velX, Y: 0, Z: velZ},
		AccelerationMPS2: model.Vec3{X: accX, Y: 0, Z: accZ},
		Confidence:       box.Confidence,
	}
}

func (t *VBTTracker) selectCandidate(boxes []model.DetectionBox, timestampNS int64) int {
	if !t.locked {
		bestIdx := -1
		bestConf := -1.0
		for i := range boxes {
			if !t.matchesBox(boxes[i]) {
				continue
			}
			if boxes[i].Confidence > bestConf {
				bestConf = boxes[i].Confidence
				bestIdx = i
			}
		}
		return bestIdx
	}

	// Expand association gate with missing-frame duration and extrapolate predicted center using last pixel velocity.
	dtGapSec := 0.0
	if timestampNS > t.lastSeenNS {
		gapNS := timestampNS - t.lastSeenNS
		if gapNS > t.cfg.MaxMissingDurationNS {
			gapNS = t.cfg.MaxMissingDurationNS
		}
		dtGapSec = float64(gapNS) / float64(time.Second)
	}

	gateM := t.cfg.MaxGateDistanceM + t.cfg.MaxGateExpansionSpeedMPS*dtGapSec
	if gateM > t.cfg.MaxDynamicGateDistanceM {
		gateM = t.cfg.MaxDynamicGateDistanceM
	}
	gatePx := t.scale.MetersToPixels(gateM)
	gateSq := gatePx * gatePx

	maxAbsPx := t.scale.MetersToPixels(t.cfg.MaxDynamicGateDistanceM)
	maxAbsSq := maxAbsPx * maxAbsPx

	predDx := t.lastVelPx.X * dtGapSec
	predDy := t.lastVelPx.Y * dtGapSec
	if predNorm := math.Hypot(predDx, predDy); predNorm > maxAbsPx && predNorm > 0 {
		s := maxAbsPx / predNorm
		predDx *= s
		predDy *= s
	}
	predX := t.lastPx.X + predDx
	predY := t.lastPx.Y + predDy

	bestIdx := -1
	bestDistSq := math.Inf(1)

	for i := range boxes {
		if !t.matchesBox(boxes[i]) {
			continue
		}
		c := boxes[i].Center()

		// Enforce hard upper bound relative to last confirmed plate position to reject distant rack plates.
		lastDx := c.X - t.lastPx.X
		lastDy := c.Y - t.lastPx.Y
		lastDistSq := lastDx*lastDx + lastDy*lastDy
		if lastDistSq > maxAbsSq {
			continue
		}

		predErrX := c.X - predX
		predErrY := c.Y - predY
		predDistSq := predErrX*predErrX + predErrY*predErrY

		// Accept candidates close to either the velocity-predicted center or the last confirmed center
		// (handles both fast continuous motion and turnaround decelerations across brief occlusions).
		effDistSq := predDistSq
		if lastDistSq < effDistSq {
			effDistSq = lastDistSq
		}
		if effDistSq > gateSq {
			continue
		}
		if effDistSq < bestDistSq || (effDistSq == bestDistSq && bestIdx >= 0 && boxes[i].Confidence > boxes[bestIdx].Confidence) {
			bestDistSq = effDistSq
			bestIdx = i
		}
	}
	return bestIdx
}

func (t *VBTTracker) matchesBox(box model.DetectionBox) bool {
	if box.Confidence < t.cfg.MinConfidence || math.IsNaN(box.Confidence) {
		return false
	}
	if box.Width() <= 0 || box.Height() <= 0 {
		return false
	}
	if len(t.cfg.TargetLabels) == 0 {
		return true
	}
	for _, label := range t.cfg.TargetLabels {
		if box.Label == label {
			return true
		}
	}
	return false
}
