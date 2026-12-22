package kinematics

import (
	"math"

	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

const (
	// DefaultSymmetryPenaltyPerDeg converts average left-right joint angle discrepancy (deg)
	// into a 0-100 symmetry score: 5 deg avg diff -> 90 score; >= 50 deg -> 0 score.
	DefaultSymmetryPenaltyPerDeg = 2.0
)

// ROMEngineConfig configures joint angle and bilateral symmetry evaluation.
type ROMEngineConfig struct {
	SymmetryPenaltyPerDeg float64
}

// DefaultROMEngineConfig returns default parameters for ROM evaluation.
func DefaultROMEngineConfig() ROMEngineConfig {
	return ROMEngineConfig{
		SymmetryPenaltyPerDeg: DefaultSymmetryPenaltyPerDeg,
	}
}

// ROMValidity records which joints and aggregate metrics had sufficient keypoint confidence.
type ROMValidity struct {
	LeftHip       bool
	RightHip      bool
	LeftKnee      bool
	RightKnee     bool
	LeftAnkle     bool
	RightAnkle    bool
	LeftShoulder  bool
	RightShoulder bool
	SquatDepth    bool
	Symmetry      bool
	SymmetryPairs int
}

// Mask encodes per-metric validity flags into a persistent bitmask.
func (v ROMValidity) Mask() uint32 {
	var mask uint32
	if v.LeftHip {
		mask |= model.ROMValidLeftHip
	}
	if v.RightHip {
		mask |= model.ROMValidRightHip
	}
	if v.LeftKnee {
		mask |= model.ROMValidLeftKnee
	}
	if v.RightKnee {
		mask |= model.ROMValidRightKnee
	}
	if v.LeftAnkle {
		mask |= model.ROMValidLeftAnkle
	}
	if v.RightAnkle {
		mask |= model.ROMValidRightAnkle
	}
	if v.LeftShoulder {
		mask |= model.ROMValidLeftShoulder
	}
	if v.RightShoulder {
		mask |= model.ROMValidRightShoulder
	}
	if v.SquatDepth {
		mask |= model.ROMValidSquatDepth
	}
	if v.Symmetry {
		mask |= model.ROMValidSymmetry
	}
	return mask
}

// ROMResult pairs the contract ROMMeasurement with per-joint validity flags for occlusion handling.
type ROMResult struct {
	Measurement model.ROMMeasurement
	Valid       ROMValidity
}

// ROMEngine evaluates hip, knee, ankle (Halpe-26 foot), and shoulder angles, squat depth,
// and bilateral symmetry from parsed skeleton poses.
type ROMEngine struct {
	cfg ROMEngineConfig
}

// NewROMEngine creates a ROMEngine with the provided configuration.
func NewROMEngine(cfg ROMEngineConfig) *ROMEngine {
	if cfg.SymmetryPenaltyPerDeg <= 0 {
		cfg.SymmetryPenaltyPerDeg = DefaultSymmetryPenaltyPerDeg
	}
	return &ROMEngine{cfg: cfg}
}

// Evaluate computes joint angles, world +Z squat depth, and bilateral symmetry from pose.
// For Halpe-26 inputs, ankle dorsiflexion is measured directly via Knee-Ankle-BigToe (falling back to SmallToe).
// For legacy COCO17 inputs without foot keypoints, ankle validity remains false rather than fabricating values.
func (e *ROMEngine) Evaluate(pose vision.ParsedPose, scale vision.ScaleCalibration, tilt model.CameraTiltCalibration) ROMResult {
	res := ROMResult{
		Measurement: model.ROMMeasurement{
			TimestampNS: pose.TimestampNS,
		},
	}

	// Hip angles: Shoulder - Hip - Knee.
	if deg, ok := evalTripletAngle(pose, vision.KPLeftShoulder, vision.KPLeftHip, vision.KPLeftKnee); ok {
		res.Measurement.LeftHipDeg = deg
		res.Valid.LeftHip = true
	}
	if deg, ok := evalTripletAngle(pose, vision.KPRightShoulder, vision.KPRightHip, vision.KPRightKnee); ok {
		res.Measurement.RightHipDeg = deg
		res.Valid.RightHip = true
	}

	// Knee angles: Hip - Knee - Ankle.
	if deg, ok := evalTripletAngle(pose, vision.KPLeftHip, vision.KPLeftKnee, vision.KPLeftAnkle); ok {
		res.Measurement.LeftKneeDeg = deg
		res.Valid.LeftKnee = true
	}
	if deg, ok := evalTripletAngle(pose, vision.KPRightHip, vision.KPRightKnee, vision.KPRightAnkle); ok {
		res.Measurement.RightKneeDeg = deg
		res.Valid.RightKnee = true
	}

	// Shoulder angles: Elbow - Shoulder - Hip.
	if deg, ok := evalTripletAngle(pose, vision.KPLeftElbow, vision.KPLeftShoulder, vision.KPLeftHip); ok {
		res.Measurement.LeftShoulderDeg = deg
		res.Valid.LeftShoulder = true
	}
	if deg, ok := evalTripletAngle(pose, vision.KPRightElbow, vision.KPRightShoulder, vision.KPRightHip); ok {
		res.Measurement.RightShoulderDeg = deg
		res.Valid.RightShoulder = true
	}

	// Ankle angles (Halpe-26): Knee - Ankle - BigToe (fallback to SmallToe if BigToe occluded).
	if deg, ok := evalAnkleAngle(pose, vision.KPLeftKnee, vision.KPLeftAnkle, vision.KPLeftBigToe, vision.KPLeftSmallToe); ok {
		res.Measurement.LeftAnkleDeg = deg
		res.Valid.LeftAnkle = true
	}
	if deg, ok := evalAnkleAngle(pose, vision.KPRightKnee, vision.KPRightAnkle, vision.KPRightBigToe, vision.KPRightSmallToe); ok {
		res.Measurement.RightAnkleDeg = deg
		res.Valid.RightAnkle = true
	}

	// Squat depth: hip height relative to knee height along world +Z (negative means below parallel).
	if scale.Valid && scale.PixelsPerMeter > 0 {
		leftDepth, leftOK := evalSideSquatDepth(pose, vision.KPLeftHip, vision.KPLeftKnee, scale, tilt)
		rightDepth, rightOK := evalSideSquatDepth(pose, vision.KPRightHip, vision.KPRightKnee, scale, tilt)
		switch {
		case leftOK && rightOK:
			res.Measurement.SquatDepthM = 0.5 * (leftDepth + rightDepth)
			res.Valid.SquatDepth = true
		case leftOK:
			res.Measurement.SquatDepthM = leftDepth
			res.Valid.SquatDepth = true
		case rightOK:
			res.Measurement.SquatDepthM = rightDepth
			res.Valid.SquatDepth = true
		}
	}

	// Bilateral symmetry: evaluated only across joint pairs where both left and right sides are valid.
	diffSum := 0.0
	pairs := 0
	if res.Valid.LeftHip && res.Valid.RightHip {
		diffSum += math.Abs(res.Measurement.LeftHipDeg - res.Measurement.RightHipDeg)
		pairs++
	}
	if res.Valid.LeftKnee && res.Valid.RightKnee {
		diffSum += math.Abs(res.Measurement.LeftKneeDeg - res.Measurement.RightKneeDeg)
		pairs++
	}
	if res.Valid.LeftAnkle && res.Valid.RightAnkle {
		diffSum += math.Abs(res.Measurement.LeftAnkleDeg - res.Measurement.RightAnkleDeg)
		pairs++
	}
	if res.Valid.LeftShoulder && res.Valid.RightShoulder {
		diffSum += math.Abs(res.Measurement.LeftShoulderDeg - res.Measurement.RightShoulderDeg)
		pairs++
	}

	if pairs > 0 {
		avgDiff := diffSum / float64(pairs)
		score := 100.0 - avgDiff*e.cfg.SymmetryPenaltyPerDeg
		if score < 0 {
			score = 0
		} else if score > 100 {
			score = 100
		}
		res.Measurement.SymmetryScore = score
		res.Valid.Symmetry = true
		res.Valid.SymmetryPairs = pairs
	}

	res.Measurement.ValidMask = res.Valid.Mask()
	return res
}

func evalTripletAngle(pose vision.ParsedPose, aID, vertexID, cID int) (float64, bool) {
	a, okA := pose.Joint(aID)
	v, okV := pose.Joint(vertexID)
	c, okC := pose.Joint(cID)
	if !okA || !okV || !okC {
		return 0, false
	}
	return jointAngleDeg(a, v, c)
}

func evalAnkleAngle(pose vision.ParsedPose, kneeID, ankleID, bigToeID, smallToeID int) (float64, bool) {
	if deg, ok := evalTripletAngle(pose, kneeID, ankleID, bigToeID); ok {
		return deg, true
	}
	return evalTripletAngle(pose, kneeID, ankleID, smallToeID)
}

func evalSideSquatDepth(pose vision.ParsedPose, hipID, kneeID int, scale vision.ScaleCalibration, tilt model.CameraTiltCalibration) (float64, bool) {
	hip, okH := pose.Joint(hipID)
	knee, okK := pose.Joint(kneeID)
	if !okH || !okK {
		return 0, false
	}
	_, dzM := scale.ImageDeltaToWorldMeters(hip.X-knee.X, hip.Y-knee.Y, tilt)
	return dzM, true
}

// jointAngleDeg returns the interior angle (degrees in [0, 180]) formed at vertex by rays vertex->a and vertex->c.
func jointAngleDeg(a, vertex, c model.Keypoint) (float64, bool) {
	v1x := a.X - vertex.X
	v1y := a.Y - vertex.Y
	v2x := c.X - vertex.X
	v2y := c.Y - vertex.Y

	n1 := math.Hypot(v1x, v1y)
	n2 := math.Hypot(v2x, v2y)
	if n1 < 1e-6 || n2 < 1e-6 {
		return 0, false
	}

	cosTheta := (v1x*v2x + v1y*v2y) / (n1 * n2)
	if cosTheta < -1.0 {
		cosTheta = -1.0
	} else if cosTheta > 1.0 {
		cosTheta = 1.0
	}
	return math.Acos(cosTheta) * 180.0 / math.Pi, true
}
