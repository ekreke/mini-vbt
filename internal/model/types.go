package model

import (
	"errors"
	"fmt"
	"math"
)

const (
	// GravityMPS2 is standard gravitational acceleration in m/s^2 along world +Z.
	GravityMPS2 = 9.80665

	// DefaultPlateDiameterM is the IPF/IWF standard barbell plate diameter (450mm).
	DefaultPlateDiameterM = 0.450

	// MaxFrameWidth and MaxFrameHeight bound single-frame geometry against malformed metadata.
	MaxFrameWidth  = 4096
	MaxFrameHeight = 4096

	// MaxFrameBytes bounds a single frame buffer to 32 MiB to respect the 45 MB board RAM budget.
	MaxFrameBytes = 32 * 1024 * 1024

	// maxTiltCorrectionCosPitch clamps cos(pitch) at 60 deg to avoid extreme noise amplification.
	minTiltCorrectionCosPitch = 0.5
)

// Vec2 represents a 2D vector in pixels or meters.
type Vec2 struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

// Vec3 represents a 3D vector in the world coordinate system (+Z vertically up).
// Units depend on context: meters (m), meters/second (m/s), or meters/second^2 (m/s^2).
type Vec3 struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	Z float64 `json:"z"`
}

// Norm returns the Euclidean magnitude of the vector.
func (v Vec3) Norm() float64 {
	return math.Sqrt(v.X*v.X + v.Y*v.Y + v.Z*v.Z)
}

// PixelFormat identifies raw image buffer encoding.
type PixelFormat string

const (
	PixelFormatUnknown PixelFormat = ""
	PixelFormatRGB24   PixelFormat = "rgb24"
	PixelFormatNV12    PixelFormat = "nv12"
)

// FrameBytes returns the exact byte length of a single frame for the given format and dimensions,
// enforcing integer-overflow checks and the board single-frame memory ceiling.
func (f PixelFormat) FrameBytes(width, height int) (int, error) {
	if width <= 0 || height <= 0 {
		return 0, fmt.Errorf("invalid frame dimensions %dx%d", width, height)
	}
	if width > MaxFrameWidth || height > MaxFrameHeight {
		return 0, fmt.Errorf("frame dimensions %dx%d exceed limit %dx%d", width, height, MaxFrameWidth, MaxFrameHeight)
	}

	w := int64(width)
	h := int64(height)
	if w > math.MaxInt64/h {
		return 0, fmt.Errorf("frame pixel count overflows int64 for %dx%d", width, height)
	}
	pixels := w * h

	var total int64
	switch f {
	case PixelFormatRGB24:
		if pixels > math.MaxInt64/3 {
			return 0, fmt.Errorf("rgb24 frame size overflows int64 for %dx%d", width, height)
		}
		total = pixels * 3
	case PixelFormatNV12:
		if width%2 != 0 || height%2 != 0 {
			return 0, fmt.Errorf("nv12 requires even dimensions, got %dx%d", width, height)
		}
		if pixels > math.MaxInt64/3 {
			return 0, fmt.Errorf("nv12 frame size overflows int64 for %dx%d", width, height)
		}
		total = (pixels * 3) / 2
	default:
		return 0, fmt.Errorf("unsupported pixel format %q", f)
	}

	if total > MaxFrameBytes || total > math.MaxInt {
		return 0, fmt.Errorf("frame size %d bytes exceeds limit %d bytes", total, MaxFrameBytes)
	}
	return int(total), nil
}

// StrideBytes returns the row stride in bytes for the primary plane.
func (f PixelFormat) StrideBytes(width int) int {
	switch f {
	case PixelFormatRGB24:
		return width * 3
	case PixelFormatNV12:
		return width
	default:
		return 0
	}
}

// Frame holds a single raw video frame. Callers may reuse Frame.Data across reads
// to keep hot-path heap allocations at zero.
type Frame struct {
	// SourceIndex identifies the raw replay frame even when Seek preserves Seq.
	SourceIndex    int
	HasSourceIndex bool
	Seq            uint64
	TimestampNS    int64
	Width          int
	Height         int
	Format         PixelFormat
	Stride         int
	Data           []byte
}

// PoseTopology identifies the keypoint index schema of a PoseResult.
type PoseTopology string

const (
	PoseTopologyUnknown PoseTopology = ""
	PoseTopologyCOCO17  PoseTopology = "coco17"
	PoseTopologyHalpe26 PoseTopology = "halpe26"
)

// Keypoint represents one human skeleton keypoint in image coordinates.
type Keypoint struct {
	ID         int     `json:"id"`
	X          float64 `json:"x"`
	Y          float64 `json:"y"`
	Confidence float64 `json:"confidence"`
}

// PoseResult holds a full-body pose inference output for a frame.
type PoseResult struct {
	TimestampNS int64        `json:"timestamp_ns"`
	Topology    PoseTopology `json:"topology,omitempty"`
	Keypoints   []Keypoint   `json:"keypoints"`
	Score       float64      `json:"score"`
}

// DetectionBox represents a 2D object detection bounding box in pixel coordinates.
type DetectionBox struct {
	ClassID    int     `json:"class_id"`
	Label      string  `json:"label"`
	X1         float64 `json:"x1"`
	Y1         float64 `json:"y1"`
	X2         float64 `json:"x2"`
	Y2         float64 `json:"y2"`
	Confidence float64 `json:"confidence"`
}

// Center returns the bounding box center in pixels.
func (b DetectionBox) Center() Vec2 {
	return Vec2{
		X: (b.X1 + b.X2) * 0.5,
		Y: (b.Y1 + b.Y2) * 0.5,
	}
}

// Width returns the bounding box width in pixels.
func (b DetectionBox) Width() float64 {
	return b.X2 - b.X1
}

// Height returns the bounding box height in pixels.
func (b DetectionBox) Height() float64 {
	return b.Y2 - b.Y1
}

// IMUSample holds one 6-axis IMU sample in the camera body frame.
// Camera body frame convention: +X right, +Y forward (optical axis), +Z camera top.
// When resting level, AccelMPS2 reads approximately (0, 0, +9.80665).
type IMUSample struct {
	TimestampNS int64 `json:"timestamp_ns"`
	AccelMPS2   Vec3  `json:"accel_mps2"`
	GyroRadPS   Vec3  `json:"gyro_radps"`
}

// CameraTiltCalibration captures static camera pitch (up/down tilt) and roll (lateral tilt)
// estimated from resting IMU gravity samples so visual displacement can be projected
// onto the true world +Z vertical axis.
type CameraTiltCalibration struct {
	PitchRad       float64 `json:"pitch_rad"`
	RollRad        float64 `json:"roll_rad"`
	GravityUnit    Vec3    `json:"gravity_unit"`
	SampleCount    int     `json:"sample_count"`
	CalibratedAtNS int64   `json:"calibrated_at_ns"`
	Valid          bool    `json:"valid"`
}

// GravityUnitFromTilt computes the expected resting unit gravity vector in camera frame
// for a given pitch (positive = tilted upward) and roll (positive = tilted clockwise right).
func GravityUnitFromTilt(pitchRad, rollRad float64) Vec3 {
	cosPitch := math.Cos(pitchRad)
	return Vec3{
		X: math.Sin(rollRad) * cosPitch,
		Y: -math.Sin(pitchRad),
		Z: math.Cos(rollRad) * cosPitch,
	}
}

// EstimateTiltFromGravity averages resting IMU accelerometer samples to estimate
// static camera pitch and roll relative to true world +Z vertical.
func EstimateTiltFromGravity(samples []IMUSample, calibratedAtNS int64) (CameraTiltCalibration, error) {
	if len(samples) == 0 {
		return CameraTiltCalibration{}, errors.New("at least one IMU sample is required")
	}

	var sum Vec3
	validCount := 0
	for _, s := range samples {
		n := s.AccelMPS2.Norm()
		if n < 0.1 || math.IsNaN(n) || math.IsInf(n, 0) {
			continue
		}
		sum.X += s.AccelMPS2.X
		sum.Y += s.AccelMPS2.Y
		sum.Z += s.AccelMPS2.Z
		validCount++
	}
	if validCount == 0 {
		return CameraTiltCalibration{}, errors.New("no valid non-zero IMU gravity samples")
	}

	avg := Vec3{
		X: sum.X / float64(validCount),
		Y: sum.Y / float64(validCount),
		Z: sum.Z / float64(validCount),
	}
	norm := avg.Norm()
	if norm < 0.1 {
		return CameraTiltCalibration{}, errors.New("averaged gravity vector magnitude is too small")
	}

	unit := Vec3{
		X: avg.X / norm,
		Y: avg.Y / norm,
		Z: avg.Z / norm,
	}

	pitchRad := math.Atan2(-unit.Y, math.Hypot(unit.X, unit.Z))
	rollRad := math.Atan2(unit.X, unit.Z)

	return CameraTiltCalibration{
		PitchRad:       pitchRad,
		RollRad:        rollRad,
		GravityUnit:    unit,
		SampleCount:    validCount,
		CalibratedAtNS: calibratedAtNS,
		Valid:          true,
	}, nil
}

// PitchDeg returns the estimated pitch angle in degrees.
func (c CameraTiltCalibration) PitchDeg() float64 {
	return c.PitchRad * 180.0 / math.Pi
}

// RollDeg returns the estimated roll angle in degrees.
func (c CameraTiltCalibration) RollDeg() float64 {
	return c.RollRad * 180.0 / math.Pi
}

// CorrectVerticalDisplacement projects an image-plane displacement (dxImg right, dyImgUp up)
// onto the true world +Z vertical axis by removing roll rotation and compensating pitch foreshortening.
// If the calibration is not valid, it returns dyImgUp unchanged.
func (c CameraTiltCalibration) CorrectVerticalDisplacement(dxImg, dyImgUp float64) float64 {
	if !c.Valid {
		return dyImgUp
	}
	// Remove lateral roll tilt in the image plane.
	dyUnrolled := dxImg*math.Sin(c.RollRad) + dyImgUp*math.Cos(c.RollRad)

	// Compensate foreshortening caused by upward/downward camera pitch.
	cosPitch := math.Abs(math.Cos(c.PitchRad))
	if cosPitch < minTiltCorrectionCosPitch {
		cosPitch = minTiltCorrectionCosPitch
	}
	return dyUnrolled / cosPitch
}

// RepPhase represents the repetition state machine phase.
type RepPhase string

const (
	PhaseIdle       RepPhase = "idle"
	PhaseEccentric  RepPhase = "eccentric"
	PhaseConcentric RepPhase = "concentric"
	PhaseLockout    RepPhase = "lockout"
)

// RepMetrics stores VBT kinematics computed for a single completed repetition.
type RepMetrics struct {
	RepIndex            int     `json:"rep_index"`
	MeanVelocityMPS     float64 `json:"mean_velocity_mps"`
	PeakVelocityMPS     float64 `json:"peak_velocity_mps"`
	MeanPowerW          float64 `json:"mean_power_w"`
	PeakPowerW          float64 `json:"peak_power_w"`
	ROMMeters           float64 `json:"rom_m"`
	ConcentricDurationNS int64  `json:"concentric_duration_ns"`
	EccentricDurationNS  int64  `json:"eccentric_duration_ns"`
	VelocityLossPct     float64 `json:"velocity_loss_pct"`
	BarPath             []Vec3  `json:"bar_path,omitempty"`
	CompletedAtNS       int64   `json:"completed_at_ns"`
}

// ROMValidity bitmask flags persisted alongside ROMMeasurement to distinguish
// valid zero readings (e.g. parallel 0.000m squat depth or 0 symmetry score) from occluded joints.
const (
	ROMValidLeftHip uint32 = 1 << iota
	ROMValidRightHip
	ROMValidLeftKnee
	ROMValidRightKnee
	ROMValidLeftAnkle
	ROMValidRightAnkle
	ROMValidLeftShoulder
	ROMValidRightShoulder
	ROMValidSquatDepth
	ROMValidSymmetry
)

// ROMMeasurement stores joint range-of-motion angles derived from pose keypoints.
type ROMMeasurement struct {
	LeftHipDeg       float64 `json:"left_hip_deg"`
	RightHipDeg      float64 `json:"right_hip_deg"`
	LeftKneeDeg      float64 `json:"left_knee_deg"`
	RightKneeDeg     float64 `json:"right_knee_deg"`
	LeftAnkleDeg     float64 `json:"left_ankle_deg"`
	RightAnkleDeg    float64 `json:"right_ankle_deg"`
	LeftShoulderDeg  float64 `json:"left_shoulder_deg"`
	RightShoulderDeg float64 `json:"right_shoulder_deg"`
	SquatDepthM      float64 `json:"squat_depth_m"`
	SymmetryScore    float64 `json:"symmetry_score"`
	TimestampNS      int64   `json:"timestamp_ns"`
	ValidMask        uint32  `json:"valid_mask,omitempty"`
}

// HasValid reports whether all bits in mask are set on this ROMMeasurement.
func (r ROMMeasurement) HasValid(mask uint32) bool {
	return mask != 0 && (r.ValidMask&mask) == mask
}

// LiveTelemetry represents a real-time frame snapshot emitted by the active session.
type LiveTelemetry struct {
	// Revision orders snapshots from one Manager, including transitions back to idle.
	Revision              uint64          `json:"-"`
	SessionID             string          `json:"session_id"`
	SetIndex              int             `json:"set_index"`
	SetActive             bool            `json:"set_active"`
	Phase                 RepPhase        `json:"phase"`
	CompletedReps         int             `json:"completed_reps"`
	InstantVelocityMPS    float64         `json:"instant_velocity_mps"`
	LatestMeanVelocityMPS float64         `json:"latest_mean_velocity_mps"`
	VelocityLossPct       float64         `json:"velocity_loss_pct"`
	StopRecommended       bool            `json:"stop_recommended"`
	BarbellPosition       Vec3            `json:"barbell_position"`
	LatestROM             *ROMMeasurement `json:"latest_rom,omitempty"`
	CameraFPS             float64         `json:"camera_fps"`
	TimestampNS           int64           `json:"timestamp_ns"`
}

// HRSample represents one heart-rate reading (e.g. from Fitbit Air or BLE HR strap).
type HRSample struct {
	SessionID         string `json:"session_id"`
	BPM               int    `json:"bpm"`
	Source            string `json:"source,omitempty"`
	TimestampNS       int64  `json:"timestamp_ns"`
	RecordedAtUnixSec int64  `json:"recorded_at_unix_sec"`
}

// RecoveryAdvice summarizes inter-set readiness and recommended rest duration.
type RecoveryAdvice struct {
	RecommendedRestSeconds int     `json:"recommended_rest_seconds"`
	ReadyForNextSet        bool    `json:"ready_for_next_set"`
	AdviceText             string  `json:"advice_text"`
	CurrentHRBPM           int     `json:"current_hr_bpm,omitempty"`
	HRSource               string  `json:"hr_source,omitempty"`
	HRIsLive               bool    `json:"hr_is_live,omitempty"`
	HRAgeSeconds           int     `json:"hr_age_seconds,omitempty"`
	LastVelocityLossPct    float64 `json:"last_velocity_loss_pct"`
}
