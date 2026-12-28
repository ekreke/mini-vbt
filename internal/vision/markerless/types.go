package markerless

import (
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

// TrackingState represents the lifecycle state of the markerless barbell tracker.
type TrackingState int

const (
	StateUnspecified TrackingState = iota
	StateSearching
	StateUnconfirmed
	StateLocked
	StateCorrecting
	StateLost
)

// String returns the canonical lowercase name of the TrackingState.
func (s TrackingState) String() string {
	switch s {
	case StateUnspecified:
		return "unspecified"
	case StateSearching:
		return "searching"
	case StateUnconfirmed:
		return "unconfirmed"
	case StateLocked:
		return "locked"
	case StateCorrecting:
		return "correcting"
	case StateLost:
		return "lost"
	default:
		return fmt.Sprintf("unknown(%d)", int(s))
	}
}

// DecisionAction indicates what the downstream VBT pipeline should do with a frame decision.
type DecisionAction int

const (
	ActionNone DecisionAction = iota
	ActionRealtimeSample
	ActionHoldCommit
	ActionReleaseCommit
	ActionRetroactiveCommit
	ActionAbortCurrentRep
)

// String returns the canonical lowercase name of the DecisionAction.
func (a DecisionAction) String() string {
	switch a {
	case ActionNone:
		return "none"
	case ActionRealtimeSample:
		return "realtime_sample"
	case ActionHoldCommit:
		return "hold_commit"
	case ActionReleaseCommit:
		return "release_commit"
	case ActionRetroactiveCommit:
		return "retroactive_commit"
	case ActionAbortCurrentRep:
		return "abort_current_rep"
	default:
		return fmt.Sprintf("unknown(%d)", int(a))
	}
}

// Config holds tunable parameters for markerless candidate extraction, tracking, and selection.
type Config struct {
	MaxCandidates            int       `json:"max_candidates"`
	HistoryDurationNS        int64     `json:"history_duration_ns"`
	MaxHistoryFrames         int       `json:"max_history_frames"`
	MinRadiusPx              int       `json:"min_radius_px"`
	MaxRadiusPx              int       `json:"max_radius_px"`
	RadiusStepPx             int       `json:"radius_step_px"`
	AxisRatios               []float64 `json:"axis_ratios"`
	GlobalSearchSlices       int       `json:"global_search_slices"`
	PeriodicReevalIntervalNS int64     `json:"periodic_reeval_interval_ns"`
	SwitchConfirmDurationNS  int64     `json:"switch_confirm_duration_ns"`
	LostTimeoutNS            int64     `json:"lost_timeout_ns"`
	EnableMultiPerson        bool      `json:"enable_multi_person"`
	EnableShoulderAssist     bool      `json:"enable_shoulder_assist"`
	ShoulderAssistMaxHz      float64   `json:"shoulder_assist_max_hz"`
	EnableStructureEvidence  bool      `json:"enable_structure_evidence"`
	EnableMotionEvidence     bool      `json:"enable_motion_evidence"`
	EnablePeriodicReeval     bool      `json:"enable_periodic_reeval"`
	HubMinVisibility         float64   `json:"hub_min_visibility"`
	CenterSelectWindowNS     int64     `json:"center_select_window_ns"`
	CenterAmbiguityMargin    float64   `json:"center_ambiguity_margin"`
	LifterAbsentTimeoutNS    int64     `json:"lifter_absent_timeout_ns"`
	PlateDiameterM           float64   `json:"plate_diameter_m"`
}

// DefaultConfig returns the production baseline configuration for 640x480@30FPS board execution.
func DefaultConfig() Config {
	return Config{
		MaxCandidates:            24,
		HistoryDurationNS:        int64(8 * time.Second),
		MaxHistoryFrames:         240,
		MinRadiusPx:              18,
		MaxRadiusPx:              96,
		RadiusStepPx:             4,
		AxisRatios:               []float64{0.58, 0.72, 0.85, 1.0},
		GlobalSearchSlices:       4,
		PeriodicReevalIntervalNS: int64(300 * time.Millisecond),
		SwitchConfirmDurationNS:  int64(250 * time.Millisecond),
		LostTimeoutNS:            int64(500 * time.Millisecond),
		EnableMultiPerson:        false,
		EnableShoulderAssist:     false,
		ShoulderAssistMaxHz:      6.0,
		EnableStructureEvidence:  true,
		EnableMotionEvidence:     true,
		EnablePeriodicReeval:     true,
		HubMinVisibility:         0.25,
		CenterSelectWindowNS:     int64(400 * time.Millisecond),
		CenterAmbiguityMargin:    0.08,
		LifterAbsentTimeoutNS:    int64(800 * time.Millisecond),
		PlateDiameterM:           model.DefaultPlateDiameterM,
	}
}

// Validate checks that all Config fields are within safe, finite bounds.
func (c Config) Validate() error {
	if c.MaxCandidates <= 0 {
		return fmt.Errorf("markerless: max_candidates must be > 0, got %d", c.MaxCandidates)
	}
	if c.HistoryDurationNS <= 0 {
		return fmt.Errorf("markerless: history_duration_ns must be > 0, got %d", c.HistoryDurationNS)
	}
	if c.MaxHistoryFrames <= 0 {
		return fmt.Errorf("markerless: max_history_frames must be > 0, got %d", c.MaxHistoryFrames)
	}
	if c.MinRadiusPx < 4 {
		return fmt.Errorf("markerless: min_radius_px must be >= 4, got %d", c.MinRadiusPx)
	}
	if c.MaxRadiusPx < c.MinRadiusPx {
		return fmt.Errorf("markerless: max_radius_px (%d) must be >= min_radius_px (%d)", c.MaxRadiusPx, c.MinRadiusPx)
	}
	if c.RadiusStepPx <= 0 {
		return fmt.Errorf("markerless: radius_step_px must be > 0, got %d", c.RadiusStepPx)
	}
	if len(c.AxisRatios) == 0 {
		return errors.New("markerless: axis_ratios must not be empty")
	}
	for i, r := range c.AxisRatios {
		if math.IsNaN(r) || math.IsInf(r, 0) || r <= 0 || r > 1.0 {
			return fmt.Errorf("markerless: axis_ratios[%d] must be in (0, 1], got %v", i, r)
		}
	}
	if c.GlobalSearchSlices <= 0 {
		return fmt.Errorf("markerless: global_search_slices must be > 0, got %d", c.GlobalSearchSlices)
	}
	if c.PeriodicReevalIntervalNS <= 0 {
		return fmt.Errorf("markerless: periodic_reeval_interval_ns must be > 0, got %d", c.PeriodicReevalIntervalNS)
	}
	if c.SwitchConfirmDurationNS < 0 {
		return fmt.Errorf("markerless: switch_confirm_duration_ns must be >= 0, got %d", c.SwitchConfirmDurationNS)
	}
	if c.LostTimeoutNS <= 0 {
		return fmt.Errorf("markerless: lost_timeout_ns must be > 0, got %d", c.LostTimeoutNS)
	}
	if math.IsNaN(c.ShoulderAssistMaxHz) || math.IsInf(c.ShoulderAssistMaxHz, 0) || c.ShoulderAssistMaxHz < 0 {
		return fmt.Errorf("markerless: shoulder_assist_max_hz must be finite and >= 0, got %v", c.ShoulderAssistMaxHz)
	}
	if c.EnableShoulderAssist && c.ShoulderAssistMaxHz <= 0 {
		return fmt.Errorf("markerless: shoulder_assist_max_hz must be > 0 when enable_shoulder_assist is true, got %v", c.ShoulderAssistMaxHz)
	}
	if math.IsNaN(c.HubMinVisibility) || math.IsInf(c.HubMinVisibility, 0) || c.HubMinVisibility < 0 || c.HubMinVisibility > 1.0 {
		return fmt.Errorf("markerless: hub_min_visibility must be in [0, 1], got %v", c.HubMinVisibility)
	}
	if c.CenterSelectWindowNS < 0 {
		return fmt.Errorf("markerless: center_select_window_ns must be >= 0, got %d", c.CenterSelectWindowNS)
	}
	if math.IsNaN(c.CenterAmbiguityMargin) || math.IsInf(c.CenterAmbiguityMargin, 0) || c.CenterAmbiguityMargin < 0 || c.CenterAmbiguityMargin > 1.0 {
		return fmt.Errorf("markerless: center_ambiguity_margin must be in [0, 1], got %v", c.CenterAmbiguityMargin)
	}
	if c.LifterAbsentTimeoutNS <= 0 {
		return fmt.Errorf("markerless: lifter_absent_timeout_ns must be > 0, got %d", c.LifterAbsentTimeoutNS)
	}
	if math.IsNaN(c.PlateDiameterM) || math.IsInf(c.PlateDiameterM, 0) || c.PlateDiameterM <= 0 {
		return fmt.Errorf("markerless: plate_diameter_m must be positive finite, got %v", c.PlateDiameterM)
	}
	return nil
}

// ActiveROI describes the non-letterboxed active image region [X0, X1) x [Y0, Y1)
// and its geometric center.
type ActiveROI struct {
	X0      int     `json:"x0"`
	Y0      int     `json:"y0"`
	X1      int     `json:"x1"`
	Y1      int     `json:"y1"`
	CenterX float64 `json:"center_x"`
	CenterY float64 `json:"center_y"`
	Valid   bool    `json:"valid"`
}

// Width returns the horizontal span of the active ROI in pixels.
func (r ActiveROI) Width() int {
	if r.X1 <= r.X0 {
		return 0
	}
	return r.X1 - r.X0
}

// Height returns the vertical span of the active ROI in pixels.
func (r ActiveROI) Height() int {
	if r.Y1 <= r.Y0 {
		return 0
	}
	return r.Y1 - r.Y0
}

// Contains reports whether pixel coordinate (x, y) lies inside the active ROI.
func (r ActiveROI) Contains(x, y float64) bool {
	return r.Valid && x >= float64(r.X0) && x < float64(r.X1) && y >= float64(r.Y0) && y < float64(r.Y1)
}

// RawCandidate represents one geometric plate/ellipse candidate extracted from a single frame.
type RawCandidate struct {
	CX               float64            `json:"cx"`
	CY               float64            `json:"cy"`
	MajorRadiusPx    float64            `json:"major_radius_px"`
	AxisRatio        float64            `json:"axis_ratio"`
	EdgeScore        float64            `json:"edge_score"`
	SectorSupport    [12]float64        `json:"sector_support"`
	HubScore         float64            `json:"hub_score"`
	HubVisibility    float64            `json:"hub_visibility"`
	ForegroundMotion float64            `json:"foreground_motion,omitempty"`
	Box              model.DetectionBox `json:"box"`
}

// TrackObservation records one frame's observation (measured or predicted) for a candidate track.
type TrackObservation struct {
	TimestampNS      int64              `json:"timestamp_ns"`
	SourceFrameIndex int                `json:"source_frame_index"`
	Measured         bool               `json:"measured"`
	Box              model.DetectionBox `json:"box"`
	MajorRadiusPx    float64            `json:"major_radius_px"`
	AxisRatio        float64            `json:"axis_ratio"`
	EdgeScore        float64            `json:"edge_score"`
	StructureScore   float64            `json:"structure_score"`
	MotionScore      float64            `json:"motion_score"`
	TotalScore       float64            `json:"total_score"`
}

// PersonCandidate represents a detected person and optional upper-body keypoints for lifter selection
// and low-rate shoulder-motion assistance.
type PersonCandidate struct {
	ID            int                `json:"id"`
	Box           model.DetectionBox `json:"box"`
	Score         float64            `json:"score"`
	LeftShoulder  model.Keypoint     `json:"left_shoulder,omitempty"`
	RightShoulder model.Keypoint     `json:"right_shoulder,omitempty"`
	LeftWrist     model.Keypoint     `json:"left_wrist,omitempty"`
	RightWrist    model.Keypoint     `json:"right_wrist,omitempty"`
	Pose          *model.PoseResult  `json:"pose,omitempty"`
}

// PersonProvider supplies person detections (and optional pose keypoints) for a video frame.
type PersonProvider interface {
	DetectPeople(frame *model.Frame) ([]PersonCandidate, error)
}

// Decision summarizes the tracker output for a single frame, including state transitions,
// real-time emission, retroactive replay payloads, and auto-scale updates.
type Decision struct {
	State          TrackingState            `json:"state"`
	Action         DecisionAction           `json:"action"`
	VelocityValid  bool                     `json:"velocity_valid"`
	ActiveTrackID  int                      `json:"active_track_id"`
	Confidence     float64                  `json:"confidence"`
	RealtimeBox    *model.DetectionBox      `json:"realtime_box,omitempty"`
	AutoScale      *vision.ScaleCalibration `json:"auto_scale,omitempty"`
	ReplayTrackID  int                      `json:"replay_track_id,omitempty"`
	ReplayObs      []TrackObservation       `json:"replay_obs,omitempty"`
	SelectedLifter *PersonCandidate         `json:"selected_lifter,omitempty"`
}
