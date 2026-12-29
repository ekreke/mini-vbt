package coach

import "github.com/ekreke/mini-vbt/internal/model"

// EventKind categorizes real-time coaching, telemetry, and health events emitted by the coach subsystem.
type EventKind string

const (
	EventRepCompleted      EventKind = "rep_completed"
	EventVLStopRecommended EventKind = "vl_stop_recommended"
	EventSetReviewed       EventKind = "set_reviewed"
	EventCoachReply        EventKind = "coach_reply"
	EventRestReady         EventKind = "rest_ready"
	EventHealthSync        EventKind = "health_sync"
	EventRealtimeState     EventKind = "realtime_state"
)

// Keyframe tag constants identify the training lifecycle moment at which a keyframe was captured.
const (
	KeyframeTagLive      = "live"
	KeyframeTagRepBottom = "rep_bottom"
	KeyframeTagRepPeak   = "rep_peak"
	KeyframeTagSetEnd    = "set_end"
)

// Target zone constants classify the velocity-based strength/power adaptation zone.
const (
	TargetZoneStrengthHeavy       = "strength_heavy"
	TargetZoneHypertrophyStrength = "hypertrophy_strength"
	TargetZonePowerSpeed          = "power_speed"
)

// LoadPrescription holds an autoregulated next-set load and rest recommendation derived from VBT and readiness data.
type LoadPrescription struct {
	Exercise                model.ExerciseType `json:"exercise"`
	CustomExerciseName      string             `json:"custom_exercise_name,omitempty"`
	CurrentLoadKg           float64            `json:"current_load_kg"`
	SuggestedLoadKg         float64            `json:"suggested_load_kg"`
	DeltaLoadKg             float64            `json:"delta_load_kg"`
	SuggestedRestSec        int                `json:"suggested_rest_sec"`
	TargetMinVelocityMPS    float64            `json:"target_min_velocity_mps"`
	TargetMaxVelocityMPS    float64            `json:"target_max_velocity_mps"`
	AchievedMeanVelocityMPS float64            `json:"achieved_mean_velocity_mps"`
	VelocityLossPct         float64            `json:"velocity_loss_pct"`
	TargetZone              string             `json:"target_zone"`
	Rationale               string             `json:"rationale"`
	Confidence              string             `json:"confidence"`
	HealthAdjusted          bool               `json:"health_adjusted"`
	Applied                 bool               `json:"applied"`
}

// ReadinessContext is a lightweight, package-decoupled snapshot of biometric readiness used to modulate VBT prescriptions.
type ReadinessContext struct {
	Available        bool    `json:"available"`
	ReadinessScore   int     `json:"readiness_score"`
	ReadinessLevel   string  `json:"readiness_level,omitempty"`
	LatestHRBPM      int     `json:"latest_hr_bpm,omitempty"`
	RestingHRBPM     int     `json:"resting_hr_bpm,omitempty"`
	HRVRMSSDMS       float64 `json:"hrv_rmssd_ms,omitempty"`
	SleepDurationMin int     `json:"sleep_duration_min,omitempty"`
	IsStale          bool    `json:"is_stale,omitempty"`
	Guidance         string  `json:"guidance,omitempty"`
}

// ToolExecutionTrace records one tool invocation performed during an agent turn for observability and UI display.
type ToolExecutionTrace struct {
	Name          string `json:"name"`
	ArgumentsJSON string `json:"arguments_json,omitempty"`
	ResultJSON    string `json:"result_json,omitempty"`
	Error         string `json:"error,omitempty"`
	DurationMS    int64  `json:"duration_ms"`
}

// CoachEvent represents a structured notification broadcast to Web clients, LCD toasts, and audio pipelines.
type CoachEvent struct {
	ID               string               `json:"id"`
	Kind             EventKind            `json:"kind"`
	TimestampNS      int64                `json:"timestamp_ns"`
	TimestampUnixSec int64                `json:"timestamp_unix_sec"`
	SessionID        string               `json:"session_id,omitempty"`
	SetIndex         int                  `json:"set_index,omitempty"`
	RepIndex         int                  `json:"rep_index,omitempty"`
	Text             string               `json:"text,omitempty"`
	Toast            string               `json:"toast,omitempty"`
	Urgent           bool                 `json:"urgent,omitempty"`
	AudioID          string               `json:"audio_id,omitempty"`
	KeyframeIDs      []string             `json:"keyframe_ids,omitempty"`
	Prescription     *LoadPrescription    `json:"prescription,omitempty"`
	ExecutedTools    []ToolExecutionTrace `json:"executed_tools,omitempty"`
	Meta             map[string]any       `json:"meta,omitempty"`
}

// KeyframeRecord stores metadata and raw JPEG bytes for a captured training video keyframe.
type KeyframeRecord struct {
	ID                string `json:"id"`
	SessionID         string `json:"session_id,omitempty"`
	SetIndex          int    `json:"set_index,omitempty"`
	RepIndex          int    `json:"rep_index,omitempty"`
	Tag               string `json:"tag"`
	Width             int    `json:"width"`
	Height            int    `json:"height"`
	CapturedAtNS      int64  `json:"captured_at_ns"`
	CapturedAtUnixSec int64  `json:"captured_at_unix_sec"`
	JPEG              []byte `json:"-"`
}

// ChatInput carries a user coaching turn sent to the REST CoachAgent.
type ChatInput struct {
	SessionID             string   `json:"session_id,omitempty"`
	Message               string   `json:"message"`
	IncludeLiveFrame      bool     `json:"include_live_frame,omitempty"`
	KeyframeIDs           []string `json:"keyframe_ids,omitempty"`
	Speak                 bool     `json:"speak,omitempty"`
	AutoApplyPrescription bool     `json:"auto_apply_prescription,omitempty"`
}

// ChatResult encapsulates the CoachAgent response, optional prescription, tool traces, and emitted event.
type ChatResult struct {
	Reply         string               `json:"reply"`
	Toast         string               `json:"toast,omitempty"`
	AudioID       string               `json:"audio_id,omitempty"`
	KeyframeIDs   []string             `json:"keyframe_ids,omitempty"`
	Prescription  *LoadPrescription    `json:"prescription,omitempty"`
	ExecutedTools []ToolExecutionTrace `json:"executed_tools,omitempty"`
	Event         *CoachEvent          `json:"event,omitempty"`
	Model         string               `json:"model,omitempty"`
	FallbackUsed  bool                 `json:"fallback_used,omitempty"`
}

// SetReviewInput bundles the completed set summary, configuration, history, ROM, and readiness context for automated review.
type SetReviewInput struct {
	SessionID   string                  `json:"session_id,omitempty"`
	Config      model.TrainingSetConfig `json:"config"`
	Summary     model.SetSummary        `json:"summary"`
	History     []model.SetSummary      `json:"history,omitempty"`
	LatestROM   *model.ROMMeasurement   `json:"latest_rom,omitempty"`
	Readiness   *ReadinessContext       `json:"readiness,omitempty"`
	KeyframeIDs []string                `json:"keyframe_ids,omitempty"`
	Speak       bool                    `json:"speak,omitempty"`
}
