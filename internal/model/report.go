package model

// SetSummary summarizes a completed training set.
type SetSummary struct {
	SetIndex           int          `json:"set_index"`
	Exercise           ExerciseType `json:"exercise"`
	CustomExerciseName string       `json:"custom_exercise_name,omitempty"`
	LoadKg             float64      `json:"load_kg"`
	EffectiveReps      int          `json:"effective_reps"`
	MeanVelocityMPS    float64      `json:"mean_velocity_mps"`
	PeakVelocityMPS    float64      `json:"peak_velocity_mps"`
	VelocityLossPct    float64      `json:"velocity_loss_pct"`
	VLTargetMet        bool         `json:"vl_target_met"`
	Reps               []RepMetrics `json:"reps,omitempty"`
	StartedAtNS        int64        `json:"started_at_ns"`
	EndedAtNS          int64        `json:"ended_at_ns"`
}

// PeriodComparison compares the current session against a historical baseline period.
type PeriodComparison struct {
	BaselineLabel           string  `json:"baseline_label"`
	EffectiveVolumeDeltaPct float64 `json:"effective_volume_delta_pct"`
	EffectiveVolumeDeltaKg  float64 `json:"effective_volume_delta_kg,omitempty"`
	HasVolumeDeltaPct       bool    `json:"has_volume_delta_pct"`
	MeanVelocityDeltaMPS    float64 `json:"mean_velocity_delta_mps"`
	HasMeanVelocityDelta    bool    `json:"has_mean_velocity_delta"`
	VLCompliantSetsDelta    int     `json:"vl_compliant_sets_delta"`
}

// SessionReport aggregates all sets, ROM metrics, comparisons, and recovery advice for a session.
type SessionReport struct {
	SessionID       string            `json:"session_id"`
	StartedAtNS     int64             `json:"started_at_ns"`
	EndedAtNS       int64             `json:"ended_at_ns"`
	Sets            []SetSummary      `json:"sets"`
	ROMRecords      []ROMMeasurement  `json:"rom_records,omitempty"`
	Comparison      *PeriodComparison `json:"comparison,omitempty"`
	ComparisonError string            `json:"comparison_error,omitempty"`
	RecoveryAdvice  string            `json:"recovery_advice,omitempty"`
	MarkdownSummary string            `json:"markdown_summary,omitempty"`
}
