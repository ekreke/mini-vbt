package health

import (
	"strings"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

// NetworkState describes the current connectivity and authorization posture of the health integration.
type NetworkState string

const (
	NetworkStateOnline              NetworkState = "online"
	NetworkStateDegradedUnreachable NetworkState = "degraded_unreachable"
	NetworkStateAuthRequired        NetworkState = "auth_required"
	NetworkStateUnconfigured        NetworkState = "unconfigured"
	NetworkStateMock                NetworkState = "mock"
	NetworkStateOff                 NetworkState = "off"
)

// Readiness level labels returned by ComputeReadinessScore.
const (
	ReadinessLevelHigh     = "high"
	ReadinessLevelModerate = "moderate"
	ReadinessLevelLow      = "low"
)

// Google Health REST API v4 OAuth 2.0 scopes.
const (
	ScopeActivityRead  = "https://www.googleapis.com/auth/googlehealth.activity_and_fitness.readonly"
	ScopeActivityWrite = "https://www.googleapis.com/auth/googlehealth.activity_and_fitness.writeonly"
	ScopeMetricsRead   = "https://www.googleapis.com/auth/googlehealth.health_metrics_and_measurements.readonly"
	ScopeSleepRead     = "https://www.googleapis.com/auth/googlehealth.sleep.readonly"
)

// DefaultGoogleHealthScopes returns the default bidirectional Google Health OAuth scopes.
func DefaultGoogleHealthScopes() []string {
	return []string{
		ScopeActivityRead,
		ScopeActivityWrite,
		ScopeMetricsRead,
		ScopeSleepRead,
	}
}

// ReadinessSnapshot holds the latest physiological readiness metrics and sync metadata.
type ReadinessSnapshot struct {
	Provider            string       `json:"provider"`
	NetworkState        NetworkState `json:"network_state"`
	Reachable           bool         `json:"reachable"`
	SyncedAtUnixSec     int64        `json:"synced_at_unix_sec,omitempty"`
	AgeSec              int64        `json:"age_sec,omitempty"`
	IsStale             bool         `json:"is_stale"`
	LatestHRBPM         int          `json:"latest_hr_bpm,omitempty"`
	LatestHRTimeUnixSec int64        `json:"latest_hr_time_unix_sec,omitempty"`
	RestingHRBPM        int          `json:"resting_hr_bpm,omitempty"`
	HRVRMSSDMS          float64      `json:"hrv_rmssd_ms,omitempty"`
	SleepDurationMin    int          `json:"sleep_duration_min,omitempty"`
	ReadinessScore      int          `json:"readiness_score"`
	ReadinessLevel      string       `json:"readiness_level"`
	Guidance            string       `json:"guidance,omitempty"`
	GrantedScopes       []string     `json:"granted_scopes,omitempty"`
	Warnings            []string     `json:"warnings,omitempty"`
}

// Clone returns a deep copy of the snapshot so callers cannot mutate shared slices.
func (s ReadinessSnapshot) Clone() ReadinessSnapshot {
	out := s
	if len(s.GrantedScopes) > 0 {
		out.GrantedScopes = append([]string(nil), s.GrantedScopes...)
	} else {
		out.GrantedScopes = nil
	}
	if len(s.Warnings) > 0 {
		out.Warnings = append([]string(nil), s.Warnings...)
	} else {
		out.Warnings = nil
	}
	return out
}

// OutboxStatus tracks delivery progress for an outbound workout exercise record.
type OutboxStatus string

const (
	OutboxStatusPending         OutboxStatus = "pending"
	OutboxStatusSynced          OutboxStatus = "synced"
	OutboxStatusFailedPermanent OutboxStatus = "failed_permanent"
)

// OutboxItem represents a locally persisted workout queued for idempotent export to Google Health.
type OutboxItem struct {
	SessionID           string             `json:"session_id"`
	Status              OutboxStatus       `json:"status"`
	Attempts            int                `json:"attempts"`
	CreatedAtUnixSec    int64              `json:"created_at_unix_sec"`
	LastAttemptUnixSec  int64              `json:"last_attempt_unix_sec,omitempty"`
	NextRetryUnixSec    int64              `json:"next_retry_unix_sec,omitempty"`
	LastError           string             `json:"last_error,omitempty"`
	ExternalDataPointID string             `json:"external_data_point_id,omitempty"`
	ExerciseType        model.ExerciseType `json:"exercise_type,omitempty"`
	StartTimeRFC3339    string             `json:"start_time_rfc3339"`
	EndTimeRFC3339      string             `json:"end_time_rfc3339"`
	TotalSets           int                `json:"total_sets"`
	TotalReps           int                `json:"total_reps"`
	TotalVolumeKg       float64            `json:"total_volume_kg"`
	Notes               string             `json:"notes,omitempty"`
}

// OAuthToken holds OAuth 2.0 bearer credentials persisted in the 0600 local state file.
type OAuthToken struct {
	AccessToken   string `json:"access_token,omitempty"`
	RefreshToken  string `json:"refresh_token,omitempty"`
	TokenType     string `json:"token_type,omitempty"`
	ExpiryUnixSec int64  `json:"expiry_unix_sec,omitempty"`
	Scope         string `json:"scope,omitempty"`
}

// HasCredentials reports whether an access or refresh token is available.
func (t OAuthToken) HasCredentials() bool {
	return strings.TrimSpace(t.AccessToken) != "" || strings.TrimSpace(t.RefreshToken) != ""
}

// IsExpired reports whether the access token is missing or expires within skew of now.
func (t OAuthToken) IsExpired(now time.Time, skew time.Duration) bool {
	if strings.TrimSpace(t.AccessToken) == "" {
		return true
	}
	if t.ExpiryUnixSec <= 0 {
		return false
	}
	return now.Add(skew).Unix() >= t.ExpiryUnixSec
}

// GrantedScopes splits the space-delimited OAuth scope string into individual scope URLs.
func (t OAuthToken) GrantedScopes() []string {
	if strings.TrimSpace(t.Scope) == "" {
		return nil
	}
	return strings.Fields(t.Scope)
}

// SyncStatus summarizes Google Health configuration, authorization, connectivity, outbox, and readiness.
type SyncStatus struct {
	Enabled              bool              `json:"enabled"`
	Provider             string            `json:"provider"`
	Configured           bool              `json:"configured"`
	Authorized           bool              `json:"authorized"`
	NetworkState         NetworkState      `json:"network_state"`
	Reachable            bool              `json:"reachable"`
	ProxyConfigured      bool              `json:"proxy_configured"`
	AutoSyncWorkout      bool              `json:"auto_sync_workout"`
	InCooldown           bool              `json:"in_cooldown"`
	CooldownUntilUnixSec int64             `json:"cooldown_until_unix_sec,omitempty"`
	ConsecutiveFailures  int               `json:"consecutive_failures,omitempty"`
	LastError            string            `json:"last_error,omitempty"`
	LastProbeUnixSec     int64             `json:"last_probe_unix_sec,omitempty"`
	LastSyncUnixSec      int64             `json:"last_sync_unix_sec,omitempty"`
	GrantedScopes        []string          `json:"granted_scopes,omitempty"`
	PendingOutboxCount   int               `json:"pending_outbox_count"`
	SyncedOutboxCount    int               `json:"synced_outbox_count"`
	FailedOutboxCount    int               `json:"failed_outbox_count"`
	Outbox               []OutboxItem      `json:"outbox,omitempty"`
	Readiness            ReadinessSnapshot `json:"readiness"`
}

// LocalIngestRequest carries local physiological metrics pushed by a companion app or wearable bridge.
type LocalIngestRequest struct {
	SessionID           string   `json:"session_id,omitempty"`
	Source              string   `json:"source,omitempty"`
	LatestHRBPM         int      `json:"latest_hr_bpm,omitempty"`
	LatestHRTimeUnixSec int64    `json:"latest_hr_time_unix_sec,omitempty"`
	RestingHRBPM        int      `json:"resting_hr_bpm,omitempty"`
	HRVRMSSDMS          float64  `json:"hrv_rmssd_ms,omitempty"`
	SleepDurationMin    int      `json:"sleep_duration_min,omitempty"`
	Warnings            []string `json:"warnings,omitempty"`
}

// WorkoutSyncResult reports the outcome of queuing and optionally pushing a workout session.
type WorkoutSyncResult struct {
	SessionID           string       `json:"session_id"`
	Status              OutboxStatus `json:"status"`
	Synced              bool         `json:"synced"`
	Queued              bool         `json:"queued"`
	ExternalDataPointID string       `json:"external_data_point_id,omitempty"`
	Message             string       `json:"message,omitempty"`
	LastError           string       `json:"last_error,omitempty"`
	NextRetryUnixSec    int64        `json:"next_retry_unix_sec,omitempty"`
}

// ProbeResult reports the outcome of a fast network connectivity probe to the Google Health endpoint.
type ProbeResult struct {
	Reachable        bool         `json:"reachable"`
	NetworkState     NetworkState `json:"network_state"`
	HTTPStatus       int          `json:"http_status,omitempty"`
	LatencyMS        int64        `json:"latency_ms"`
	ProxyConfigured  bool         `json:"proxy_configured"`
	CheckedAtUnixSec int64        `json:"checked_at_unix_sec"`
	Message          string       `json:"message,omitempty"`
	Error            string       `json:"error,omitempty"`
}
