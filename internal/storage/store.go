package storage

import (
	"context"
	"errors"

	"github.com/ekreke/mini-vbt/internal/model"
)

// ErrNotFound indicates the requested session or record does not exist in storage.
var ErrNotFound = errors.New("storage: record not found")

// SessionRecord stores persistent metadata for a training session across restarts.
type SessionRecord struct {
	SessionID        string `json:"session_id"`
	StartedAtNS      int64  `json:"started_at_ns"`
	EndedAtNS        int64  `json:"ended_at_ns"`
	StartedAtUnixSec int64  `json:"started_at_unix_sec"`
	EndedAtUnixSec   int64  `json:"ended_at_unix_sec"`
	RecoveryAdvice   string `json:"recovery_advice,omitempty"`
	MarkdownSummary  string `json:"markdown_summary,omitempty"`
}

// HistoryFilter specifies exercise and wall-clock UTC time bounds for querying historical sets.
type HistoryFilter struct {
	Exercise           model.ExerciseType
	CustomExerciseName string
	SinceUnixSec       int64
	UntilUnixSec       int64
	ExcludeSessionID   string
	Limit              int
}

// Store abstracts persistent storage for training sessions, sets, reps, ROM records, and heart-rate samples.
type Store interface {
	CreateSession(ctx context.Context, rec SessionRecord) error
	EndSession(ctx context.Context, sessionID string, endedAtNS, endedAtUnixSec int64, recoveryAdvice, markdownSummary string) error
	GetSession(ctx context.Context, sessionID string) (*SessionRecord, error)

	SaveSet(ctx context.Context, sessionID string, startedAtUnixSec, endedAtUnixSec int64, summary model.SetSummary) error
	ListSessionSets(ctx context.Context, sessionID string) ([]model.SetSummary, error)
	QueryHistorySets(ctx context.Context, filter HistoryFilter) ([]model.SetSummary, error)

	SaveROMRecord(ctx context.Context, sessionID string, recordedAtUnixSec int64, rom model.ROMMeasurement) error
	ListSessionROM(ctx context.Context, sessionID string) ([]model.ROMMeasurement, error)

	SaveHRSample(ctx context.Context, sample model.HRSample) error
	ListSessionHR(ctx context.Context, sessionID string, limit int) ([]model.HRSample, error)

	Close() error
}
