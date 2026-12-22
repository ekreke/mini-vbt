package storage

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "modernc.org/sqlite"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// maxDuplicateSetEndDeltaNS and maxDuplicateSetEndDeltaUnixSec bound the end-timestamp
	// difference tolerated when auto-deduplicating legacy concurrent StopSet double-writes.
	maxDuplicateSetEndDeltaNS      = int64(5 * time.Second)
	maxDuplicateSetEndDeltaUnixSec = int64(5)
)

// SQLiteStore implements Store using pure-Go modernc.org/sqlite (zero CGO, arm64 static friendly).
type SQLiteStore struct {
	db *sql.DB
}

// NewSQLiteStore opens (or creates) a SQLite database at path (or ":memory:") and applies the M3 schema.
func NewSQLiteStore(ctx context.Context, path string) (*SQLiteStore, error) {
	dsn := strings.TrimSpace(path)
	if dsn == "" {
		dsn = ":memory:"
	}
	isMemory := dsn == ":memory:" || strings.Contains(dsn, "mode=memory")

	if !isMemory && !strings.HasPrefix(dsn, "file:") {
		dir := filepath.Dir(dsn)
		if dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return nil, fmt.Errorf("storage: create sqlite directory: %w", err)
			}
		}
	}

	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("storage: open sqlite: %w", err)
	}

	// Single connection serializes writes cleanly and bounds memory under the 45 MB board ceiling.
	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)

	if err := db.PingContext(ctx); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("storage: ping sqlite: %w", err)
	}

	pragmas := []string{
		"PRAGMA foreign_keys = ON;",
		"PRAGMA busy_timeout = 5000;",
		"PRAGMA cache_size = -2000;", // Cap SQLite page cache to ~2 MiB
		"PRAGMA synchronous = NORMAL;",
	}
	if !isMemory {
		pragmas = append([]string{"PRAGMA journal_mode = WAL;"}, pragmas...)
	}
	for _, p := range pragmas {
		if _, err := db.ExecContext(ctx, p); err != nil {
			_ = db.Close()
			return nil, fmt.Errorf("storage: exec pragma %q: %w", p, err)
		}
	}

	s := &SQLiteStore{db: db}
	if err := s.initSchema(ctx); err != nil {
		_ = db.Close()
		return nil, err
	}
	return s, nil
}

func (s *SQLiteStore) initSchema(ctx context.Context) error {
	const ddl = `
CREATE TABLE IF NOT EXISTS sessions (
	session_id TEXT PRIMARY KEY,
	started_at_ns INTEGER NOT NULL,
	ended_at_ns INTEGER NOT NULL DEFAULT 0,
	started_at_unix_sec INTEGER NOT NULL,
	ended_at_unix_sec INTEGER NOT NULL DEFAULT 0,
	recovery_advice TEXT NOT NULL DEFAULT '',
	markdown_summary TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS sets (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	session_id TEXT NOT NULL,
	set_index INTEGER NOT NULL,
	exercise TEXT NOT NULL,
	custom_exercise_name TEXT NOT NULL DEFAULT '',
	load_kg REAL NOT NULL,
	effective_reps INTEGER NOT NULL,
	mean_velocity_mps REAL NOT NULL,
	peak_velocity_mps REAL NOT NULL,
	velocity_loss_pct REAL NOT NULL,
	vl_target_met INTEGER NOT NULL,
	started_at_ns INTEGER NOT NULL,
	ended_at_ns INTEGER NOT NULL,
	started_at_unix_sec INTEGER NOT NULL,
	ended_at_unix_sec INTEGER NOT NULL,
	UNIQUE(session_id, set_index),
	FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sets_history ON sets(exercise, started_at_unix_sec);

CREATE TABLE IF NOT EXISTS reps (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	set_id INTEGER NOT NULL,
	rep_index INTEGER NOT NULL,
	mean_velocity_mps REAL NOT NULL,
	peak_velocity_mps REAL NOT NULL,
	mean_power_w REAL NOT NULL,
	peak_power_w REAL NOT NULL,
	rom_m REAL NOT NULL,
	concentric_duration_ns INTEGER NOT NULL,
	eccentric_duration_ns INTEGER NOT NULL,
	velocity_loss_pct REAL NOT NULL,
	bar_path_json TEXT NOT NULL DEFAULT '[]',
	completed_at_ns INTEGER NOT NULL,
	FOREIGN KEY(set_id) REFERENCES sets(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_reps_set ON reps(set_id, rep_index);

CREATE TABLE IF NOT EXISTS rom_records (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	session_id TEXT NOT NULL,
	left_hip_deg REAL NOT NULL,
	right_hip_deg REAL NOT NULL,
	left_knee_deg REAL NOT NULL,
	right_knee_deg REAL NOT NULL,
	left_ankle_deg REAL NOT NULL,
	right_ankle_deg REAL NOT NULL,
	left_shoulder_deg REAL NOT NULL,
	right_shoulder_deg REAL NOT NULL,
	squat_depth_m REAL NOT NULL,
	symmetry_score REAL NOT NULL,
	valid_mask INTEGER NOT NULL DEFAULT 0,
	timestamp_ns INTEGER NOT NULL,
	recorded_at_unix_sec INTEGER NOT NULL,
	FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_rom_session ON rom_records(session_id, timestamp_ns);

CREATE TABLE IF NOT EXISTS hr_samples (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	session_id TEXT NOT NULL,
	bpm INTEGER NOT NULL,
	source TEXT NOT NULL DEFAULT '',
	timestamp_ns INTEGER NOT NULL,
	recorded_at_unix_sec INTEGER NOT NULL,
	FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_hr_session ON hr_samples(session_id, recorded_at_unix_sec);
`
	if _, err := s.db.ExecContext(ctx, ddl); err != nil {
		return fmt.Errorf("storage: init sqlite schema: %w", err)
	}
	return s.ensureSchemaMigrations(ctx)
}

func (s *SQLiteStore) ensureSchemaMigrations(ctx context.Context) error {
	hasValidMask, err := s.tableHasColumn(ctx, "rom_records", "valid_mask")
	if err != nil {
		return err
	}
	if !hasValidMask {
		if _, err := s.db.ExecContext(ctx, `ALTER TABLE rom_records ADD COLUMN valid_mask INTEGER NOT NULL DEFAULT 0;`); err != nil {
			return fmt.Errorf("storage: migrate rom_records valid_mask: %w", err)
		}
	}

	hasCustomName, err := s.tableHasColumn(ctx, "sets", "custom_exercise_name")
	if err != nil {
		return err
	}
	if !hasCustomName {
		if _, err := s.db.ExecContext(ctx, `ALTER TABLE sets ADD COLUMN custom_exercise_name TEXT NOT NULL DEFAULT '';`); err != nil {
			return fmt.Errorf("storage: migrate sets custom_exercise_name: %w", err)
		}
	}
	if _, err := s.db.ExecContext(ctx, `CREATE INDEX IF NOT EXISTS idx_sets_history_custom ON sets(exercise, custom_exercise_name, started_at_unix_sec);`); err != nil {
		return fmt.Errorf("storage: create custom exercise history index: %w", err)
	}

	return s.ensureUniqueSetIndex(ctx)
}

type duplicateSetKey struct {
	sessionID string
	setIndex  int
}

type migrationRepRow struct {
	repIndex        int
	meanVelocityMPS float64
	peakVelocityMPS float64
	meanPowerW      float64
	peakPowerW      float64
	romM            float64
	conDurNS        int64
	eccDurNS        int64
	vlPct           float64
	barPathJSON     string
	completedAtNS   int64
}

type migrationSetRow struct {
	id                 int64
	exercise           string
	customExerciseName string
	loadKg             float64
	effectiveReps      int
	meanVelocityMPS    float64
	peakVelocityMPS    float64
	velocityLossPct    float64
	vlTargetMet        int
	startedAtNS        int64
	endedAtNS          int64
	startedAtUnixSec   int64
	endedAtUnixSec     int64
	reps               []migrationRepRow
}

// Compare the full range of each clock, independent of the insertion order.
func withinDuplicateEndWindow(rows []migrationSetRow) bool {
	if len(rows) < 2 {
		return true
	}
	minNS, maxNS := rows[0].endedAtNS, rows[0].endedAtNS
	minUnix, maxUnix := rows[0].endedAtUnixSec, rows[0].endedAtUnixSec
	for _, row := range rows[1:] {
		minNS, maxNS = min(minNS, row.endedAtNS), max(maxNS, row.endedAtNS)
		minUnix, maxUnix = min(minUnix, row.endedAtUnixSec), max(maxUnix, row.endedAtUnixSec)
	}
	// Ordered endpoints have a nonnegative difference that always fits uint64.
	return uint64(maxNS)-uint64(minNS) <= uint64(maxDuplicateSetEndDeltaNS) &&
		uint64(maxUnix)-uint64(minUnix) <= uint64(maxDuplicateSetEndDeltaUnixSec)
}

func sameMigrationSet(a, b migrationSetRow) bool {
	if a.exercise != b.exercise ||
		a.customExerciseName != b.customExerciseName ||
		a.loadKg != b.loadKg ||
		a.effectiveReps != b.effectiveReps ||
		a.meanVelocityMPS != b.meanVelocityMPS ||
		a.peakVelocityMPS != b.peakVelocityMPS ||
		a.velocityLossPct != b.velocityLossPct ||
		a.vlTargetMet != b.vlTargetMet ||
		a.startedAtNS != b.startedAtNS ||
		a.startedAtUnixSec != b.startedAtUnixSec {
		return false
	}
	if len(a.reps) != len(b.reps) {
		return false
	}
	for i := range a.reps {
		if a.reps[i] != b.reps[i] {
			return false
		}
	}
	return true
}

// ensureUniqueSetIndex deduplicates identical legacy duplicate sets within a transaction,
// aborts with explicit conflict details if duplicate rows diverge, and enforces UNIQUE(session_id, set_index).
func (s *SQLiteStore) ensureUniqueSetIndex(ctx context.Context) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("storage: begin unique set migration tx: %w", err)
	}
	defer func() {
		if tx != nil {
			_ = tx.Rollback()
		}
	}()

	dupRows, err := tx.QueryContext(ctx, `
SELECT session_id, set_index
FROM sets
GROUP BY session_id, set_index
HAVING COUNT(*) > 1
ORDER BY session_id ASC, set_index ASC`)
	if err != nil {
		return fmt.Errorf("storage: detect duplicate sets: %w", err)
	}
	var dupKeys []duplicateSetKey
	for dupRows.Next() {
		var k duplicateSetKey
		if err := dupRows.Scan(&k.sessionID, &k.setIndex); err != nil {
			_ = dupRows.Close()
			return fmt.Errorf("storage: scan duplicate set key: %w", err)
		}
		dupKeys = append(dupKeys, k)
	}
	if err := dupRows.Err(); err != nil {
		_ = dupRows.Close()
		return fmt.Errorf("storage: iterate duplicate set keys: %w", err)
	}
	if err := dupRows.Close(); err != nil {
		return fmt.Errorf("storage: close duplicate set keys: %w", err)
	}

	var redundantIDs []int64
	var conflicts []string

	for _, key := range dupKeys {
		rows, err := tx.QueryContext(ctx, `
SELECT id, exercise, custom_exercise_name, load_kg, effective_reps, mean_velocity_mps, peak_velocity_mps,
       velocity_loss_pct, vl_target_met, started_at_ns, ended_at_ns, started_at_unix_sec, ended_at_unix_sec
FROM sets
WHERE session_id = ? AND set_index = ?
ORDER BY id ASC`, key.sessionID, key.setIndex)
		if err != nil {
			return fmt.Errorf("storage: load duplicate sets for (%s, %d): %w", key.sessionID, key.setIndex, err)
		}
		var candidates []migrationSetRow
		for rows.Next() {
			var c migrationSetRow
			if err := rows.Scan(
				&c.id, &c.exercise, &c.customExerciseName, &c.loadKg, &c.effectiveReps, &c.meanVelocityMPS, &c.peakVelocityMPS,
				&c.velocityLossPct, &c.vlTargetMet, &c.startedAtNS, &c.endedAtNS, &c.startedAtUnixSec, &c.endedAtUnixSec,
			); err != nil {
				_ = rows.Close()
				return fmt.Errorf("storage: scan duplicate set row: %w", err)
			}
			candidates = append(candidates, c)
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return fmt.Errorf("storage: iterate duplicate set rows: %w", err)
		}
		if err := rows.Close(); err != nil {
			return fmt.Errorf("storage: close duplicate set rows: %w", err)
		}

		for i := range candidates {
			repRows, err := tx.QueryContext(ctx, `
SELECT rep_index, mean_velocity_mps, peak_velocity_mps, mean_power_w, peak_power_w,
       rom_m, concentric_duration_ns, eccentric_duration_ns, velocity_loss_pct, bar_path_json, completed_at_ns
FROM reps
WHERE set_id = ?
ORDER BY rep_index ASC, id ASC`, candidates[i].id)
			if err != nil {
				return fmt.Errorf("storage: load reps for duplicate set %d: %w", candidates[i].id, err)
			}
			for repRows.Next() {
				var r migrationRepRow
				if err := repRows.Scan(
					&r.repIndex, &r.meanVelocityMPS, &r.peakVelocityMPS, &r.meanPowerW, &r.peakPowerW,
					&r.romM, &r.conDurNS, &r.eccDurNS, &r.vlPct, &r.barPathJSON, &r.completedAtNS,
				); err != nil {
					_ = repRows.Close()
					return fmt.Errorf("storage: scan duplicate rep row: %w", err)
				}
				candidates[i].reps = append(candidates[i].reps, r)
			}
			if err := repRows.Err(); err != nil {
				_ = repRows.Close()
				return fmt.Errorf("storage: iterate duplicate rep rows: %w", err)
			}
			if err := repRows.Close(); err != nil {
				return fmt.Errorf("storage: close duplicate rep rows: %w", err)
			}
		}

		identical := withinDuplicateEndWindow(candidates)
		ids := make([]int64, 0, len(candidates))
		for i, c := range candidates {
			ids = append(ids, c.id)
			if i > 0 && !sameMigrationSet(candidates[0], c) {
				identical = false
			}
		}
		if identical {
			for _, c := range candidates[1:] {
				redundantIDs = append(redundantIDs, c.id)
			}
		} else {
			conflicts = append(conflicts, fmt.Sprintf("(session_id=%q, set_index=%d, set_ids=%v)", key.sessionID, key.setIndex, ids))
		}
	}

	if len(conflicts) > 0 {
		return fmt.Errorf("storage: cannot create unique index on sets(session_id, set_index) due to conflicting duplicate rows [%s]; inspect and remove conflicting rows manually before restarting", strings.Join(conflicts, ", "))
	}

	for _, id := range redundantIDs {
		if _, err := tx.ExecContext(ctx, `DELETE FROM reps WHERE set_id = ?`, id); err != nil {
			return fmt.Errorf("storage: delete redundant reps for set %d: %w", id, err)
		}
		if _, err := tx.ExecContext(ctx, `DELETE FROM sets WHERE id = ?`, id); err != nil {
			return fmt.Errorf("storage: delete redundant duplicate set %d: %w", id, err)
		}
	}

	if _, err := tx.ExecContext(ctx, `CREATE UNIQUE INDEX IF NOT EXISTS idx_sets_session_unique ON sets(session_id, set_index);`); err != nil {
		return fmt.Errorf("storage: create unique sets index: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("storage: commit unique set migration tx: %w", err)
	}
	tx = nil
	return nil
}

func (s *SQLiteStore) tableHasColumn(ctx context.Context, table, column string) (bool, error) {
	rows, err := s.db.QueryContext(ctx, fmt.Sprintf("PRAGMA table_info(%s);", table))
	if err != nil {
		return false, fmt.Errorf("storage: inspect %s schema: %w", table, err)
	}
	defer rows.Close()

	for rows.Next() {
		var cid int
		var name, colType string
		var notNull int
		var defaultVal sql.NullString
		var pk int
		if err := rows.Scan(&cid, &name, &colType, &notNull, &defaultVal, &pk); err != nil {
			return false, fmt.Errorf("storage: scan %s table_info: %w", table, err)
		}
		if name == column {
			return true, nil
		}
	}
	if err := rows.Err(); err != nil {
		return false, fmt.Errorf("storage: iterate %s table_info: %w", table, err)
	}
	return false, nil
}

// CreateSession inserts a new training session record.
func (s *SQLiteStore) CreateSession(ctx context.Context, rec SessionRecord) error {
	if strings.TrimSpace(rec.SessionID) == "" {
		return errors.New("storage: session_id must not be empty")
	}
	_, err := s.db.ExecContext(ctx, `
INSERT INTO sessions (
	session_id, started_at_ns, ended_at_ns, started_at_unix_sec, ended_at_unix_sec, recovery_advice, markdown_summary
) VALUES (?, ?, ?, ?, ?, ?, ?)`,
		rec.SessionID, rec.StartedAtNS, rec.EndedAtNS, rec.StartedAtUnixSec, rec.EndedAtUnixSec, rec.RecoveryAdvice, rec.MarkdownSummary,
	)
	if err != nil {
		return fmt.Errorf("storage: create session: %w", err)
	}
	return nil
}

// EndSession updates end timestamps and persisted report summaries on an existing session.
func (s *SQLiteStore) EndSession(ctx context.Context, sessionID string, endedAtNS, endedAtUnixSec int64, recoveryAdvice, markdownSummary string) error {
	res, err := s.db.ExecContext(ctx, `
UPDATE sessions
SET ended_at_ns = ?, ended_at_unix_sec = ?, recovery_advice = ?, markdown_summary = ?
WHERE session_id = ?`,
		endedAtNS, endedAtUnixSec, recoveryAdvice, markdownSummary, sessionID,
	)
	if err != nil {
		return fmt.Errorf("storage: end session: %w", err)
	}
	affected, err := res.RowsAffected()
	if err == nil && affected == 0 {
		return ErrNotFound
	}
	return nil
}

// GetSession loads metadata for one session by ID.
func (s *SQLiteStore) GetSession(ctx context.Context, sessionID string) (*SessionRecord, error) {
	row := s.db.QueryRowContext(ctx, `
SELECT session_id, started_at_ns, ended_at_ns, started_at_unix_sec, ended_at_unix_sec, recovery_advice, markdown_summary
FROM sessions WHERE session_id = ?`, sessionID)

	var rec SessionRecord
	err := row.Scan(
		&rec.SessionID, &rec.StartedAtNS, &rec.EndedAtNS,
		&rec.StartedAtUnixSec, &rec.EndedAtUnixSec,
		&rec.RecoveryAdvice, &rec.MarkdownSummary,
	)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, fmt.Errorf("storage: get session: %w", err)
	}
	return &rec, nil
}

// SaveSet atomically persists a completed SetSummary and all nested RepMetrics rows.
func (s *SQLiteStore) SaveSet(ctx context.Context, sessionID string, startedAtUnixSec, endedAtUnixSec int64, summary model.SetSummary) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("storage: begin save set tx: %w", err)
	}
	defer func() {
		if tx != nil {
			_ = tx.Rollback()
		}
	}()

	vlMet := 0
	if summary.VLTargetMet {
		vlMet = 1
	}

	customName := strings.TrimSpace(summary.CustomExerciseName)
	res, err := tx.ExecContext(ctx, `
INSERT INTO sets (
	session_id, set_index, exercise, custom_exercise_name, load_kg, effective_reps,
	mean_velocity_mps, peak_velocity_mps, velocity_loss_pct, vl_target_met,
	started_at_ns, ended_at_ns, started_at_unix_sec, ended_at_unix_sec
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		sessionID, summary.SetIndex, string(summary.Exercise), customName, summary.LoadKg, summary.EffectiveReps,
		summary.MeanVelocityMPS, summary.PeakVelocityMPS, summary.VelocityLossPct, vlMet,
		summary.StartedAtNS, summary.EndedAtNS, startedAtUnixSec, endedAtUnixSec,
	)
	if err != nil {
		return fmt.Errorf("storage: insert set: %w", err)
	}
	setID, err := res.LastInsertId()
	if err != nil {
		return fmt.Errorf("storage: read inserted set id: %w", err)
	}

	for _, rep := range summary.Reps {
		barPathJSON := "[]"
		if len(rep.BarPath) > 0 {
			raw, marshalErr := json.Marshal(rep.BarPath)
			if marshalErr != nil {
				return fmt.Errorf("storage: marshal bar_path: %w", marshalErr)
			}
			barPathJSON = string(raw)
		}
		_, err = tx.ExecContext(ctx, `
INSERT INTO reps (
	set_id, rep_index, mean_velocity_mps, peak_velocity_mps, mean_power_w, peak_power_w,
	rom_m, concentric_duration_ns, eccentric_duration_ns, velocity_loss_pct, bar_path_json, completed_at_ns
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			setID, rep.RepIndex, rep.MeanVelocityMPS, rep.PeakVelocityMPS, rep.MeanPowerW, rep.PeakPowerW,
			rep.ROMMeters, rep.ConcentricDurationNS, rep.EccentricDurationNS, rep.VelocityLossPct, barPathJSON, rep.CompletedAtNS,
		)
		if err != nil {
			return fmt.Errorf("storage: insert rep %d: %w", rep.RepIndex, err)
		}
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("storage: commit save set tx: %w", err)
	}
	tx = nil
	return nil
}

type setRowWithID struct {
	id      int64
	summary model.SetSummary
}

// ListSessionSets returns all sets (with nested reps) recorded under sessionID in set_index order.
func (s *SQLiteStore) ListSessionSets(ctx context.Context, sessionID string) ([]model.SetSummary, error) {
	rows, err := s.db.QueryContext(ctx, `
SELECT id, set_index, exercise, custom_exercise_name, load_kg, effective_reps,
       mean_velocity_mps, peak_velocity_mps, velocity_loss_pct, vl_target_met,
       started_at_ns, ended_at_ns
FROM sets
WHERE session_id = ?
ORDER BY set_index ASC, id ASC`, sessionID)
	if err != nil {
		return nil, fmt.Errorf("storage: list session sets: %w", err)
	}
	return s.hydrateSets(ctx, rows)
}

// QueryHistorySets retrieves historical sets filtered by exercise and UTC wall-clock window.
func (s *SQLiteStore) QueryHistorySets(ctx context.Context, filter HistoryFilter) ([]model.SetSummary, error) {
	var where []string
	var args []any

	if filter.Exercise != "" {
		where = append(where, "exercise = ?")
		args = append(args, string(filter.Exercise))
	}
	if name := strings.TrimSpace(filter.CustomExerciseName); name != "" {
		where = append(where, "custom_exercise_name = ?")
		args = append(args, name)
	}
	if filter.SinceUnixSec > 0 {
		where = append(where, "started_at_unix_sec >= ?")
		args = append(args, filter.SinceUnixSec)
	}
	if filter.UntilUnixSec > 0 {
		where = append(where, "started_at_unix_sec < ?")
		args = append(args, filter.UntilUnixSec)
	}
	if filter.ExcludeSessionID != "" {
		where = append(where, "session_id != ?")
		args = append(args, filter.ExcludeSessionID)
	}

	query := `
SELECT id, set_index, exercise, custom_exercise_name, load_kg, effective_reps,
       mean_velocity_mps, peak_velocity_mps, velocity_loss_pct, vl_target_met,
       started_at_ns, ended_at_ns
FROM sets`
	if len(where) > 0 {
		query += " WHERE " + strings.Join(where, " AND ")
	}
	query += " ORDER BY started_at_unix_sec DESC, set_index ASC, id DESC"
	if filter.Limit > 0 {
		query += " LIMIT ?"
		args = append(args, filter.Limit)
	}

	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("storage: query history sets: %w", err)
	}
	return s.hydrateSets(ctx, rows)
}

func (s *SQLiteStore) hydrateSets(ctx context.Context, rows *sql.Rows) ([]model.SetSummary, error) {
	var items []setRowWithID
	for rows.Next() {
		var item setRowWithID
		var ex string
		var vlMet int
		if err := rows.Scan(
			&item.id, &item.summary.SetIndex, &ex, &item.summary.CustomExerciseName, &item.summary.LoadKg, &item.summary.EffectiveReps,
			&item.summary.MeanVelocityMPS, &item.summary.PeakVelocityMPS, &item.summary.VelocityLossPct, &vlMet,
			&item.summary.StartedAtNS, &item.summary.EndedAtNS,
		); err != nil {
			_ = rows.Close()
			return nil, fmt.Errorf("storage: scan set row: %w", err)
		}
		item.summary.Exercise = model.ExerciseType(ex)
		item.summary.VLTargetMet = vlMet != 0
		items = append(items, item)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, fmt.Errorf("storage: iterate set rows: %w", err)
	}
	// Close outer cursor before querying nested reps on the single-connection pool.
	if err := rows.Close(); err != nil {
		return nil, fmt.Errorf("storage: close set rows: %w", err)
	}

	out := make([]model.SetSummary, len(items))
	for i, item := range items {
		reps, err := s.listSetReps(ctx, item.id)
		if err != nil {
			return nil, err
		}
		item.summary.Reps = reps
		out[i] = item.summary
	}
	return out, nil
}

func (s *SQLiteStore) listSetReps(ctx context.Context, setID int64) ([]model.RepMetrics, error) {
	rows, err := s.db.QueryContext(ctx, `
SELECT rep_index, mean_velocity_mps, peak_velocity_mps, mean_power_w, peak_power_w,
       rom_m, concentric_duration_ns, eccentric_duration_ns, velocity_loss_pct, bar_path_json, completed_at_ns
FROM reps
WHERE set_id = ?
ORDER BY rep_index ASC, id ASC`, setID)
	if err != nil {
		return nil, fmt.Errorf("storage: list reps for set %d: %w", setID, err)
	}
	defer rows.Close()

	var reps []model.RepMetrics
	for rows.Next() {
		var r model.RepMetrics
		var pathJSON string
		if err := rows.Scan(
			&r.RepIndex, &r.MeanVelocityMPS, &r.PeakVelocityMPS, &r.MeanPowerW, &r.PeakPowerW,
			&r.ROMMeters, &r.ConcentricDurationNS, &r.EccentricDurationNS, &r.VelocityLossPct, &pathJSON, &r.CompletedAtNS,
		); err != nil {
			return nil, fmt.Errorf("storage: scan rep row: %w", err)
		}
		if pathJSON != "" && pathJSON != "[]" {
			var path []model.Vec3
			if err := json.Unmarshal([]byte(pathJSON), &path); err != nil {
				return nil, fmt.Errorf("storage: unmarshal bar_path: %w", err)
			}
			r.BarPath = path
		}
		reps = append(reps, r)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("storage: iterate rep rows: %w", err)
	}
	return reps, nil
}

// SaveROMRecord appends one joint range-of-motion measurement for sessionID.
func (s *SQLiteStore) SaveROMRecord(ctx context.Context, sessionID string, recordedAtUnixSec int64, rom model.ROMMeasurement) error {
	_, err := s.db.ExecContext(ctx, `
INSERT INTO rom_records (
	session_id, left_hip_deg, right_hip_deg, left_knee_deg, right_knee_deg,
	left_ankle_deg, right_ankle_deg, left_shoulder_deg, right_shoulder_deg,
	squat_depth_m, symmetry_score, valid_mask, timestamp_ns, recorded_at_unix_sec
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		sessionID, rom.LeftHipDeg, rom.RightHipDeg, rom.LeftKneeDeg, rom.RightKneeDeg,
		rom.LeftAnkleDeg, rom.RightAnkleDeg, rom.LeftShoulderDeg, rom.RightShoulderDeg,
		rom.SquatDepthM, rom.SymmetryScore, rom.ValidMask, rom.TimestampNS, recordedAtUnixSec,
	)
	if err != nil {
		return fmt.Errorf("storage: insert rom_record: %w", err)
	}
	return nil
}

// ListSessionROM retrieves all ROM measurements recorded under sessionID ordered by timestamp.
func (s *SQLiteStore) ListSessionROM(ctx context.Context, sessionID string) ([]model.ROMMeasurement, error) {
	rows, err := s.db.QueryContext(ctx, `
SELECT left_hip_deg, right_hip_deg, left_knee_deg, right_knee_deg,
       left_ankle_deg, right_ankle_deg, left_shoulder_deg, right_shoulder_deg,
       squat_depth_m, symmetry_score, valid_mask, timestamp_ns
FROM rom_records
WHERE session_id = ?
ORDER BY timestamp_ns ASC, id ASC`, sessionID)
	if err != nil {
		return nil, fmt.Errorf("storage: list rom_records: %w", err)
	}
	defer rows.Close()

	var out []model.ROMMeasurement
	for rows.Next() {
		var r model.ROMMeasurement
		var validMask int64
		if err := rows.Scan(
			&r.LeftHipDeg, &r.RightHipDeg, &r.LeftKneeDeg, &r.RightKneeDeg,
			&r.LeftAnkleDeg, &r.RightAnkleDeg, &r.LeftShoulderDeg, &r.RightShoulderDeg,
			&r.SquatDepthM, &r.SymmetryScore, &validMask, &r.TimestampNS,
		); err != nil {
			return nil, fmt.Errorf("storage: scan rom_record: %w", err)
		}
		if validMask > 0 {
			r.ValidMask = uint32(validMask)
		}
		out = append(out, r)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("storage: iterate rom_records: %w", err)
	}
	return out, nil
}

// SaveHRSample inserts one heart-rate sample (e.g. from Fitbit Air) into hr_samples.
func (s *SQLiteStore) SaveHRSample(ctx context.Context, sample model.HRSample) error {
	if sample.BPM <= 0 {
		return fmt.Errorf("storage: hr bpm must be > 0, got %d", sample.BPM)
	}
	_, err := s.db.ExecContext(ctx, `
INSERT INTO hr_samples (session_id, bpm, source, timestamp_ns, recorded_at_unix_sec)
VALUES (?, ?, ?, ?, ?)`,
		sample.SessionID, sample.BPM, sample.Source, sample.TimestampNS, sample.RecordedAtUnixSec,
	)
	if err != nil {
		return fmt.Errorf("storage: insert hr_sample: %w", err)
	}
	return nil
}

// ListSessionHR returns the most recent heart-rate samples for sessionID (newest first).
func (s *SQLiteStore) ListSessionHR(ctx context.Context, sessionID string, limit int) ([]model.HRSample, error) {
	query := `
SELECT session_id, bpm, source, timestamp_ns, recorded_at_unix_sec
FROM hr_samples
WHERE session_id = ?
ORDER BY recorded_at_unix_sec DESC, timestamp_ns DESC, id DESC`
	var args []any
	args = append(args, sessionID)
	if limit > 0 {
		query += " LIMIT ?"
		args = append(args, limit)
	}

	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("storage: list hr_samples: %w", err)
	}
	defer rows.Close()

	var out []model.HRSample
	for rows.Next() {
		var sample model.HRSample
		if err := rows.Scan(&sample.SessionID, &sample.BPM, &sample.Source, &sample.TimestampNS, &sample.RecordedAtUnixSec); err != nil {
			return nil, fmt.Errorf("storage: scan hr_sample: %w", err)
		}
		out = append(out, sample)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("storage: iterate hr_samples: %w", err)
	}
	return out, nil
}

// Close closes the underlying SQLite database handle.
func (s *SQLiteStore) Close() error {
	if s.db == nil {
		return nil
	}
	return s.db.Close()
}
