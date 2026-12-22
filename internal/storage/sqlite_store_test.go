package storage

import (
	"context"
	"database/sql"
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

func TestSQLiteStore_FullSchemaPersistenceAndHistoryQuery(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "mini-vbt.db")

	store, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}

	baseTime := time.Date(2026, 12, 15, 10, 0, 0, 0, time.UTC)
	lastWeekUnix := baseTime.Unix()
	thisWeekUnix := baseTime.Add(7 * 24 * time.Hour).Unix()

	// Create two sessions separated by 7 days.
	if err := store.CreateSession(ctx, SessionRecord{
		SessionID:        "sess-prev-week",
		StartedAtNS:      100,
		StartedAtUnixSec: lastWeekUnix,
	}); err != nil {
		t.Fatalf("CreateSession prev week failed: %v", err)
	}
	if err := store.CreateSession(ctx, SessionRecord{
		SessionID:        "sess-this-week",
		StartedAtNS:      200,
		StartedAtUnixSec: thisWeekUnix,
	}); err != nil {
		t.Fatalf("CreateSession this week failed: %v", err)
	}

	prevSet := model.SetSummary{
		SetIndex:        1,
		Exercise:        model.ExerciseSquat,
		LoadKg:          100,
		EffectiveReps:   5,
		MeanVelocityMPS: 0.62,
		PeakVelocityMPS: 0.94,
		VelocityLossPct: 16.0,
		VLTargetMet:     true,
		StartedAtNS:     1_000,
		EndedAtNS:       20_000,
		Reps: []model.RepMetrics{
			{
				RepIndex:             1,
				MeanVelocityMPS:      0.68,
				PeakVelocityMPS:      0.94,
				MeanPowerW:           667,
				PeakPowerW:           1120,
				ROMMeters:            0.65,
				ConcentricDurationNS: 950_000_000,
				EccentricDurationNS:  1_200_000_000,
				VelocityLossPct:      0,
				BarPath:              []model.Vec3{{X: 0, Z: 0}, {X: 0.01, Z: -0.65}, {X: 0, Z: 0}},
				CompletedAtNS:        5_000,
			},
		},
	}
	if err := store.SaveSet(ctx, "sess-prev-week", lastWeekUnix, lastWeekUnix+40, prevSet); err != nil {
		t.Fatalf("SaveSet prev week failed: %v", err)
	}

	thisSet := prevSet
	thisSet.LoadKg = 105
	thisSet.MeanVelocityMPS = 0.66
	if err := store.SaveSet(ctx, "sess-this-week", thisWeekUnix, thisWeekUnix+40, thisSet); err != nil {
		t.Fatalf("SaveSet this week failed: %v", err)
	}

	romMask := model.ROMValidLeftKnee | model.ROMValidRightKnee | model.ROMValidLeftAnkle | model.ROMValidRightAnkle | model.ROMValidSquatDepth | model.ROMValidSymmetry
	if err := store.SaveROMRecord(ctx, "sess-this-week", thisWeekUnix+10, model.ROMMeasurement{
		LeftKneeDeg:   78.5,
		RightKneeDeg:  80.0,
		LeftAnkleDeg:  67.0,
		RightAnkleDeg: 68.0,
		SquatDepthM:   -0.06,
		SymmetryScore: 97.5,
		TimestampNS:   5000,
		ValidMask:     romMask,
	}); err != nil {
		t.Fatalf("SaveROMRecord failed: %v", err)
	}

	if err := store.SaveHRSample(ctx, model.HRSample{
		SessionID:         "sess-this-week",
		BPM:               148,
		Source:            "fitbit_air",
		TimestampNS:       6000,
		RecordedAtUnixSec: thisWeekUnix + 45,
	}); err != nil {
		t.Fatalf("SaveHRSample 1 failed: %v", err)
	}
	if err := store.SaveHRSample(ctx, model.HRSample{
		SessionID:         "sess-this-week",
		BPM:               114,
		Source:            "fitbit_air",
		TimestampNS:       9000,
		RecordedAtUnixSec: thisWeekUnix + 160,
	}); err != nil {
		t.Fatalf("SaveHRSample 2 failed: %v", err)
	}

	if err := store.EndSession(ctx, "sess-this-week", 50_000, thisWeekUnix+300, "rest 150s", "# Report"); err != nil {
		t.Fatalf("EndSession failed: %v", err)
	}
	if err := store.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}

	// Reopen from disk to verify cross-restart persistence.
	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen NewSQLiteStore failed: %v", err)
	}
	defer reopened.Close()

	sess, err := reopened.GetSession(ctx, "sess-this-week")
	if err != nil {
		t.Fatalf("GetSession failed: %v", err)
	}
	if sess.MarkdownSummary != "# Report" || sess.EndedAtUnixSec != thisWeekUnix+300 {
		t.Fatalf("unexpected reopened session: %+v", sess)
	}

	sets, err := reopened.ListSessionSets(ctx, "sess-prev-week")
	if err != nil || len(sets) != 1 || len(sets[0].Reps) != 1 || len(sets[0].Reps[0].BarPath) != 3 {
		t.Fatalf("unexpected sets/reps after reopen: sets=%+v err=%v", sets, err)
	}

	// Verify last-week window query excluding current session.
	hist, err := reopened.QueryHistorySets(ctx, HistoryFilter{
		Exercise:         model.ExerciseSquat,
		SinceUnixSec:     thisWeekUnix - int64(14*24*time.Hour/time.Second),
		UntilUnixSec:     thisWeekUnix - int64(6*24*time.Hour/time.Second),
		ExcludeSessionID: "sess-this-week",
	})
	if err != nil || len(hist) != 1 || hist[0].LoadKg != 100 {
		t.Fatalf("unexpected last-week history query: hist=%+v err=%v", hist, err)
	}

	roms, err := reopened.ListSessionROM(ctx, "sess-this-week")
	if err != nil || len(roms) != 1 || roms[0].SquatDepthM != -0.06 || roms[0].ValidMask != romMask {
		t.Fatalf("unexpected rom records: roms=%+v err=%v", roms, err)
	}

	hrs, err := reopened.ListSessionHR(ctx, "sess-this-week", 2)
	if err != nil || len(hrs) != 2 || hrs[0].BPM != 114 || hrs[1].BPM != 148 {
		t.Fatalf("unexpected hr samples (want newest first 114, 148): hrs=%+v err=%v", hrs, err)
	}

	if _, err := reopened.GetSession(ctx, "non-existent"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("expected ErrNotFound, got %v", err)
	}
}

func TestSQLiteStore_DuplicateSetIndexRejected(t *testing.T) {
	ctx := context.Background()
	store, err := NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	now := time.Now().UTC().Unix()
	if err := store.CreateSession(ctx, SessionRecord{
		SessionID:        "sess-dup",
		StartedAtNS:      10,
		StartedAtUnixSec: now,
	}); err != nil {
		t.Fatalf("CreateSession failed: %v", err)
	}

	set := model.SetSummary{
		SetIndex:      1,
		Exercise:      model.ExerciseSquat,
		LoadKg:        100,
		EffectiveReps: 3,
	}
	if err := store.SaveSet(ctx, "sess-dup", now, now+20, set); err != nil {
		t.Fatalf("first SaveSet failed: %v", err)
	}
	if err := store.SaveSet(ctx, "sess-dup", now, now+25, set); err == nil {
		t.Fatalf("expected duplicate (session_id, set_index) SaveSet to fail due to UNIQUE constraint")
	}
}

func TestSQLiteStore_LegacyROMTableMigration(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy.db")

	// Seed a legacy database without the valid_mask column on rom_records.
	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy sqlite failed: %v", err)
	}
	legacyDDL := `
CREATE TABLE sessions (
	session_id TEXT PRIMARY KEY,
	started_at_ns INTEGER NOT NULL,
	ended_at_ns INTEGER NOT NULL DEFAULT 0,
	started_at_unix_sec INTEGER NOT NULL,
	ended_at_unix_sec INTEGER NOT NULL DEFAULT 0,
	recovery_advice TEXT NOT NULL DEFAULT '',
	markdown_summary TEXT NOT NULL DEFAULT ''
);
CREATE TABLE rom_records (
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
	timestamp_ns INTEGER NOT NULL,
	recorded_at_unix_sec INTEGER NOT NULL
);`
	if _, err := rawDB.ExecContext(ctx, legacyDDL); err != nil {
		_ = rawDB.Close()
		t.Fatalf("seed legacy schema failed: %v", err)
	}
	_ = rawDB.Close()

	store, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore migration failed: %v", err)
	}
	defer store.Close()

	now := time.Now().UTC().Unix()
	if err := store.CreateSession(ctx, SessionRecord{SessionID: "sess-mig", StartedAtNS: 1, StartedAtUnixSec: now}); err != nil {
		t.Fatalf("CreateSession failed: %v", err)
	}
	mask := model.ROMValidLeftKnee | model.ROMValidSquatDepth
	if err := store.SaveROMRecord(ctx, "sess-mig", now, model.ROMMeasurement{
		LeftKneeDeg: 85.0,
		SquatDepthM: -0.05,
		TimestampNS: 100,
		ValidMask:   mask,
	}); err != nil {
		t.Fatalf("SaveROMRecord after migration failed: %v", err)
	}
	roms, err := store.ListSessionROM(ctx, "sess-mig")
	if err != nil || len(roms) != 1 || roms[0].ValidMask != mask {
		t.Fatalf("unexpected migrated ROM rows: roms=%+v err=%v", roms, err)
	}
}

func seedLegacySetsSchema(t *testing.T, dbPath string) *sql.DB {
	t.Helper()
	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy sqlite failed: %v", err)
	}
	legacyDDL := `
CREATE TABLE sessions (
	session_id TEXT PRIMARY KEY,
	started_at_ns INTEGER NOT NULL,
	ended_at_ns INTEGER NOT NULL DEFAULT 0,
	started_at_unix_sec INTEGER NOT NULL,
	ended_at_unix_sec INTEGER NOT NULL DEFAULT 0,
	recovery_advice TEXT NOT NULL DEFAULT '',
	markdown_summary TEXT NOT NULL DEFAULT ''
);
CREATE TABLE sets (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	session_id TEXT NOT NULL,
	set_index INTEGER NOT NULL,
	exercise TEXT NOT NULL,
	load_kg REAL NOT NULL,
	effective_reps INTEGER NOT NULL,
	mean_velocity_mps REAL NOT NULL,
	peak_velocity_mps REAL NOT NULL,
	velocity_loss_pct REAL NOT NULL,
	vl_target_met INTEGER NOT NULL,
	started_at_ns INTEGER NOT NULL,
	ended_at_ns INTEGER NOT NULL,
	started_at_unix_sec INTEGER NOT NULL,
	ended_at_unix_sec INTEGER NOT NULL
);
CREATE TABLE reps (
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
	completed_at_ns INTEGER NOT NULL
);`
	if _, err := rawDB.Exec(legacyDDL); err != nil {
		_ = rawDB.Close()
		t.Fatalf("seed legacy sets schema failed: %v", err)
	}
	return rawDB
}

func TestSQLiteStore_DuplicateSetsMigration_IdenticalDedup(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy_dup_identical.db")
	rawDB := seedLegacySetsSchema(t, dbPath)

	// Insert one session with two identical duplicate set_index=1 rows (differing only by 2ms ended_at_ns)
	// and identical reps, simulating a legacy concurrent StopSet double-write.
	_, err := rawDB.Exec(`
INSERT INTO sessions (session_id, started_at_ns, started_at_unix_sec) VALUES ('sess-dup', 100, 1700000000);
INSERT INTO sets (session_id, set_index, exercise, load_kg, effective_reps, mean_velocity_mps, peak_velocity_mps, velocity_loss_pct, vl_target_met, started_at_ns, ended_at_ns, started_at_unix_sec, ended_at_unix_sec)
VALUES
  ('sess-dup', 1, 'squat', 100.0, 1, 0.72, 1.05, 0.0, 1, 1000, 5000000, 1700000010, 1700000040),
  ('sess-dup', 1, 'squat', 100.0, 1, 0.72, 1.05, 0.0, 1, 1000, 7000000, 1700000010, 1700000040);
INSERT INTO reps (set_id, rep_index, mean_velocity_mps, peak_velocity_mps, mean_power_w, peak_power_w, rom_m, concentric_duration_ns, eccentric_duration_ns, velocity_loss_pct, bar_path_json, completed_at_ns)
VALUES
  (1, 1, 0.72, 1.05, 706.0, 1100.0, 0.65, 900000000, 1000000000, 0.0, '[]', 4000000),
  (2, 1, 0.72, 1.05, 706.0, 1100.0, 0.65, 900000000, 1000000000, 0.0, '[]', 4000000);`)
	if err != nil {
		_ = rawDB.Close()
		t.Fatalf("seed identical duplicate sets failed: %v", err)
	}
	_ = rawDB.Close()

	store, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore failed to deduplicate identical legacy sets: %v", err)
	}
	defer store.Close()

	sets, err := store.ListSessionSets(ctx, "sess-dup")
	if err != nil || len(sets) != 1 || len(sets[0].Reps) != 1 || sets[0].LoadKg != 100.0 {
		t.Fatalf("expected 1 deduplicated set with 1 rep, got sets=%+v err=%v", sets, err)
	}
	// Verify unique index is enforced after migration.
	if err := store.SaveSet(ctx, "sess-dup", 1700000010, 1700000045, sets[0]); err == nil {
		t.Fatalf("expected duplicate SaveSet to fail after migration created unique index")
	}
}

func TestSQLiteStore_DuplicateSetsMigration_ConflictFailsSafely(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy_dup_conflict.db")
	rawDB := seedLegacySetsSchema(t, dbPath)

	// Insert conflicting duplicate set_index=1 rows (100kg vs 120kg) that cannot be auto-deduplicated safely.
	_, err := rawDB.Exec(`
INSERT INTO sessions (session_id, started_at_ns, started_at_unix_sec) VALUES ('sess-conflict', 100, 1700000000);
INSERT INTO sets (session_id, set_index, exercise, load_kg, effective_reps, mean_velocity_mps, peak_velocity_mps, velocity_loss_pct, vl_target_met, started_at_ns, ended_at_ns, started_at_unix_sec, ended_at_unix_sec)
VALUES
  ('sess-conflict', 1, 'squat', 100.0, 3, 0.72, 1.05, 10.0, 1, 1000, 5000000, 1700000010, 1700000040),
  ('sess-conflict', 1, 'squat', 120.0, 3, 0.65, 0.98, 12.0, 1, 1000, 6000000, 1700000010, 1700000041);`)
	if err != nil {
		_ = rawDB.Close()
		t.Fatalf("seed conflicting duplicate sets failed: %v", err)
	}
	_ = rawDB.Close()

	store, err := NewSQLiteStore(ctx, dbPath)
	if err == nil {
		_ = store.Close()
		t.Fatalf("expected NewSQLiteStore to reject conflicting duplicate sets")
	}
	if !strings.Contains(err.Error(), "sess-conflict") || !strings.Contains(err.Error(), "conflicting duplicate") {
		t.Fatalf("expected explicit conflict details in error, got: %v", err)
	}

	// Verify rollback left both original rows intact without silent data loss.
	verifyDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("reopen raw sqlite failed: %v", err)
	}
	defer verifyDB.Close()
	var count int
	if err := verifyDB.QueryRow(`SELECT COUNT(*) FROM sets WHERE session_id = 'sess-conflict'`).Scan(&count); err != nil {
		t.Fatalf("count sets failed: %v", err)
	}
	if count != 2 {
		t.Fatalf("expected conflicting rows to remain untouched (count=2), got %d", count)
	}
}

func TestSQLiteStore_DuplicateSetsMigration_EndTimeExceedsToleranceFails(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy_dup_far_apart.db")
	rawDB := seedLegacySetsSchema(t, dbPath)

	// Two rows with identical metrics but ended_at_ns 1 hour apart must NOT be auto-merged.
	_, err := rawDB.Exec(`
INSERT INTO sessions (session_id, started_at_ns, started_at_unix_sec) VALUES ('sess-hour-gap', 100, 1700000000);
INSERT INTO sets (session_id, set_index, exercise, load_kg, effective_reps, mean_velocity_mps, peak_velocity_mps, velocity_loss_pct, vl_target_met, started_at_ns, ended_at_ns, started_at_unix_sec, ended_at_unix_sec)
VALUES
  ('sess-hour-gap', 1, 'squat', 100.0, 1, 0.72, 1.05, 0.0, 1, 1000, 5000000, 1700000010, 1700000040),
  ('sess-hour-gap', 1, 'squat', 100.0, 1, 0.72, 1.05, 0.0, 1, 1000, 3600005000000, 1700000010, 1700003640);`)
	if err != nil {
		_ = rawDB.Close()
		t.Fatalf("seed 1h gap duplicate sets failed: %v", err)
	}
	_ = rawDB.Close()

	store, err := NewSQLiteStore(ctx, dbPath)
	if err == nil {
		_ = store.Close()
		t.Fatalf("expected NewSQLiteStore to reject duplicate sets whose end timestamps differ by 1 hour")
	}
	if !strings.Contains(err.Error(), "sess-hour-gap") {
		t.Fatalf("expected session id in conflict error, got: %v", err)
	}

	verifyDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("reopen raw sqlite failed: %v", err)
	}
	defer verifyDB.Close()
	var count int
	if err := verifyDB.QueryRow(`SELECT COUNT(*) FROM sets WHERE session_id = 'sess-hour-gap'`).Scan(&count); err != nil {
		t.Fatalf("count sets failed: %v", err)
	}
	if count != 2 {
		t.Fatalf("expected 1h-gap rows to remain untouched (count=2), got %d", count)
	}
}

func TestSQLiteStore_LegacySetsCustomExerciseNameMigration(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy_custom_name.db")
	rawDB := seedLegacySetsSchema(t, dbPath)
	_ = rawDB.Close()

	store, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore migration for custom_exercise_name failed: %v", err)
	}
	defer store.Close()

	now := time.Now().UTC().Unix()
	if err := store.CreateSession(ctx, SessionRecord{SessionID: "sess-custom", StartedAtNS: 1, StartedAtUnixSec: now}); err != nil {
		t.Fatalf("CreateSession failed: %v", err)
	}
	if err := store.SaveSet(ctx, "sess-custom", now, now+20, model.SetSummary{
		SetIndex:           1,
		Exercise:           model.ExerciseCustom,
		CustomExerciseName: "barbell_row",
		LoadKg:             70,
		EffectiveReps:      5,
	}); err != nil {
		t.Fatalf("SaveSet barbell_row failed: %v", err)
	}
	if err := store.SaveSet(ctx, "sess-custom", now+30, now+50, model.SetSummary{
		SetIndex:           2,
		Exercise:           model.ExerciseCustom,
		CustomExerciseName: "bicep_curl",
		LoadKg:             30,
		EffectiveReps:      8,
	}); err != nil {
		t.Fatalf("SaveSet bicep_curl failed: %v", err)
	}

	curls, err := store.QueryHistorySets(ctx, HistoryFilter{
		Exercise:           model.ExerciseCustom,
		CustomExerciseName: "bicep_curl",
	})
	if err != nil || len(curls) != 1 || curls[0].CustomExerciseName != "bicep_curl" || curls[0].LoadKg != 30 {
		t.Fatalf("expected only bicep_curl custom set, got sets=%+v err=%v", curls, err)
	}
}

func TestDuplicateSetEndWindow(t *testing.T) {
	const sec = int64(time.Second)
	type end struct{ ns, unix int64 }
	a, b, c := end{21 * sec, 21}, end{25 * sec, 25}, end{29 * sec, 29}
	cases := map[string][]end{
		"abc": {a, b, c}, "acb": {a, c, b}, "bac": {b, a, c}, "bca": {b, c, a}, "cab": {c, a, b}, "cba": {c, b, a},
		"monotonic only": {a, b, {26*sec + 1, 26}},
		"wall only":      {a, b, {26 * sec, 27}},
		"overflow":       {{-1, 21}, {1<<63 - 1, 21}, {-1, 21}},
		"boundary":       {b, a, {26 * sec, 26}},
	}
	for name, ends := range cases {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "legacy.db")
			db := seedLegacySetsSchema(t, path)
			defer db.Close()
			if _, err := db.Exec("INSERT INTO sessions(session_id,started_at_ns,started_at_unix_sec) VALUES ('s',0,1)"); err != nil {
				t.Fatal(err)
			}
			// The first group can always be merged. A conflict in the second must preserve both.
			for i, v := range append([]end{a, b}, ends...) {
				group := 1
				if i >= 2 {
					group = 2
				}
				if _, err := db.Exec("INSERT INTO sets VALUES(NULL,'s',?,'squat',60,1,1,1,1,1,0,?,1,?)", group, v.ns, v.unix); err != nil {
					t.Fatal(err)
				}
				if _, err := db.Exec("INSERT INTO reps VALUES(NULL,?,1,1,1,1,1,1,1,1,1,'[]',1)", i+1); err != nil {
					t.Fatal(err)
				}
			}
			for range 2 {
				store, err := NewSQLiteStore(context.Background(), path)
				if store != nil {
					store.Close()
				}
				if name == "boundary" {
					if err != nil {
						t.Fatal(err)
					}
				} else if err == nil || !strings.Contains(err.Error(), "set_index=2") {
					t.Fatalf("expected conflict for group 2, got %v", err)
				}
			}
			want := "1,2,3,4,5"
			if name == "boundary" {
				want = "1,3"
			}
			for _, q := range []string{"SELECT group_concat(id) FROM (SELECT id FROM sets ORDER BY id)", "SELECT group_concat(set_id) FROM (SELECT set_id FROM reps ORDER BY set_id)"} {
				var got string
				if err := db.QueryRow(q).Scan(&got); err != nil || got != want {
					t.Fatalf("%s: got %q want %q, err %v", q, got, want, err)
				}
			}
		})
	}
}
