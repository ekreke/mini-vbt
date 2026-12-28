package markerless

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ekreke/mini-vbt/internal/model"
)

func floatPtr(v float64) *float64 { return &v }

func TestR1ManifestAndGateCounterexamples(t *testing.T) {
	t.Run("rejects out-of-bounds segment in LoadManifest and EvaluateGate", func(t *testing.T) {
		m := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		// 600-frame clip annotated with segment starting at frame 650.
		m.Clips[3].FrameCount = 600
		m.Clips[3].Segments = []SceneSegment{{
			StartFrame: 650,
			EndFrame:   680,
			Tag:        SceneMultiPerson,
		}}

		tmp := t.TempDir()
		path := filepath.Join(tmp, "oob.json")
		raw, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadManifest(path); err == nil {
			t.Fatal("LoadManifest must reject segment at frame 650 on 600-frame clip")
		}

		// Calling EvaluateGate directly must also reject it.
		gate := EvaluateGate(m, buildPassingResults(), buildPassingBoardPerf())
		if gate.Passed {
			t.Fatalf("EvaluateGate must reject out-of-bounds segment, got passed=true")
		}
	})

	t.Run("rejects missing or failing segment score despite 97% full-clip hit rate", func(t *testing.T) {
		m := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		m.Clips[3].Segments = []SceneSegment{{
			StartFrame: 100,
			EndFrame:   200,
			Tag:        SceneMultiPerson,
		}}

		// Case A: full-clip hit rate is 97%, but multi_person segment has no score at all.
		resMissing := buildPassingResults()
		resMissing[3].Segments = nil
		gateA := EvaluateGate(m, resMissing, buildPassingBoardPerf())
		if gateA.Passed {
			t.Fatal("EvaluateGate must fail when multi_person segment lacks independent score")
		}
		joinedA := strings.Join(gateA.Failures, "\n")
		if !strings.Contains(joinedA, "blind_side_multi") || !strings.Contains(joinedA, "multi_person") {
			t.Fatalf("expected failure message to report clip ID and scene, got: %s", joinedA)
		}

		// Case B: full-clip hit rate is 97%, but multi_person segment is 0% hits.
		resZero := buildPassingResults()
		resZero[3].Segments = []SegmentScore{{
			SceneSegment: m.Clips[3].Segments[0],
			Visible:      101,
			Hits:         0,
		}}
		gateB := EvaluateGate(m, resZero, buildPassingBoardPerf())
		if gateB.Passed {
			t.Fatal("EvaluateGate must fail when multi_person segment has 0 hits despite 97% full-clip rate")
		}
		joinedB := strings.Join(gateB.Failures, "\n")
		if !strings.Contains(joinedB, "blind_side_multi") || !strings.Contains(joinedB, "[100,200]") || !strings.Contains(joinedB, "multi_person") {
			t.Fatalf("expected failure message to report clip ID, interval [100,200], and scene, got: %s", joinedB)
		}
	})

	t.Run("rejects zero-rep false counts even when FalseReps is 0 and rejects missing expected_reps", func(t *testing.T) {
		m := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		res := buildPassingResults()
		// Find the zero-rep negative clip and inject 3 false detections while falsely reporting FalseReps=0.
		negIdx := -1
		for i, c := range m.Clips {
			if c.ExpectedReps == 0 {
				negIdx = i
				break
			}
		}
		if negIdx < 0 {
			t.Fatal("buildPassingManifest must include a zero-rep negative clip")
		}
		res[negIdx].DetectedReps = 3
		res[negIdx].FalseReps = 0
		res[negIdx].MissedReps = 0
		res[negIdx].DuplicateReps = 0

		gate := EvaluateGate(m, res, buildPassingBoardPerf())
		if gate.Passed {
			t.Fatal("EvaluateGate must fail when expected_reps=0 clip detects 3 reps even if FalseReps=0")
		}

		// Missing expected_reps key in JSON must fail at LoadManifest as an input error.
		tmp := t.TempDir()
		missingJSON := `{
			"version": "1.0",
			"clips": [{
				"id": "neg_missing",
				"split": "blind",
				"source_id": "src_neg_missing",
				"video_path": "neg.rgb",
				"sha256": "` + strings.Repeat("b", 64) + `",
				"pts_path": "neg.pts",
				"pts_sha256": "` + strings.Repeat("c", 64) + `",
				"width": 640,
				"height": 480,
				"fps": 30,
				"frame_count": 100
			}]
		}`
		p := filepath.Join(tmp, "missing_expected.json")
		if err := os.WriteFile(p, []byte(missingJSON), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadManifest(p); err == nil || !strings.Contains(err.Error(), "expected_reps") {
			t.Fatalf("LoadManifest must report missing expected_reps input error, got: %v", err)
		}
	})

	t.Run("rejects reused source across dev and blind and rejects duplicate or missing results", func(t *testing.T) {
		// Case A: Same source_id with different case/whitespace between dev and blind.
		m1 := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		m1.Clips[3].SourceID = "  SRC_GYM  "
		if err := ValidateManifest(m1); err == nil {
			t.Fatal("ValidateManifest must reject case/whitespace-variant source reuse between dev and blind")
		}
		if g := EvaluateGate(m1, buildPassingResults(), buildPassingBoardPerf()); g.Passed {
			t.Fatal("EvaluateGate must reject source reuse between dev and blind")
		}

		// Case B: Same video_path with ./ prefix between dev and blind.
		m2 := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		m2.Clips[3].VideoPath = "./" + m2.Clips[1].VideoPath
		if err := ValidateManifest(m2); err == nil {
			t.Fatal("ValidateManifest must reject cleaned-path video reuse between dev and blind")
		}

		// Case C: Duplicate result or missing result.
		m3 := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		resDup := buildPassingResults()
		resDup[len(resDup)-1] = resDup[0]
		if g := EvaluateGate(m3, resDup, buildPassingBoardPerf()); g.Passed {
			t.Fatal("EvaluateGate must reject duplicate clip results")
		}
		resMissing := buildPassingResults()[:len(m3.Clips)-1]
		if g := EvaluateGate(m3, resMissing, buildPassingBoardPerf()); g.Passed {
			t.Fatal("EvaluateGate must reject missing clip results")
		}
	})

	t.Run("rejects single-round board perf failure even when aggregate looks passing", func(t *testing.T) {
		m := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		res := buildPassingResults()

		// Round 2 exceeds P95 (35.1ms > 33.3ms), while aggregate claims 25.0ms.
		perf := buildPassingBoardPerf()
		perf.Rounds[1].SteadyP95MS = 35.1
		perf.SteadyP95MS = 25.0
		g1 := EvaluateGate(m, res, perf)
		if g1.Passed {
			t.Fatal("EvaluateGate must fail when round 2 P95 exceeds 33.3ms even if aggregate is passing")
		}
		if len(perf.Rounds) != 3 {
			t.Fatalf("per-round data must be preserved, got %d rounds", len(perf.Rounds))
		}

		// Round 3 drops below 29.5 FPS, while aggregate claims 30.0 FPS.
		perfFPS := buildPassingBoardPerf()
		perfFPS.Rounds[2].ActualFPS = 29.1
		perfFPS.ActualFPS = 30.0
		if g2 := EvaluateGate(m, res, perfFPS); g2.Passed {
			t.Fatal("EvaluateGate must fail when round 3 actual_fps < 29.5")
		}

		// Aggregate ActualFPS < 29.5 directly.
		perfAggFPS := buildPassingBoardPerf()
		perfAggFPS.ActualFPS = 29.0
		if g3 := EvaluateGate(m, res, perfAggFPS); g3.Passed {
			t.Fatal("EvaluateGate must fail when aggregate actual_fps < 29.5")
		}
	})

	t.Run("rejects unexecuted lock or occlusion recovery with zero latency and rejects split forgery", func(t *testing.T) {
		m := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))

		// Unexecuted first motion lock with 0.0s must fail.
		resNoLock := buildPassingResults()
		resNoLock[3].FirstMotionLockTested = false
		resNoLock[3].FirstMotionLockSec = 0
		if g := EvaluateGate(m, resNoLock, buildPassingBoardPerf()); g.Passed {
			t.Fatal("EvaluateGate must reject unexecuted first-motion lock with 0s")
		}

		// Natural occlusion segment with nil RecoverySec must fail.
		resNoRec := buildPassingResults()
		resNoRec[4].Segments[0].RecoverySec = nil
		if g := EvaluateGate(m, resNoRec, buildPassingBoardPerf()); g.Passed {
			t.Fatal("EvaluateGate must reject nil occlusion segment RecoverySec")
		}

		// Putting gym into SplitBlind must fail missing gym dev benchmark.
		mForge := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		mForge.Clips[1].Split = SplitBlind
		mForge.Clips[1].VideoPath = "unique_gym_forged.rgb"
		mForge.Clips[1].SHA256 = strings.Repeat("f", 64)
		resForge := buildPassingResults()
		resForge[1].Split = SplitBlind
		if g := EvaluateGate(mForge, resForge, buildPassingBoardPerf()); g.Passed {
			t.Fatal("EvaluateGate must reject gym benchmark placed in blind split")
		}
	})
}

func TestValidateManifestExerciseField(t *testing.T) {
	validExercises := []struct {
		name     string
		exercise model.ExerciseType
	}{
		{name: "empty_default", exercise: ""},
		{name: "squat", exercise: model.ExerciseSquat},
		{name: "bench_press", exercise: model.ExerciseBenchPress},
		{name: "deadlift", exercise: model.ExerciseDeadlift},
		{name: "overhead_press", exercise: model.ExerciseOverheadPress},
	}

	for _, tc := range validExercises {
		t.Run("valid_"+tc.name, func(t *testing.T) {
			m := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
			m.Clips[0].Exercise = tc.exercise
			if err := ValidateManifest(m); err != nil {
				t.Fatalf("ValidateManifest rejected valid exercise %q: %v", tc.exercise, err)
			}
		})
	}

	// Verify explicit string literal "deadlift" round-trips through JSON and LoadManifest.
	t.Run("load_manifest_json_deadlift", func(t *testing.T) {
		m := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
		m.Clips[1].Exercise = model.ExerciseType("deadlift")
		raw, err := json.Marshal(m)
		if err != nil {
			t.Fatalf("marshal manifest: %v", err)
		}
		path := filepath.Join(t.TempDir(), "deadlift_manifest.json")
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatalf("write manifest: %v", err)
		}
		loaded, err := LoadManifest(path)
		if err != nil {
			t.Fatalf("LoadManifest rejected valid deadlift exercise: %v", err)
		}
		if loaded.Clips[1].Exercise != model.ExerciseDeadlift {
			t.Fatalf("loaded exercise mismatch: got %q, want %q", loaded.Clips[1].Exercise, model.ExerciseDeadlift)
		}
	})

	invalidExercises := []string{"curl", "bench", "DEADLIFT", "bicep_curl"}
	for _, ex := range invalidExercises {
		t.Run("invalid_"+ex, func(t *testing.T) {
			m := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
			m.Clips[2].Exercise = model.ExerciseType(ex)
			err := ValidateManifest(m)
			if err == nil {
				t.Fatalf("ValidateManifest must reject invalid exercise %q", ex)
			}
			msg := err.Error()
			if !strings.Contains(msg, "invalid exercise") || !strings.Contains(msg, m.Clips[2].ID) || !strings.Contains(msg, ex) {
				t.Fatalf("expected clear error mentioning clip id and invalid exercise %q, got: %v", ex, err)
			}

			// LoadManifest must also reject the invalid exercise from JSON.
			raw, marshalErr := json.Marshal(m)
			if marshalErr != nil {
				t.Fatalf("marshal manifest: %v", marshalErr)
			}
			path := filepath.Join(t.TempDir(), "invalid_exercise.json")
			if writeErr := os.WriteFile(path, raw, 0o600); writeErr != nil {
				t.Fatalf("write manifest: %v", writeErr)
			}
			if _, loadErr := LoadManifest(path); loadErr == nil || !strings.Contains(loadErr.Error(), "invalid exercise") {
				t.Fatalf("LoadManifest must reject invalid exercise %q, got: %v", ex, loadErr)
			}
		})
	}
}
