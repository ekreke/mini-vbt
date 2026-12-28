package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	ml "github.com/ekreke/mini-vbt/internal/vision/markerless"
)

func shaHex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func writeSyntheticClip(t *testing.T, dir, id string, frames int, badPTS, truncateRGB bool) ml.ClipEntry {
	t.Helper()
	const w, h = 64, 48
	rgbBytes := make([]byte, frames*w*h*3)
	if truncateRGB && len(rgbBytes) > 10 {
		rgbBytes = rgbBytes[:len(rgbBytes)-10]
	}
	var ptsBuf strings.Builder
	var refBuf strings.Builder
	for i := 0; i < frames; i++ {
		ts := float64(i) / 30.0
		if badPTS && i == frames-1 {
			ts = float64(i-1) / 30.0
		}
		fmt.Fprintf(&ptsBuf, "%.6f\n", ts)
		fmt.Fprintf(&refBuf, "32.0 24.0 16.0\n")
	}

	rgbPath := filepath.Join(dir, id+".rgb")
	ptsPath := filepath.Join(dir, id+".pts")
	refPath := filepath.Join(dir, id+".ref")
	if err := os.WriteFile(rgbPath, rgbBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(ptsPath, []byte(ptsBuf.String()), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(refPath, []byte(refBuf.String()), 0o600); err != nil {
		t.Fatal(err)
	}

	return ml.ClipEntry{
		ID:              id,
		Split:           ml.SplitDev,
		SourceID:        "src_" + id,
		VideoPath:       id + ".rgb",
		SHA256:          shaHex(rgbBytes),
		PTSPath:         id + ".pts",
		PTSSHA256:       shaHex([]byte(ptsBuf.String())),
		ReferenceGTPath: id + ".ref",
		ReferenceSHA256: shaHex([]byte(refBuf.String())),
		Width:           w,
		Height:          h,
		FPS:             30,
		FrameCount:      frames,
		ExpectedReps:    0,
		SceneTags:       []ml.SceneTag{ml.SceneLightingNormal},
	}
}

func TestVBTEvalCLIModesAndErrorPaths(t *testing.T) {
	t.Run("dev mode normal execution produces csv, summary, results, key_failures, repro_cmd", func(t *testing.T) {
		tmp := t.TempDir()
		clip := writeSyntheticClip(t, tmp, "idle_small", 6, false, false)
		m := ml.EvalManifest{Version: "1.0", Clips: []ml.ClipEntry{clip}}
		mPath := filepath.Join(tmp, "manifest.json")
		if err := writeJSON(mPath, m); err != nil {
			t.Fatal(err)
		}

		outDir := filepath.Join(tmp, "out_dev")
		if err := run(mPath, "dev", outDir, "", ""); err != nil {
			t.Fatalf("dev run failed: %v", err)
		}
		for _, name := range []string{"idle_small.csv", "results.json", "summary.json", "key_failures.json", "repro_cmd.txt"} {
			if _, err := os.Stat(filepath.Join(outDir, name)); err != nil {
				t.Fatalf("expected artifact %s: %v", name, err)
			}
		}
		csvRaw, err := os.ReadFile(filepath.Join(outDir, "idle_small.csv"))
		if err != nil {
			t.Fatal(err)
		}
		header := strings.SplitN(string(csvRaw), "\n", 2)[0]
		for _, col := range []string{"struct_score", "motion_score", "total_score", "cand_count", "phase", "velocity", "reps"} {
			if !strings.Contains(header, col) {
				t.Fatalf("expected CSV header to contain %q, got: %s", col, header)
			}
		}
	})

	t.Run("rejects missing file, bad SHA256, non-monotonic PTS, and truncated RGB", func(t *testing.T) {
		// Missing file.
		tmp := t.TempDir()
		clip := writeSyntheticClip(t, tmp, "missing_clip", 4, false, false)
		_ = os.Remove(filepath.Join(tmp, "missing_clip.rgb"))
		mPath := filepath.Join(tmp, "m_missing.json")
		_ = writeJSON(mPath, ml.EvalManifest{Version: "1.0", Clips: []ml.ClipEntry{clip}})
		if err := run(mPath, "dev", filepath.Join(tmp, "o1"), "", ""); err == nil {
			t.Fatal("expected error on missing video file")
		}

		// Bad SHA256.
		clip2 := writeSyntheticClip(t, tmp, "bad_hash", 4, false, false)
		clip2.SHA256 = strings.Repeat("0", 64)
		mPath2 := filepath.Join(tmp, "m_hash.json")
		_ = writeJSON(mPath2, ml.EvalManifest{Version: "1.0", Clips: []ml.ClipEntry{clip2}})
		if err := run(mPath2, "dev", filepath.Join(tmp, "o2"), "", ""); err == nil {
			t.Fatal("expected error on sha256 mismatch")
		}

		// Bad non-monotonic PTS.
		clip3 := writeSyntheticClip(t, tmp, "bad_pts", 4, true, false)
		mPath3 := filepath.Join(tmp, "m_pts.json")
		_ = writeJSON(mPath3, ml.EvalManifest{Version: "1.0", Clips: []ml.ClipEntry{clip3}})
		if err := run(mPath3, "dev", filepath.Join(tmp, "o3"), "", ""); err == nil {
			t.Fatal("expected error on non-monotonic PTS")
		}

		// Truncated RGB.
		clip4 := writeSyntheticClip(t, tmp, "trunc_rgb", 4, false, true)
		mPath4 := filepath.Join(tmp, "m_trunc.json")
		_ = writeJSON(mPath4, ml.EvalManifest{Version: "1.0", Clips: []ml.ClipEntry{clip4}})
		if err := run(mPath4, "dev", filepath.Join(tmp, "o4"), "", ""); err == nil {
			t.Fatal("expected error on truncated RGB")
		}
	})

	t.Run("gate mode rejects clip filter, failing thresholds, and missing rep_windows", func(t *testing.T) {
		tmp := t.TempDir()
		clip := writeSyntheticClip(t, tmp, "fail_gate", 6, false, false)
		clip.ExpectedReps = 1
		clip.RepWindows = [][2]int{{1, 5}}
		clip.Segments = []ml.SceneSegment{{StartFrame: 0, EndFrame: 5, Tag: ml.SceneSide}}
		mPath := filepath.Join(tmp, "m_gate.json")
		_ = writeJSON(mPath, ml.EvalManifest{Version: "1.0", Clips: []ml.ClipEntry{clip}})

		// -clip filter must be rejected in gate mode.
		if err := run(mPath, "gate", filepath.Join(tmp, "og0"), "", "fail_gate"); err == nil {
			t.Fatal("gate mode must reject -clip filter")
		}

		// Gate must fail with non-nil error and write gate.json when thresholds/checks fail.
		outGate := filepath.Join(tmp, "og1")
		err := run(mPath, "gate", outGate, "", "")
		if err == nil {
			t.Fatal("gate mode must fail on failing blank clip and missing benchmarks")
		}
		raw, rErr := os.ReadFile(filepath.Join(outGate, "gate.json"))
		if rErr != nil {
			t.Fatalf("expected gate.json to be written on failure: %v", rErr)
		}
		var gs ml.GateSummary
		if err := json.Unmarshal(raw, &gs); err != nil {
			t.Fatal(err)
		}
		if gs.Passed || len(gs.Failures) == 0 {
			t.Fatalf("expected failed GateSummary with failures, got %+v", gs)
		}

		// Missing rep_windows when expected_reps > 0 must fail in gate mode.
		clipNoWin := clip
		clipNoWin.RepWindows = nil
		mPathNoWin := filepath.Join(tmp, "m_nowin.json")
		_ = writeJSON(mPathNoWin, ml.EvalManifest{Version: "1.0", Clips: []ml.ClipEntry{clipNoWin}})
		if err := run(mPathNoWin, "gate", filepath.Join(tmp, "og2"), "", ""); err == nil {
			t.Fatal("gate mode must reject missing rep_windows when expected_reps > 0")
		}
	})
}
