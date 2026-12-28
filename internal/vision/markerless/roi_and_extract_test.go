package markerless

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

func TestConfigAndEnums(t *testing.T) {
	cfg := DefaultConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("DefaultConfig().Validate() failed: %v", err)
	}
	if cfg.MaxCandidates != 24 || cfg.GlobalSearchSlices != 4 || cfg.MinRadiusPx != 18 || cfg.MaxRadiusPx != 96 {
		t.Fatalf("unexpected default config values: %+v", cfg)
	}

	bad := cfg
	bad.AxisRatios = nil
	if err := bad.Validate(); err == nil {
		t.Fatal("expected error for empty AxisRatios")
	}

	bad = cfg
	bad.EnableShoulderAssist = true
	bad.ShoulderAssistMaxHz = 0
	if err := bad.Validate(); err == nil {
		t.Fatal("expected error when EnableShoulderAssist is true with 0 Hz")
	}

	states := []TrackingState{
		StateUnspecified, StateSearching, StateUnconfirmed, StateLocked, StateCorrecting, StateLost,
	}
	for _, st := range states {
		if st.String() == "" || strings.HasPrefix(st.String(), "unknown") {
			t.Fatalf("unexpected TrackingState.String(): %q", st.String())
		}
	}

	actions := []DecisionAction{
		ActionNone, ActionRealtimeSample, ActionHoldCommit, ActionReleaseCommit, ActionRetroactiveCommit, ActionAbortCurrentRep,
	}
	for _, act := range actions {
		if act.String() == "" || strings.HasPrefix(act.String(), "unknown") {
			t.Fatalf("unexpected DecisionAction.String(): %q", act.String())
		}
	}
}

func TestActiveROIDetectorLetterbox(t *testing.T) {
	const w, h = 640, 480
	det := NewActiveROIDetector()

	t.Run("RGB24 top and bottom bars", func(t *testing.T) {
		f := makeSyntheticRGB24Frame(w, h, 130, 135, 140)
		fillRGB24Rect(f, 0, 0, w, 60, 2, 3, 2)
		fillRGB24Rect(f, 0, h-52, w, h, 4, 4, 5)

		roi, err := det.Detect(f)
		if err != nil {
			t.Fatalf("Detect failed: %v", err)
		}
		if !roi.Valid {
			t.Fatal("expected valid ROI")
		}
		if roi.X0 != 0 || roi.X1 != w || roi.Y0 != 60 || roi.Y1 != h-52 {
			t.Fatalf("unexpected ROI: got [%d,%d)x[%d,%d), want [0,%d)x[60,%d)", roi.X0, roi.X1, roi.Y0, roi.Y1, w, h-52)
		}
		wantCY := float64(60+h-52) * 0.5
		if math.Abs(roi.CenterX-320) > 1e-6 || math.Abs(roi.CenterY-wantCY) > 1e-6 {
			t.Fatalf("unexpected ROI center: (%.2f, %.2f), want (320, %.2f)", roi.CenterX, roi.CenterY, wantCY)
		}
	})

	t.Run("RGB24 left and right bars", func(t *testing.T) {
		f := makeSyntheticRGB24Frame(w, h, 120, 125, 130)
		fillRGB24Rect(f, 0, 0, 84, h, 3, 3, 3)
		fillRGB24Rect(f, w-76, 0, w, h, 5, 4, 4)

		roi, err := det.Detect(f)
		if err != nil {
			t.Fatalf("Detect failed: %v", err)
		}
		if !roi.Valid {
			t.Fatal("expected valid ROI")
		}
		if roi.X0 != 84 || roi.X1 != w-76 || roi.Y0 != 0 || roi.Y1 != h {
			t.Fatalf("unexpected ROI: got [%d,%d)x[%d,%d), want [84,%d)x[0,%d)", roi.X0, roi.X1, roi.Y0, roi.Y1, w-76, h)
		}
		wantCX := float64(84+w-76) * 0.5
		if math.Abs(roi.CenterX-wantCX) > 1e-6 || math.Abs(roi.CenterY-240) > 1e-6 {
			t.Fatalf("unexpected ROI center: (%.2f, %.2f), want (%.2f, 240)", roi.CenterX, roi.CenterY, wantCX)
		}
	})

	t.Run("NV12 all-side letterbox zero-copy Y plane", func(t *testing.T) {
		f := makeSyntheticNV12Frame(w, h, 140)
		fillNV12YRect(f, 0, 0, w, 48, 2)
		fillNV12YRect(f, 0, h-40, w, h, 3)
		fillNV12YRect(f, 0, 0, 64, h, 2)
		fillNV12YRect(f, w-56, 0, w, h, 4)

		roi, err := det.Detect(f)
		if err != nil {
			t.Fatalf("Detect failed: %v", err)
		}
		if !roi.Valid {
			t.Fatal("expected valid ROI")
		}
		if roi.X0 != 64 || roi.X1 != w-56 || roi.Y0 != 48 || roi.Y1 != h-40 {
			t.Fatalf("unexpected NV12 ROI: got [%d,%d)x[%d,%d), want [64,%d)x[48,%d)", roi.X0, roi.X1, roi.Y0, roi.Y1, w-56, h-40)
		}
		wantCX := float64(64+w-56) * 0.5
		wantCY := float64(48+h-40) * 0.5
		if math.Abs(roi.CenterX-wantCX) > 1e-6 || math.Abs(roi.CenterY-wantCY) > 1e-6 {
			t.Fatalf("unexpected NV12 ROI center: (%.2f, %.2f), want (%.2f, %.2f)", roi.CenterX, roi.CenterY, wantCX, wantCY)
		}
	})

	t.Run("blackout frame marked invalid", func(t *testing.T) {
		f := makeSyntheticRGB24Frame(w, h, 0, 0, 0)
		roi, err := det.Detect(f)
		if err != nil {
			t.Fatalf("Detect failed: %v", err)
		}
		if roi.Valid {
			t.Fatalf("expected invalid ROI for full-black frame, got %+v", roi)
		}
	})
}

func TestCandidateExtractorSyntheticShapesAndDistractors(t *testing.T) {
	const w, h = 640, 480
	cfg := DefaultConfig()
	ext, err := NewCandidateExtractor(cfg)
	if err != nil {
		t.Fatalf("NewCandidateExtractor failed: %v", err)
	}

	t.Run("circle with window grid distractors", func(t *testing.T) {
		f := makeSyntheticRGB24Frame(w, h, 210, 212, 215)
		// Add bright/dark straight-line window grid on right side.
		drawWindowGridRGB24(f, 380, 40, 600, 320, 44, 5)
		// Draw dark barbell plate with metallic inner hub.
		const targetX, targetY, targetR = 220.0, 250.0, 46.0
		drawPlateRGB24(f, targetX, targetY, targetR, 1.0)

		cands := ext.ExtractGlobal(f, cfg.MaxCandidates)
		if len(cands) == 0 {
			t.Fatal("expected candidates from global extraction")
		}
		best, rank := findClosestCandidate(cands, targetX, targetY, 6.0)
		if rank < 0 {
			t.Fatalf("circle target not found; top candidate=%+v", cands[0])
		}
		if rank != 0 {
			t.Fatalf("expected true circle to rank #0 above window grid distractors, got rank=%d (top=%+v, match=%+v)", rank, cands[0], best)
		}
		errPx := math.Hypot(best.CX-targetX, best.CY-targetY)
		if errPx >= 2.0 {
			t.Fatalf("center error %.2fpx >= 2px (got %.2f, %.2f)", errPx, best.CX, best.CY)
		}
		if math.Abs(best.MajorRadiusPx-targetR) > 2.0 {
			t.Fatalf("radius error too large: got %.2f, want %.2f", best.MajorRadiusPx, targetR)
		}
		if best.HubVisibility < 0.8 || best.HubScore < 0.3 {
			t.Fatalf("expected strong hub visibility/score on synthetic plate, got vis=%.2f score=%.2f", best.HubVisibility, best.HubScore)
		}
	})

	t.Run("oblique ellipse 0.68 global, sliced, and local refine", func(t *testing.T) {
		f := makeSyntheticRGB24Frame(w, h, 205, 208, 210)
		drawWindowGridRGB24(f, 400, 50, 610, 360, 48, 4)
		const targetX, targetY, targetR, targetRatio = 214.0, 218.0, 44.0, 0.68
		drawPlateRGB24(f, targetX, targetY, targetR, targetRatio)

		// 1) Full global extraction.
		cands := ext.ExtractGlobal(f, cfg.MaxCandidates)
		best, rank := findClosestCandidate(cands, targetX, targetY, 6.0)
		if rank < 0 {
			t.Fatalf("oblique ellipse not found in global extraction (total=%d)", len(cands))
		}
		errPx := math.Hypot(best.CX-targetX, best.CY-targetY)
		if errPx >= 2.0 {
			t.Fatalf("global oblique center error %.2fpx >= 2px (got %.2f, %.2f)", errPx, best.CX, best.CY)
		}
		if math.Abs(best.AxisRatio-targetRatio) > 0.12 {
			t.Fatalf("oblique axis ratio %.2f too far from %.2f", best.AxisRatio, targetRatio)
		}

		// 2) Amortized 4-slice extraction should also find the oblique ellipse across slices.
		var sliceBest RawCandidate
		foundSlice := false
		for s := 0; s < cfg.GlobalSearchSlices; s++ {
			sc := ext.ExtractGlobalSlice(f, s, cfg.GlobalSearchSlices)
			if m, r := findClosestCandidate(sc, targetX, targetY, 6.0); r >= 0 {
				if !foundSlice || m.EdgeScore > sliceBest.EdgeScore {
					sliceBest = m
					foundSlice = true
				}
			}
		}
		if !foundSlice {
			t.Fatal("oblique ellipse not found across 4 global slices")
		}
		if d := math.Hypot(sliceBest.CX-targetX, sliceBest.CY-targetY); d >= 2.0 {
			t.Fatalf("sliced oblique center error %.2fpx >= 2px", d)
		}

		// 3) Local refinement on a moved frame with velocity prediction.
		f2 := makeSyntheticRGB24Frame(w, h, 205, 208, 210)
		f2.Seq = 2
		f2.TimestampNS = 33_333_333
		const nextX, nextY = targetX + 3.0, targetY - 6.0
		drawPlateRGB24(f2, nextX, nextY, targetR, targetRatio)

		if _, err := ext.PrepareFrame(f2); err != nil {
			t.Fatalf("PrepareFrame failed: %v", err)
		}
		refined, ok := ext.RefineLocal(f2, best, 2.0, -5.0)
		if !ok {
			t.Fatal("RefineLocal failed on moved oblique ellipse")
		}
		if d := math.Hypot(refined.CX-nextX, refined.CY-nextY); d >= 2.0 {
			t.Fatalf("RefineLocal center error %.2fpx >= 2px (got %.2f, %.2f, want %.2f, %.2f)", d, refined.CX, refined.CY, nextX, nextY)
		}
	})

	t.Run("NV12 oblique ellipse extraction and steady-state zero-alloc RefineLocal", func(t *testing.T) {
		f := makeSyntheticNV12Frame(w, h, 205)
		const targetX, targetY, targetR, targetRatio = 300.0, 240.0, 42.0, 0.72
		drawPlateNV12(f, targetX, targetY, targetR, targetRatio)

		cands := ext.ExtractGlobal(f, cfg.MaxCandidates)
		best, rank := findClosestCandidate(cands, targetX, targetY, 6.0)
		if rank < 0 {
			t.Fatalf("NV12 oblique ellipse not found (total=%d)", len(cands))
		}
		if d := math.Hypot(best.CX-targetX, best.CY-targetY); d >= 2.0 {
			t.Fatalf("NV12 center error %.2fpx >= 2px", d)
		}

		// Verify RefineLocal on prepared frame performs zero heap allocations.
		allocs := testing.AllocsPerRun(20, func() {
			_, ok := ext.RefineLocal(f, best, 0, 0)
			if !ok {
				t.Fatal("RefineLocal unexpectedly failed")
			}
		})
		if allocs > 0 {
			t.Fatalf("expected 0 heap allocs in steady-state RefineLocal, got %.1f", allocs)
		}
	})
}

func TestRealBlindSampleSmoke(t *testing.T) {
	rgbPath := filepath.Join("..", "..", "..", ".maixpy", "ab", "blind.rgb")
	refPath := filepath.Join("..", "..", "..", ".maixpy", "ab", "blind.ref")

	if _, err := os.Stat(rgbPath); err != nil {
		t.Skipf("real blind sample not available at %s: %v", rgbPath, err)
	}
	if _, err := os.Stat(refPath); err != nil {
		t.Skipf("real blind reference not available at %s: %v", refPath, err)
	}

	refs, err := loadRefFile(refPath)
	if err != nil {
		t.Fatalf("load blind.ref: %v", err)
	}
	if len(refs) < 670 {
		t.Fatalf("unexpected short blind.ref: %d lines", len(refs))
	}

	f, err := os.Open(rgbPath)
	if err != nil {
		t.Fatalf("open blind.rgb: %v", err)
	}
	defer f.Close()

	const w, h = 640, 480
	const frameBytes = w * h * 3
	buf := make([]byte, frameBytes)

	cfg := DefaultConfig()
	ext, err := NewCandidateExtractor(cfg)
	if err != nil {
		t.Fatalf("NewCandidateExtractor: %v", err)
	}

	// Test frame 0, mid-squat frame 667, and blackout recovery frame 674 (1319/2 + ~0.25s at 60fps).
	testFrames := []struct {
		name  string
		index int
	}{
		{name: "frame_0", index: 0},
		{name: "recovery_frame_667", index: 667},
		{name: "recovery_frame_674", index: 674},
	}

	for _, tc := range testFrames {
		if _, err := f.ReadAt(buf, int64(tc.index)*frameBytes); err != nil {
			t.Fatalf("read frame %d: %v", tc.index, err)
		}
		frame := &model.Frame{
			SourceIndex:    tc.index,
			HasSourceIndex: true,
			Seq:            uint64(tc.index + 1),
			TimestampNS:    int64(tc.index) * 33_333_333,
			Width:          w,
			Height:         h,
			Format:         model.PixelFormatRGB24,
			Stride:         w * 3,
			Data:           buf,
		}

		tPrep := time.Now()
		roi, err := ext.PrepareFrame(frame)
		prepDur := time.Since(tPrep)
		if err != nil {
			t.Fatalf("PrepareFrame(%s): %v", tc.name, err)
		}
		if !roi.Valid {
			t.Fatalf("expected valid ROI on %s", tc.name)
		}

		tGlobal := time.Now()
		cands := ext.ExtractGlobal(frame, cfg.MaxCandidates)
		globalDur := time.Since(tGlobal)

		ref := refs[tc.index]
		tolPx := math.Max(0.15*ref.DiameterPx, 10.0)
		match, rank := findMatchingPlateCandidate(cands, ref.CenterX, ref.CenterY, ref.DiameterPx*0.5, tolPx)

		// Benchmark 4-slice amortized scan and local refine.
		var sliceTotal time.Duration
		for s := 0; s < cfg.GlobalSearchSlices; s++ {
			t0 := time.Now()
			_ = ext.ExtractGlobalSlice(frame, s, cfg.GlobalSearchSlices)
			sliceTotal += time.Since(t0)
		}

		var localDur time.Duration
		var localOK bool
		if rank >= 0 {
			t0 := time.Now()
			_, localOK = ext.RefineLocal(frame, match, 0, 0)
			localDur = time.Since(t0)
		}

		t.Logf("%s: ref=(%.1f,%.1f,D=%.1f) ROI=[%d,%d)x[%d,%d) cands=%d rank=%d err=%.2fpx r=%.1f ratio=%.2f edge=%.3f hub=%.2f(vis=%.2f) | prep=%v global=%v slice_avg=%v local=%v(ok=%v)",
			tc.name, ref.CenterX, ref.CenterY, ref.DiameterPx,
			roi.X0, roi.X1, roi.Y0, roi.Y1,
			len(cands), rank,
			math.Hypot(match.CX-ref.CenterX, match.CY-ref.CenterY),
			match.MajorRadiusPx, match.AxisRatio, match.EdgeScore, match.HubScore, match.HubVisibility,
			prepDur, globalDur, sliceTotal/time.Duration(cfg.GlobalSearchSlices), localDur, localOK,
		)

		if rank < 0 || rank >= cfg.MaxCandidates {
			probe := ext.RefineCandidate(frame, RawCandidate{CX: ref.CenterX, CY: ref.CenterY, MajorRadiusPx: ref.DiameterPx * 0.5, AxisRatio: 0.64})
			t.Logf("  GT probe: (%.1f,%.1f) r=%.1f a=%.2f edge=%.3f rankScore=%.3f hub=%.2f", probe.CX, probe.CY, probe.MajorRadiusPx, probe.AxisRatio, probe.EdgeScore, rankScore(probe), probe.HubScore)
			for i, c := range cands {
				t.Logf("  cand[%02d]: (%.1f,%.1f) r=%.1f a=%.2f edge=%.3f rankScore=%.3f dist=%.1f", i, c.CX, c.CY, c.MajorRadiusPx, c.AxisRatio, c.EdgeScore, rankScore(c), math.Hypot(c.CX-ref.CenterX, c.CY-ref.CenterY))
			}
			t.Fatalf("%s: reference plate (%.1f,%.1f,D=%.1f) missing from Top-%d candidates", tc.name, ref.CenterX, ref.CenterY, ref.DiameterPx, cfg.MaxCandidates)
		}
	}
}

func TestEvalManifestAndGate(t *testing.T) {
	t.Run("LoadManifest and VerifyFileSHA256", func(t *testing.T) {
		tmp := t.TempDir()
		sampleFile := filepath.Join(tmp, "clip.bin")
		payload := []byte("markerless-test-video-payload")
		if err := os.WriteFile(sampleFile, payload, 0o600); err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(payload)
		hexSum := hex.EncodeToString(sum[:])

		if err := VerifyFileSHA256(sampleFile, strings.ToUpper(hexSum)); err != nil {
			t.Fatalf("VerifyFileSHA256 failed on valid hash: %v", err)
		}
		if err := VerifyFileSHA256(sampleFile, strings.Repeat("0", 64)); err == nil {
			t.Fatal("expected sha256 mismatch error")
		}
		if err := VerifyFileSHA256(sampleFile, ""); err == nil {
			t.Fatal("expected error on empty sha256")
		}

		manifest := buildPassingManifest(sampleFile, hexSum)
		raw, err := json.Marshal(manifest)
		if err != nil {
			t.Fatal(err)
		}
		manifestPath := filepath.Join(tmp, "manifest.json")
		if err := os.WriteFile(manifestPath, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		loaded, err := LoadManifest(manifestPath)
		if err != nil {
			t.Fatalf("LoadManifest failed: %v", err)
		}
		if len(loaded.Clips) != len(manifest.Clips) {
			t.Fatalf("loaded %d clips, want %d", len(loaded.Clips), len(manifest.Clips))
		}

		// Invalid split should be rejected.
		badManifest := manifest
		badManifest.Clips = []ClipEntry{{ID: "x", Split: "unknown"}}
		badRaw, _ := json.Marshal(badManifest)
		badPath := filepath.Join(tmp, "bad.json")
		_ = os.WriteFile(badPath, badRaw, 0o600)
		if _, err := LoadManifest(badPath); err == nil {
			t.Fatal("expected error for invalid split")
		}
	})

	t.Run("FrameReferenceGT IsHit rules", func(t *testing.T) {
		gt := FrameReferenceGT{
			FrameIndex: 10,
			CenterX:    200,
			CenterY:    172,
			DiameterPx: 80,
			Visible:    true,
			Readable:   true,
		}
		// Exactly 0.10 * 80 = 8px error is a hit when measured and confirmed.
		if !gt.IsHit(208, 172, true, true) {
			t.Fatal("expected hit at 0.10*refD boundary")
		}
		if gt.IsHit(208.1, 172, true, true) {
			t.Fatal("expected miss beyond 0.10*refD")
		}
		// Unconfirmed or predicted fills must NEVER count as hits.
		if gt.IsHit(200, 172, false, true) {
			t.Fatal("predicted/unmeasured frame must not count as hit")
		}
		if gt.IsHit(200, 172, true, false) {
			t.Fatal("unconfirmed frame must not count as hit")
		}
		gt.Readable = false
		if gt.IsHit(200, 172, true, true) {
			t.Fatal("unreadable frame must not count as hit")
		}
	})

	t.Run("EvaluateGate full pass", func(t *testing.T) {
		manifest := buildPassingManifest("dummy.rgb", strings.Repeat("a", 64))
		results := buildPassingResults()
		perf := buildPassingBoardPerf()

		gate := EvaluateGate(manifest, results, perf)
		if !gate.Passed {
			t.Fatalf("expected gate to pass, got failures=%v missing=%v", gate.Failures, gate.MissingRequiredChecks)
		}
		if gate.PassedClips != len(manifest.Clips) {
			t.Fatalf("expected %d passed clips, got %d", len(manifest.Clips), gate.PassedClips)
		}
	})

	t.Run("EvaluateGate rejects missing required blind scene", func(t *testing.T) {
		manifest := buildPassingManifest("dummy.rgb", strings.Repeat("a", 64))
		// Remove multi_person tag from blind clips.
		for i := range manifest.Clips {
			if manifest.Clips[i].Split == SplitBlind {
				filtered := manifest.Clips[i].SceneTags[:0]
				for _, tag := range manifest.Clips[i].SceneTags {
					if tag != SceneMultiPerson {
						filtered = append(filtered, tag)
					}
				}
				manifest.Clips[i].SceneTags = filtered
			}
		}
		gate := EvaluateGate(manifest, buildPassingResults(), buildPassingBoardPerf())
		if gate.Passed {
			t.Fatal("expected gate failure when multi_person is missing from blind split")
		}
		if len(gate.MissingRequiredScenes) != 1 || gate.MissingRequiredScenes[0] != SceneMultiPerson {
			t.Fatalf("expected missing multi_person scene, got %v", gate.MissingRequiredScenes)
		}
	})

	t.Run("EvaluateGate rejects missing low or backlight lighting", func(t *testing.T) {
		manifest := buildPassingManifest("dummy.rgb", strings.Repeat("a", 64))
		for i := range manifest.Clips {
			if manifest.Clips[i].Split == SplitBlind {
				filtered := manifest.Clips[i].SceneTags[:0]
				for _, tag := range manifest.Clips[i].SceneTags {
					if tag != SceneLightingLow && tag != SceneLightingBacklight {
						filtered = append(filtered, tag)
					}
				}
				manifest.Clips[i].SceneTags = filtered
			}
		}
		gate := EvaluateGate(manifest, buildPassingResults(), buildPassingBoardPerf())
		if gate.Passed || !gate.MissingLightingCondition {
			t.Fatalf("expected MissingLightingCondition failure, got %+v", gate)
		}
	})

	t.Run("EvaluateGate rejects localization, latency, rep, calibration, and perf regressions", func(t *testing.T) {
		manifest := buildPassingManifest("dummy.rgb", strings.Repeat("a", 64))

		// 1) Measured hit rate < 95% even if caller passes inflated VisibleHitRate.
		res1 := buildPassingResults()
		res1[0].MeasuredConfirmedHits = 94
		res1[0].ReadableVisibleFrames = 100
		res1[0].VisibleHitRate = 0.99
		if g := EvaluateGate(manifest, res1, buildPassingBoardPerf()); g.Passed {
			t.Fatal("expected failure when measured confirmed hit rate < 95%")
		}

		// 2) First motion lock > 1.0s.
		res2 := buildPassingResults()
		res2[3].FirstMotionLockSec = 1.05
		if g := EvaluateGate(manifest, res2, buildPassingBoardPerf()); g.Passed {
			t.Fatal("expected failure when first motion lock > 1.0s")
		}

		// 3) Occlusion recovery > 0.5s.
		res3 := buildPassingResults()
		res3[4].OcclusionRecoverySec = 0.55
		if g := EvaluateGate(manifest, res3, buildPassingBoardPerf()); g.Passed {
			t.Fatal("expected failure when occlusion recovery > 0.5s")
		}

		// 4) Mislock recovery missing across all clips.
		res4 := buildPassingResults()
		for i := range res4 {
			res4[i].MislockInjectionTested = false
		}
		if g := EvaluateGate(manifest, res4, buildPassingBoardPerf()); g.Passed {
			t.Fatal("expected failure when mislock injection test is missing")
		}

		// 5) Concentric false switch > 0.
		res5 := buildPassingResults()
		res5[1].ConcentricFalseSwitches = 1
		if g := EvaluateGate(manifest, res5, buildPassingBoardPerf()); g.Passed {
			t.Fatal("expected failure when concentric_false_switches > 0")
		}

		// 6) Auto-scale failed.
		res6 := buildPassingResults()
		res6[2].AutoScalePassed = false
		if g := EvaluateGate(manifest, res6, buildPassingBoardPerf()); g.Passed {
			t.Fatal("expected failure when auto-scale fails")
		}

		// 7) Missing boardPerf.
		if g := EvaluateGate(manifest, buildPassingResults(), nil); g.Passed {
			t.Fatal("expected failure when boardPerf is nil")
		}

		// 8) BoardPerf P95 > 33.3ms or RSS > 45MB or drops > 0 or rounds < 3.
		p1 := buildPassingBoardPerf()
		p1.SteadyP95MS = 33.4
		if g := EvaluateGate(manifest, buildPassingResults(), p1); g.Passed {
			t.Fatal("expected failure when SteadyP95MS > 33.3")
		}
		p2 := buildPassingBoardPerf()
		p2.PeakRSSMB = 45.1
		if g := EvaluateGate(manifest, buildPassingResults(), p2); g.Passed {
			t.Fatal("expected failure when PeakRSSMB > 45.0")
		}
		p3 := buildPassingBoardPerf()
		p3.RoundsCompleted = 2
		if g := EvaluateGate(manifest, buildPassingResults(), p3); g.Passed {
			t.Fatal("expected failure when RoundsCompleted < 3")
		}
		p4 := buildPassingBoardPerf()
		p4.ActiveFrameDrops = 1
		if g := EvaluateGate(manifest, buildPassingResults(), p4); g.Passed {
			t.Fatal("expected failure when ActiveFrameDrops > 0")
		}
	})
}

func buildPassingManifest(videoPath, sha string) EvalManifest {
	ptsSHA := strings.Repeat("1", 64)
	refSHA := strings.Repeat("2", 64)
	m := EvalManifest{
		Version: "1.0",
		Clips: []ClipEntry{
			{
				ID:               "reg",
				Split:            SplitRegression,
				SourceID:         "src_reg",
				VideoPath:        videoPath,
				SHA256:           sha,
				PTSPath:          "reg.pts",
				PTSSHA256:        ptsSHA,
				Width:            640,
				Height:           480,
				FPS:              30,
				FrameCount:       400,
				ExpectedReps:     4,
				RequireAutoScale: true,
				SceneTags:        []SceneTag{SceneSide, SceneLightingNormal},
			},
			{
				ID:               "gym",
				Split:            SplitDev,
				SourceID:         "src_gym",
				VideoPath:        videoPath,
				SHA256:           sha,
				PTSPath:          "gym.pts",
				PTSSHA256:        ptsSHA,
				ReferenceGTPath:  "gym.ref",
				ReferenceSHA256:  refSHA,
				Width:            640,
				Height:           480,
				FPS:              30,
				FrameCount:       500,
				ExpectedReps:     5,
				RequireAutoScale: true,
				SceneTags:        []SceneTag{SceneSide, SceneComplexBG, SceneLightingNormal},
			},
			{
				ID:               "blind",
				Split:            SplitDev,
				SourceID:         "src_blind_dev",
				VideoPath:        videoPath,
				SHA256:           sha,
				PTSPath:          "blind.pts",
				PTSSHA256:        ptsSHA,
				ReferenceGTPath:  "blind.ref",
				ReferenceSHA256:  refSHA,
				Width:            640,
				Height:           480,
				FPS:              30,
				FrameCount:       1319,
				ExpectedReps:     5,
				RequireAutoScale: true,
				SceneTags:        []SceneTag{SceneOblique, SceneComplexBG, SceneLightingNormal},
			},
			{
				ID:               "blind_side_multi",
				Split:            SplitBlind,
				SourceID:         "src_blind_side_multi",
				VideoPath:        videoPath + "_blind_side_multi",
				SHA256:           fmt.Sprintf("%064x", 101),
				PTSPath:          "blind_side_multi.pts",
				PTSSHA256:        ptsSHA,
				ReferenceGTPath:  "blind_side_multi.ref",
				ReferenceSHA256:  refSHA,
				Width:            640,
				Height:           480,
				FPS:              30,
				FrameCount:       600,
				ExpectedReps:     5,
				RequireAutoScale: true,
				SceneTags:        []SceneTag{SceneSide, SceneMultiPerson, SceneComplexBG, SceneLightingNormal},
			},
			{
				ID:               "blind_oblique_occ_low",
				Split:            SplitBlind,
				SourceID:         "src_blind_oblique_occ_low",
				VideoPath:        videoPath + "_blind_oblique_occ_low",
				SHA256:           fmt.Sprintf("%064x", 102),
				PTSPath:          "blind_oblique_occ_low.pts",
				PTSSHA256:        ptsSHA,
				ReferenceGTPath:  "blind_oblique_occ_low.ref",
				ReferenceSHA256:  refSHA,
				Width:            640,
				Height:           480,
				FPS:              30,
				FrameCount:       600,
				ExpectedReps:     5,
				RequireAutoScale: true,
				SceneTags:        []SceneTag{SceneOblique, SceneNaturalOcclusion, SceneLightingLow},
				Segments: []SceneSegment{{
					StartFrame: 200,
					EndFrame:   220,
					Tag:        SceneNaturalOcclusion,
				}},
			},
			{
				ID:           "blind_neg_idle",
				Split:        SplitBlind,
				SourceID:     "src_blind_neg_idle",
				VideoPath:    videoPath + "_blind_neg_idle",
				SHA256:       fmt.Sprintf("%064x", 103),
				PTSPath:      "blind_neg_idle.pts",
				PTSSHA256:    ptsSHA,
				Width:        640,
				Height:       480,
				FPS:          30,
				FrameCount:   180,
				ExpectedReps: 0,
				SceneTags:    []SceneTag{SceneComplexBG, SceneLightingNormal},
			},
		},
	}
	return m
}

func buildPassingResults() []ClipEvalMetrics {
	occRec := 0.35
	return []ClipEvalMetrics{
		{
			ClipID:                  "reg",
			Split:                   SplitRegression,
			ReadableVisibleFrames:   400,
			MeasuredConfirmedHits:   396,
			VisibleHitRate:          0.99,
			FirstMotionLockTested:   true,
			FirstMotionLockSec:      0.35,
			MislockInjectionTested:  true,
			MislockRecoverySec:      0.60,
			ExpectedReps:            4,
			DetectedReps:            4,
			AutoScaleTested:         true,
			AutoScalePassed:         true,
			AutoScalePixelsPerMeter: 185.0,
		},
		{
			ClipID:                  "gym",
			Split:                   SplitDev,
			ReadableVisibleFrames:   500,
			MeasuredConfirmedHits:   495,
			VisibleHitRate:          0.99,
			FirstMotionLockTested:   true,
			FirstMotionLockSec:      0.40,
			ExpectedReps:            5,
			DetectedReps:            5,
			AutoScaleTested:         true,
			AutoScalePassed:         true,
			AutoScalePixelsPerMeter: 192.0,
		},
		{
			ClipID:                  "blind",
			Split:                   SplitDev,
			ReadableVisibleFrames:   1300,
			MeasuredConfirmedHits:   1260,
			VisibleHitRate:          1260.0 / 1300.0,
			FirstMotionLockTested:   true,
			FirstMotionLockSec:      0.55,
			ExpectedReps:            5,
			DetectedReps:            5,
			AutoScaleTested:         true,
			AutoScalePassed:         true,
			AutoScalePixelsPerMeter: 178.0,
		},
		{
			ClipID:                  "blind_side_multi",
			Split:                   SplitBlind,
			ReadableVisibleFrames:   600,
			MeasuredConfirmedHits:   582,
			VisibleHitRate:          0.97,
			FirstMotionLockTested:   true,
			FirstMotionLockSec:      0.65,
			MislockInjectionTested:  true,
			MislockRecoverySec:      0.75,
			ExpectedReps:            5,
			DetectedReps:            5,
			AutoScaleTested:         true,
			AutoScalePassed:         true,
			AutoScalePixelsPerMeter: 180.0,
		},
		{
			ClipID:                  "blind_oblique_occ_low",
			Split:                   SplitBlind,
			ReadableVisibleFrames:   540,
			MeasuredConfirmedHits:   520,
			VisibleHitRate:          520.0 / 540.0,
			FirstMotionLockTested:   true,
			FirstMotionLockSec:      0.70,
			OcclusionRecoveryTested: true,
			OcclusionRecoverySec:    0.35,
			ExpectedReps:            5,
			DetectedReps:            5,
			AutoScaleTested:         true,
			AutoScalePassed:         true,
			AutoScalePixelsPerMeter: 175.0,
			Segments: []SegmentScore{{
				SceneSegment: SceneSegment{StartFrame: 200, EndFrame: 220, Tag: SceneNaturalOcclusion},
				Visible:      0,
				Hits:         0,
				RecoverySec:  &occRec,
			}},
		},
		{
			ClipID:       "blind_neg_idle",
			Split:        SplitBlind,
			ExpectedReps: 0,
			DetectedReps: 0,
		},
	}
}

func buildPassingBoardPerf() *BoardPerfMetrics {
	p := &BoardPerfMetrics{ActualFPS: 30,
		RoundsCompleted:  3,
		Width:            640,
		Height:           480,
		TargetFPS:        30.0,
		RealtimePaced:    true,
		SustainedBacklog: false,
		ActiveFrameDrops: 0,
		SteadyP95MS:      24.8,
		PeakRSSMB:        31.2,
	}
	p.Rounds = []BoardPerfMetrics{*p, *p, *p}
	return p
}

func makeSyntheticRGB24Frame(w, h int, r, g, b uint8) *model.Frame {
	data := make([]byte, w*h*3)
	for i := 0; i < len(data); i += 3 {
		data[i] = r
		data[i+1] = g
		data[i+2] = b
	}
	return &model.Frame{
		Seq:         1,
		TimestampNS: 1_000_000,
		Width:       w,
		Height:      h,
		Format:      model.PixelFormatRGB24,
		Stride:      w * 3,
		Data:        data,
	}
}

func makeSyntheticNV12Frame(w, h int, yVal uint8) *model.Frame {
	data := make([]byte, (w*h*3)/2)
	ySize := w * h
	for i := 0; i < ySize; i++ {
		data[i] = yVal
	}
	for i := ySize; i < len(data); i++ {
		data[i] = 128
	}
	return &model.Frame{
		Seq:         1,
		TimestampNS: 1_000_000,
		Width:       w,
		Height:      h,
		Format:      model.PixelFormatNV12,
		Stride:      w,
		Data:        data,
	}
}

func fillRGB24Rect(f *model.Frame, x0, y0, x1, y1 int, r, g, b uint8) {
	for y := maxInt(y0, 0); y < minInt(y1, f.Height); y++ {
		row := y * f.Stride
		for x := maxInt(x0, 0); x < minInt(x1, f.Width); x++ {
			off := row + x*3
			f.Data[off] = r
			f.Data[off+1] = g
			f.Data[off+2] = b
		}
	}
}

func fillNV12YRect(f *model.Frame, x0, y0, x1, y1 int, yVal uint8) {
	for y := maxInt(y0, 0); y < minInt(y1, f.Height); y++ {
		row := y * f.Stride
		for x := maxInt(x0, 0); x < minInt(x1, f.Width); x++ {
			f.Data[row+x] = yVal
		}
	}
}

func drawWindowGridRGB24(f *model.Frame, x0, y0, x1, y1, spacing, thickness int) {
	for x := x0; x <= x1; x += spacing {
		fillRGB24Rect(f, x, y0, x+thickness, y1, 25, 25, 28)
	}
	for y := y0; y <= y1; y += spacing {
		fillRGB24Rect(f, x0, y, x1, y+thickness, 25, 25, 28)
	}
}

func drawPlateRGB24(f *model.Frame, cx, cy, r, axisRatio float64) {
	rx := r * axisRatio
	ry := r
	hubRx := rx * 0.22
	hubRy := ry * 0.22
	xMin := maxInt(int(math.Floor(cx-rx-2)), 0)
	xMax := minInt(int(math.Ceil(cx+rx+2)), f.Width-1)
	yMin := maxInt(int(math.Floor(cy-ry-2)), 0)
	yMax := minInt(int(math.Ceil(cy+ry+2)), f.Height-1)

	for y := yMin; y <= yMax; y++ {
		dy := float64(y) - cy
		row := y * f.Stride
		for x := xMin; x <= xMax; x++ {
			dx := float64(x) - cx
			normOuter := (dx*dx)/(rx*rx) + (dy*dy)/(ry*ry)
			if normOuter <= 1.0 {
				off := row + x*3
				normHub := (dx*dx)/(hubRx*hubRx) + (dy*dy)/(hubRy*hubRy)
				if normHub <= 1.0 {
					// Bright metallic center sleeve/hub.
					f.Data[off] = 175
					f.Data[off+1] = 175
					f.Data[off+2] = 180
				} else {
					// Dark bumper plate body.
					f.Data[off] = 28
					f.Data[off+1] = 30
					f.Data[off+2] = 34
				}
			}
		}
	}
}

func drawPlateNV12(f *model.Frame, cx, cy, r, axisRatio float64) {
	rx := r * axisRatio
	ry := r
	hubRx := rx * 0.22
	hubRy := ry * 0.22
	xMin := maxInt(int(math.Floor(cx-rx-2)), 0)
	xMax := minInt(int(math.Ceil(cx+rx+2)), f.Width-1)
	yMin := maxInt(int(math.Floor(cy-ry-2)), 0)
	yMax := minInt(int(math.Ceil(cy+ry+2)), f.Height-1)

	for y := yMin; y <= yMax; y++ {
		dy := float64(y) - cy
		row := y * f.Stride
		for x := xMin; x <= xMax; x++ {
			dx := float64(x) - cx
			normOuter := (dx*dx)/(rx*rx) + (dy*dy)/(ry*ry)
			if normOuter <= 1.0 {
				normHub := (dx*dx)/(hubRx*hubRx) + (dy*dy)/(hubRy*hubRy)
				if normHub <= 1.0 {
					f.Data[row+x] = 175
				} else {
					f.Data[row+x] = 28
				}
			}
		}
	}
}

func findClosestCandidate(cands []RawCandidate, targetX, targetY, maxDist float64) (RawCandidate, int) {
	bestIdx := -1
	bestDist := math.MaxFloat64
	for i, c := range cands {
		d := math.Hypot(c.CX-targetX, c.CY-targetY)
		if d <= maxDist && d < bestDist {
			bestDist = d
			bestIdx = i
		}
	}
	if bestIdx < 0 {
		return RawCandidate{}, -1
	}
	return cands[bestIdx], bestIdx
}

func findMatchingPlateCandidate(cands []RawCandidate, targetX, targetY, targetR, maxDist float64) (RawCandidate, int) {
	bestIdx := -1
	bestDist := math.MaxFloat64
	for i, c := range cands {
		d := math.Hypot(c.CX-targetX, c.CY-targetY)
		rErr := math.Abs(c.MajorRadiusPx - targetR)
		if d <= maxDist && rErr <= math.Max(12.0, 0.35*targetR) && d < bestDist {
			bestDist = d
			bestIdx = i
		}
	}
	if bestIdx < 0 {
		return RawCandidate{}, -1
	}
	return cands[bestIdx], bestIdx
}
