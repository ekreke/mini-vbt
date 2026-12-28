package markerless

import (
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ekreke/mini-vbt/internal/vision"
)

func makeUniformPTS(n int, fps float64) []int64 {
	pts := make([]int64, n)
	for i := 0; i < n; i++ {
		pts[i] = int64(math.Round(float64(i) * 1e9 / fps))
	}
	return pts
}

func TestScoreReplayFrames94PercentFailsGate(t *testing.T) {
	// 100 readable visible frames: first 6 frames unlocked/unconfirmed, next 94 frames exact hits.
	// Post-lock hit rate is 100%, but full-clip visible hit rate is 94% and MUST fail the 95% gate.
	const n = 100
	pts := makeUniformPTS(n, 30.0)
	refs := make([]FrameReferenceGT, n)
	recs := make([]FrameScoreRecord, n)
	for i := 0; i < n; i++ {
		y := 200.0
		if i >= 2 {
			y = 220.0 + float64(i)
		}
		refs[i] = FrameReferenceGT{
			FrameIndex: i,
			CenterX:    300,
			CenterY:    y,
			DiameterPx: 80,
			Visible:    true,
			Readable:   true,
		}
		if i < 6 {
			recs[i] = FrameScoreRecord{
				FrameIndex:  i,
				TimestampNS: pts[i],
				State:       StateUnconfirmed,
				Measured:    false,
				Confirmed:   false,
				PredX:       300, // Even with exact coordinates, unconfirmed/predicted cannot count as hit.
				PredY:       y,
			}
		} else {
			recs[i] = FrameScoreRecord{
				FrameIndex:    i,
				TimestampNS:   pts[i],
				State:         StateLocked,
				VelocityValid: true,
				Measured:      true,
				Confirmed:     true,
				PredX:         300,
				PredY:         y,
				TrackID:       1,
			}
		}
	}

	clip := ClipEntry{
		ID:           "blind_side_multi",
		Split:        SplitBlind,
		ExpectedReps: 5,
		FrameCount:   n,
		RepWindows:   [][2]int{{10, 20}, {25, 35}, {40, 50}, {55, 65}, {70, 95}},
	}
	repTimes := []int64{pts[15], pts[30], pts[45], pts[60], pts[80]}
	scale := vision.ScaleCalibration{PixelsPerMeter: 180, Valid: true}

	metrics, fails, err := ScoreReplayFrames(clip, pts, refs, recs, repTimes, scale)
	if err != nil {
		t.Fatalf("ScoreReplayFrames error: %v", err)
	}
	if metrics.ReadableVisibleFrames != 100 || metrics.MeasuredConfirmedHits != 94 {
		t.Fatalf("got %d/%d hits, want 94/100", metrics.MeasuredConfirmedHits, metrics.ReadableVisibleFrames)
	}
	if math.Abs(metrics.VisibleHitRate-0.94) > 1e-9 {
		t.Fatalf("got VisibleHitRate=%.6f, want 0.94", metrics.VisibleHitRate)
	}
	if math.Abs(metrics.PostLockHitRate-1.0) > 1e-9 {
		t.Fatalf("got diagnostic PostLockHitRate=%.6f, want 1.0", metrics.PostLockHitRate)
	}
	if len(fails) != 6 {
		t.Fatalf("expected 6 key failure frames for 6 unlocked frames, got %d", len(fails))
	}

	// Verify EvaluateGate rejects this 94% clip even though post-lock hit rate is 100%.
	manifest := buildPassingManifest("clip.rgb", strings.Repeat("a", 64))
	manifest.Clips[3].FrameCount = n
	results := buildPassingResults()
	metrics.MislockInjectionTested = true
	metrics.MislockRecoverySec = 0.5
	results[3] = metrics
	gate := EvaluateGate(manifest, results, buildPassingBoardPerf())
	if gate.Passed {
		t.Fatal("EvaluateGate must fail clip with 94/100 full-clip hit rate despite 100% post-lock hit rate")
	}
}

func TestScoreReplayFramesBoundaryLatenciesAndRepMatching(t *testing.T) {
	t.Run("first motion lock exact 1.000s passes and 1.001s fails", func(t *testing.T) {
		// 1000 Hz timestamps (1ms per frame) for exact millisecond boundary testing.
		const n = 1200
		pts := makeUniformPTS(n, 1000.0)
		refs := make([]FrameReferenceGT, n)
		for i := 0; i < n; i++ {
			y := 200.0
			if i >= 10 {
				y = 220.0
			}
			refs[i] = FrameReferenceGT{FrameIndex: i, CenterX: 300, CenterY: y, DiameterPx: 80, Visible: true, Readable: true}
		}
		makeRecs := func(lockStart int) []FrameScoreRecord {
			recs := make([]FrameScoreRecord, n)
			for i := 0; i < n; i++ {
				locked := i >= lockStart
				recs[i] = FrameScoreRecord{
					FrameIndex:    i,
					TimestampNS:   pts[i],
					State:         StateLocked,
					VelocityValid: locked,
					Measured:      locked,
					Confirmed:     locked,
					PredX:         300,
					PredY:         refs[i].CenterY,
					TrackID:       1,
				}
			}
			return recs
		}
		onset := 10
		clip := ClipEntry{ID: "c", Split: SplitDev, ExpectedReps: 1, FrameCount: n, MotionFrame: &onset}
		scale := vision.ScaleCalibration{PixelsPerMeter: 180, Valid: true}

		// Lock starts at frame 1010 -> exactly 1.000s after onset frame 10.
		mPass, _, err := ScoreReplayFrames(clip, pts, refs, makeRecs(1010), []int64{pts[1150]}, scale)
		if err != nil {
			t.Fatal(err)
		}
		if !mPass.FirstMotionLockTested || math.Abs(mPass.FirstMotionLockSec-1.0) > 1e-6 {
			t.Fatalf("expected FirstMotionLockSec=1.000, got tested=%v sec=%.6f", mPass.FirstMotionLockTested, mPass.FirstMotionLockSec)
		}

		// Lock starts at frame 1011 -> 1.001s > 1.0s limit.
		mFail, _, err := ScoreReplayFrames(clip, pts, refs, makeRecs(1011), []int64{pts[1150]}, scale)
		if err != nil {
			t.Fatal(err)
		}
		if !mFail.FirstMotionLockTested || mFail.FirstMotionLockSec <= GateMaxFirstMotionLockSec {
			t.Fatalf("expected FirstMotionLockSec > 1.0, got tested=%v sec=%.6f", mFail.FirstMotionLockTested, mFail.FirstMotionLockSec)
		}

		// Pre-motion transient lock (frames 0..4) followed by unlock until frame 1011 must NOT clamp to 0.0s.
		recsTransient := makeRecs(1011)
		for i := 0; i < 5; i++ {
			recsTransient[i].Measured = true
			recsTransient[i].Confirmed = true
			recsTransient[i].VelocityValid = true
		}
		mTrans, _, err := ScoreReplayFrames(clip, pts, refs, recsTransient, []int64{pts[1150]}, scale)
		if err != nil {
			t.Fatal(err)
		}
		if mTrans.FirstMotionLockSec <= GateMaxFirstMotionLockSec {
			t.Fatalf("transient pre-motion lock must not mask 1.001s post-motion lock delay, got %.6fs", mTrans.FirstMotionLockSec)
		}
	})

	t.Run("rep boundary matching does not let missed and duplicate reps cancel out", func(t *testing.T) {
		pts := makeUniformPTS(100, 30.0)
		refs := make([]FrameReferenceGT, 100)
		recs := make([]FrameScoreRecord, 100)
		for i := 0; i < 100; i++ {
			refs[i] = FrameReferenceGT{FrameIndex: i, CenterX: 300, CenterY: 200, DiameterPx: 80, Visible: true, Readable: true}
			recs[i] = FrameScoreRecord{FrameIndex: i, TimestampNS: pts[i], State: StateLocked, VelocityValid: true, Measured: true, Confirmed: true, PredX: 300, PredY: 200, TrackID: 1}
		}
		clip := ClipEntry{
			ID:           "c",
			Split:        SplitDev,
			ExpectedReps: 2,
			FrameCount:   100,
			RepWindows:   [][2]int{{10, 30}, {50, 70}},
		}
		// Two completions both inside window 0, zero in window 1 -> DetectedReps == 2, but MissedReps=1, DuplicateReps=1!
		m, _, err := ScoreReplayFrames(clip, pts, refs, recs, []int64{pts[15], pts[25]}, vision.ScaleCalibration{PixelsPerMeter: 180, Valid: true})
		if err != nil {
			t.Fatal(err)
		}
		if m.DetectedReps != 2 || m.MissedReps != 1 || m.DuplicateReps != 1 {
			t.Fatalf("expected detected=2 missed=1 dup=1, got %+v", m)
		}

		// Zero-rep sample with 1 spurious rep must record FalseReps=1.
		negClip := ClipEntry{ID: "neg", Split: SplitBlind, ExpectedReps: 0, FrameCount: 100}
		mNeg, _, err := ScoreReplayFrames(negClip, pts, nil, recs, []int64{pts[40]}, vision.ScaleCalibration{})
		if err != nil {
			t.Fatal(err)
		}
		if mNeg.DetectedReps != 1 || mNeg.FalseReps != 1 {
			t.Fatalf("expected detected=1 false=1 on zero-rep clip, got %+v", mNeg)
		}
	})

	t.Run("occlusion segment exact 0.500s vs 0.501s", func(t *testing.T) {
		pts := makeUniformPTS(700, 1000.0)
		refs := make([]FrameReferenceGT, 700)
		recs := make([]FrameScoreRecord, 700)
		for i := 0; i < 700; i++ {
			vis := i < 50 || i > 100
			refs[i] = FrameReferenceGT{FrameIndex: i, CenterX: 300, CenterY: 200, DiameterPx: 80, Visible: vis, Readable: vis}
			recs[i] = FrameScoreRecord{FrameIndex: i, TimestampNS: pts[i], State: StateLocked, VelocityValid: vis, Measured: vis, Confirmed: vis, PredX: 300, PredY: 200, TrackID: 1}
		}
		// Unset hits for frames [101..600] so recovery happens at frame 601 (exactly 0.500s after frame 101).
		for i := 101; i < 601; i++ {
			recs[i].Measured = false
			recs[i].Confirmed = false
		}
		clip := ClipEntry{
			ID:           "occ",
			Split:        SplitBlind,
			ExpectedReps: 1,
			FrameCount:   700,
			Segments:     []SceneSegment{{StartFrame: 50, EndFrame: 100, Tag: SceneNaturalOcclusion}},
		}
		mPass, _, err := ScoreReplayFrames(clip, pts, refs, recs, []int64{pts[650]}, vision.ScaleCalibration{PixelsPerMeter: 180, Valid: true})
		if err != nil {
			t.Fatal(err)
		}
		if !mPass.OcclusionRecoveryTested || math.Abs(mPass.OcclusionRecoverySec-0.5) > 1e-6 {
			t.Fatalf("expected 0.500s occlusion recovery, got tested=%v sec=%.6f", mPass.OcclusionRecoveryTested, mPass.OcclusionRecoverySec)
		}

		// Delay by 1ms to frame 602 -> 0.501s > 0.500s.
		recs[601].Measured = false
		recs[601].Confirmed = false
		mFail, _, err := ScoreReplayFrames(clip, pts, refs, recs, []int64{pts[650]}, vision.ScaleCalibration{PixelsPerMeter: 180, Valid: true})
		if err != nil {
			t.Fatal(err)
		}
		if mFail.OcclusionRecoverySec <= GateMaxOcclusionRecoverySec {
			t.Fatalf("expected >0.500s occlusion recovery, got %.6f", mFail.OcclusionRecoverySec)
		}
	})
}

func TestParseBoardPoseJSONLFormatCompatibility(t *testing.T) {
	// Exact format emitted by scripts/export_board_poses.py.
	line := `{"frame_index":7,"timestamp_ns":233333333,"npu_ms":17.4,"people":[{"person_id":2,"score":0.91,"x1":120.5,"y1":80.0,"x2":260.5,"y2":440.0,"keypoints":[{"id":5,"x":160.0,"y":150.0,"confidence":0.88},{"id":6,"x":220.0,"y":152.0,"confidence":0.89},{"id":9,"x":140.0,"y":210.0,"confidence":0.82},{"id":10,"x":240.0,"y":212.0,"confidence":0.84}]}]}`
	frameIdx, ts, people, err := ParseBoardPoseJSONLRow([]byte(line))
	if err != nil {
		t.Fatalf("ParseBoardPoseJSONLRow failed: %v", err)
	}
	if frameIdx != 7 || ts != 233333333 || len(people) != 1 {
		t.Fatalf("unexpected decoded metadata: frame=%d ts=%d len=%d", frameIdx, ts, len(people))
	}
	p := people[0]
	if p.ID != 2 || p.Box.X1 != 120.5 || p.Box.Y2 != 440.0 || p.Score != 0.91 {
		t.Fatalf("unexpected person box/id: %+v", p)
	}
	if p.LeftShoulder.X != 160.0 || p.RightShoulder.X != 220.0 || p.LeftWrist.X != 140.0 || p.RightWrist.X != 240.0 {
		t.Fatalf("expected COCO shoulder/wrist keypoints mapped, got LS=%+v RS=%+v LW=%+v RW=%+v", p.LeftShoulder, p.RightShoulder, p.LeftWrist, p.RightWrist)
	}
	if p.Pose == nil || len(p.Pose.Keypoints) != 4 {
		t.Fatalf("expected Pose.Keypoints populated, got %+v", p.Pose)
	}
}

func TestReplayClipRejectsBadInputs(t *testing.T) {
	tmp := t.TempDir()
	rgbPath := filepath.Join(tmp, "clip.rgb")
	ptsPath := filepath.Join(tmp, "clip.pts")
	refPath := filepath.Join(tmp, "clip.ref")

	// 2 frames of 64x48 RGB24.
	if err := os.WriteFile(rgbPath, make([]byte, 2*64*48*3), 0o600); err != nil {
		t.Fatal(err)
	}
	// Non-monotonic timestamps must fail.
	if err := os.WriteFile(ptsPath, []byte("0.033\n0.033\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(refPath, []byte("32 24 20\n32 24 20\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	c := ClipEntry{
		ID:              "bad_pts",
		Split:           SplitDev,
		VideoPath:       rgbPath,
		PTSPath:         ptsPath,
		ReferenceGTPath: refPath,
		Width:           64,
		Height:          48,
		FPS:             30,
		FrameCount:      2,
		ExpectedReps:    1,
	}
	if _, err := ReplayClip(c, io.Discard, nil); err == nil {
		t.Fatal("ReplayClip must reject non-monotonic timestamps")
	}

	// Fix PTS, truncate RGB by 10 bytes -> must fail.
	if err := os.WriteFile(ptsPath, []byte("0.000\n0.033\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(rgbPath, make([]byte, 2*64*48*3-10), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ReplayClip(c, io.Discard, nil); err == nil {
		t.Fatal("ReplayClip must reject truncated RGB file")
	}

	// Restore RGB, omit ReferenceGTPath on unmarked dev clip with reps -> must fail.
	if err := os.WriteFile(rgbPath, make([]byte, 2*64*48*3), 0o600); err != nil {
		t.Fatal(err)
	}
	c.ReferenceGTPath = ""
	if _, err := ReplayClip(c, io.Discard, nil); err == nil {
		t.Fatal("ReplayClip must reject unmarked clip missing reference GT")
	}

	// Verify ReplayClip works cleanly with matching board-format pose JSONL on a zero-rep sample.
	posePath := filepath.Join(tmp, "clip.poses.jsonl")
	poseBody := fmt.Sprintf("{\"frame_index\":0,\"timestamp_ns\":0,\"people\":[]}\n{\"frame_index\":1,\"timestamp_ns\":33000000,\"people\":[]}\n")
	if err := os.WriteFile(posePath, []byte(poseBody), 0o600); err != nil {
		t.Fatal(err)
	}
	c.ExpectedReps = 0
	c.PosePath = posePath
	m, err := ReplayClip(c, io.Discard, nil)
	if err != nil {
		t.Fatalf("ReplayClip failed on valid zero-rep clip with pose JSONL: %v", err)
	}
	if m.DetectedReps != 0 || m.FalseReps != 0 {
		t.Fatalf("expected 0 reps on blank zero-rep clip, got %+v", m)
	}
}
