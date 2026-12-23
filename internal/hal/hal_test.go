package hal

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
)

func createTestReplayDataset(t *testing.T, width, height int, fps float64, format model.PixelFormat, frameCount int) string {
	t.Helper()
	dir := t.TempDir()
	frameBytes, err := format.FrameBytes(width, height)
	if err != nil {
		t.Fatalf("FrameBytes failed: %v", err)
	}

	framesFile := "frames." + string(format)
	buf := make([]byte, frameBytes*frameCount)
	for i := 0; i < frameCount; i++ {
		pattern := byte((i + 1) * 17)
		start := i * frameBytes
		for j := 0; j < frameBytes; j++ {
			buf[start+j] = pattern
		}
	}
	if err := os.WriteFile(filepath.Join(dir, framesFile), buf, 0o644); err != nil {
		t.Fatalf("write frames failed: %v", err)
	}

	meta := ReplayMeta{
		Source:      "synthetic_test",
		Width:       width,
		Height:      height,
		FPS:         fps,
		PixelFormat: format,
		FrameCount:  frameCount,
		FrameBytes:  frameBytes,
		FramesFile:  framesFile,
	}
	rawMeta, err := json.Marshal(meta)
	if err != nil {
		t.Fatalf("marshal meta failed: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "meta.json"), rawMeta, 0o644); err != nil {
		t.Fatalf("write meta.json failed: %v", err)
	}
	return dir
}

func TestReplayCamera_AccurateFPSPacingAndBufferReuse(t *testing.T) {
	for _, format := range []model.PixelFormat{model.PixelFormatRGB24, model.PixelFormatNV12} {
		t.Run(string(format), func(t *testing.T) {
			const fps = 120.0
			const frameCount = 5
			dir := createTestReplayDataset(t, 16, 12, fps, format, frameCount)
			fc := clock.NewFakeClock(10_000_000)

			cam := NewReplayCamera(dir,
				WithReplayClock(fc),
				WithReplayPace(PaceRealtime),
			)
			ctx := context.Background()
			if err := cam.Open(ctx); err != nil {
				t.Fatalf("Open failed: %v", err)
			}
			defer func() { _ = cam.Close() }()

			var frame model.Frame
			var firstBufPtr *byte

			for i := 0; i < frameCount; i++ {
				if err := cam.ReadFrame(ctx, &frame); err != nil {
					t.Fatalf("ReadFrame %d failed: %v", i, err)
				}
				if i == 0 {
					firstBufPtr = &frame.Data[0]
				} else if &frame.Data[0] != firstBufPtr {
					t.Fatalf("frame %d reallocated buffer instead of reusing dst.Data", i)
				}

				wantPattern := byte((i + 1) * 17)
				if frame.Data[0] != wantPattern || frame.Data[len(frame.Data)-1] != wantPattern {
					t.Fatalf("frame %d data mismatch: got [%d..%d], want %d", i, frame.Data[0], frame.Data[len(frame.Data)-1], wantPattern)
				}

				wantTS := int64(10_000_000) + int64(math.Round(float64(i)*float64(time.Second)/fps))
				if frame.TimestampNS != wantTS {
					t.Fatalf("frame %d timestamp got %d, want %d", i, frame.TimestampNS, wantTS)
				}
			}

			// Next read must return ErrEOF when loop is disabled.
			if err := cam.ReadFrame(ctx, &frame); !errors.Is(err, ErrEOF) {
				t.Fatalf("expected ErrEOF after last frame, got %v", err)
			}

			// Seek back to frame 2 and verify exact payload.
			if err := cam.Seek(2); err != nil {
				t.Fatalf("Seek(2) failed: %v", err)
			}
			if err := cam.ReadFrame(ctx, &frame); err != nil {
				t.Fatalf("ReadFrame after seek failed: %v", err)
			}
			if frame.Data[0] != byte(3*17) {
				t.Fatalf("after Seek(2) expected payload %d, got %d", byte(3*17), frame.Data[0])
			}
		})
	}
}

func TestReplayCamera_LoopAndCancel(t *testing.T) {
	dir := createTestReplayDataset(t, 8, 8, 30.0, model.PixelFormatRGB24, 2)
	cam := NewReplayCamera(dir,
		WithReplayPace(PaceAsFastAsPossible),
		WithReplayLoop(true),
	)
	ctx := context.Background()
	if err := cam.Open(ctx); err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer func() { _ = cam.Close() }()

	var frame model.Frame
	wantSeqBytes := []byte{17, 34, 17, 34}
	for i, wantByte := range wantSeqBytes {
		if err := cam.ReadFrame(ctx, &frame); err != nil {
			t.Fatalf("loop read %d failed: %v", i, err)
		}
		if frame.Data[0] != wantByte {
			t.Fatalf("loop read %d got %d, want %d", i, frame.Data[0], wantByte)
		}
	}

	canceledCtx, cancel := context.WithCancel(ctx)
	cancel()
	if err := cam.ReadFrame(canceledCtx, &frame); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestReplayCamera_FastModePreservesMediaTimestamps(t *testing.T) {
	const fps = 30.0
	const frameCount = 31
	dir := createTestReplayDataset(t, 8, 8, fps, model.PixelFormatRGB24, frameCount)
	fc := clock.NewFakeClock(123)

	cam := NewReplayCamera(dir,
		WithReplayClock(fc),
		WithReplayPace(PaceAsFastAsPossible),
	)
	ctx := context.Background()
	if err := cam.Open(ctx); err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer func() { _ = cam.Close() }()

	var frame model.Frame
	var timestamps [frameCount]int64
	for i := 0; i < frameCount; i++ {
		if err := cam.ReadFrame(ctx, &frame); err != nil {
			t.Fatalf("ReadFrame %d failed: %v", i, err)
		}
		timestamps[i] = frame.TimestampNS
	}

	// FakeClock must not have slept in PaceAsFastAsPossible mode.
	if len(fc.SleepHistory()) != 0 {
		t.Fatalf("expected no sleeps in PaceAsFastAsPossible, got %v", fc.SleepHistory())
	}

	if timestamps[0] != 123 {
		t.Fatalf("frame 0 timestamp got %d, want 123", timestamps[0])
	}
	if timestamps[1] != 123+33_333_333 {
		t.Fatalf("frame 1 timestamp got %d, want %d", timestamps[1], 123+33_333_333)
	}
	// Frame 30 at 30 FPS must be exactly +1.000000000s with zero cumulative rounding drift.
	if timestamps[30] != 123+int64(time.Second) {
		t.Fatalf("frame 30 timestamp got %d, want %d", timestamps[30], 123+int64(time.Second))
	}
}

func TestReplayMeta_OverflowRejected(t *testing.T) {
	meta := ReplayMeta{
		Source:      "malformed",
		Width:       640,
		Height:      480,
		FPS:         30,
		PixelFormat: model.PixelFormatRGB24,
		FrameCount:  math.MaxInt,
		FrameBytes:  640 * 480 * 3,
		FramesFile:  "frames.rgb24",
	}
	if err := meta.Validate(); !errors.Is(err, ErrInvalidReplayMeta) {
		t.Fatalf("expected ErrInvalidReplayMeta on frame_count overflow, got %v", err)
	}
}

func TestMockDrivers_AndIMUTiltCalibrationIntegration(t *testing.T) {
	fc := clock.NewFakeClock(0)
	cam := NewMockCamera(32, 24, 60.0, model.PixelFormatRGB24, fc, WithMockMaxFrames(2))
	ctx := context.Background()
	if err := cam.Open(ctx); err != nil {
		t.Fatalf("MockCamera.Open failed: %v", err)
	}
	var frame model.Frame
	if err := cam.ReadFrame(ctx, &frame); err != nil {
		t.Fatalf("MockCamera.ReadFrame 0 failed: %v", err)
	}
	if err := cam.ReadFrame(ctx, &frame); err != nil {
		t.Fatalf("MockCamera.ReadFrame 1 failed: %v", err)
	}
	if err := cam.ReadFrame(ctx, &frame); !errors.Is(err, ErrEOF) {
		t.Fatalf("expected ErrEOF, got %v", err)
	}
	_ = cam.Close()

	npu := NewMockNPU()
	if _, err := npu.InferPose(ctx, &frame); !errors.Is(err, ErrNPUNotReady) {
		t.Fatalf("expected ErrNPUNotReady before LoadModel, got %v", err)
	}
	if err := npu.LoadModel(ctx, "yolo11n_pose.axmodel"); err != nil {
		t.Fatalf("LoadModel failed: %v", err)
	}
	if _, err := npu.InferPose(ctx, &frame); err != nil {
		t.Fatalf("InferPose failed: %v", err)
	}
	_ = npu.Close()

	// Simulate PineaCAM placed on an uneven gym floor: 15 deg upward pitch and 6 deg side roll.
	imu := NewMockIMU(fc, WithStaticTilt(15.0, 6.0))
	if err := imu.Open(ctx); err != nil {
		t.Fatalf("MockIMU.Open failed: %v", err)
	}
	defer func() { _ = imu.Close() }()

	samples := make([]model.IMUSample, 30)
	for i := range samples {
		s, err := imu.ReadSample(ctx)
		if err != nil {
			t.Fatalf("ReadSample %d failed: %v", i, err)
		}
		samples[i] = s
	}

	cal, err := model.EstimateTiltFromGravity(samples, fc.NowNS())
	if err != nil {
		t.Fatalf("EstimateTiltFromGravity failed: %v", err)
	}
	if math.Abs(cal.PitchDeg()-15.0) > 1e-6 || math.Abs(cal.RollDeg()-6.0) > 1e-6 {
		t.Fatalf("tilt mismatch: got pitch=%.4f roll=%.4f, want 15.0/6.0", cal.PitchDeg(), cal.RollDeg())
	}
}

func TestBusyLock_AcquireConflictStaleAndSafeRelease(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "run", "busy")

	livePIDs := map[int]bool{
		1001: true,
		2002: true,
	}
	aliveFn := func(pid int) bool { return livePIDs[pid] }

	lockA := NewBusyLock(lockPath, WithBusyLockPID(1001), WithProcessAliveFunc(aliveFn))
	lockB := NewBusyLock(lockPath, WithBusyLockPID(2002), WithProcessAliveFunc(aliveFn))

	// A acquires successfully.
	if err := lockA.Acquire(); err != nil {
		t.Fatalf("lockA.Acquire failed: %v", err)
	}
	if !lockA.HeldBySelf() {
		t.Fatalf("expected lockA.HeldBySelf() == true")
	}
	// Re-acquiring by same PID is idempotent.
	if err := lockA.Acquire(); err != nil {
		t.Fatalf("idempotent lockA.Acquire failed: %v", err)
	}

	// B must fail with ErrDeviceBusy while A is alive.
	if err := lockB.Acquire(); !errors.Is(err, ErrDeviceBusy) {
		t.Fatalf("expected ErrDeviceBusy for lockB, got %v", err)
	}

	// B calling Release must NOT delete A's lock file.
	if err := lockB.Release(); err != nil {
		t.Fatalf("lockB.Release failed: %v", err)
	}
	if !lockA.HeldBySelf() {
		t.Fatalf("lockB.Release must not remove lockA's marker")
	}

	// Simulate A crashing (stale PID): B must take over cleanly.
	livePIDs[1001] = false
	if err := lockB.Acquire(); err != nil {
		t.Fatalf("lockB stale takeover failed: %v", err)
	}
	if !lockB.HeldBySelf() || lockA.HeldBySelf() {
		t.Fatalf("expected lockB to own lock after stale takeover")
	}

	// B releases its own lock.
	if err := lockB.Release(); err != nil {
		t.Fatalf("lockB.Release failed: %v", err)
	}
	if _, err := os.Stat(lockPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected lock file removed after owner release, stat err=%v", err)
	}
}

func TestBusyLock_ConcurrentStaleTakeover(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "run", "busy")
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		t.Fatalf("mkdir failed: %v", err)
	}
	// Pre-populate with a dead stale PID.
	if err := os.WriteFile(lockPath, []byte("99999\n"), 0o644); err != nil {
		t.Fatalf("write stale pid failed: %v", err)
	}

	const competitors = 16
	aliveFn := func(pid int) bool {
		// Stale PID 99999 is dead; all competitor PIDs [5000..5015] are alive.
		return pid >= 5000 && pid < 5000+competitors
	}

	start := make(chan struct{})
	var winners atomic.Int32
	var busyErrors atomic.Int32
	var winnerPID atomic.Int32
	var wg sync.WaitGroup

	for i := 0; i < competitors; i++ {
		pid := 5000 + i
		lock := NewBusyLock(lockPath, WithBusyLockPID(pid), WithProcessAliveFunc(aliveFn))
		wg.Add(1)
		go func(p int, l *BusyLock) {
			defer wg.Done()
			<-start
			err := l.Acquire()
			if err == nil {
				winners.Add(1)
				winnerPID.Store(int32(p))
			} else if errors.Is(err, ErrDeviceBusy) {
				busyErrors.Add(1)
			} else {
				t.Errorf("pid %d unexpected error: %v", p, err)
			}
		}(pid, lock)
	}

	close(start)
	wg.Wait()

	if winners.Load() != 1 {
		t.Fatalf("expected exactly 1 winner under concurrent stale takeover, got %d (busy=%d)", winners.Load(), busyErrors.Load())
	}
	if busyErrors.Load() != competitors-1 {
		t.Fatalf("expected %d ErrDeviceBusy results, got %d", competitors-1, busyErrors.Load())
	}

	// Verify the winning lock instance still owns the marker file.
	winLock := NewBusyLock(lockPath, WithBusyLockPID(int(winnerPID.Load())), WithProcessAliveFunc(aliveFn))
	if !winLock.HeldBySelf() {
		t.Fatalf("expected winner pid %d to hold busy lock", winnerPID.Load())
	}
	if err := winLock.Release(); err != nil {
		t.Fatalf("winner release failed: %v", err)
	}
}

// TestReplayCamera_SampleDataset verifies real-time frame-rate stepping against the downloaded
// squat replay dataset when present at testdata/replays/squat_sample.
func TestReplayCamera_SampleDataset(t *testing.T) {
	sampleDir := filepath.Join("..", "..", "testdata", "replays", "squat_sample")
	if _, err := os.Stat(filepath.Join(sampleDir, "meta.json")); errors.Is(err, os.ErrNotExist) {
		t.Skip("squat_sample dataset not prepared; run scripts/prepare_replay.sh first")
	}

	cam := NewReplayCamera(sampleDir, WithReplayPace(PaceRealtime))
	ctx := context.Background()
	if err := cam.Open(ctx); err != nil {
		t.Fatalf("Open sample dataset failed: %v", err)
	}
	defer func() { _ = cam.Close() }()

	meta := cam.Meta()
	if meta.Width != 640 || meta.Height != 480 {
		t.Fatalf("unexpected sample resolution %dx%d, want 640x480", meta.Width, meta.Height)
	}

	const checkFrames = 6
	if meta.FrameCount < checkFrames {
		t.Fatalf("sample dataset has too few frames: %d", meta.FrameCount)
	}

	var frame model.Frame
	var prevCopy []byte
	start := time.Now()
	changedFrames := 0

	for i := 0; i < checkFrames; i++ {
		if err := cam.ReadFrame(ctx, &frame); err != nil {
			t.Fatalf("ReadFrame %d failed: %v", i, err)
		}
		if len(prevCopy) > 0 && !bytes.Equal(prevCopy, frame.Data) {
			changedFrames++
		}
		prevCopy = append(prevCopy[:0], frame.Data...)
	}

	expectedElapsed := float64(checkFrames-1) / meta.FPS
	actualElapsed := time.Since(start).Seconds()
	if actualElapsed < expectedElapsed*0.85 {
		t.Fatalf("real-time pacing too fast: actual=%.4fs, expected>=%.4fs (fps=%.2f)", actualElapsed, expectedElapsed*0.85, meta.FPS)
	}
	if changedFrames == 0 {
		t.Fatalf("expected non-identical video frames across sample replay")
	}
}

func TestReplaySeekPreservesTimeline(t *testing.T) {
	dir := createTestReplayDataset(t, 8, 8, 25, model.PixelFormatRGB24, 6)
	for _, mode := range []PaceMode{PaceRealtime, PaceAsFastAsPossible} {
		fc := clock.NewFakeClock(123)
		cam := NewReplayCamera(dir, WithReplayClock(fc), WithReplayPace(mode))
		ctx := context.Background()
		if err := cam.Open(ctx); err != nil {
			t.Fatal(err)
		}
		defer cam.Close()
		var frame model.Frame
		for i, index := range []int{0, 1, 4, 5, 0, 1} {
			if i == 2 || i == 4 {
				fc.Advance(time.Second)
				if err := cam.Seek(index); err != nil {
					t.Fatal(err)
				}
			}
			if err := cam.ReadFrame(ctx, &frame); err != nil {
				t.Fatal(err)
			}
			if frame.Seq != uint64(i) || frame.TimestampNS != 123+int64(i)*40_000_000 || frame.Data[0] != byte((index+1)*17) {
				t.Fatalf("mode %d output %d: seq=%d ts=%d data=%d", mode, i, frame.Seq, frame.TimestampNS, frame.Data[0])
			}
			wantSleeps := 0
			if mode == PaceRealtime {
				wantSleeps = (i + 1) / 2
			}
			history := fc.SleepHistory()
			if len(history) != wantSleeps || (wantSleeps > 0 && history[wantSleeps-1] != 40*time.Millisecond) {
				t.Fatalf("mode %d output %d: unexpected waits %v", mode, i, history)
			}
		}
	}
}

func TestBusyLockReadFailurePreservesMarker(t *testing.T) {
	path := filepath.Join(t.TempDir(), "busy")
	if err := os.Symlink(path, path); err != nil {
		t.Fatal(err)
	}
	lock := NewBusyLock(path)
	if err := lock.Acquire(); !errors.Is(err, syscall.ELOOP) {
		t.Fatalf("expected ELOOP, got %v", err)
	}
	if dest, err := os.Readlink(path); err != nil || dest != path {
		t.Fatalf("marker changed: %q, %v", dest, err)
	}
}

func TestBusyLockMalformedPID(t *testing.T) {
	path := filepath.Join(t.TempDir(), "busy")
	if err := os.WriteFile(path, []byte("bad pid"), 0644); err != nil {
		t.Fatal(err)
	}
	lock := NewBusyLock(path)
	if err := lock.Acquire(); err != nil {
		t.Fatal(err)
	}
	if !lock.HeldBySelf() {
		t.Fatal("failed to replace malformed marker")
	}
}

func TestSyntheticSquatNPU_And_ReplayAnnotationNPU(t *testing.T) {
	ctx := context.Background()

	// 1. Verify synthetic squat NPU produces valid 450mm barbell plate detections and Halpe-26 poses across a rep cycle.
	syn := NewSyntheticSquatNPU(640, 480, 30)
	if err := syn.LoadModel(ctx, "mock://synthetic"); err != nil {
		t.Fatalf("LoadModel failed: %v", err)
	}
	var minY, maxY float64 = 1e9, -1e9
	for i := 0; i < 60; i++ {
		frame := &model.Frame{
			Seq:         uint64(i),
			TimestampNS: int64(i) * int64(33_333_333),
			Width:       640,
			Height:      480,
		}
		boxes, err := syn.InferDetect(ctx, frame)
		if err != nil || len(boxes) != 1 {
			t.Fatalf("frame %d InferDetect got boxes=%d err=%v", i, len(boxes), err)
		}
		cy := boxes[0].Center().Y
		if cy < minY {
			minY = cy
		}
		if cy > maxY {
			maxY = cy
		}
		pose, err := syn.InferPose(ctx, frame)
		if err != nil || pose == nil || pose.Topology != model.PoseTopologyHalpe26 || len(pose.Keypoints) != 26 {
			t.Fatalf("frame %d InferPose unexpected: pose=%+v err=%v", i, pose, err)
		}
	}
	if maxY-minY < 150.0 {
		t.Fatalf("expected synthetic squat barbell excursion >= 150px, got %.1fpx", maxY-minY)
	}

	// 2. Verify replay annotation NPU loads testdata/fixtures/squat_sample_annotations.jsonl and wraps cleanly.
	annPath := filepath.Join("..", "..", "testdata", "fixtures", "squat_sample_annotations.jsonl")
	if _, err := os.Stat(annPath); err == nil {
		repNPU, err := NewReplayAnnotationNPU(annPath, 0)
		if err != nil {
			t.Fatalf("NewReplayAnnotationNPU failed: %v", err)
		}
		if err := repNPU.LoadModel(ctx, "replay://test"); err != nil {
			t.Fatalf("LoadModel replay failed: %v", err)
		}
		f := &model.Frame{Seq: 0, TimestampNS: 999_000}
		boxes, err := repNPU.InferDetect(ctx, f)
		if err != nil || len(boxes) == 0 {
			t.Fatalf("expected detections from replay annotations, got boxes=%d err=%v", len(boxes), err)
		}
		pose, err := repNPU.InferPose(ctx, f)
		if err != nil || pose == nil || pose.TimestampNS != 999_000 || len(pose.Keypoints) != 26 {
			t.Fatalf("unexpected pose from replay annotations: pose=%+v err=%v", pose, err)
		}
	}
}

func TestReplayAnnotationNPU_SparseFramesAndValidation(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()

	// Sparse annotations: frame 0 -> plate A (x1=10), frame 2 -> plate C (x1=30), frame 1 missing.
	sparsePath := filepath.Join(tmpDir, "sparse.jsonl")
	sparseContent := strings.Join([]string{
		`{"frame_index":0,"detections":[{"x1":10,"y1":10,"x2":50,"y2":50,"score":0.95,"class_id":0,"label":"barbell_plate"}]}`,
		`{"frame_index":2,"detections":[{"x1":30,"y1":10,"x2":70,"y2":50,"score":0.95,"class_id":0,"label":"barbell_plate"}]}`,
	}, "\n") + "\n"
	if err := os.WriteFile(sparsePath, []byte(sparseContent), 0644); err != nil {
		t.Fatalf("write sparse annotations failed: %v", err)
	}

	npu, err := NewReplayAnnotationNPU(sparsePath, 3)
	if err != nil {
		t.Fatalf("NewReplayAnnotationNPU(totalFrames=3) failed: %v", err)
	}
	if err := npu.LoadModel(ctx, "replay://sparse"); err != nil {
		t.Fatalf("LoadModel failed: %v", err)
	}

	// Frame 0 -> A (x1=10).
	boxes0, err := npu.InferDetect(ctx, &model.Frame{Seq: 0, TimestampNS: 100})
	if err != nil || len(boxes0) != 1 || boxes0[0].X1 != 10 {
		t.Fatalf("frame 0 expected A (x1=10), got boxes=%+v err=%v", boxes0, err)
	}
	// Frame 1 -> missing -> empty detections and empty pose.
	boxes1, err := npu.InferDetect(ctx, &model.Frame{Seq: 1, TimestampNS: 200})
	if err != nil || len(boxes1) != 0 {
		t.Fatalf("frame 1 expected empty detections, got boxes=%+v err=%v", boxes1, err)
	}
	pose1, err := npu.InferPose(ctx, &model.Frame{Seq: 1, TimestampNS: 200})
	if err != nil || pose1 == nil || len(pose1.Keypoints) != 0 || pose1.TimestampNS != 200 {
		t.Fatalf("frame 1 expected empty pose with ts=200, got pose=%+v err=%v", pose1, err)
	}
	// Frame 2 -> C (x1=30).
	boxes2, err := npu.InferDetect(ctx, &model.Frame{Seq: 2, TimestampNS: 300})
	if err != nil || len(boxes2) != 1 || boxes2[0].X1 != 30 {
		t.Fatalf("frame 2 expected C (x1=30), got boxes=%+v err=%v", boxes2, err)
	}
	// Frame 3 wraps modulo totalFrames=3 back to Frame 0 -> A (x1=10).
	boxes3, err := npu.InferDetect(ctx, &model.Frame{Seq: 3, TimestampNS: 400})
	if err != nil || len(boxes3) != 1 || boxes3[0].X1 != 10 {
		t.Fatalf("frame 3 (wrapped) expected A (x1=10), got boxes=%+v err=%v", boxes3, err)
	}

	// Out-of-range frame_index (>= totalFrames) must be rejected at load time.
	if _, err := NewReplayAnnotationNPU(sparsePath, 2); err == nil {
		t.Fatalf("expected out-of-range error when totalFrames=2 and frame_index=2")
	}

	// Duplicate frame_index must be rejected at load time.
	dupPath := filepath.Join(tmpDir, "dup.jsonl")
	dupContent := "{\"frame_index\":0,\"detections\":[]}\n{\"frame_index\":0,\"detections\":[]}\n"
	if err := os.WriteFile(dupPath, []byte(dupContent), 0644); err != nil {
		t.Fatalf("write dup annotations failed: %v", err)
	}
	if _, err := NewReplayAnnotationNPU(dupPath, 3); err == nil {
		t.Fatalf("expected duplicate frame_index error")
	}

	// Negative frame_index must be rejected at load time.
	negPath := filepath.Join(tmpDir, "neg.jsonl")
	if err := os.WriteFile(negPath, []byte("{\"frame_index\":-1,\"detections\":[]}\n"), 0644); err != nil {
		t.Fatalf("write neg annotations failed: %v", err)
	}
	if _, err := NewReplayAnnotationNPU(negPath, 3); err == nil {
		t.Fatalf("expected negative frame_index error")
	}
}

func TestReplayAnnotationSeekAndReuse(t *testing.T) {
	ctx := context.Background()
	dir := createTestReplayDataset(t, 8, 8, 25, model.PixelFormatRGB24, 6)
	cam := NewReplayCamera(dir, WithReplayPace(PaceAsFastAsPossible), WithReplayLoop(true))
	if err := cam.Open(ctx); err != nil {
		t.Fatal(err)
	}
	defer cam.Close()
	p := filepath.Join(dir, "annotations.jsonl")
	if err := os.WriteFile(p, []byte(`{"frame_index":0,"detections":[{"label":"zero"}],"pose":{"score":0.2}}
{"frame_index":4,"detections":[{"label":"four"}],"pose":{"score":0.8}}`), 0600); err != nil {
		t.Fatal(err)
	}
	n, err := NewReplayAnnotationNPU(p, 6)
	if err != nil {
		t.Fatal(err)
	}
	if err = n.LoadModel(ctx, "test"); err != nil {
		t.Fatal(err)
	}
	var f model.Frame
	for i, step := range []struct {
		seek  int
		label string
		score float64
	}{{4, "four", 0.8}, {-1, "", 0}, {-1, "zero", 0.2}, {0, "zero", 0.2}, {-1, "", 0}} {
		if step.seek >= 0 {
			if err = cam.Seek(step.seek); err != nil {
				t.Fatal(err)
			}
		}
		if err = cam.ReadFrame(ctx, &f); err != nil {
			t.Fatal(err)
		}
		boxes, err := n.InferDetect(ctx, &f)
		if err != nil {
			t.Fatal(err)
		}
		pose, err := n.InferPose(ctx, &f)
		if err != nil {
			t.Fatal(err)
		}
		label := ""
		if len(boxes) > 0 {
			label = boxes[0].Label
		}
		if f.Seq != uint64(i) || label != step.label || pose.Score != step.score || pose.TimestampNS != f.TimestampNS {
			t.Errorf("step %d: seq=%d label=%q score=%v", i, f.Seq, label, pose.Score)
		}
	}
}
