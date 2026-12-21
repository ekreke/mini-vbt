package hal

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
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
