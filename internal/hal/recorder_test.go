package hal

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
)

func fillDeterministicPattern(seq uint64, buf []byte) {
	for i := range buf {
		buf[i] = byte((seq*31 + uint64(i)*17) & 0xFF)
	}
}

func parseAndVerifyPTSFile(t *testing.T, path string, wantCount int) []int64 {
	t.Helper()

	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open frames.pts: %v", err)
	}
	defer f.Close()

	var out []int64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		sec, err := strconv.ParseFloat(line, 64)
		if err != nil {
			t.Fatalf("parse pts line %d (%q): %v", len(out), line, err)
		}
		if math.IsNaN(sec) || math.IsInf(sec, 0) {
			t.Fatalf("non-finite pts at frame %d: %v", len(out), sec)
		}
		ts := int64(math.Round(sec * 1e9))
		if ts < 0 {
			t.Fatalf("negative pts at frame %d: %d", len(out), ts)
		}
		if len(out) == 0 && ts != 0 {
			t.Fatalf("first pts must start at 0.0, got %q (%d ns)", line, ts)
		}
		if len(out) > 0 && ts <= out[len(out)-1] {
			t.Fatalf("non-monotonic pts at frame %d: %d <= %d", len(out), ts, out[len(out)-1])
		}
		out = append(out, ts)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan frames.pts: %v", err)
	}
	if len(out) != wantCount {
		t.Fatalf("pts line count = %d, want %d", len(out), wantCount)
	}
	return out
}

func TestRecordingCameraRGB24RoundTrip(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()

	const (
		width      = 16
		height     = 12
		fps        = 60.0
		frameCount = 10
	)
	frameStep := time.Second / time.Duration(fps)
	fakeClk := clock.NewFakeClock(1_000_000_000)

	mockCam := NewMockCamera(
		width, height, fps, model.PixelFormatRGB24, fakeClk,
		WithMockMaxFrames(frameCount),
		WithMockFillFunc(fillDeterministicPattern),
	)

	recCam := NewRecordingCamera(mockCam, RecorderConfig{
		Dir:        dir,
		Source:     "test-rgb24",
		IncludePTS: true,
		QueueDepth: 16,
	})
	if err := recCam.Open(ctx); err != nil {
		t.Fatalf("Open failed: %v", err)
	}

	expectedFrames := make([][]byte, 0, frameCount)
	var reusable model.Frame
	for i := 0; i < frameCount; i++ {
		if i > 0 {
			fakeClk.Advance(frameStep)
		}
		if err := recCam.ReadFrame(ctx, &reusable); err != nil {
			t.Fatalf("ReadFrame %d failed: %v", i, err)
		}
		copied := make([]byte, len(reusable.Data))
		copy(copied, reusable.Data)
		expectedFrames = append(expectedFrames, copied)
	}

	if err := recCam.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	// Verify Close is idempotent.
	if err := recCam.Close(); err != nil {
		t.Fatalf("second Close failed: %v", err)
	}

	stats := recCam.Stats()
	if stats.Active {
		t.Fatalf("expected Active=false after Close")
	}
	if stats.FramesWritten != frameCount || stats.FramesDropped != 0 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	expectedFrameBytes, _ := model.PixelFormatRGB24.FrameBytes(width, height)
	if stats.BytesWritten != int64(frameCount*expectedFrameBytes) {
		t.Fatalf("BytesWritten = %d, want %d", stats.BytesWritten, frameCount*expectedFrameBytes)
	}

	// Verify meta.json passes ReplayMeta.Validate cleanly.
	rawMeta, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		t.Fatalf("read meta.json: %v", err)
	}
	var meta ReplayMeta
	if err := json.Unmarshal(rawMeta, &meta); err != nil {
		t.Fatalf("unmarshal meta.json: %v", err)
	}
	if err := meta.Validate(); err != nil {
		t.Fatalf("ReplayMeta.Validate failed: %v", err)
	}
	if meta.Source != "test-rgb24" || meta.FrameCount != frameCount || meta.PixelFormat != model.PixelFormatRGB24 || meta.FramesFile != "frames.rgb24" {
		t.Fatalf("unexpected meta: %+v", meta)
	}
	if math.Abs(meta.FPS-fps) > 0.5 {
		t.Fatalf("effective FPS = %.3f, want ~%.1f", meta.FPS, fps)
	}

	// Verify frames.pts matches vbt-eval loadPTSFile constraints.
	pts := parseAndVerifyPTSFile(t, filepath.Join(dir, "frames.pts"), frameCount)
	if pts[0] != 0 {
		t.Fatalf("first PTS = %d, want 0", pts[0])
	}

	// Replay every frame back via ReplayCamera and verify byte-for-byte identity.
	replay := NewReplayCamera(dir, WithReplayPace(PaceAsFastAsPossible))
	if err := replay.Open(ctx); err != nil {
		t.Fatalf("ReplayCamera.Open failed: %v", err)
	}
	defer replay.Close()

	var out model.Frame
	for i := 0; i < frameCount; i++ {
		if err := replay.ReadFrame(ctx, &out); err != nil {
			t.Fatalf("ReplayCamera.ReadFrame %d failed: %v", i, err)
		}
		if !bytes.Equal(out.Data, expectedFrames[i]) {
			t.Fatalf("frame %d payload mismatch after replay round-trip", i)
		}
	}
	if err := replay.ReadFrame(ctx, &out); !errors.Is(err, ErrEOF) {
		t.Fatalf("expected ErrEOF after %d frames, got %v", frameCount, err)
	}
}

func TestRecordingCameraNV12RoundTrip(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()

	const (
		width      = 16
		height     = 12
		fps        = 30.0
		frameCount = 8
	)
	fakeClk := clock.NewFakeClock(500_000_000)

	mockCam := NewMockCamera(
		width, height, fps, model.PixelFormatNV12, fakeClk,
		WithMockMaxFrames(frameCount),
		WithMockFillFunc(fillDeterministicPattern),
	)

	recCam := NewRecordingCamera(mockCam, RecorderConfig{
		Dir:        dir,
		Source:     "test-nv12",
		IncludePTS: true,
	})
	if err := recCam.Open(ctx); err != nil {
		t.Fatalf("Open failed: %v", err)
	}

	expectedFrames := make([][]byte, 0, frameCount)
	var reusable model.Frame
	for i := 0; i < frameCount; i++ {
		// Intentionally test equal timestamps on some frames to verify +1ns monotonic nudging.
		if i%2 == 1 {
			fakeClk.Advance(33 * time.Millisecond)
		}
		if err := recCam.ReadFrame(ctx, &reusable); err != nil {
			t.Fatalf("ReadFrame %d failed: %v", i, err)
		}
		copied := make([]byte, len(reusable.Data))
		copy(copied, reusable.Data)
		expectedFrames = append(expectedFrames, copied)
	}

	if err := recCam.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}

	parseAndVerifyPTSFile(t, filepath.Join(dir, "frames.pts"), frameCount)

	replay := NewReplayCamera(dir, WithReplayPace(PaceAsFastAsPossible))
	if err := replay.Open(ctx); err != nil {
		t.Fatalf("ReplayCamera.Open failed: %v", err)
	}
	defer replay.Close()

	if replay.Meta().PixelFormat != model.PixelFormatNV12 || replay.Meta().FramesFile != "frames.nv12" {
		t.Fatalf("unexpected NV12 replay meta: %+v", replay.Meta())
	}

	var out model.Frame
	for i := 0; i < frameCount; i++ {
		if err := replay.ReadFrame(ctx, &out); err != nil {
			t.Fatalf("ReplayCamera.ReadFrame %d failed: %v", i, err)
		}
		if !bytes.Equal(out.Data, expectedFrames[i]) {
			t.Fatalf("NV12 frame %d payload mismatch", i)
		}
	}
}

func TestRecordingCameraDynamicStartStopMidStream(t *testing.T) {
	ctx := context.Background()
	dir1 := filepath.Join(t.TempDir(), "clip1")
	dir2 := filepath.Join(t.TempDir(), "clip2")

	fakeClk := clock.NewFakeClock(100_000_000)
	mockCam := NewMockCamera(
		8, 8, 30.0, model.PixelFormatRGB24, fakeClk,
		WithMockFillFunc(fillDeterministicPattern),
	)

	// Open with no initial recording directory.
	recCam := NewRecordingCamera(mockCam, RecorderConfig{
		IncludePTS: true,
	})
	if err := recCam.Open(ctx); err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer recCam.Close()

	var frame model.Frame
	// Read 3 frames while not recording.
	for i := 0; i < 3; i++ {
		fakeClk.Advance(33 * time.Millisecond)
		if err := recCam.ReadFrame(ctx, &frame); err != nil {
			t.Fatalf("pre-record ReadFrame %d failed: %v", i, err)
		}
	}
	if recCam.Stats().Active {
		t.Fatalf("expected Active=false before StartRecording")
	}

	// Start first clip mid-stream.
	if err := recCam.StartRecording(dir1); err != nil {
		t.Fatalf("StartRecording(dir1) failed: %v", err)
	}
	if err := recCam.StartRecording(dir2); !errors.Is(err, ErrRecordingActive) {
		t.Fatalf("expected ErrRecordingActive on duplicate StartRecording, got %v", err)
	}

	clip1Expected := make([][]byte, 0, 5)
	for i := 0; i < 5; i++ {
		fakeClk.Advance(33 * time.Millisecond)
		if err := recCam.ReadFrame(ctx, &frame); err != nil {
			t.Fatalf("clip1 ReadFrame %d failed: %v", i, err)
		}
		cp := append([]byte(nil), frame.Data...)
		clip1Expected = append(clip1Expected, cp)
	}

	stats1, err := recCam.StopRecording()
	if err != nil {
		t.Fatalf("StopRecording(dir1) failed: %v", err)
	}
	if stats1.Active || stats1.FramesWritten != 5 || stats1.Dir != dir1 {
		t.Fatalf("unexpected clip1 stats: %+v", stats1)
	}

	// Continue streaming without recording to confirm camera stayed open.
	for i := 0; i < 2; i++ {
		fakeClk.Advance(33 * time.Millisecond)
		if err := recCam.ReadFrame(ctx, &frame); err != nil {
			t.Fatalf("gap ReadFrame %d failed: %v", i, err)
		}
	}

	// Start second clip mid-stream and verify both clips replay independently.
	if err := recCam.StartRecording(dir2); err != nil {
		t.Fatalf("StartRecording(dir2) failed: %v", err)
	}
	clip2Expected := make([][]byte, 0, 4)
	for i := 0; i < 4; i++ {
		fakeClk.Advance(33 * time.Millisecond)
		if err := recCam.ReadFrame(ctx, &frame); err != nil {
			t.Fatalf("clip2 ReadFrame %d failed: %v", i, err)
		}
		cp := append([]byte(nil), frame.Data...)
		clip2Expected = append(clip2Expected, cp)
	}
	stats2, err := recCam.StopRecording()
	if err != nil {
		t.Fatalf("StopRecording(dir2) failed: %v", err)
	}
	if stats2.Active || stats2.FramesWritten != 4 || stats2.Dir != dir2 {
		t.Fatalf("unexpected clip2 stats: %+v", stats2)
	}

	// Verify both recorded clips are valid ReplayCamera bundles.
	for idx, tc := range []struct {
		dir      string
		expected [][]byte
	}{
		{dir: dir1, expected: clip1Expected},
		{dir: dir2, expected: clip2Expected},
	} {
		replay := NewReplayCamera(tc.dir, WithReplayPace(PaceAsFastAsPossible))
		if err := replay.Open(ctx); err != nil {
			t.Fatalf("clip %d ReplayCamera.Open failed: %v", idx+1, err)
		}
		var out model.Frame
		for i, want := range tc.expected {
			if err := replay.ReadFrame(ctx, &out); err != nil {
				t.Fatalf("clip %d ReadFrame %d failed: %v", idx+1, i, err)
			}
			if !bytes.Equal(out.Data, want) {
				t.Fatalf("clip %d frame %d mismatch", idx+1, i)
			}
		}
		_ = replay.Close()
		parseAndVerifyPTSFile(t, filepath.Join(tc.dir, "frames.pts"), len(tc.expected))
	}
}

func TestStreamRecorderNonBlockingDropAndRaceSafety(t *testing.T) {
	dir := t.TempDir()
	info := CameraInfo{
		Name:   "drop-test",
		Width:  8,
		Height: 8,
		FPS:    120.0,
		Format: model.PixelFormatRGB24,
	}
	frameBytes, err := info.Format.FrameBytes(info.Width, info.Height)
	if err != nil {
		t.Fatalf("FrameBytes failed: %v", err)
	}

	rec, err := NewStreamRecorder(RecorderConfig{
		Dir:        dir,
		Source:     "drop-test",
		IncludePTS: true,
		QueueDepth: 1,
	}, info)
	if err != nil {
		t.Fatalf("NewStreamRecorder failed: %v", err)
	}

	// Pause writer goroutine on the very first frame so queue saturation is deterministic.
	writerEntered := make(chan struct{})
	releaseWriter := make(chan struct{})
	var enterOnce sync.Once
	rec.beforeWrite = func() {
		enterOnce.Do(func() {
			close(writerEntered)
			<-releaseWriter
		})
	}

	frame := &model.Frame{
		Width:  info.Width,
		Height: info.Height,
		Format: info.Format,
		Data:   make([]byte, frameBytes),
	}

	// Frame 0 is dequeued by writeLoop and blocks on releaseWriter.
	fillDeterministicPattern(0, frame.Data)
	frame.TimestampNS = 1000
	if err := rec.WriteFrame(frame); err != nil {
		t.Fatalf("WriteFrame 0 failed: %v", err)
	}
	<-writerEntered

	// Frame 1 fills the QueueDepth=1 channel buffer.
	fillDeterministicPattern(1, frame.Data)
	frame.TimestampNS = 2000
	if err := rec.WriteFrame(frame); err != nil {
		t.Fatalf("WriteFrame 1 failed: %v", err)
	}

	// Frames 2..9 must drop immediately without blocking.
	start := time.Now()
	const droppedCount = 8
	for i := 0; i < droppedCount; i++ {
		fillDeterministicPattern(uint64(i+2), frame.Data)
		frame.TimestampNS = int64(3000 + i*1000)
		if err := rec.WriteFrame(frame); err != nil {
			t.Fatalf("saturated WriteFrame %d returned error: %v", i+2, err)
		}
	}
	if elapsed := time.Since(start); elapsed > 200*time.Millisecond {
		t.Fatalf("WriteFrame blocked while queue saturated: elapsed=%v", elapsed)
	}

	// Exercise concurrent Stats/WriteFrame/Close under -race.
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 20; i++ {
			_ = rec.Stats()
		}
	}()
	go func() {
		defer wg.Done()
		close(releaseWriter)
		_ = rec.Close()
	}()
	wg.Wait()

	if err := rec.Close(); err != nil {
		t.Fatalf("idempotent Close failed: %v", err)
	}

	stats := rec.Stats()
	if stats.FramesWritten != 2 {
		t.Fatalf("FramesWritten = %d, want 2", stats.FramesWritten)
	}
	if stats.FramesDropped != droppedCount {
		t.Fatalf("FramesDropped = %d, want %d", stats.FramesDropped, droppedCount)
	}
	if stats.BytesWritten != int64(2*frameBytes) {
		t.Fatalf("BytesWritten = %d, want %d", stats.BytesWritten, 2*frameBytes)
	}

	// Verify the surviving 2 frames form a valid ReplayCamera bundle.
	replay := NewReplayCamera(dir, WithReplayPace(PaceAsFastAsPossible))
	if err := replay.Open(context.Background()); err != nil {
		t.Fatalf("ReplayCamera.Open after drops failed: %v", err)
	}
	defer replay.Close()
	if replay.FrameCount() != 2 {
		t.Fatalf("replay FrameCount = %d, want 2", replay.FrameCount())
	}
	parseAndVerifyPTSFile(t, filepath.Join(dir, "frames.pts"), 2)
}

func TestStreamRecorderZeroFramesSkipsMeta(t *testing.T) {
	dir := t.TempDir()
	rec, err := NewStreamRecorder(RecorderConfig{
		Dir:        dir,
		IncludePTS: true,
	}, CameraInfo{
		Name:   "empty",
		Width:  8,
		Height: 8,
		FPS:    30.0,
		Format: model.PixelFormatRGB24,
	})
	if err != nil {
		t.Fatalf("NewStreamRecorder failed: %v", err)
	}
	if err := rec.Close(); err != nil {
		t.Fatalf("Close on empty recorder failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "meta.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected no meta.json when 0 frames written, stat err=%v", err)
	}
}
