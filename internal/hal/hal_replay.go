package hal

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
)

// PaceMode controls how ReplayCamera paces frame delivery.
// Both modes emit identical deterministic media timestamps derived from frame index and FPS;
// PaceMode only controls whether ReadFrame sleeps to match real time.
type PaceMode int

const (
	// PaceRealtime sleeps between frames using an absolute schedule anchored at the first read
	// so playback matches the recorded FPS without cumulative drift.
	PaceRealtime PaceMode = iota
	// PaceAsFastAsPossible emits frames immediately without sleeping while preserving exact media timestamps.
	PaceAsFastAsPossible
)

// ReplayMeta mirrors meta.json generated alongside a raw frame stream file.
type ReplayMeta struct {
	Source      string            `json:"source"`
	Width       int               `json:"width"`
	Height      int               `json:"height"`
	FPS         float64           `json:"fps"`
	PixelFormat model.PixelFormat `json:"pixel_format"`
	FrameCount  int               `json:"frame_count"`
	FrameBytes  int               `json:"frame_bytes"`
	FramesFile  string            `json:"frames_file"`
	CreatedAt   string            `json:"created_at,omitempty"`
}

// Validate verifies metadata consistency, single-frame bounds, and total stream byte size overflow.
func (m ReplayMeta) Validate() error {
	if m.Width <= 0 || m.Height <= 0 {
		return fmt.Errorf("%w: invalid dimensions %dx%d", ErrInvalidReplayMeta, m.Width, m.Height)
	}
	if m.FPS <= 0 || math.IsNaN(m.FPS) || math.IsInf(m.FPS, 0) {
		return fmt.Errorf("%w: invalid fps %v", ErrInvalidReplayMeta, m.FPS)
	}
	expectedBytes, err := m.PixelFormat.FrameBytes(m.Width, m.Height)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidReplayMeta, err)
	}
	if m.FrameBytes != expectedBytes {
		return fmt.Errorf("%w: frame_bytes=%d does not match format expected %d", ErrInvalidReplayMeta, m.FrameBytes, expectedBytes)
	}
	if m.FrameCount <= 0 {
		return fmt.Errorf("%w: frame_count must be > 0, got %d", ErrInvalidReplayMeta, m.FrameCount)
	}
	if int64(m.FrameCount) > math.MaxInt64/int64(m.FrameBytes) {
		return fmt.Errorf("%w: frame_count * frame_bytes overflows int64", ErrInvalidReplayMeta)
	}
	if m.FramesFile == "" {
		return fmt.Errorf("%w: frames_file must not be empty", ErrInvalidReplayMeta)
	}
	return nil
}

// ExpectedTotalBytes returns FrameCount * FrameBytes safely (call only after Validate).
func (m ReplayMeta) ExpectedTotalBytes() int64 {
	return int64(m.FrameCount) * int64(m.FrameBytes)
}

// ReplayOption configures ReplayCamera behavior.
type ReplayOption func(*ReplayCamera)

// WithReplayPace sets the pacing strategy (default PaceRealtime).
func WithReplayPace(mode PaceMode) ReplayOption {
	return func(r *ReplayCamera) {
		r.paceMode = mode
	}
}

// WithReplayLoop enables automatic looping back to frame 0 upon reaching EOF.
func WithReplayLoop(loop bool) ReplayOption {
	return func(r *ReplayCamera) {
		r.loop = loop
	}
}

// WithReplayClock injects a custom Clock (defaults to MonotonicClock).
func WithReplayClock(clk clock.Clock) ReplayOption {
	return func(r *ReplayCamera) {
		if clk != nil {
			r.clk = clk
		}
	}
}

// ReplayCamera implements Camera over a zero-OpenCV fixed-size raw binary frame stream + meta.json.
type ReplayCamera struct {
	mu            sync.Mutex
	dir           string
	meta          ReplayMeta
	file          *os.File
	opened        bool
	clk           clock.Clock
	paceMode      PaceMode
	loop          bool
	nextIndex     int
	pacedFrames   uint64
	paceOriginNS  int64
	seq           uint64
	mediaOriginNS int64
}

// NewReplayCamera creates an offline ReplayCamera pointing at dir (containing meta.json and raw frames).
func NewReplayCamera(dir string, opts ...ReplayOption) *ReplayCamera {
	r := &ReplayCamera{
		dir:      dir,
		clk:      clock.NewMonotonicClock(),
		paceMode: PaceRealtime,
	}
	for _, opt := range opts {
		opt(r)
	}
	return r
}

// Open loads meta.json, validates stream file size, and opens the raw frame file.
func (r *ReplayCamera) Open(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if r.file != nil {
		_ = r.file.Close()
		r.file = nil
		r.opened = false
	}

	metaPath := filepath.Join(r.dir, "meta.json")
	rawMeta, err := os.ReadFile(metaPath)
	if err != nil {
		return fmt.Errorf("%w: read meta.json: %v", ErrInvalidReplayMeta, err)
	}

	var meta ReplayMeta
	if err := json.Unmarshal(rawMeta, &meta); err != nil {
		return fmt.Errorf("%w: parse meta.json: %v", ErrInvalidReplayMeta, err)
	}
	if err := meta.Validate(); err != nil {
		return err
	}

	framesPath := meta.FramesFile
	if !filepath.IsAbs(framesPath) {
		framesPath = filepath.Join(r.dir, framesPath)
	}
	f, err := os.Open(framesPath)
	if err != nil {
		return fmt.Errorf("%w: open frames file: %v", ErrInvalidReplayMeta, err)
	}
	stat, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return fmt.Errorf("%w: stat frames file: %v", ErrInvalidReplayMeta, err)
	}

	minSize := meta.ExpectedTotalBytes()
	if stat.Size() < minSize {
		_ = f.Close()
		return fmt.Errorf("%w: frames file size %d < expected %d", ErrInvalidReplayMeta, stat.Size(), minSize)
	}

	r.meta = meta
	r.file = f
	r.opened = true
	r.nextIndex = 0
	r.pacedFrames = 0
	r.seq = 0
	r.mediaOriginNS = 0
	return nil
}

// ReadFrame reads the next fixed-size raw frame into dst, reusing dst.Data when capacity suffices.
func (r *ReplayCamera) ReadFrame(ctx context.Context, dst *model.Frame) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if dst == nil {
		return fmt.Errorf("hal: dst frame must not be nil")
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if !r.opened || r.file == nil {
		return ErrCameraNotOpen
	}

	if r.nextIndex >= r.meta.FrameCount {
		if !r.loop {
			return ErrEOF
		}
		if _, err := r.file.Seek(0, io.SeekStart); err != nil {
			return fmt.Errorf("hal: replay loop seek failed: %w", err)
		}
		r.nextIndex = 0
	}

	if r.seq == 0 {
		r.mediaOriginNS = r.clk.NowNS()
	}
	mediaTS := r.mediaOriginNS + r.frameOffsetNS(r.seq)

	// A seek starts a new wall-clock schedule without rewinding media time.
	if r.paceMode == PaceRealtime {
		if r.pacedFrames == 0 {
			r.paceOriginNS = r.clk.NowNS()
		} else {
			target := r.paceOriginNS + r.frameOffsetNS(r.pacedFrames)
			if waitNS := target - r.clk.NowNS(); waitNS > 0 {
				r.clk.Sleep(time.Duration(waitNS))
			}
		}
		if err := ctx.Err(); err != nil {
			return err
		}
	}

	frameBytes := r.meta.FrameBytes
	if cap(dst.Data) < frameBytes {
		dst.Data = make([]byte, frameBytes)
	} else {
		dst.Data = dst.Data[:frameBytes]
	}

	if _, err := io.ReadFull(r.file, dst.Data); err != nil {
		return fmt.Errorf("hal: read replay frame %d: %w", r.nextIndex, err)
	}

	dst.SourceIndex, dst.HasSourceIndex = r.nextIndex, true
	dst.Seq = r.seq
	dst.TimestampNS = mediaTS
	dst.Width = r.meta.Width
	dst.Height = r.meta.Height
	dst.Format = r.meta.PixelFormat
	dst.Stride = r.meta.PixelFormat.StrideBytes(r.meta.Width)

	r.nextIndex++
	r.pacedFrames++
	r.seq++
	return nil
}

func (r *ReplayCamera) frameOffsetNS(emitted uint64) int64 {
	return int64(math.Round(float64(emitted) * float64(time.Second) / r.meta.FPS))
}

// Seek repositions the replay stream to the specified 0-based frame index.
// The next frame is delivered immediately. Seq and TimestampNS continue at
// the output frame rate regardless of the direction or distance of the seek.
func (r *ReplayCamera) Seek(frameIndex int) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.opened || r.file == nil {
		return ErrCameraNotOpen
	}
	if frameIndex < 0 || frameIndex >= r.meta.FrameCount {
		return fmt.Errorf("hal: seek index %d out of range [0, %d)", frameIndex, r.meta.FrameCount)
	}
	offset := int64(frameIndex) * int64(r.meta.FrameBytes)
	if _, err := r.file.Seek(offset, io.SeekStart); err != nil {
		return fmt.Errorf("hal: seek failed: %w", err)
	}
	r.nextIndex = frameIndex
	r.pacedFrames = 0
	return nil
}

// FrameCount returns total frames available in the replay stream.
func (r *ReplayCamera) FrameCount() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.meta.FrameCount
}

// CurrentIndex returns the next 0-based frame index to be read.
func (r *ReplayCamera) CurrentIndex() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.nextIndex
}

// Meta returns a copy of the loaded ReplayMeta.
func (r *ReplayCamera) Meta() ReplayMeta {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.meta
}

// Info returns CameraInfo derived from meta.json.
func (r *ReplayCamera) Info() CameraInfo {
	r.mu.Lock()
	defer r.mu.Unlock()
	return CameraInfo{
		Name:   "replay:" + r.meta.Source,
		Width:  r.meta.Width,
		Height: r.meta.Height,
		FPS:    r.meta.FPS,
		Format: r.meta.PixelFormat,
	}
}

// Close closes the underlying raw frame file.
func (r *ReplayCamera) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.opened = false
	if r.file != nil {
		err := r.file.Close()
		r.file = nil
		return err
	}
	return nil
}
