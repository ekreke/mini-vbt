package hal

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	defaultRecorderQueueDepth = 8
	defaultRecorderFPS        = 30.0
	framesWriterBufSize       = 256 * 1024
	ptsWriterBufSize          = 16 * 1024
)

var (
	// ErrRecorderClosed indicates WriteFrame was called after Close.
	ErrRecorderClosed = errors.New("hal: stream recorder is closed")
	// ErrRecordingActive indicates StartRecording was called while a recording is already active.
	ErrRecordingActive = errors.New("hal: recording is already active")
)

type recordedFrame struct {
	buf         *[]byte
	timestampNS int64
}

// StreamRecorder writes raw frames, optional monotonic PTS timestamps, and replay meta.json.
type StreamRecorder struct {
	dir        string
	source     string
	info       CameraInfo
	frameBytes int
	framesFile string
	includePTS bool

	framesFH  *os.File
	framesBuf *bufio.Writer
	ptsFH     *os.File
	ptsBuf    *bufio.Writer

	bufPool sync.Pool
	queue   chan recordedFrame
	done    chan struct{}

	stateMu    sync.RWMutex
	closedFlag bool
	closed     atomic.Bool
	closeOnce  sync.Once
	closeErr   error

	framesWritten atomic.Int64
	framesDropped atomic.Int64
	bytesWritten  atomic.Int64

	// Writer-goroutine-only state (safe to read after <-done).
	firstRawTSNS int64
	lastRawTSNS  int64
	lastRelNS    int64
	hadRealSpan  bool
	writeErr     error

	// Optional test hook invoked by writeLoop before writing each dequeued frame.
	beforeWrite func()
}

// NewStreamRecorder creates a StreamRecorder targeting cfg.Dir and launches its async writer goroutine.
func NewStreamRecorder(cfg RecorderConfig, info CameraInfo) (*StreamRecorder, error) {
	dir := strings.TrimSpace(cfg.Dir)
	if dir == "" {
		return nil, errors.New("hal: recorder dir must not be empty")
	}
	if info.Width <= 0 || info.Height <= 0 {
		return nil, fmt.Errorf("hal: invalid camera dimensions %dx%d", info.Width, info.Height)
	}

	var framesFile string
	switch info.Format {
	case model.PixelFormatRGB24:
		framesFile = "frames.rgb24"
	case model.PixelFormatNV12:
		framesFile = "frames.nv12"
	default:
		return nil, fmt.Errorf("hal: unsupported recorder pixel format %q", info.Format)
	}

	frameBytes, err := info.Format.FrameBytes(info.Width, info.Height)
	if err != nil {
		return nil, fmt.Errorf("hal: invalid recorder frame geometry: %w", err)
	}

	queueDepth := cfg.QueueDepth
	if queueDepth <= 0 {
		queueDepth = defaultRecorderQueueDepth
	}

	source := strings.TrimSpace(cfg.Source)
	if source == "" {
		source = strings.TrimSpace(info.Name)
	}
	if source == "" {
		source = "camera"
	}

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("hal: create recorder dir %q: %w", dir, err)
	}

	framesPath := filepath.Join(dir, framesFile)
	framesFH, err := os.OpenFile(framesPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return nil, fmt.Errorf("hal: open frames output %q: %w", framesPath, err)
	}

	var ptsFH *os.File
	var ptsBuf *bufio.Writer
	if cfg.IncludePTS {
		ptsPath := filepath.Join(dir, "frames.pts")
		ptsFH, err = os.OpenFile(ptsPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			_ = framesFH.Close()
			return nil, fmt.Errorf("hal: open pts output %q: %w", ptsPath, err)
		}
		ptsBuf = bufio.NewWriterSize(ptsFH, ptsWriterBufSize)
	}

	r := &StreamRecorder{
		dir:        dir,
		source:     source,
		info:       info,
		frameBytes: frameBytes,
		framesFile: framesFile,
		includePTS: cfg.IncludePTS,
		framesFH:   framesFH,
		framesBuf:  bufio.NewWriterSize(framesFH, framesWriterBufSize),
		ptsFH:      ptsFH,
		ptsBuf:     ptsBuf,
		queue:      make(chan recordedFrame, queueDepth),
		done:       make(chan struct{}),
	}
	r.bufPool.New = func() any {
		b := make([]byte, frameBytes)
		return &b
	}

	go r.writeLoop()
	return r, nil
}

// WriteFrame copies frame.Data and enqueues it for asynchronous disk recording.
// If the writer queue is full, the frame is dropped without blocking the capture loop.
func (r *StreamRecorder) WriteFrame(frame *model.Frame) error {
	if frame == nil {
		return errors.New("hal: frame must not be nil")
	}
	if len(frame.Data) != r.frameBytes {
		return fmt.Errorf("hal: frame byte length %d does not match expected %d", len(frame.Data), r.frameBytes)
	}
	if (frame.Width != 0 && frame.Width != r.info.Width) ||
		(frame.Height != 0 && frame.Height != r.info.Height) ||
		(frame.Format != model.PixelFormatUnknown && frame.Format != r.info.Format) {
		return fmt.Errorf("hal: frame geometry %dx%d (%s) does not match recorder %dx%d (%s)",
			frame.Width, frame.Height, frame.Format, r.info.Width, r.info.Height, r.info.Format)
	}
	if r.closed.Load() {
		return ErrRecorderClosed
	}

	bufPtr := r.getBuffer()
	copy(*bufPtr, frame.Data)

	r.stateMu.RLock()
	if r.closedFlag {
		r.stateMu.RUnlock()
		r.putBuffer(bufPtr)
		return ErrRecorderClosed
	}
	select {
	case r.queue <- recordedFrame{buf: bufPtr, timestampNS: frame.TimestampNS}:
	default:
		r.putBuffer(bufPtr)
		r.framesDropped.Add(1)
	}
	r.stateMu.RUnlock()
	return nil
}

// Stats returns current recorded and dropped frame counters.
func (r *StreamRecorder) Stats() RecorderStats {
	return RecorderStats{
		Dir:           r.dir,
		Active:        !r.closed.Load(),
		FramesWritten: int(r.framesWritten.Load()),
		FramesDropped: int(r.framesDropped.Load()),
		BytesWritten:  r.bytesWritten.Load(),
	}
}

// Close flushes all queued frames, closes output streams, and atomically writes meta.json.
// Close is idempotent and safe to invoke concurrently.
func (r *StreamRecorder) Close() error {
	r.closeOnce.Do(func() {
		r.stateMu.Lock()
		r.closedFlag = true
		r.closed.Store(true)
		close(r.queue)
		r.stateMu.Unlock()

		<-r.done
		r.closeErr = r.finalize()
	})
	return r.closeErr
}

func (r *StreamRecorder) getBuffer() *[]byte {
	bufPtr := r.bufPool.Get().(*[]byte)
	if len(*bufPtr) != r.frameBytes {
		b := make([]byte, r.frameBytes)
		bufPtr = &b
	}
	return bufPtr
}

func (r *StreamRecorder) putBuffer(bufPtr *[]byte) {
	if bufPtr != nil && cap(*bufPtr) >= r.frameBytes {
		*bufPtr = (*bufPtr)[:r.frameBytes]
		r.bufPool.Put(bufPtr)
	}
}

func (r *StreamRecorder) writeLoop() {
	defer close(r.done)

	written := int64(0)
	for item := range r.queue {
		if r.beforeWrite != nil {
			r.beforeWrite()
		}
		if r.writeErr == nil {
			if err := r.writeOneFrame(item, written); err != nil {
				r.writeErr = err
			} else {
				written++
				r.framesWritten.Store(written)
				r.bytesWritten.Add(int64(r.frameBytes))
			}
		}
		r.putBuffer(item.buf)
	}
}

func (r *StreamRecorder) writeOneFrame(item recordedFrame, index int64) error {
	if _, err := r.framesBuf.Write((*item.buf)[:r.frameBytes]); err != nil {
		return fmt.Errorf("hal: write frame %d: %w", index, err)
	}

	var relNS int64
	if index == 0 {
		r.firstRawTSNS = item.timestampNS
		r.lastRawTSNS = item.timestampNS
		relNS = 0
	} else {
		relNS = item.timestampNS - r.firstRawTSNS
		if item.timestampNS > r.firstRawTSNS {
			r.hadRealSpan = true
		}
		r.lastRawTSNS = item.timestampNS
		if relNS <= r.lastRelNS {
			// Enforce strictly monotonically increasing PTS for vbt-eval loadPTSFile compatibility.
			relNS = r.lastRelNS + 1
		}
	}
	r.lastRelNS = relNS

	if r.ptsBuf != nil {
		if _, err := fmt.Fprintf(r.ptsBuf, "%.9f\n", float64(relNS)/1e9); err != nil {
			return fmt.Errorf("hal: write pts frame %d: %w", index, err)
		}
	}
	return nil
}

func (r *StreamRecorder) finalize() error {
	var errs []error
	if r.writeErr != nil {
		errs = append(errs, r.writeErr)
	}

	if r.framesBuf != nil {
		if err := r.framesBuf.Flush(); err != nil {
			errs = append(errs, fmt.Errorf("hal: flush frames file: %w", err))
		}
	}
	if r.framesFH != nil {
		if err := r.framesFH.Sync(); err != nil {
			errs = append(errs, fmt.Errorf("hal: sync frames file: %w", err))
		}
		if err := r.framesFH.Close(); err != nil {
			errs = append(errs, fmt.Errorf("hal: close frames file: %w", err))
		}
		r.framesFH = nil
	}

	if r.ptsBuf != nil {
		if err := r.ptsBuf.Flush(); err != nil {
			errs = append(errs, fmt.Errorf("hal: flush pts file: %w", err))
		}
	}
	if r.ptsFH != nil {
		if err := r.ptsFH.Sync(); err != nil {
			errs = append(errs, fmt.Errorf("hal: sync pts file: %w", err))
		}
		if err := r.ptsFH.Close(); err != nil {
			errs = append(errs, fmt.Errorf("hal: close pts file: %w", err))
		}
		r.ptsFH = nil
	}

	if len(errs) > 0 {
		return errors.Join(errs...)
	}

	framesWritten := r.framesWritten.Load()
	if framesWritten == 0 {
		// Skip writing meta.json so we never emit an invalid frame_count=0 bundle.
		return nil
	}

	fps := r.effectiveFPS(framesWritten)
	meta := ReplayMeta{
		Source:      r.source,
		Width:       r.info.Width,
		Height:      r.info.Height,
		FPS:         fps,
		PixelFormat: r.info.Format,
		FrameCount:  int(framesWritten),
		FrameBytes:  r.frameBytes,
		FramesFile:  r.framesFile,
		CreatedAt:   time.Now().UTC().Format(time.RFC3339),
	}
	if err := meta.Validate(); err != nil {
		return fmt.Errorf("hal: validate recorder metadata: %w", err)
	}
	return writeMetaAtomically(r.dir, meta)
}

func (r *StreamRecorder) effectiveFPS(framesWritten int64) float64 {
	fps := r.info.FPS
	if framesWritten >= 2 && r.lastRelNS > 0 && r.hadRealSpan {
		computed := float64(framesWritten-1) / (float64(r.lastRelNS) / 1e9)
		if computed > 0 && !math.IsNaN(computed) && !math.IsInf(computed, 0) {
			fps = computed
		}
	}
	if fps <= 0 || math.IsNaN(fps) || math.IsInf(fps, 0) {
		fps = defaultRecorderFPS
	}
	return fps
}

func writeMetaAtomically(dir string, meta ReplayMeta) error {
	payload, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return fmt.Errorf("hal: marshal meta.json: %w", err)
	}
	payload = append(payload, '\n')

	tmpPath := filepath.Join(dir, ".meta.json.tmp")
	f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return fmt.Errorf("hal: create temp meta.json: %w", err)
	}
	if _, err := f.Write(payload); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return fmt.Errorf("hal: write temp meta.json: %w", err)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return fmt.Errorf("hal: sync temp meta.json: %w", err)
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("hal: close temp meta.json: %w", err)
	}
	metaPath := filepath.Join(dir, "meta.json")
	if err := os.Rename(tmpPath, metaPath); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("hal: publish meta.json: %w", err)
	}
	return nil
}

var _ Camera = (*RecordingCamera)(nil)

// RecordingCamera wraps any Camera to transparently support automatic or on-demand raw stream recording.
type RecordingCamera struct {
	inner   Camera
	baseCfg RecorderConfig

	mu        sync.RWMutex
	opened    bool
	recorder  *StreamRecorder
	lastStats RecorderStats
}

// NewRecordingCamera wraps cam with optional automatic (when cfg.Dir != "") or on-demand recording.
func NewRecordingCamera(cam Camera, cfg RecorderConfig) *RecordingCamera {
	return &RecordingCamera{
		inner:   cam,
		baseCfg: cfg,
	}
}

// Open opens the underlying camera and starts recording immediately if cfg.Dir is configured.
func (c *RecordingCamera) Open(ctx context.Context) error {
	if c.inner == nil {
		return errors.New("hal: inner camera must not be nil")
	}
	if err := c.inner.Open(ctx); err != nil {
		return err
	}

	c.mu.Lock()
	c.opened = true
	autoDir := strings.TrimSpace(c.baseCfg.Dir)
	cfg := c.baseCfg
	c.mu.Unlock()

	if autoDir != "" {
		rec, err := NewStreamRecorder(cfg, c.inner.Info())
		if err != nil {
			c.mu.Lock()
			c.opened = false
			c.mu.Unlock()
			_ = c.inner.Close()
			return err
		}
		c.mu.Lock()
		c.recorder = rec
		c.mu.Unlock()
	}
	return nil
}

// ReadFrame reads a frame from the inner camera and asynchronously records it when active.
// Recorder drops or stop races never cause ReadFrame to fail.
func (c *RecordingCamera) ReadFrame(ctx context.Context, dst *model.Frame) error {
	if c.inner == nil {
		return errors.New("hal: inner camera must not be nil")
	}
	if err := c.inner.ReadFrame(ctx, dst); err != nil {
		return err
	}

	c.mu.RLock()
	rec := c.recorder
	c.mu.RUnlock()
	if rec != nil {
		_ = rec.WriteFrame(dst)
	}
	return nil
}

// Info delegates to the underlying camera.
func (c *RecordingCamera) Info() CameraInfo {
	if c.inner == nil {
		return CameraInfo{}
	}
	return c.inner.Info()
}

// StartRecording begins recording into dir (or the default configured directory when dir is empty).
// It works both when RecordingCamera.Open was called and when wrapping an already-opened Camera.
func (c *RecordingCamera) StartRecording(dir string) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.inner == nil {
		return ErrCameraNotOpen
	}
	info := c.inner.Info()
	if !c.opened && (info.Width <= 0 || info.Height <= 0) {
		return ErrCameraNotOpen
	}
	if c.recorder != nil {
		return ErrRecordingActive
	}

	cfg := c.baseCfg
	if trimmed := strings.TrimSpace(dir); trimmed != "" {
		cfg.Dir = trimmed
	}
	rec, err := NewStreamRecorder(cfg, info)
	if err != nil {
		return err
	}
	c.recorder = rec
	return nil
}

// StopRecording flushes and closes the active recorder and returns its final statistics.
func (c *RecordingCamera) StopRecording() (RecorderStats, error) {
	c.mu.Lock()
	rec := c.recorder
	c.recorder = nil
	last := c.lastStats
	c.mu.Unlock()

	if rec == nil {
		return last, nil
	}

	err := rec.Close()
	stats := rec.Stats()

	c.mu.Lock()
	c.lastStats = stats
	c.mu.Unlock()
	return stats, err
}

// Stats returns live counters for the active recorder or the final counters from the last recording.
func (c *RecordingCamera) Stats() RecorderStats {
	c.mu.RLock()
	rec := c.recorder
	last := c.lastStats
	c.mu.RUnlock()

	if rec != nil {
		return rec.Stats()
	}
	return last
}

// Close flushes and closes any active recorder before closing the underlying camera.
func (c *RecordingCamera) Close() error {
	_, recErr := c.StopRecording()

	c.mu.Lock()
	c.opened = false
	c.mu.Unlock()

	var camErr error
	if c.inner != nil {
		camErr = c.inner.Close()
	}
	return errors.Join(recErr, camErr)
}
