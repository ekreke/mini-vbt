package hal

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
)

// MockCamera generates deterministic raw frames in memory for unit tests.
type MockCamera struct {
	mu          sync.Mutex
	info        CameraInfo
	clk         clock.Clock
	maxFrames   int
	opened      bool
	seq         uint64
	frameBytes  int
	fillFrameFn func(seq uint64, buf []byte)
}

// MockCameraOption configures a MockCamera instance.
type MockCameraOption func(*MockCamera)

// WithMockMaxFrames limits how many frames MockCamera emits before returning ErrEOF (<=0 means infinite).
func WithMockMaxFrames(n int) MockCameraOption {
	return func(c *MockCamera) {
		c.maxFrames = n
	}
}

// WithMockFillFunc sets a custom frame buffer generator.
func WithMockFillFunc(fn func(seq uint64, buf []byte)) MockCameraOption {
	return func(c *MockCamera) {
		c.fillFrameFn = fn
	}
}

// NewMockCamera creates an in-memory Camera double.
func NewMockCamera(width, height int, fps float64, format model.PixelFormat, clk clock.Clock, opts ...MockCameraOption) *MockCamera {
	if clk == nil {
		clk = clock.NewMonotonicClock()
	}
	if format == model.PixelFormatUnknown {
		format = model.PixelFormatRGB24
	}
	c := &MockCamera{
		info: CameraInfo{
			Name:   "mock-camera",
			Width:  width,
			Height: height,
			FPS:    fps,
			Format: format,
		},
		clk: clk,
	}
	for _, opt := range opts {
		opt(c)
	}
	return c
}

// Open validates stream geometry and marks the camera ready.
func (c *MockCamera) Open(_ context.Context) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	fb, err := c.info.Format.FrameBytes(c.info.Width, c.info.Height)
	if err != nil {
		return err
	}
	c.frameBytes = fb
	c.seq = 0
	c.opened = true
	return nil
}

// ReadFrame writes a synthetic frame into dst, reusing dst.Data when possible.
func (c *MockCamera) ReadFrame(ctx context.Context, dst *model.Frame) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if dst == nil {
		return fmt.Errorf("hal: dst frame must not be nil")
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.opened {
		return ErrCameraNotOpen
	}
	if c.maxFrames > 0 && int(c.seq) >= c.maxFrames {
		return ErrEOF
	}

	if cap(dst.Data) < c.frameBytes {
		dst.Data = make([]byte, c.frameBytes)
	} else {
		dst.Data = dst.Data[:c.frameBytes]
	}

	if c.fillFrameFn != nil {
		c.fillFrameFn(c.seq, dst.Data)
	} else if len(dst.Data) > 0 {
		dst.Data[0] = byte(c.seq & 0xFF)
	}

	dst.SourceIndex, dst.HasSourceIndex = 0, false
	dst.Seq = c.seq
	dst.TimestampNS = c.clk.NowNS()
	dst.Width = c.info.Width
	dst.Height = c.info.Height
	dst.Format = c.info.Format
	dst.Stride = c.info.Format.StrideBytes(c.info.Width)
	c.seq++
	return nil
}

// Info returns the configured camera stream properties.
func (c *MockCamera) Info() CameraInfo {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.info
}

// Close marks the mock camera closed.
func (c *MockCamera) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.opened = false
	return nil
}

// MockNPU is an in-memory NPU test double with pluggable inference callbacks.
type MockNPU struct {
	mu       sync.Mutex
	loaded   bool
	model    string
	PoseFn   func(frame *model.Frame) (*model.PoseResult, error)
	DetectFn func(frame *model.Frame) ([]model.DetectionBox, error)
}

// NewMockNPU constructs a MockNPU.
func NewMockNPU() *MockNPU {
	return &MockNPU{}
}

// LoadModel marks the mock NPU ready with the given model path.
func (n *MockNPU) LoadModel(_ context.Context, modelPath string) error {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.model = modelPath
	n.loaded = true
	return nil
}

// InferPose delegates to PoseFn or returns an empty PoseResult.
func (n *MockNPU) InferPose(ctx context.Context, frame *model.Frame) (*model.PoseResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	n.mu.Lock()
	loaded := n.loaded
	fn := n.PoseFn
	n.mu.Unlock()
	if !loaded {
		return nil, ErrNPUNotReady
	}
	if fn != nil {
		return fn(frame)
	}
	var ts int64
	if frame != nil {
		ts = frame.TimestampNS
	}
	return &model.PoseResult{TimestampNS: ts}, nil
}

// InferDetect delegates to DetectFn or returns nil boxes.
func (n *MockNPU) InferDetect(ctx context.Context, frame *model.Frame) ([]model.DetectionBox, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	n.mu.Lock()
	loaded := n.loaded
	fn := n.DetectFn
	n.mu.Unlock()
	if !loaded {
		return nil, ErrNPUNotReady
	}
	if fn != nil {
		return fn(frame)
	}
	return nil, nil
}

// Close unloads the mock model.
func (n *MockNPU) Close() error {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.loaded = false
	return nil
}

// MockIMU simulates a static or tilted 6-axis IMU sensor.
type MockIMU struct {
	mu       sync.Mutex
	clk      clock.Clock
	opened   bool
	pitchRad float64
	rollRad  float64
}

// MockIMUOption configures MockIMU.
type MockIMUOption func(*MockIMU)

// WithStaticTilt configures MockIMU to emit resting gravity samples matching a camera
// placed at the given pitch (upward tilt, degrees) and roll (clockwise lateral tilt, degrees).
func WithStaticTilt(pitchDeg, rollDeg float64) MockIMUOption {
	return func(m *MockIMU) {
		m.pitchRad = pitchDeg * math.Pi / 180.0
		m.rollRad = rollDeg * math.Pi / 180.0
	}
}

// NewMockIMU constructs a MockIMU (defaults to perfectly level: 0 deg pitch, 0 deg roll).
func NewMockIMU(clk clock.Clock, opts ...MockIMUOption) *MockIMU {
	if clk == nil {
		clk = clock.NewMonotonicClock()
	}
	m := &MockIMU{clk: clk}
	for _, opt := range opts {
		opt(m)
	}
	return m
}

// Open marks the mock IMU active.
func (m *MockIMU) Open(_ context.Context) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.opened = true
	return nil
}

// ReadSample returns a resting gravity acceleration sample consistent with the configured static tilt.
func (m *MockIMU) ReadSample(ctx context.Context) (model.IMUSample, error) {
	if err := ctx.Err(); err != nil {
		return model.IMUSample{}, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.opened {
		return model.IMUSample{}, ErrIMUNotOpen
	}
	gUnit := model.GravityUnitFromTilt(m.pitchRad, m.rollRad)
	return model.IMUSample{
		TimestampNS: m.clk.NowNS(),
		AccelMPS2: model.Vec3{
			X: gUnit.X * model.GravityMPS2,
			Y: gUnit.Y * model.GravityMPS2,
			Z: gUnit.Z * model.GravityMPS2,
		},
	}, nil
}

// Close marks the mock IMU closed.
func (m *MockIMU) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.opened = false
	return nil
}
