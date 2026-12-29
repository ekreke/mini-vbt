package hal

import (
	"context"
	"errors"

	"github.com/ekreke/mini-vbt/internal/model"
)

var (
	// ErrCameraNotOpen indicates a read or seek was attempted on a closed camera.
	ErrCameraNotOpen = errors.New("hal: camera is not open")
	// ErrEOF indicates the end of a finite frame stream (e.g. offline replay).
	ErrEOF = errors.New("hal: end of frame stream")
	// ErrDeviceBusy indicates another live process currently holds the hardware busy lock.
	ErrDeviceBusy = errors.New("hal: device busy")
	// ErrInvalidReplayMeta indicates replay metadata or frame stream integrity validation failed.
	ErrInvalidReplayMeta = errors.New("hal: invalid replay metadata")
	// ErrIMUNotOpen indicates an IMU read was attempted before Open.
	ErrIMUNotOpen = errors.New("hal: imu is not open")
	// ErrNPUNotReady indicates NPU inference was attempted before a model was loaded.
	ErrNPUNotReady = errors.New("hal: npu model not loaded")
)

// CameraInfo describes static stream properties reported by a Camera backend.
type CameraInfo struct {
	Name   string
	Width  int
	Height int
	FPS    float64
	Format model.PixelFormat
}

// Camera abstracts raw frame acquisition across real AX620E ISP, offline replay, and mock sources.
type Camera interface {
	// Open initializes the underlying camera or replay stream.
	Open(ctx context.Context) error
	// ReadFrame populates dst with the next raw frame.
	// Implementations reuse dst.Data when its capacity is sufficient to avoid per-frame allocations.
	ReadFrame(ctx context.Context, dst *model.Frame) error
	// Info returns stream geometry, pixel format, and nominal FPS.
	Info() CameraInfo
	// Close releases all hardware or file resources.
	Close() error
}

// NPU abstracts hardware-accelerated pose estimation and barbell detection inference.
type NPU interface {
	// LoadModel loads an axmodel (or mock descriptor) into the inference runtime.
	LoadModel(ctx context.Context, modelPath string) error
	// InferPose runs COCO17 skeleton pose estimation on frame.
	InferPose(ctx context.Context, frame *model.Frame) (*model.PoseResult, error)
	// InferDetect runs object detection (e.g. 450mm barbell plates) on frame.
	InferDetect(ctx context.Context, frame *model.Frame) ([]model.DetectionBox, error)
	// Close releases inference runtime resources.
	Close() error
}

// IMU abstracts 6-axis inertial sensing used for static gravity tilt calibration
// (correcting camera pitch/roll on uneven gym floors or tripods) and future sensor fusion.
type IMU interface {
	// Open initializes the IMU sensor.
	Open(ctx context.Context) error
	// ReadSample returns one timestamped 6-axis accelerometer/gyroscope sample.
	ReadSample(ctx context.Context) (model.IMUSample, error)
	// Close releases the IMU sensor.
	Close() error
}

// PersonPose pairs one detected person bounding box with their pose skeleton from a single NPU pass.
type PersonPose struct {
	PersonID int
	Box      model.DetectionBox
	Score    float64
	Pose     *model.PoseResult
}

// MultiPoseNPU is an optional NPU capability returning multi-person boxes and keypoints in one inference pass.
type MultiPoseNPU interface {
	NPU
	// InferMultiPose runs multi-person pose estimation on frame and returns all detected people.
	InferMultiPose(ctx context.Context, frame *model.Frame) ([]PersonPose, error)
}

// AX620EConfig configures the native Songguo / MaixCAM2 (AX620E) hardware backend.
type AX620EConfig struct {
	Width             int
	Height            int
	FPS               float64
	Format            model.PixelFormat
	Flip              bool
	Mirror            bool
	PoseModelPath     string
	DetectModelPath   string
	UseVNPU           bool
	BusyLockPath      string
	EnableIMU         bool
	IMUBus            int
	IMUAddr           uint8
	ConfThreshold     float64
	IOUThreshold      float64
	KeypointThreshold float64
	AsyncPose         bool
	NPUPoseIntervalMS int
}

// RecorderConfig configures raw frame recording into a replay- and vbt-eval-compatible bundle directory.
type RecorderConfig struct {
	Dir        string
	Source     string
	IncludePTS bool
	QueueDepth int
}

// RecorderStats summarizes recorded and dropped frame counts for an active or closed recorder.
type RecorderStats struct {
	Dir           string
	Active        bool
	FramesWritten int
	FramesDropped int
	BytesWritten  int64
}

// DisplayInfo describes the active on-device LCD output surface.
type DisplayInfo struct {
	Name   string
	Width  int
	Height int
	Format model.PixelFormat
}

// Display abstracts local LCD output (e.g. Songguo / MaixCAM2 VO 640x480 landscape panel).
type Display interface {
	// Open initializes the local display output channel.
	Open(ctx context.Context) error
	// ShowRGB24 pushes one RGB24 frame (width*height*3 bytes) to the LCD panel.
	ShowRGB24(width, height int, rgb []byte) error
	// Info returns nominal display geometry and pixel format.
	Info() DisplayInfo
	// Close releases display hardware resources cleanly so the system launcher can reclaim VO.
	Close() error
}

// InputEventKind distinguishes capacitive touch taps from hardware key presses.
type InputEventKind int

const (
	InputEventTouchDown InputEventKind = iota + 1
	InputEventTouchUp
	InputEventKeyExit
)

// InputEvent represents a normalized landscape-screen touch or hardware button event.
type InputEvent struct {
	Kind        InputEventKind
	X           int
	Y           int
	TimestampNS int64
}

// InputReader streams normalized touch and hardware button events on the device.
type InputReader interface {
	// Open starts listening to the underlying input devices.
	Open(ctx context.Context) error
	// Events returns a read-only channel of normalized input events (closed when Open context ends or Close is called).
	Events() <-chan InputEvent
	// Close stops listening and releases input device descriptors.
	Close() error
}

// DisplayConfig configures the on-device AX620E VO LCD output channel.
type DisplayConfig struct {
	Width  int
	Height int
	FPS    int
	Flip   bool
	Mirror bool
	Rotate int
}

// InputConfig configures Linux evdev touchscreen and hardware key inputs.
type InputConfig struct {
	TouchDevicePath string
	KeyDevicePath   string
	ScreenWidth     int
	ScreenHeight    int
	RawMaxX         int
	RawMaxY         int
}

// Bundle groups the active HAL peripherals for dependency injection.
type Bundle struct {
	Camera Camera
	NPU    NPU
	IMU    IMU
	Lock   *BusyLock
}
