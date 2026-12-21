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

// Bundle groups the active HAL peripherals for dependency injection.
type Bundle struct {
	Camera Camera
	NPU    NPU
	IMU    IMU
	Lock   *BusyLock
}
