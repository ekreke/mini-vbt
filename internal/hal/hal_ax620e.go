//go:build ax620e && cgo

package hal

/*
#cgo CXXFLAGS: -std=c++17 -O2
#cgo LDFLAGS: -lmaixcam_lib -lax_engine -lax_sys -lstdc++ -lpthread -lm
#include "ax_bridge.h"
#include <stdlib.h>
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"unsafe"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	axErrBufLen       = 256
	axCamPollMS       = 200
	axMaxNPUOutputs   = 16
	defaultConfThresh = 0.25
	defaultIOUThresh  = 0.45
	defaultKptThresh  = 0.30
)

// AX620ECamera captures live RGB24 or NV12 frames from the Songguo / MaixCAM2 ISP/VI pipeline.
type AX620ECamera struct {
	mu         sync.Mutex
	handle     *C.vbt_cam_t
	info       CameraInfo
	flip       bool
	mirror     bool
	clk        clock.Clock
	frameBytes int
	seq        uint64
}

// NewAX620ECamera constructs a native AX620E camera handle (not yet opened).
func NewAX620ECamera(cfg AX620EConfig, clk clock.Clock) *AX620ECamera {
	if clk == nil {
		clk = clock.NewMonotonicClock()
	}
	w := cfg.Width
	h := cfg.Height
	if w <= 0 {
		w = 640
	}
	if h <= 0 {
		h = 480
	}
	fps := cfg.FPS
	if fps <= 0 {
		fps = 60.0
	}
	fmtPix := cfg.Format
	if fmtPix == model.PixelFormatUnknown {
		fmtPix = model.PixelFormatRGB24
	}
	return &AX620ECamera{
		info: CameraInfo{
			Name:   "ax620e-vi",
			Width:  w,
			Height: h,
			FPS:    fps,
			Format: fmtPix,
		},
		flip:   cfg.Flip,
		mirror: cfg.Mirror,
		clk:    clk,
	}
}

// Open initializes the MaixCAM2 VI channel for the configured geometry and format.
func (c *AX620ECamera) Open(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle != nil {
		return nil
	}

	fb, err := c.info.Format.FrameBytes(c.info.Width, c.info.Height)
	if err != nil {
		return fmt.Errorf("hal: invalid ax620e camera geometry: %w", err)
	}
	cFmt, err := toBridgePixelFormat(c.info.Format)
	if err != nil {
		return err
	}

	var errBuf [axErrBufLen]C.char
	fpsInt := int(math.Round(c.info.FPS))
	if fpsInt <= 0 {
		fpsInt = 30
	}
	handle := C.vbt_cam_open(
		C.int(c.info.Width),
		C.int(c.info.Height),
		C.int(fpsInt),
		cFmt,
		boolToCInt(c.flip),
		boolToCInt(c.mirror),
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if handle == nil {
		return fmt.Errorf("hal: ax620e camera open failed: %s", cErrString(&errBuf[0]))
	}

	c.handle = handle
	c.frameBytes = fb
	c.seq = 0
	return nil
}

// ReadFrame acquires the next live frame into dst, reusing dst.Data when capacity suffices.
func (c *AX620ECamera) ReadFrame(ctx context.Context, dst *model.Frame) error {
	if dst == nil {
		return errors.New("hal: dst frame must not be nil")
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle == nil {
		return ErrCameraNotOpen
	}

	if cap(dst.Data) < c.frameBytes {
		dst.Data = make([]byte, c.frameBytes)
	} else {
		dst.Data = dst.Data[:c.frameBytes]
	}

	var (
		outLen  C.size_t
		outW    C.int
		outH    C.int
		outTSNS C.int64_t
		errBuf  [axErrBufLen]C.char
	)

	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		rc := C.vbt_cam_read(
			c.handle,
			(*C.uint8_t)(unsafe.Pointer(&dst.Data[0])),
			C.size_t(len(dst.Data)),
			C.int(axCamPollMS),
			&outLen,
			&outW,
			&outH,
			&outTSNS,
			&errBuf[0],
			C.size_t(len(errBuf)),
		)
		if rc == C.VBT_ERR_TIMEOUT {
			continue
		}
		if rc != C.VBT_OK {
			return fmt.Errorf("hal: ax620e camera read failed (rc=%d): %s", int(rc), cErrString(&errBuf[0]))
		}
		break
	}

	n := int(outLen)
	if n > len(dst.Data) {
		n = len(dst.Data)
	}
	dst.Data = dst.Data[:n]
	dst.SourceIndex = 0
	dst.HasSourceIndex = false
	dst.Seq = c.seq
	c.seq++

	tsNS := int64(outTSNS)
	if tsNS <= 0 {
		tsNS = c.clk.NowNS()
	}
	dst.TimestampNS = tsNS
	dst.Width = int(outW)
	dst.Height = int(outH)
	dst.Format = c.info.Format
	dst.Stride = c.info.Format.StrideBytes(dst.Width)
	return nil
}

// Info returns the configured camera stream metadata.
func (c *AX620ECamera) Info() CameraInfo {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.info
}

// Close releases the underlying VI channel and decrements the middleware SYS reference count.
func (c *AX620ECamera) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle != nil {
		C.vbt_cam_close(c.handle)
		c.handle = nil
	}
	return nil
}

// AX620ENPU runs YOLO11-Pose inference on the Axera AX620E NPU and implements both NPU and MultiPoseNPU.
type AX620ENPU struct {
	mu       sync.Mutex
	handle   *C.vbt_npu_t
	useVNPU  bool
	confTh   float64
	iouTh    float64
	kptTh    float64
	inW      int
	inH      int
	cmmBytes uint32
	outSizes []int
	outViews [][]float32
}

var _ MultiPoseNPU = (*AX620ENPU)(nil)

// NewAX620ENPU constructs an AX620E NPU runtime handle configured from cfg.
func NewAX620ENPU(cfg AX620EConfig) *AX620ENPU {
	confTh := cfg.ConfThreshold
	if confTh <= 0 {
		confTh = defaultConfThresh
	}
	iouTh := cfg.IOUThreshold
	if iouTh <= 0 {
		iouTh = defaultIOUThresh
	}
	kptTh := cfg.KeypointThreshold
	if kptTh <= 0 {
		kptTh = defaultKptThresh
	}
	return &AX620ENPU{
		useVNPU: cfg.UseVNPU,
		confTh:  confTh,
		iouTh:   iouTh,
		kptTh:   kptTh,
	}
}

// LoadModel resolves a .mud or .axmodel path and loads the model onto the AX620E NPU.
func (n *AX620ENPU) LoadModel(ctx context.Context, modelPath string) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	resolved, err := ResolveAXModelPath(modelPath, n.useVNPU)
	if err != nil {
		return err
	}

	n.mu.Lock()
	defer n.mu.Unlock()

	if n.handle != nil {
		C.vbt_npu_close(n.handle)
		n.handle = nil
		n.outSizes = nil
		n.outViews = nil
	}

	cPath := C.CString(resolved)
	defer C.free(unsafe.Pointer(cPath))

	var errBuf [axErrBufLen]C.char
	handle := C.vbt_npu_open(cPath, boolToCInt(n.useVNPU), &errBuf[0], C.size_t(len(errBuf)))
	if handle == nil {
		return fmt.Errorf("hal: ax620e npu open %q failed: %s", resolved, cErrString(&errBuf[0]))
	}

	var (
		inW        C.int
		inH        C.int
		numOutputs C.int
		outFloats  [axMaxNPUOutputs]C.uint32_t
		cmmBytes   C.uint32_t
	)
	rc := C.vbt_npu_info(handle, &inW, &inH, &numOutputs, &outFloats[0], C.int(axMaxNPUOutputs), &cmmBytes)
	if rc != C.VBT_OK || numOutputs <= 0 || numOutputs > axMaxNPUOutputs {
		C.vbt_npu_close(handle)
		return fmt.Errorf("hal: ax620e npu info failed (rc=%d, outputs=%d)", int(rc), int(numOutputs))
	}

	nOut := int(numOutputs)
	sizes := make([]int, nOut)
	totalFloats := 0
	for i := 0; i < nOut; i++ {
		sizes[i] = int(outFloats[i])
		totalFloats += sizes[i]
	}
	if totalFloats <= 0 {
		C.vbt_npu_close(handle)
		return errors.New("hal: ax620e npu reported zero output elements")
	}

	n.handle = handle
	n.inW = int(inW)
	n.inH = int(inH)
	n.cmmBytes = uint32(cmmBytes)
	n.outSizes = sizes
	n.outViews = make([][]float32, nOut)
	return nil
}

// InferMultiPose executes one synchronous NPU pass and decodes all detected people and COCO-17 skeletons
// directly from zero-copy CMM output buffers.
func (n *AX620ENPU) InferMultiPose(ctx context.Context, frame *model.Frame) ([]PersonPose, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if frame == nil || len(frame.Data) == 0 {
		return nil, errors.New("hal: frame must not be empty")
	}

	cFmt, err := toBridgePixelFormat(frame.Format)
	if err != nil {
		return nil, err
	}

	n.mu.Lock()
	defer n.mu.Unlock()

	if n.handle == nil || len(n.outSizes) == 0 {
		return nil, ErrNPUNotReady
	}

	var (
		outPtrs [axMaxNPUOutputs]*C.float
		scaleX  C.float
		scaleY  C.float
		padX    C.float
		padY    C.float
		errBuf  [axErrBufLen]C.char
	)
	rc := C.vbt_npu_run_pose_zerocopy(
		n.handle,
		(*C.uint8_t)(unsafe.Pointer(&frame.Data[0])),
		C.int(frame.Width),
		C.int(frame.Height),
		cFmt,
		&outPtrs[0],
		C.int(len(n.outSizes)),
		&scaleX,
		&scaleY,
		&padX,
		&padY,
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if rc != C.VBT_OK {
		return nil, fmt.Errorf("hal: ax620e npu run failed (rc=%d): %s", int(rc), cErrString(&errBuf[0]))
	}

	for i, sz := range n.outSizes {
		n.outViews[i] = unsafe.Slice((*float32)(unsafe.Pointer(outPtrs[i])), sz)
	}

	people := DecodeYOLO11Pose(
		n.outViews,
		n.inW,
		n.inH,
		float64(scaleX),
		float64(scaleY),
		float64(padX),
		float64(padY),
		n.confTh,
		n.iouTh,
		n.kptTh,
		frame.TimestampNS,
	)
	return people, nil
}

// InferPose delegates to InferMultiPose and returns the highest-scoring person's PoseResult.
func (n *AX620ENPU) InferPose(ctx context.Context, frame *model.Frame) (*model.PoseResult, error) {
	people, err := n.InferMultiPose(ctx, frame)
	if err != nil {
		return nil, err
	}
	if len(people) == 0 {
		var ts int64
		if frame != nil {
			ts = frame.TimestampNS
		}
		return &model.PoseResult{
			TimestampNS: ts,
			Topology:    model.PoseTopologyCOCO17,
		}, nil
	}
	return people[0].Pose, nil
}

// InferDetect delegates to InferMultiPose and returns all detected person bounding boxes.
func (n *AX620ENPU) InferDetect(ctx context.Context, frame *model.Frame) ([]model.DetectionBox, error) {
	people, err := n.InferMultiPose(ctx, frame)
	if err != nil {
		return nil, err
	}
	if len(people) == 0 {
		return nil, nil
	}
	boxes := make([]model.DetectionBox, len(people))
	for i, p := range people {
		boxes[i] = p.Box
	}
	return boxes, nil
}

// Close releases CMM buffers, destroys the AX_ENGINE handle, and decrements hardware refcounts.
func (n *AX620ENPU) Close() error {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.handle != nil {
		C.vbt_npu_close(n.handle)
		n.handle = nil
	}
	n.outSizes = nil
	n.outViews = nil
	return nil
}

// NewAX620ENPUOnly initializes only the native AX620E NPU (without opening the camera or IMU),
// allowing on-board replay pipelines to run real YOLO11n-Pose multi-person inference.
func NewAX620ENPUOnly(ctx context.Context, cfg AX620EConfig) (NPU, error) {
	poseModelPath := strings.TrimSpace(cfg.PoseModelPath)
	if poseModelPath == "" {
		poseModelPath = model.DefaultPoseModelPath
	}
	npu := NewAX620ENPU(cfg)
	if err := npu.LoadModel(ctx, poseModelPath); err != nil {
		_ = npu.Close()
		return nil, err
	}
	return npu, nil
}

// NewAX620EBundle initializes the native AX620E hardware bundle (BusyLock, Camera, NPU, and optional IMU).
// On any initialization failure, all partially opened resources and the BusyLock are released cleanly.
func NewAX620EBundle(ctx context.Context, cfg AX620EConfig, clk clock.Clock) (*Bundle, error) {
	if clk == nil {
		clk = clock.NewMonotonicClock()
	}

	bundle := &Bundle{}
	var acquiredLock bool

	cleanup := func() {
		if bundle.IMU != nil {
			_ = bundle.IMU.Close()
		}
		if bundle.NPU != nil {
			_ = bundle.NPU.Close()
		}
		if bundle.Camera != nil {
			_ = bundle.Camera.Close()
		}
		if acquiredLock && bundle.Lock != nil {
			_ = bundle.Lock.Release()
		}
	}

	if strings.TrimSpace(cfg.BusyLockPath) != "" {
		lock := NewBusyLock(cfg.BusyLockPath)
		if err := lock.Acquire(); err != nil {
			return nil, fmt.Errorf("hal: acquire busy lock: %w", err)
		}
		bundle.Lock = lock
		acquiredLock = true
	}

	cam := NewAX620ECamera(cfg, clk)
	if err := cam.Open(ctx); err != nil {
		cleanup()
		return nil, err
	}
	bundle.Camera = cam

	poseModelPath := strings.TrimSpace(cfg.PoseModelPath)
	if poseModelPath == "" {
		poseModelPath = model.DefaultPoseModelPath
	}
	npu := NewAX620ENPU(cfg)
	if err := npu.LoadModel(ctx, poseModelPath); err != nil {
		cleanup()
		return nil, err
	}
	bundle.NPU = npu

	if cfg.EnableIMU {
		imu := NewAX620EIMU(cfg.IMUBus, cfg.IMUAddr, clk)
		if err := imu.Open(ctx); err != nil {
			cleanup()
			return nil, err
		}
		bundle.IMU = imu
	}

	return bundle, nil
}

func toBridgePixelFormat(f model.PixelFormat) (C.int, error) {
	switch f {
	case model.PixelFormatRGB24:
		return C.VBT_FMT_RGB24, nil
	case model.PixelFormatNV12:
		return C.VBT_FMT_NV12, nil
	default:
		return 0, fmt.Errorf("hal: unsupported ax620e pixel format %q", f)
	}
}

func boolToCInt(v bool) C.int {
	if v {
		return 1
	}
	return 0
}

func cErrString(buf *C.char) string {
	msg := strings.TrimSpace(C.GoString(buf))
	if msg == "" {
		return "unknown error"
	}
	return msg
}
