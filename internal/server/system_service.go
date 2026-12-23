package server

import (
	"context"
	"errors"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	minivbtv1 "github.com/ekreke/mini-vbt/gen/go/minivbt/v1"
	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

// DefaultVersion is reported by Health when no build version is injected.
const DefaultVersion = "dev"

// SystemStatusSnapshot captures current hardware, FPS, memory, busy-lock, and tilt diagnostics.
type SystemStatusSnapshot struct {
	HALMode             string
	CameraFPS           float64
	ResidentMemoryBytes uint64
	BusyLockHeld        bool
	Tilt                model.CameraTiltCalibration
}

// SystemStatusProvider returns live hardware and pipeline status for GetSystemStatus.
type SystemStatusProvider func() SystemStatusSnapshot

// ErrNoPlateDetected indicates automatic plate scale calibration found no valid barbell plate detections.
var ErrNoPlateDetected = errors.New("server: no valid barbell plate detected for scale calibration")

// CalibrationResult reports the outcome of pixel-to-meter scaling and IMU resting gravity tilt calibration.
type CalibrationResult struct {
	Scale           vision.ScaleCalibration
	Tilt            model.CameraTiltCalibration
	ScaleCalibrated bool
	ScaleSource     string
}

// CalibrationRunner executes plate-based (or explicit manual) pixel-to-meter scaling and resting IMU gravity tilt calibration.
type CalibrationRunner func(ctx context.Context, plateDiameterM float64, imuSampleCount int, manualPixelsPerMeter float64) (CalibrationResult, error)

// SystemServiceOption configures optional SystemService dependencies.
type SystemServiceOption func(*SystemService)

// WithSystemStatusProvider injects a dynamic hardware/runtime diagnostics provider.
func WithSystemStatusProvider(fn SystemStatusProvider) SystemServiceOption {
	return func(s *SystemService) {
		if fn != nil {
			s.statusFn = fn
		}
	}
}

// WithCalibrationRunner injects a plate + IMU calibration handler.
func WithCalibrationRunner(fn CalibrationRunner) SystemServiceOption {
	return func(s *SystemService) {
		if fn != nil {
			s.calibrateFn = fn
		}
	}
}

// SystemService implements minivbtv1.SystemServiceServer.
type SystemService struct {
	minivbtv1.UnimplementedSystemServiceServer
	version     string
	clk         clock.Clock
	startedAtNS int64
	statusFn    SystemStatusProvider
	calibrateFn CalibrationRunner
}

// NewSystemService creates a SystemService handler with the given build version, clock, and options.
func NewSystemService(version string, clk clock.Clock, opts ...SystemServiceOption) *SystemService {
	if version == "" {
		version = DefaultVersion
	}
	if clk == nil {
		clk = clock.NewMonotonicClock()
	}
	s := &SystemService{
		version:     version,
		clk:         clk,
		startedAtNS: clk.NowNS(),
	}
	for _, opt := range opts {
		opt(s)
	}
	return s
}

// Health returns service liveness, build version, and current monotonic timestamp.
func (s *SystemService) Health(_ context.Context, _ *minivbtv1.HealthRequest) (*minivbtv1.HealthResponse, error) {
	return &minivbtv1.HealthResponse{
		Status:      "ok",
		Version:     s.version,
		TimestampNs: s.clk.NowNS(),
	}, nil
}

// GetSystemStatus returns HAL driver mode, live FPS, resident memory, busy lock status, tilt, and uptime.
func (s *SystemService) GetSystemStatus(_ context.Context, _ *minivbtv1.GetSystemStatusRequest) (*minivbtv1.GetSystemStatusResponse, error) {
	snap := SystemStatusSnapshot{
		HALMode: string(model.HALModeMock),
	}
	if s.statusFn != nil {
		snap = s.statusFn()
	}
	if snap.ResidentMemoryBytes == 0 {
		snap.ResidentMemoryBytes = ReadResidentMemoryBytes()
	}
	uptimeNS := s.clk.NowNS() - s.startedAtNS
	if uptimeNS < 0 {
		uptimeNS = 0
	}
	return &minivbtv1.GetSystemStatusResponse{
		HalMode:             snap.HALMode,
		CameraFps:           snap.CameraFPS,
		ResidentMemoryBytes: snap.ResidentMemoryBytes,
		BusyLockHeld:        snap.BusyLockHeld,
		TiltStatus:          tiltToProto(snap.Tilt),
		UptimeNs:            uptimeNS,
	}, nil
}

// StartCalibration runs plate-based (or explicit manual) pixel-to-meter scaling and resting IMU gravity tilt calibration.
func (s *SystemService) StartCalibration(ctx context.Context, req *minivbtv1.StartCalibrationRequest) (*minivbtv1.StartCalibrationResponse, error) {
	if s.calibrateFn == nil {
		return nil, status.Error(codes.Unimplemented, "calibration runner is not configured")
	}
	plateDiameterM := model.DefaultPlateDiameterM
	imuSamples := 30
	manualPPM := 0.0
	if req != nil {
		rawPlate := req.GetPlateDiameterM()
		if math.IsNaN(rawPlate) || math.IsInf(rawPlate, 0) || rawPlate < 0 {
			return nil, status.Error(codes.InvalidArgument, "plate_diameter_m must be finite and >= 0")
		}
		if rawPlate > 0 {
			plateDiameterM = rawPlate
		}
		rawIMU := req.GetImuSampleCount()
		if rawIMU < 0 {
			return nil, status.Error(codes.InvalidArgument, "imu_sample_count must be >= 0")
		}
		if rawIMU > 0 {
			imuSamples = int(rawIMU)
		}
		rawManual := req.GetManualPixelsPerMeter()
		if math.IsNaN(rawManual) || math.IsInf(rawManual, 0) || rawManual < 0 {
			return nil, status.Error(codes.InvalidArgument, "manual_pixels_per_meter must be finite and >= 0")
		}
		manualPPM = rawManual
	}
	if plateDiameterM <= 0 || plateDiameterM > 1.0 {
		return nil, status.Error(codes.InvalidArgument, "plate_diameter_m must be in (0, 1.0]")
	}
	if imuSamples <= 0 || imuSamples > 600 {
		return nil, status.Error(codes.InvalidArgument, "imu_sample_count must be in [1, 600]")
	}

	res, err := s.calibrateFn(ctx, plateDiameterM, imuSamples, manualPPM)
	if err != nil {
		switch {
		case errors.Is(err, ErrNoPlateDetected):
			return nil, status.Error(codes.FailedPrecondition, err.Error())
		case errors.Is(err, context.Canceled):
			return nil, status.Error(codes.Canceled, err.Error())
		case errors.Is(err, context.DeadlineExceeded):
			return nil, status.Error(codes.DeadlineExceeded, err.Error())
		default:
			return nil, status.Error(codes.Internal, err.Error())
		}
	}
	return &minivbtv1.StartCalibrationResponse{
		PixelsPerMeter:  res.Scale.PixelsPerMeter,
		TiltStatus:      tiltToProto(res.Tilt),
		ScaleCalibrated: res.ScaleCalibrated,
		ScaleSource:     res.ScaleSource,
	}, nil
}

// ReadResidentMemoryBytes returns Linux RSS from /proc/self/statm when available,
// falling back to Go runtime MemStats.Sys on non-Linux hosts.
func ReadResidentMemoryBytes() uint64 {
	if raw, err := os.ReadFile("/proc/self/statm"); err == nil {
		fields := strings.Fields(string(raw))
		if len(fields) >= 2 {
			if rssPages, parseErr := strconv.ParseUint(fields[1], 10, 64); parseErr == nil {
				return rssPages * uint64(os.Getpagesize())
			}
		}
	}
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return ms.Sys
}

func tiltToProto(tilt model.CameraTiltCalibration) *minivbtv1.CameraTiltStatus {
	return &minivbtv1.CameraTiltStatus{
		PitchDeg:          tilt.PitchDeg(),
		RollDeg:           tilt.RollDeg(),
		GravityCalibrated: tilt.Valid,
		CalibratedAtNs:    tilt.CalibratedAtNS,
	}
}
