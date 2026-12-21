package model

import (
	"errors"
	"fmt"
)

// ExerciseType identifies the tracked resistance movement.
type ExerciseType string

const (
	ExerciseSquat         ExerciseType = "squat"
	ExerciseBenchPress    ExerciseType = "bench_press"
	ExerciseDeadlift      ExerciseType = "deadlift"
	ExerciseOverheadPress ExerciseType = "overhead_press"
	ExerciseCustom        ExerciseType = "custom"
)

// HALMode selects which hardware backend drives camera, NPU, and IMU.
type HALMode string

const (
	HALModeMock   HALMode = "mock"
	HALModeReplay HALMode = "replay"
	HALModeAX620E HALMode = "ax620e"
)

// DefaultBusyLockPath is the PineaCAM board-level hardware busy PID marker path.
const DefaultBusyLockPath = "/maixapp/modelbest/run/busy"

// TrainingSetConfig configures parameters for a single VBT/ROM training set.
type TrainingSetConfig struct {
	Exercise                 ExerciseType `json:"exercise" yaml:"exercise"`
	CustomExerciseName       string       `json:"custom_exercise_name,omitempty" yaml:"custom_exercise_name,omitempty"`
	LoadKg                   float64      `json:"load_kg" yaml:"load_kg"`
	PlateDiameterM           float64      `json:"plate_diameter_m" yaml:"plate_diameter_m"`
	TargetMinVelocityMPS     float64      `json:"target_min_velocity_mps" yaml:"target_min_velocity_mps"`
	TargetMaxVelocityMPS     float64      `json:"target_max_velocity_mps" yaml:"target_max_velocity_mps"`
	VelocityLossThresholdPct float64      `json:"velocity_loss_threshold_pct" yaml:"velocity_loss_threshold_pct"`
	EnableROM                bool         `json:"enable_rom" yaml:"enable_rom"`
}

// DefaultTrainingSetConfig returns sensible defaults for a barbell back squat set.
func DefaultTrainingSetConfig() TrainingSetConfig {
	return TrainingSetConfig{
		Exercise:                 ExerciseSquat,
		LoadKg:                   60.0,
		PlateDiameterM:           DefaultPlateDiameterM,
		TargetMinVelocityMPS:     0.50,
		TargetMaxVelocityMPS:     0.75,
		VelocityLossThresholdPct: 20.0,
		EnableROM:                true,
	}
}

// Validate checks that all training set parameters are physically valid.
func (c TrainingSetConfig) Validate() error {
	switch c.Exercise {
	case ExerciseSquat, ExerciseBenchPress, ExerciseDeadlift, ExerciseOverheadPress:
	case ExerciseCustom:
		if c.CustomExerciseName == "" {
			return errors.New("custom_exercise_name is required when exercise is custom")
		}
	default:
		return fmt.Errorf("unsupported exercise type %q", c.Exercise)
	}
	if c.LoadKg < 0 {
		return fmt.Errorf("load_kg must be >= 0, got %v", c.LoadKg)
	}
	if c.PlateDiameterM <= 0 || c.PlateDiameterM > 1.0 {
		return fmt.Errorf("plate_diameter_m must be in (0, 1.0], got %v", c.PlateDiameterM)
	}
	if c.TargetMinVelocityMPS < 0 || c.TargetMaxVelocityMPS < 0 {
		return errors.New("target velocity bounds must be >= 0")
	}
	if c.TargetMaxVelocityMPS > 0 && c.TargetMinVelocityMPS > c.TargetMaxVelocityMPS {
		return fmt.Errorf("target_min_velocity_mps (%v) exceeds target_max_velocity_mps (%v)", c.TargetMinVelocityMPS, c.TargetMaxVelocityMPS)
	}
	if c.VelocityLossThresholdPct <= 0 || c.VelocityLossThresholdPct > 100 {
		return fmt.Errorf("velocity_loss_threshold_pct must be in (0, 100], got %v", c.VelocityLossThresholdPct)
	}
	return nil
}

// AppConfig holds runtime configuration for the mini-vbt daemon.
type AppConfig struct {
	HALMode                 HALMode `json:"hal_mode" yaml:"hal_mode"`
	CameraWidth             int     `json:"camera_width" yaml:"camera_width"`
	CameraHeight            int     `json:"camera_height" yaml:"camera_height"`
	CameraFPS               float64 `json:"camera_fps" yaml:"camera_fps"`
	ReplayDir               string  `json:"replay_dir" yaml:"replay_dir"`
	GRPCAddr                string  `json:"grpc_addr" yaml:"grpc_addr"`
	HTTPAddr                string  `json:"http_addr" yaml:"http_addr"`
	SQLitePath              string  `json:"sqlite_path" yaml:"sqlite_path"`
	BusyLockPath            string  `json:"busy_lock_path" yaml:"busy_lock_path"`
	EnableIMUTiltCorrection bool    `json:"enable_imu_tilt_correction" yaml:"enable_imu_tilt_correction"`
}

// DefaultAppConfig returns default local development configuration.
func DefaultAppConfig() AppConfig {
	return AppConfig{
		HALMode:                 HALModeMock,
		CameraWidth:             640,
		CameraHeight:            480,
		CameraFPS:               120.0,
		ReplayDir:               "testdata/replays/squat_sample",
		GRPCAddr:                ":50051",
		HTTPAddr:                ":8080",
		SQLitePath:              "mini-vbt.db",
		BusyLockPath:            DefaultBusyLockPath,
		EnableIMUTiltCorrection: true,
	}
}

// Validate checks runtime application configuration constraints.
func (c AppConfig) Validate() error {
	switch c.HALMode {
	case HALModeMock, HALModeReplay, HALModeAX620E:
	default:
		return fmt.Errorf("unsupported hal_mode %q", c.HALMode)
	}
	if c.HALMode == HALModeReplay && c.ReplayDir == "" {
		return errors.New("replay_dir is required when hal_mode is replay")
	}
	if c.CameraWidth <= 0 || c.CameraHeight <= 0 {
		return fmt.Errorf("camera dimensions must be positive, got %dx%d", c.CameraWidth, c.CameraHeight)
	}
	if c.CameraFPS <= 0 {
		return fmt.Errorf("camera_fps must be > 0, got %v", c.CameraFPS)
	}
	if c.GRPCAddr == "" {
		return errors.New("grpc_addr must not be empty")
	}
	if c.HTTPAddr == "" {
		return errors.New("http_addr must not be empty")
	}
	return nil
}
