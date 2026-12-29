package model

import (
	"errors"
	"fmt"
	"math"
	"strings"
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

// DefaultPoseModelPath is the default on-board YOLO11n-Pose model descriptor path on Songguo.
const DefaultPoseModelPath = "/root/models/yolo11n_pose.mud"

// TrackerMode selects how barbell positions are extracted from video frames.
type TrackerMode string

const (
	TrackerModeAuto       TrackerMode = "auto"
	TrackerModeDetector   TrackerMode = "detector"
	TrackerModeMarkerless TrackerMode = "markerless"
)

// LLMProviderKind selects the backing multimodal LLM implementation.
type LLMProviderKind string

const (
	LLMProviderMock         LLMProviderKind = "mock"
	LLMProviderMAP          LLMProviderKind = "map"
	LLMProviderOpenAICompat LLMProviderKind = "openai_compat"
)

// DefaultMAPBaseURL is the ModelBest MAP API base URL.
const DefaultMAPBaseURL = "https://api.modelbest.cn/v1"

// DefaultMAPRealtimeURL is the ModelBest MAP full-duplex WebSocket endpoint.
const DefaultMAPRealtimeURL = "wss://api.modelbest.cn/v1/realtime"

// DefaultMAPChatModel is the verified ModelBest MAP text+tool-calling model ID.
const DefaultMAPChatModel = "MiniCPM5-15B-A2.5B"

// DefaultMAPVisionModel is the verified ModelBest MAP multimodal vision+tool-calling model ID.
const DefaultMAPVisionModel = "MiniCPM-V-4.7-35B-A3B"

// DefaultMAPSpeechModel is the verified ModelBest MAP VoxCPM2 SSE TTS model ID.
const DefaultMAPSpeechModel = "VoxCPM2"

// DefaultMAPRealtimeModel is the verified ModelBest MAP full-duplex omnimodal FC model ID.
const DefaultMAPRealtimeModel = "MiniCPM-o-5.5"

// LLMConfig configures the multimodal LLM backend without storing plaintext secrets.
type LLMConfig struct {
	Provider      LLMProviderKind `json:"provider" yaml:"provider"`
	BaseURL       string          `json:"base_url,omitempty" yaml:"base_url,omitempty"`
	RealtimeURL   string          `json:"realtime_url,omitempty" yaml:"realtime_url,omitempty"`
	APIKeyEnv     string          `json:"api_key_env,omitempty" yaml:"api_key_env,omitempty"`
	ChatModel     string          `json:"chat_model,omitempty" yaml:"chat_model,omitempty"`
	VisionModel   string          `json:"vision_model,omitempty" yaml:"vision_model,omitempty"`
	SpeechModel   string          `json:"speech_model,omitempty" yaml:"speech_model,omitempty"`
	RealtimeModel string          `json:"realtime_model,omitempty" yaml:"realtime_model,omitempty"`
	RealtimeMode  string          `json:"realtime_mode,omitempty" yaml:"realtime_mode,omitempty"` // "omni" | "audio"
	Voice         string          `json:"voice,omitempty" yaml:"voice,omitempty"`
	TimeoutSec    int             `json:"timeout_sec,omitempty" yaml:"timeout_sec,omitempty"`
}

// DefaultLLMConfig returns a safe local mock LLM configuration with verified MAP defaults.
func DefaultLLMConfig() LLMConfig {
	return LLMConfig{
		Provider:      LLMProviderMock,
		BaseURL:       DefaultMAPBaseURL,
		RealtimeURL:   DefaultMAPRealtimeURL,
		APIKeyEnv:     "MODELBEST_API_KEY",
		ChatModel:     DefaultMAPChatModel,
		VisionModel:   DefaultMAPVisionModel,
		SpeechModel:   DefaultMAPSpeechModel,
		RealtimeModel: DefaultMAPRealtimeModel,
		RealtimeMode:  "omni",
		Voice:         "default",
		TimeoutSec:    15,
	}
}

// Validate checks LLMConfig field constraints.
func (c LLMConfig) Validate() error {
	switch c.Provider {
	case "", LLMProviderMock:
		return nil
	case LLMProviderMAP, LLMProviderOpenAICompat:
		if c.Provider == LLMProviderOpenAICompat && c.BaseURL == "" {
			return errors.New("llm.base_url is required when llm.provider is openai_compat")
		}
	default:
		return fmt.Errorf("unsupported llm.provider %q", c.Provider)
	}
	if c.RealtimeMode != "" && c.RealtimeMode != "omni" && c.RealtimeMode != "audio" {
		return fmt.Errorf("unsupported llm.realtime_mode %q (want omni or audio)", c.RealtimeMode)
	}
	if c.TimeoutSec < 0 {
		return fmt.Errorf("llm.timeout_sec must be >= 0, got %d", c.TimeoutSec)
	}
	return nil
}

// AudioMode selects where synthesized coaching cues are played.
type AudioMode string

const (
	AudioModeOff       AudioMode = "off"
	AudioModeWeb       AudioMode = "web"
	AudioModeBoardALSA AudioMode = "board_alsa"
	AudioModeBoth      AudioMode = "both"
)

// AudioConfig controls coaching voice cue output across Web and optional board ALSA speaker channels.
type AudioConfig struct {
	Mode             AudioMode `json:"mode,omitempty" yaml:"mode,omitempty"`
	ALSADevice       string    `json:"alsa_device,omitempty" yaml:"alsa_device,omitempty"`
	UseCloudTTS      bool      `json:"use_cloud_tts" yaml:"use_cloud_tts"`
	SpeakRepVelocity bool      `json:"speak_rep_velocity" yaml:"speak_rep_velocity"`
	SpeakVLWarning   bool      `json:"speak_vl_warning" yaml:"speak_vl_warning"`
	SpeakSetReview   bool      `json:"speak_set_review" yaml:"speak_set_review"`
}

// DefaultAudioConfig returns safe default coaching audio settings (Web playback enabled, board ALSA opt-in).
func DefaultAudioConfig() AudioConfig {
	return AudioConfig{
		Mode:             AudioModeWeb,
		ALSADevice:       "default",
		UseCloudTTS:      true,
		SpeakRepVelocity: true,
		SpeakVLWarning:   true,
		SpeakSetReview:   true,
	}
}

// Validate checks AudioConfig field constraints.
func (c AudioConfig) Validate() error {
	switch c.Mode {
	case "", AudioModeOff, AudioModeWeb, AudioModeBoardALSA, AudioModeBoth:
		return nil
	default:
		return fmt.Errorf("unsupported audio.mode %q", c.Mode)
	}
}

// AgentConfig controls the built-in REST CoachAgent, keyframe capture, and full-duplex realtime bridge.
type AgentConfig struct {
	Enabled               bool   `json:"enabled" yaml:"enabled"`
	AutoReviewOnSetStop   bool   `json:"auto_review_on_set_stop" yaml:"auto_review_on_set_stop"`
	MaxToolSteps          int    `json:"max_tool_steps,omitempty" yaml:"max_tool_steps,omitempty"`
	MaxKeyframesPerSet    int    `json:"max_keyframes_per_set,omitempty" yaml:"max_keyframes_per_set,omitempty"`
	KeyframeJPEGQuality   int    `json:"keyframe_jpeg_quality,omitempty" yaml:"keyframe_jpeg_quality,omitempty"`
	RealtimeMaxSessionSec int    `json:"realtime_max_session_sec,omitempty" yaml:"realtime_max_session_sec,omitempty"`
	RealtimeVideoFPS      int    `json:"realtime_video_fps,omitempty" yaml:"realtime_video_fps,omitempty"`
	CoachPersona          string `json:"coach_persona,omitempty" yaml:"coach_persona,omitempty"`
}

// DefaultAgentConfig returns production defaults for the VBT Coach Agent.
func DefaultAgentConfig() AgentConfig {
	return AgentConfig{
		Enabled:               true,
		AutoReviewOnSetStop:   true,
		MaxToolSteps:          4,
		MaxKeyframesPerSet:    3,
		KeyframeJPEGQuality:   72,
		RealtimeMaxSessionSec: 600,
		RealtimeVideoFPS:      1,
	}
}

// Validate checks AgentConfig field constraints.
func (c AgentConfig) Validate() error {
	if c.MaxToolSteps < 0 {
		return fmt.Errorf("agent.max_tool_steps must be >= 0, got %d", c.MaxToolSteps)
	}
	if c.MaxKeyframesPerSet < 0 {
		return fmt.Errorf("agent.max_keyframes_per_set must be >= 0, got %d", c.MaxKeyframesPerSet)
	}
	if c.KeyframeJPEGQuality < 0 || c.KeyframeJPEGQuality > 100 {
		return fmt.Errorf("agent.keyframe_jpeg_quality must be in [0, 100], got %d", c.KeyframeJPEGQuality)
	}
	if c.RealtimeMaxSessionSec < 0 {
		return fmt.Errorf("agent.realtime_max_session_sec must be >= 0, got %d", c.RealtimeMaxSessionSec)
	}
	if c.RealtimeVideoFPS < 0 || c.RealtimeVideoFPS > 5 {
		return fmt.Errorf("agent.realtime_video_fps must be in [0, 5], got %d", c.RealtimeVideoFPS)
	}
	return nil
}

// GoogleHealthProviderKind selects the Google Health integration backend.
type GoogleHealthProviderKind string

const (
	GoogleHealthProviderOff      GoogleHealthProviderKind = "off"
	GoogleHealthProviderAuto     GoogleHealthProviderKind = "auto"
	GoogleHealthProviderMock     GoogleHealthProviderKind = "mock"
	GoogleHealthProviderGoogleV4 GoogleHealthProviderKind = "google_v4"
)

// DefaultGoogleHealthBaseURL is the Google Health REST API v4 base URL.
const DefaultGoogleHealthBaseURL = "https://health.googleapis.com/v4"

// GoogleHealthConfig configures offline-first bidirectional sync with Google Health REST API v4
// and local Health Connect companion ingestion.
type GoogleHealthConfig struct {
	Enabled         bool                     `json:"enabled" yaml:"enabled"`
	Provider        GoogleHealthProviderKind `json:"provider,omitempty" yaml:"provider,omitempty"`
	BaseURL         string                   `json:"base_url,omitempty" yaml:"base_url,omitempty"`
	ClientIDEnv     string                   `json:"client_id_env,omitempty" yaml:"client_id_env,omitempty"`
	ClientSecretEnv string                   `json:"client_secret_env,omitempty" yaml:"client_secret_env,omitempty"`
	RedirectURL     string                   `json:"redirect_url,omitempty" yaml:"redirect_url,omitempty"`
	ProxyURL        string                   `json:"proxy_url,omitempty" yaml:"proxy_url,omitempty"`
	StateFile       string                   `json:"state_file,omitempty" yaml:"state_file,omitempty"`
	AutoSyncWorkout bool                     `json:"auto_sync_workout" yaml:"auto_sync_workout"`
	DialTimeoutMS   int                      `json:"dial_timeout_ms,omitempty" yaml:"dial_timeout_ms,omitempty"`
	TimeoutSec      int                      `json:"timeout_sec,omitempty" yaml:"timeout_sec,omitempty"`
	RetryBaseSec    int                      `json:"retry_base_sec,omitempty" yaml:"retry_base_sec,omitempty"`
	RetryMaxSec     int                      `json:"retry_max_sec,omitempty" yaml:"retry_max_sec,omitempty"`
	PollIntervalSec int                      `json:"poll_interval_sec,omitempty" yaml:"poll_interval_sec,omitempty"`
	MaxOutboxItems  int                      `json:"max_outbox_items,omitempty" yaml:"max_outbox_items,omitempty"`
}

// DefaultGoogleHealthConfig returns offline-first defaults safe for flaky or restricted networks.
func DefaultGoogleHealthConfig() GoogleHealthConfig {
	return GoogleHealthConfig{
		Enabled:         true,
		Provider:        GoogleHealthProviderAuto,
		BaseURL:         DefaultGoogleHealthBaseURL,
		ClientIDEnv:     "GOOGLE_HEALTH_CLIENT_ID",
		ClientSecretEnv: "GOOGLE_HEALTH_CLIENT_SECRET",
		RedirectURL:     "http://127.0.0.1:8080/v1/health/google/callback",
		StateFile:       "data/google_health_state.json",
		AutoSyncWorkout: true,
		DialTimeoutMS:   2500,
		TimeoutSec:      5,
		RetryBaseSec:    30,
		RetryMaxSec:     1800,
		PollIntervalSec: 120,
		MaxOutboxItems:  64,
	}
}

// Validate checks GoogleHealthConfig field constraints.
func (c GoogleHealthConfig) Validate() error {
	switch c.Provider {
	case "", GoogleHealthProviderOff, GoogleHealthProviderAuto, GoogleHealthProviderMock, GoogleHealthProviderGoogleV4:
	default:
		return fmt.Errorf("unsupported google_health.provider %q", c.Provider)
	}
	if c.DialTimeoutMS < 0 {
		return fmt.Errorf("google_health.dial_timeout_ms must be >= 0, got %d", c.DialTimeoutMS)
	}
	if c.TimeoutSec < 0 {
		return fmt.Errorf("google_health.timeout_sec must be >= 0, got %d", c.TimeoutSec)
	}
	if c.RetryBaseSec < 0 || c.RetryMaxSec < 0 {
		return errors.New("google_health retry backoff seconds must be >= 0")
	}
	if c.PollIntervalSec < 0 {
		return fmt.Errorf("google_health.poll_interval_sec must be >= 0, got %d", c.PollIntervalSec)
	}
	if c.MaxOutboxItems < 0 {
		return fmt.Errorf("google_health.max_outbox_items must be >= 0, got %d", c.MaxOutboxItems)
	}
	return nil
}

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
		if strings.TrimSpace(c.CustomExerciseName) == "" {
			return errors.New("custom_exercise_name is required when exercise is custom")
		}
	default:
		return fmt.Errorf("unsupported exercise type %q", c.Exercise)
	}
	if math.IsNaN(c.LoadKg) || math.IsInf(c.LoadKg, 0) || c.LoadKg < 0 {
		return fmt.Errorf("load_kg must be finite and >= 0, got %v", c.LoadKg)
	}
	if math.IsNaN(c.PlateDiameterM) || math.IsInf(c.PlateDiameterM, 0) || c.PlateDiameterM <= 0 || c.PlateDiameterM > 1.0 {
		return fmt.Errorf("plate_diameter_m must be finite and in (0, 1.0], got %v", c.PlateDiameterM)
	}
	if math.IsNaN(c.TargetMinVelocityMPS) || math.IsInf(c.TargetMinVelocityMPS, 0) ||
		math.IsNaN(c.TargetMaxVelocityMPS) || math.IsInf(c.TargetMaxVelocityMPS, 0) ||
		c.TargetMinVelocityMPS < 0 || c.TargetMaxVelocityMPS < 0 {
		return errors.New("target velocity bounds must be finite and >= 0")
	}
	if c.TargetMaxVelocityMPS > 0 && c.TargetMinVelocityMPS > c.TargetMaxVelocityMPS {
		return fmt.Errorf("target_min_velocity_mps (%v) exceeds target_max_velocity_mps (%v)", c.TargetMinVelocityMPS, c.TargetMaxVelocityMPS)
	}
	if math.IsNaN(c.VelocityLossThresholdPct) || math.IsInf(c.VelocityLossThresholdPct, 0) || c.VelocityLossThresholdPct <= 0 || c.VelocityLossThresholdPct > 100 {
		return fmt.Errorf("velocity_loss_threshold_pct must be finite and in (0, 100], got %v", c.VelocityLossThresholdPct)
	}
	return nil
}

// TrainingSetConfigPatch carries optional fields for atomic partial updates to TrainingSetConfig.
type TrainingSetConfigPatch struct {
	Exercise                 *ExerciseType `json:"exercise,omitempty"`
	CustomExerciseName       *string       `json:"custom_exercise_name,omitempty"`
	LoadKg                   *float64      `json:"load_kg,omitempty"`
	PlateDiameterM           *float64      `json:"plate_diameter_m,omitempty"`
	TargetMinVelocityMPS     *float64      `json:"target_min_velocity_mps,omitempty"`
	TargetMaxVelocityMPS     *float64      `json:"target_max_velocity_mps,omitempty"`
	VelocityLossThresholdPct *float64      `json:"velocity_loss_threshold_pct,omitempty"`
	EnableROM                *bool         `json:"enable_rom,omitempty"`
}

// Apply merges all non-nil patch fields onto base and validates the resulting configuration.
func (p TrainingSetConfigPatch) Apply(base TrainingSetConfig) (TrainingSetConfig, error) {
	cfg := base
	if p.Exercise != nil {
		cfg.Exercise = ExerciseType(strings.TrimSpace(string(*p.Exercise)))
	}
	if cfg.Exercise != ExerciseCustom {
		cfg.CustomExerciseName = ""
	} else if p.CustomExerciseName != nil {
		cfg.CustomExerciseName = strings.TrimSpace(*p.CustomExerciseName)
	}
	if p.LoadKg != nil {
		cfg.LoadKg = *p.LoadKg
	}
	if p.PlateDiameterM != nil {
		cfg.PlateDiameterM = *p.PlateDiameterM
	}
	if p.TargetMinVelocityMPS != nil {
		cfg.TargetMinVelocityMPS = *p.TargetMinVelocityMPS
	}
	if p.TargetMaxVelocityMPS != nil {
		cfg.TargetMaxVelocityMPS = *p.TargetMaxVelocityMPS
	}
	if p.VelocityLossThresholdPct != nil {
		cfg.VelocityLossThresholdPct = *p.VelocityLossThresholdPct
	}
	if p.EnableROM != nil {
		cfg.EnableROM = *p.EnableROM
	}
	if err := cfg.Validate(); err != nil {
		return TrainingSetConfig{}, err
	}
	return cfg, nil
}

// AppConfig holds runtime configuration for the mini-vbt daemon.
type AppConfig struct {
	HALMode                 HALMode            `json:"hal_mode" yaml:"hal_mode"`
	TrackerMode             TrackerMode        `json:"tracker_mode,omitempty" yaml:"tracker_mode,omitempty"`
	CameraWidth             int                `json:"camera_width" yaml:"camera_width"`
	CameraHeight            int                `json:"camera_height" yaml:"camera_height"`
	CameraFPS               float64            `json:"camera_fps" yaml:"camera_fps"`
	CameraFormat            PixelFormat        `json:"camera_format,omitempty" yaml:"camera_format,omitempty"`
	PoseModelPath           string             `json:"pose_model_path,omitempty" yaml:"pose_model_path,omitempty"`
	DetectModelPath         string             `json:"detect_model_path,omitempty" yaml:"detect_model_path,omitempty"`
	NPUPoseIntervalMS       int                `json:"npu_pose_interval_ms,omitempty" yaml:"npu_pose_interval_ms,omitempty"`
	EnableAsyncPose         bool               `json:"enable_async_pose,omitempty" yaml:"enable_async_pose,omitempty"`
	RecordDir               string             `json:"record_dir,omitempty" yaml:"record_dir,omitempty"`
	RecordIncludePTS        bool               `json:"record_include_pts,omitempty" yaml:"record_include_pts,omitempty"`
	EnableLCD               bool               `json:"enable_lcd,omitempty" yaml:"enable_lcd,omitempty"`
	ReplayDir               string             `json:"replay_dir" yaml:"replay_dir"`
	ReplayAnnotationsPath   string             `json:"replay_annotations_path,omitempty" yaml:"replay_annotations_path,omitempty"`
	GRPCAddr                string             `json:"grpc_addr" yaml:"grpc_addr"`
	HTTPAddr                string             `json:"http_addr" yaml:"http_addr"`
	SQLitePath              string             `json:"sqlite_path" yaml:"sqlite_path"`
	BusyLockPath            string             `json:"busy_lock_path" yaml:"busy_lock_path"`
	EnableIMUTiltCorrection bool               `json:"enable_imu_tilt_correction" yaml:"enable_imu_tilt_correction"`
	LLM                     LLMConfig          `json:"llm" yaml:"llm"`
	Audio                   AudioConfig        `json:"audio" yaml:"audio"`
	Agent                   AgentConfig        `json:"agent" yaml:"agent"`
	GoogleHealth            GoogleHealthConfig `json:"google_health" yaml:"google_health"`
}

// DefaultAppConfig returns default local development configuration.
func DefaultAppConfig() AppConfig {
	return AppConfig{
		HALMode:                 HALModeMock,
		TrackerMode:             TrackerModeAuto,
		CameraWidth:             640,
		CameraHeight:            480,
		CameraFPS:               60.0,
		CameraFormat:            PixelFormatRGB24,
		PoseModelPath:           DefaultPoseModelPath,
		NPUPoseIntervalMS:       33,
		EnableAsyncPose:         true,
		RecordIncludePTS:        true,
		ReplayDir:               "testdata/replays/squat_sample",
		GRPCAddr:                ":50051",
		HTTPAddr:                ":8080",
		SQLitePath:              "mini-vbt.db",
		BusyLockPath:            DefaultBusyLockPath,
		EnableIMUTiltCorrection: true,
		LLM:                     DefaultLLMConfig(),
		Audio:                   DefaultAudioConfig(),
		Agent:                   DefaultAgentConfig(),
		GoogleHealth:            DefaultGoogleHealthConfig(),
	}
}

// EffectiveTrackerMode resolves TrackerModeAuto into a concrete mode based on HALMode and replay inputs.
func (c AppConfig) EffectiveTrackerMode() TrackerMode {
	switch c.TrackerMode {
	case TrackerModeDetector, TrackerModeMarkerless:
		return c.TrackerMode
	default:
		switch c.HALMode {
		case HALModeAX620E:
			return TrackerModeMarkerless
		case HALModeReplay:
			if strings.TrimSpace(c.ReplayAnnotationsPath) != "" {
				return TrackerModeDetector
			}
			return TrackerModeMarkerless
		default:
			return TrackerModeDetector
		}
	}
}

// Validate checks runtime application configuration constraints.
func (c AppConfig) Validate() error {
	switch c.HALMode {
	case HALModeMock, HALModeReplay, HALModeAX620E:
	default:
		return fmt.Errorf("unsupported hal_mode %q", c.HALMode)
	}
	switch c.TrackerMode {
	case "", TrackerModeAuto, TrackerModeDetector, TrackerModeMarkerless:
	default:
		return fmt.Errorf("unsupported tracker_mode %q", c.TrackerMode)
	}
	if c.CameraFormat != "" && c.CameraFormat != PixelFormatRGB24 && c.CameraFormat != PixelFormatNV12 {
		return fmt.Errorf("unsupported camera_format %q", c.CameraFormat)
	}
	if c.NPUPoseIntervalMS < 0 {
		return fmt.Errorf("npu_pose_interval_ms must be >= 0, got %d", c.NPUPoseIntervalMS)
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
	if err := c.LLM.Validate(); err != nil {
		return err
	}
	if err := c.Audio.Validate(); err != nil {
		return err
	}
	if err := c.Agent.Validate(); err != nil {
		return err
	}
	if err := c.GoogleHealth.Validate(); err != nil {
		return err
	}
	return nil
}
