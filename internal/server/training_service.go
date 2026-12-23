package server

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	minivbtv1 "github.com/ekreke/mini-vbt/gen/go/minivbt/v1"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
)

// TrainingService implements minivbtv1.TrainingServiceServer backed by session.Manager and TelemetryHub.
type TrainingService struct {
	minivbtv1.UnimplementedTrainingServiceServer
	mgr *session.Manager
	hub *TelemetryHub
}

// NewTrainingService constructs a TrainingService handler.
func NewTrainingService(mgr *session.Manager, hub *TelemetryHub) *TrainingService {
	if hub == nil {
		hub = NewTelemetryHub(DefaultHubBufferSize)
	}
	return &TrainingService{
		mgr: mgr,
		hub: hub,
	}
}

// SetConfig validates and stores the training set configuration for subsequent sets.
// When patch is provided, it is applied atomically under the Manager lock; otherwise config is validated as a full replacement.
func (s *TrainingService) SetConfig(_ context.Context, req *minivbtv1.SetConfigRequest) (*minivbtv1.SetConfigResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}
	if req == nil || (req.GetConfig() == nil && req.GetPatch() == nil) {
		return nil, status.Error(codes.InvalidArgument, "config or patch is required")
	}
	if req.GetPatch() != nil {
		patch, err := protoPatchToModel(req.GetPatch())
		if err != nil {
			return nil, status.Error(codes.InvalidArgument, err.Error())
		}
		updated, err := s.mgr.PatchConfig(patch)
		if err != nil {
			return nil, status.Error(codes.InvalidArgument, err.Error())
		}
		return &minivbtv1.SetConfigResponse{
			Config: trainingConfigToProto(updated),
		}, nil
	}

	cfg, err := protoToFullTrainingConfig(req.GetConfig())
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	if err := s.mgr.SetConfig(cfg); err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	return &minivbtv1.SetConfigResponse{
		Config: trainingConfigToProto(s.mgr.Config()),
	}, nil
}

// StartSet begins recording a new training set, auto-creating a session when idle.
func (s *TrainingService) StartSet(ctx context.Context, req *minivbtv1.StartSetRequest) (*minivbtv1.StartSetResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}

	sessionID := ""
	if req != nil {
		sessionID = strings.TrimSpace(req.GetSessionId())
	}

	var (
		outSessionID string
		setIndex     int
		startedAtNS  int64
		err          error
	)
	switch {
	case req != nil && req.GetPatch() != nil:
		patch, pErr := protoPatchToModel(req.GetPatch())
		if pErr != nil {
			return nil, status.Error(codes.InvalidArgument, pErr.Error())
		}
		outSessionID, setIndex, startedAtNS, err = s.mgr.StartSetWithPatch(ctx, sessionID, &patch)
	case req != nil && req.GetConfig() != nil:
		cfg, cErr := protoToFullTrainingConfig(req.GetConfig())
		if cErr != nil {
			return nil, status.Error(codes.InvalidArgument, cErr.Error())
		}
		outSessionID, setIndex, startedAtNS, err = s.mgr.StartSet(ctx, sessionID, &cfg)
	default:
		outSessionID, setIndex, startedAtNS, err = s.mgr.StartSet(ctx, sessionID, nil)
	}
	if err != nil {
		return nil, mapSessionError(err)
	}
	s.hub.Publish(s.mgr.LiveStatus())
	return &minivbtv1.StartSetResponse{
		SessionId:   outSessionID,
		SetIndex:    int32(setIndex),
		StartedAtNs: startedAtNS,
	}, nil
}

// StopSet finishes the active training set and persists its summary atomically.
func (s *TrainingService) StopSet(ctx context.Context, req *minivbtv1.StopSetRequest) (*minivbtv1.StopSetResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}
	if req == nil {
		req = &minivbtv1.StopSetRequest{}
	}
	summary, err := s.mgr.StopSetForTarget(ctx, req.GetSessionId(), req.ExpectedSetIndex)
	if err != nil {
		return nil, mapSessionError(err)
	}
	s.hub.Publish(s.mgr.LiveStatus())
	return &minivbtv1.StopSetResponse{
		Summary: setSummaryToProto(*summary),
	}, nil
}

// EndSession finishes any active set, persists final report summaries, and resets session state.
func (s *TrainingService) EndSession(ctx context.Context, req *minivbtv1.EndSessionRequest) (*minivbtv1.EndSessionResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}
	if req == nil {
		req = &minivbtv1.EndSessionRequest{}
	}
	report, err := s.mgr.EndSessionForTarget(ctx, req.GetSessionId(), req.ExpectedSetIndex)
	if err != nil {
		return nil, mapSessionError(err)
	}
	s.hub.Publish(s.mgr.LiveStatus())
	return &minivbtv1.EndSessionResponse{
		Report: sessionReportToProto(report),
	}, nil
}

// RecordHRSample ingests an external heart-rate reading for the active session.
func (s *TrainingService) RecordHRSample(ctx context.Context, req *minivbtv1.RecordHRSampleRequest) (*minivbtv1.RecordHRSampleResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}
	if req == nil || req.GetBpm() <= 0 {
		return nil, status.Error(codes.InvalidArgument, "bpm must be > 0")
	}
	source := strings.TrimSpace(req.GetSource())
	if source == "" {
		source = "external"
	}
	if err := s.mgr.RecordHRSample(ctx, int(req.GetBpm()), source); err != nil {
		return nil, mapSessionError(err)
	}
	return &minivbtv1.RecordHRSampleResponse{Accepted: true}, nil
}

// GetLiveStatus returns the latest thread-safe LiveTelemetry snapshot.
func (s *TrainingService) GetLiveStatus(_ context.Context, req *minivbtv1.GetLiveStatusRequest) (*minivbtv1.GetLiveStatusResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}
	expectedSession := ""
	if req != nil {
		expectedSession = strings.TrimSpace(req.GetSessionId())
	}
	live, err := s.mgr.LiveStatusForSession(expectedSession)
	if err != nil {
		if errors.Is(err, session.ErrSessionMismatch) {
			return nil, status.Error(codes.NotFound, "requested session is not active")
		}
		return nil, mapSessionError(err)
	}
	return &minivbtv1.GetLiveStatusResponse{
		Telemetry: liveTelemetryToProto(live),
	}, nil
}

// StreamLiveTelemetry streams throttled real-time VBT and ROM telemetry to connected dashboards.
func (s *TrainingService) StreamLiveTelemetry(req *minivbtv1.StreamLiveTelemetryRequest, stream minivbtv1.TrainingService_StreamLiveTelemetryServer) error {
	if s.mgr == nil {
		return status.Error(codes.Unavailable, "session manager is not initialized")
	}
	sessionID := ""
	maxHz := DefaultStreamMaxHz
	if req != nil {
		sessionID = strings.TrimSpace(req.GetSessionId())
		if req.GetMaxHz() < 0 {
			return status.Error(codes.InvalidArgument, "max_hz must be >= 0")
		}
		if req.GetMaxHz() > 0 {
			maxHz = int(req.GetMaxHz())
		}
	}

	// Seed the same ordered cache used by ongoing publications.
	s.hub.Publish(s.mgr.LiveStatus())
	ch, unsubscribe, err := s.hub.TrySubscribe(sessionID, maxHz)
	if err != nil {
		if errors.Is(err, ErrTooManySubscribers) {
			return status.Error(codes.ResourceExhausted, err.Error())
		}
		return status.Error(codes.Internal, err.Error())
	}
	defer unsubscribe()

	ctx := stream.Context()
	for {
		select {
		case <-ctx.Done():
			return nil
		case tel, ok := <-ch:
			if !ok {
				return nil
			}
			if err := stream.Send(&minivbtv1.StreamLiveTelemetryResponse{
				Telemetry: liveTelemetryToProto(tel),
			}); err != nil {
				return err
			}
		}
	}
}

// GetRecoveryAdvice computes inter-set recovery readiness and coaching text.
func (s *TrainingService) GetRecoveryAdvice(ctx context.Context, req *minivbtv1.GetRecoveryAdviceRequest) (*minivbtv1.GetRecoveryAdviceResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}
	expectedSession := ""
	hrBPM := 0
	if req != nil {
		expectedSession = strings.TrimSpace(req.GetSessionId())
		if req.GetCurrentHrBpm() < 0 {
			return nil, status.Error(codes.InvalidArgument, "current_hr_bpm must be >= 0")
		}
		hrBPM = int(req.GetCurrentHrBpm())
	}
	adv, err := s.mgr.GetRecoveryAdviceForSession(ctx, expectedSession, hrBPM)
	if err != nil {
		return nil, mapSessionError(err)
	}
	return &minivbtv1.GetRecoveryAdviceResponse{
		RecommendedRestSeconds: int32(adv.RecommendedRestSeconds),
		ReadyForNextSet:        adv.ReadyForNextSet,
		AdviceText:             adv.AdviceText,
		CurrentHrBpm:           int32(adv.CurrentHRBPM),
		HrSource:               adv.HRSource,
		HrIsLive:               adv.HRIsLive,
		HrAgeSeconds:           int32(adv.HRAgeSeconds),
		LastVelocityLossPct:    adv.LastVelocityLossPct,
	}, nil
}

func mapSessionError(err error) error {
	switch {
	case err == nil:
		return nil
	case errors.Is(err, context.Canceled):
		return status.Error(codes.Canceled, err.Error())
	case errors.Is(err, context.DeadlineExceeded):
		return status.Error(codes.DeadlineExceeded, err.Error())
	case errors.Is(err, session.ErrNoActiveSession),
		errors.Is(err, session.ErrNoActiveSet),
		errors.Is(err, session.ErrSetAlreadyActive),
		errors.Is(err, session.ErrSessionAlreadyActive):
		return status.Error(codes.FailedPrecondition, err.Error())
	case errors.Is(err, session.ErrSetMismatch),
		errors.Is(err, session.ErrSetStopping),
		errors.Is(err, session.ErrSessionBusy):
		return status.Error(codes.Aborted, err.Error())
	case errors.Is(err, session.ErrInvalidSetTarget),
		errors.Is(err, session.ErrSessionMismatch),
		errors.Is(err, session.ErrInvalidSessionID),
		errors.Is(err, session.ErrInvalidTrainingConfig):
		return status.Error(codes.InvalidArgument, err.Error())
	case errors.Is(err, storage.ErrNotFound):
		return status.Error(codes.NotFound, err.Error())
	default:
		return status.Error(codes.Internal, err.Error())
	}
}

func protoToExerciseTypeStrict(ex minivbtv1.ExerciseType) (model.ExerciseType, error) {
	switch ex {
	case minivbtv1.ExerciseType_EXERCISE_TYPE_UNSPECIFIED:
		return "", nil
	case minivbtv1.ExerciseType_EXERCISE_TYPE_SQUAT:
		return model.ExerciseSquat, nil
	case minivbtv1.ExerciseType_EXERCISE_TYPE_BENCH_PRESS:
		return model.ExerciseBenchPress, nil
	case minivbtv1.ExerciseType_EXERCISE_TYPE_DEADLIFT:
		return model.ExerciseDeadlift, nil
	case minivbtv1.ExerciseType_EXERCISE_TYPE_OVERHEAD_PRESS:
		return model.ExerciseOverheadPress, nil
	case minivbtv1.ExerciseType_EXERCISE_TYPE_CUSTOM:
		return model.ExerciseCustom, nil
	default:
		return "", fmt.Errorf("unsupported exercise enum value %d", int32(ex))
	}
}

func exerciseTypeToProto(ex model.ExerciseType) minivbtv1.ExerciseType {
	switch ex {
	case model.ExerciseSquat:
		return minivbtv1.ExerciseType_EXERCISE_TYPE_SQUAT
	case model.ExerciseBenchPress:
		return minivbtv1.ExerciseType_EXERCISE_TYPE_BENCH_PRESS
	case model.ExerciseDeadlift:
		return minivbtv1.ExerciseType_EXERCISE_TYPE_DEADLIFT
	case model.ExerciseOverheadPress:
		return minivbtv1.ExerciseType_EXERCISE_TYPE_OVERHEAD_PRESS
	case model.ExerciseCustom:
		return minivbtv1.ExerciseType_EXERCISE_TYPE_CUSTOM
	default:
		return minivbtv1.ExerciseType_EXERCISE_TYPE_UNSPECIFIED
	}
}

func repPhaseToProto(p model.RepPhase) minivbtv1.RepPhase {
	switch p {
	case model.PhaseIdle:
		return minivbtv1.RepPhase_REP_PHASE_IDLE
	case model.PhaseEccentric:
		return minivbtv1.RepPhase_REP_PHASE_ECCENTRIC
	case model.PhaseConcentric:
		return minivbtv1.RepPhase_REP_PHASE_CONCENTRIC
	case model.PhaseLockout:
		return minivbtv1.RepPhase_REP_PHASE_LOCKOUT
	default:
		return minivbtv1.RepPhase_REP_PHASE_UNSPECIFIED
	}
}

// protoPatchToModel converts a proto3 optional TrainingSetConfigPatch into a model patch.
func protoPatchToModel(in *minivbtv1.TrainingSetConfigPatch) (model.TrainingSetConfigPatch, error) {
	var p model.TrainingSetConfigPatch
	if in.Exercise != nil {
		ex, err := protoToExerciseTypeStrict(*in.Exercise)
		if err != nil {
			return model.TrainingSetConfigPatch{}, err
		}
		if ex == "" {
			return model.TrainingSetConfigPatch{}, fmt.Errorf("exercise must not be unspecified")
		}
		p.Exercise = &ex
	}
	if in.CustomExerciseName != nil {
		v := strings.TrimSpace(*in.CustomExerciseName)
		p.CustomExerciseName = &v
	}
	if in.LoadKg != nil {
		v := *in.LoadKg
		p.LoadKg = &v
	}
	if in.PlateDiameterM != nil {
		v := *in.PlateDiameterM
		p.PlateDiameterM = &v
	}
	if in.TargetMinVelocityMps != nil {
		v := *in.TargetMinVelocityMps
		p.TargetMinVelocityMPS = &v
	}
	if in.TargetMaxVelocityMps != nil {
		v := *in.TargetMaxVelocityMps
		p.TargetMaxVelocityMPS = &v
	}
	if in.VelocityLossThresholdPct != nil {
		v := *in.VelocityLossThresholdPct
		p.VelocityLossThresholdPct = &v
	}
	if in.EnableRom != nil {
		v := *in.EnableRom
		p.EnableROM = &v
	}
	return p, nil
}

// protoToFullTrainingConfig converts a full TrainingSetConfig message (legacy compatibility path).
func protoToFullTrainingConfig(in *minivbtv1.TrainingSetConfig) (model.TrainingSetConfig, error) {
	ex, err := protoToExerciseTypeStrict(in.GetExercise())
	if err != nil {
		return model.TrainingSetConfig{}, err
	}
	if ex == "" {
		return model.TrainingSetConfig{}, fmt.Errorf("exercise is required in full config (use patch for partial updates)")
	}
	plateDiam := in.GetPlateDiameterM()
	if plateDiam == 0 {
		plateDiam = model.DefaultPlateDiameterM
	}
	cfg := model.TrainingSetConfig{
		Exercise:                 ex,
		CustomExerciseName:       strings.TrimSpace(in.GetCustomExerciseName()),
		LoadKg:                   in.GetLoadKg(),
		PlateDiameterM:           plateDiam,
		TargetMinVelocityMPS:     in.GetTargetMinVelocityMps(),
		TargetMaxVelocityMPS:     in.GetTargetMaxVelocityMps(),
		VelocityLossThresholdPct: in.GetVelocityLossThresholdPct(),
		EnableROM:                in.GetEnableRom(),
	}
	if cfg.Exercise != model.ExerciseCustom {
		cfg.CustomExerciseName = ""
	}
	if err := cfg.Validate(); err != nil {
		return model.TrainingSetConfig{}, err
	}
	return cfg, nil
}

func trainingConfigToProto(cfg model.TrainingSetConfig) *minivbtv1.TrainingSetConfig {
	return &minivbtv1.TrainingSetConfig{
		Exercise:                 exerciseTypeToProto(cfg.Exercise),
		CustomExerciseName:       cfg.CustomExerciseName,
		LoadKg:                   cfg.LoadKg,
		PlateDiameterM:           cfg.PlateDiameterM,
		TargetMinVelocityMps:     cfg.TargetMinVelocityMPS,
		TargetMaxVelocityMps:     cfg.TargetMaxVelocityMPS,
		VelocityLossThresholdPct: cfg.VelocityLossThresholdPct,
		EnableRom:                cfg.EnableROM,
	}
}

func vec3ToProto(v model.Vec3) *minivbtv1.Vec3 {
	return &minivbtv1.Vec3{X: v.X, Y: v.Y, Z: v.Z}
}

func romToProto(r *model.ROMMeasurement) *minivbtv1.ROMMeasurement {
	if r == nil {
		return nil
	}
	return &minivbtv1.ROMMeasurement{
		LeftHipDeg:       r.LeftHipDeg,
		RightHipDeg:      r.RightHipDeg,
		LeftKneeDeg:      r.LeftKneeDeg,
		RightKneeDeg:     r.RightKneeDeg,
		LeftAnkleDeg:     r.LeftAnkleDeg,
		RightAnkleDeg:    r.RightAnkleDeg,
		LeftShoulderDeg:  r.LeftShoulderDeg,
		RightShoulderDeg: r.RightShoulderDeg,
		SquatDepthM:      r.SquatDepthM,
		SymmetryScore:    r.SymmetryScore,
		TimestampNs:      r.TimestampNS,
		ValidMask:        r.ValidMask,
	}
}

func liveTelemetryToProto(t model.LiveTelemetry) *minivbtv1.LiveTelemetry {
	return &minivbtv1.LiveTelemetry{
		SessionId:             t.SessionID,
		SetIndex:              int32(t.SetIndex),
		SetActive:             t.SetActive,
		Phase:                 repPhaseToProto(t.Phase),
		CompletedReps:         int32(t.CompletedReps),
		InstantVelocityMps:    t.InstantVelocityMPS,
		LatestMeanVelocityMps: t.LatestMeanVelocityMPS,
		VelocityLossPct:       t.VelocityLossPct,
		StopRecommended:       t.StopRecommended,
		BarbellPosition:       vec3ToProto(t.BarbellPosition),
		LatestRom:             romToProto(t.LatestROM),
		CameraFps:             t.CameraFPS,
		TimestampNs:           t.TimestampNS,
	}
}

func repMetricsToProto(r model.RepMetrics) *minivbtv1.RepMetrics {
	path := make([]*minivbtv1.Vec3, len(r.BarPath))
	for i, p := range r.BarPath {
		path[i] = vec3ToProto(p)
	}
	return &minivbtv1.RepMetrics{
		RepIndex:             int32(r.RepIndex),
		MeanVelocityMps:      r.MeanVelocityMPS,
		PeakVelocityMps:      r.PeakVelocityMPS,
		MeanPowerW:           r.MeanPowerW,
		PeakPowerW:           r.PeakPowerW,
		RomM:                 r.ROMMeters,
		ConcentricDurationNs: r.ConcentricDurationNS,
		EccentricDurationNs:  r.EccentricDurationNS,
		VelocityLossPct:      r.VelocityLossPct,
		BarPath:              path,
		CompletedAtNs:        r.CompletedAtNS,
	}
}

func setSummaryToProto(s model.SetSummary) *minivbtv1.SetSummary {
	reps := make([]*minivbtv1.RepMetrics, len(s.Reps))
	for i, r := range s.Reps {
		reps[i] = repMetricsToProto(r)
	}
	return &minivbtv1.SetSummary{
		SetIndex:           int32(s.SetIndex),
		Exercise:           exerciseTypeToProto(s.Exercise),
		CustomExerciseName: s.CustomExerciseName,
		LoadKg:             s.LoadKg,
		EffectiveReps:      int32(s.EffectiveReps),
		MeanVelocityMps:    s.MeanVelocityMPS,
		PeakVelocityMps:    s.PeakVelocityMPS,
		VelocityLossPct:    s.VelocityLossPct,
		VlTargetMet:        s.VLTargetMet,
		Reps:               reps,
		StartedAtNs:        s.StartedAtNS,
		EndedAtNs:          s.EndedAtNS,
	}
}

func sessionReportToProto(rep *model.SessionReport) *minivbtv1.SessionReport {
	if rep == nil {
		return nil
	}
	sets := make([]*minivbtv1.SetSummary, len(rep.Sets))
	for i, s := range rep.Sets {
		sets[i] = setSummaryToProto(s)
	}
	roms := make([]*minivbtv1.ROMMeasurement, len(rep.ROMRecords))
	for i := range rep.ROMRecords {
		r := rep.ROMRecords[i]
		roms[i] = romToProto(&r)
	}
	var comp *minivbtv1.PeriodComparison
	if rep.Comparison != nil {
		comp = &minivbtv1.PeriodComparison{
			BaselineLabel:           rep.Comparison.BaselineLabel,
			EffectiveVolumeDeltaPct: rep.Comparison.EffectiveVolumeDeltaPct,
			EffectiveVolumeDeltaKg:  rep.Comparison.EffectiveVolumeDeltaKg,
			HasVolumeDeltaPct:       rep.Comparison.HasVolumeDeltaPct,
			MeanVelocityDeltaMps:    rep.Comparison.MeanVelocityDeltaMPS,
			HasMeanVelocityDelta:    rep.Comparison.HasMeanVelocityDelta,
			VlCompliantSetsDelta:    int32(rep.Comparison.VLCompliantSetsDelta),
		}
	}
	compErr := ""
	if rep.ComparisonError != "" {
		// Expose a stable public error code rather than internal SQL/storage details.
		compErr = "history_unavailable"
	}
	return &minivbtv1.SessionReport{
		SessionId:       rep.SessionID,
		StartedAtNs:     rep.StartedAtNS,
		EndedAtNs:       rep.EndedAtNS,
		Sets:            sets,
		RomRecords:      roms,
		Comparison:      comp,
		ComparisonError: compErr,
		RecoveryAdvice:  rep.RecoveryAdvice,
		MarkdownSummary: rep.MarkdownSummary,
	}
}
