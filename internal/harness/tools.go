package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
)

var (
	// ErrUnknownTool indicates an invocation targeted an unregistered tool name.
	ErrUnknownTool = errors.New("harness: unknown tool")
	// ErrInvalidArguments indicates tool input arguments failed JSON decoding or validation.
	ErrInvalidArguments = errors.New("harness: invalid tool arguments")
)

const (
	defaultHarnessHistoryLimit = 20
	maxHarnessHistoryLimit     = 200
)

// TelemetryPublisher broadcasts live telemetry updates triggered by tool actions (e.g. StartSet/StopSet).
type TelemetryPublisher interface {
	Publish(tel model.LiveTelemetry)
}

// ToolHandler executes one tool invocation given raw JSON arguments.
type ToolHandler func(ctx context.Context, rawArgs json.RawMessage) (any, error)

// ToolSpec describes one registered Agent Harness tool and its JSON Schema.
type ToolSpec struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema"`
	handler     ToolHandler
}

// Registry stores all callable VBT/ROM tools exposed to O5 Harness HTTP actions, MCP clients,
// and multimodal LLM ToolCall loops.
type Registry struct {
	mgr   *session.Manager
	pub   TelemetryPublisher
	order []string
	tools map[string]ToolSpec
}

// NewRegistry builds a Registry backed by session.Manager and an optional TelemetryPublisher.
func NewRegistry(mgr *session.Manager, pub TelemetryPublisher) (*Registry, error) {
	if mgr == nil {
		return nil, errors.New("harness: session manager must not be nil")
	}
	r := &Registry{
		mgr:   mgr,
		pub:   pub,
		tools: make(map[string]ToolSpec),
	}
	r.registerBuiltinTools()
	return r, nil
}

// List returns all registered tools in deterministic registration order.
func (r *Registry) List() []ToolSpec {
	out := make([]ToolSpec, 0, len(r.order))
	for _, name := range r.order {
		spec := r.tools[name]
		spec.handler = nil
		out = append(out, spec)
	}
	return out
}

// LLMToolDefinitions exports all registered tools in llm.ToolDefinition format for model ToolCall requests.
func (r *Registry) LLMToolDefinitions() []llm.ToolDefinition {
	out := make([]llm.ToolDefinition, 0, len(r.order))
	for _, name := range r.order {
		spec := r.tools[name]
		out = append(out, llm.ToolDefinition{
			Name:           spec.Name,
			Description:    spec.Description,
			ParametersJSON: spec.InputSchema,
		})
	}
	return out
}

// Invoke dispatches a tool call by name with JSON arguments.
func (r *Registry) Invoke(ctx context.Context, name string, rawArgs json.RawMessage) (any, error) {
	spec, ok := r.tools[strings.TrimSpace(name)]
	if !ok {
		return nil, fmt.Errorf("%w: %q", ErrUnknownTool, name)
	}
	trimmed := bytes.TrimSpace(rawArgs)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		trimmed = []byte("{}")
	}
	return spec.handler(ctx, trimmed)
}

func (r *Registry) register(spec ToolSpec) {
	r.order = append(r.order, spec.Name)
	r.tools[spec.Name] = spec
}

func (r *Registry) publishLive() {
	if r.pub != nil {
		r.pub.Publish(r.mgr.LiveStatus())
	}
}

func (r *Registry) registerBuiltinTools() {
	r.register(ToolSpec{
		Name:        "set_config",
		Description: "Set exercise type, load (kg), target velocity range, VL% stop threshold, and ROM mode for the next training set.",
		InputSchema: json.RawMessage(`{
			"type": "object",
			"properties": {
				"exercise": {"type": "string", "enum": ["squat", "bench_press", "deadlift", "overhead_press", "custom"]},
				"custom_exercise_name": {"type": "string"},
				"load_kg": {"type": "number", "minimum": 0},
				"plate_diameter_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
				"target_min_velocity_mps": {"type": "number", "minimum": 0},
				"target_max_velocity_mps": {"type": "number", "minimum": 0},
				"velocity_loss_threshold_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
				"enable_rom": {"type": "boolean"}
			}
		}`),
		handler: r.handleSetConfig,
	})

	r.register(ToolSpec{
		Name:        "start_set",
		Description: "Start recording a new VBT/ROM training set, automatically creating a session when idle.",
		InputSchema: json.RawMessage(`{
			"type": "object",
			"properties": {
				"session_id": {"type": "string"},
				"config": {
					"type": "object",
					"properties": {
						"exercise": {"type": "string", "enum": ["squat", "bench_press", "deadlift", "overhead_press", "custom"]},
						"custom_exercise_name": {"type": "string"},
						"load_kg": {"type": "number", "minimum": 0},
						"plate_diameter_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
						"target_min_velocity_mps": {"type": "number", "minimum": 0},
						"target_max_velocity_mps": {"type": "number", "minimum": 0},
						"velocity_loss_threshold_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
						"enable_rom": {"type": "boolean"}
					}
				}
			}
		}`),
		handler: r.handleStartSet,
	})

	r.register(ToolSpec{
		Name:        "stop_set",
		Description: "Stop the active training set, persist all repetitions atomically, and return the SetSummary.",
		InputSchema: json.RawMessage(`{
			"type": "object",
			"properties": {
				"session_id": {"type": "string"},
				"expected_set_index": {"type": "integer", "minimum": 1, "description": "Requires session_id. Reject if the displayed set has changed."}
			}
		}`),
		handler: r.handleStopSet,
	})

	r.register(ToolSpec{
		Name:        "end_session",
		Description: "End the active training session, generate the cross-week Markdown report, and reset runtime state.",
		InputSchema: json.RawMessage(`{
			"type": "object",
			"properties": {
				"session_id": {"type": "string"},
				"expected_set_index": {"type": "integer", "minimum": 1, "description": "Requires session_id. Reject if the displayed set has changed."}
			}
		}`),
		handler: r.handleEndSession,
	})

	r.register(ToolSpec{
		Name:        "get_live_status",
		Description: "Get the latest live VBT/ROM telemetry snapshot (instant velocity, mean velocity, VL%, stop alert, ROM).",
		InputSchema: json.RawMessage(`{
			"type": "object",
			"properties": {
				"session_id": {"type": "string"}
			}
		}`),
		handler: r.handleGetLiveStatus,
	})

	r.register(ToolSpec{
		Name:        "get_recovery_advice",
		Description: "Compute inter-set recovery readiness, recommended rest seconds, and coaching advice (optionally with live heart rate).",
		InputSchema: json.RawMessage(`{
			"type": "object",
			"properties": {
				"current_hr_bpm": {"type": "integer", "minimum": 0}
			}
		}`),
		handler: r.handleGetRecoveryAdvice,
	})

	r.register(ToolSpec{
		Name:        "export_session_report",
		Description: "Export a structured and optional Markdown session report with last-week cross-period comparison.",
		InputSchema: json.RawMessage(`{
			"type": "object",
			"properties": {
				"session_id": {"type": "string"},
				"include_markdown": {"type": "boolean"}
			}
		}`),
		handler: r.handleExportSessionReport,
	})

	r.register(ToolSpec{
		Name:        "query_history",
		Description: "Query historical training sets filtered by exercise, custom exercise name, and UTC Unix timestamps.",
		InputSchema: json.RawMessage(`{
			"type": "object",
			"properties": {
				"exercise": {"type": "string", "enum": ["squat", "bench_press", "deadlift", "overhead_press", "custom"]},
				"custom_exercise_name": {"type": "string"},
				"since_unix_sec": {"type": "integer", "minimum": 0},
				"until_unix_sec": {"type": "integer", "minimum": 0},
				"limit": {"type": "integer", "minimum": 1, "maximum": 200}
			}
		}`),
		handler: r.handleQueryHistory,
	})
}

type configPatchArgs struct {
	Exercise                 *string  `json:"exercise"`
	CustomExerciseName       *string  `json:"custom_exercise_name"`
	LoadKg                   *float64 `json:"load_kg"`
	PlateDiameterM           *float64 `json:"plate_diameter_m"`
	TargetMinVelocityMPS     *float64 `json:"target_min_velocity_mps"`
	TargetMaxVelocityMPS     *float64 `json:"target_max_velocity_mps"`
	VelocityLossThresholdPct *float64 `json:"velocity_loss_threshold_pct"`
	EnableROM                *bool    `json:"enable_rom"`
}

func toModelConfigPatch(patch configPatchArgs) model.TrainingSetConfigPatch {
	var out model.TrainingSetConfigPatch
	if patch.Exercise != nil {
		ex := model.ExerciseType(strings.TrimSpace(*patch.Exercise))
		out.Exercise = &ex
	}
	if patch.CustomExerciseName != nil {
		v := strings.TrimSpace(*patch.CustomExerciseName)
		out.CustomExerciseName = &v
	}
	out.LoadKg = patch.LoadKg
	out.PlateDiameterM = patch.PlateDiameterM
	out.TargetMinVelocityMPS = patch.TargetMinVelocityMPS
	out.TargetMaxVelocityMPS = patch.TargetMaxVelocityMPS
	out.VelocityLossThresholdPct = patch.VelocityLossThresholdPct
	out.EnableROM = patch.EnableROM
	return out
}

func decodeStrictJSON(raw json.RawMessage, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidArguments, err)
	}
	var trailing any
	if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
		return fmt.Errorf("%w: unexpected trailing JSON data", ErrInvalidArguments)
	}
	return nil
}

func (r *Registry) handleSetConfig(_ context.Context, rawArgs json.RawMessage) (any, error) {
	var args configPatchArgs
	if err := decodeStrictJSON(rawArgs, &args); err != nil {
		return nil, err
	}
	updated, err := r.mgr.PatchConfig(toModelConfigPatch(args))
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidArguments, err)
	}
	return map[string]any{
		"config": updated,
	}, nil
}

func (r *Registry) handleStartSet(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	var args struct {
		SessionID string           `json:"session_id"`
		Config    *configPatchArgs `json:"config"`
	}
	if err := decodeStrictJSON(rawArgs, &args); err != nil {
		return nil, err
	}
	var patchPtr *model.TrainingSetConfigPatch
	if args.Config != nil {
		p := toModelConfigPatch(*args.Config)
		patchPtr = &p
	}
	sessionID, setIdx, startedAtNS, err := r.mgr.StartSetWithPatch(ctx, strings.TrimSpace(args.SessionID), patchPtr)
	if err != nil {
		if errors.Is(err, session.ErrInvalidSessionID) {
			return nil, fmt.Errorf("%w: %v", ErrInvalidArguments, err)
		}
		return nil, err
	}
	r.publishLive()
	return map[string]any{
		"session_id":    sessionID,
		"set_index":     setIdx,
		"started_at_ns": startedAtNS,
	}, nil
}

type setTargetArgs struct {
	SessionID        string `json:"session_id"`
	ExpectedSetIndex *int32 `json:"expected_set_index"`
}

func (r *Registry) handleStopSet(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	var args setTargetArgs
	if err := decodeStrictJSON(rawArgs, &args); err != nil {
		return nil, err
	}
	summary, err := r.mgr.StopSetForTarget(ctx, args.SessionID, args.ExpectedSetIndex)
	if err != nil {
		return nil, err
	}
	r.publishLive()
	return map[string]any{
		"summary": summary,
	}, nil
}

func (r *Registry) handleEndSession(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	var args setTargetArgs
	if err := decodeStrictJSON(rawArgs, &args); err != nil {
		return nil, err
	}
	report, err := r.mgr.EndSessionForTarget(ctx, args.SessionID, args.ExpectedSetIndex)
	if err != nil {
		return nil, err
	}
	r.publishLive()
	return map[string]any{
		"report": report,
	}, nil
}

func (r *Registry) handleGetLiveStatus(_ context.Context, rawArgs json.RawMessage) (any, error) {
	var args struct {
		SessionID string `json:"session_id"`
	}
	if err := decodeStrictJSON(rawArgs, &args); err != nil {
		return nil, err
	}
	live, err := r.mgr.LiveStatusForSession(strings.TrimSpace(args.SessionID))
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"telemetry": live,
	}, nil
}

func (r *Registry) handleGetRecoveryAdvice(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	var args struct {
		CurrentHRBPM int `json:"current_hr_bpm"`
	}
	if err := decodeStrictJSON(rawArgs, &args); err != nil {
		return nil, err
	}
	if args.CurrentHRBPM < 0 {
		return nil, fmt.Errorf("%w: current_hr_bpm must be >= 0", ErrInvalidArguments)
	}
	advice, err := r.mgr.GetRecoveryAdvice(ctx, args.CurrentHRBPM)
	if err != nil {
		return nil, err
	}
	return advice, nil
}

func (r *Registry) handleExportSessionReport(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	var args struct {
		SessionID       string `json:"session_id"`
		IncludeMarkdown *bool  `json:"include_markdown"`
	}
	if err := decodeStrictJSON(rawArgs, &args); err != nil {
		return nil, err
	}
	includeMD := true
	if args.IncludeMarkdown != nil {
		includeMD = *args.IncludeMarkdown
	}
	sessID := strings.TrimSpace(args.SessionID)
	if sessID == "current" {
		sessID = ""
	}
	report, err := r.mgr.ExportSessionReport(ctx, sessID, includeMD)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"report": report,
	}, nil
}

func (r *Registry) handleQueryHistory(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	var args struct {
		Exercise           string `json:"exercise"`
		CustomExerciseName string `json:"custom_exercise_name"`
		SinceUnixSec       int64  `json:"since_unix_sec"`
		UntilUnixSec       int64  `json:"until_unix_sec"`
		Limit              int    `json:"limit"`
	}
	if err := decodeStrictJSON(rawArgs, &args); err != nil {
		return nil, err
	}
	if args.SinceUnixSec < 0 || args.UntilUnixSec < 0 || args.Limit < 0 {
		return nil, fmt.Errorf("%w: timestamps and limit must be >= 0", ErrInvalidArguments)
	}
	if args.UntilUnixSec > 0 && args.SinceUnixSec > args.UntilUnixSec {
		return nil, fmt.Errorf("%w: since_unix_sec exceeds until_unix_sec", ErrInvalidArguments)
	}
	ex := model.ExerciseType(strings.TrimSpace(args.Exercise))
	if ex != "" {
		switch ex {
		case model.ExerciseSquat, model.ExerciseBenchPress, model.ExerciseDeadlift, model.ExerciseOverheadPress, model.ExerciseCustom:
		default:
			return nil, fmt.Errorf("%w: unsupported exercise %q", ErrInvalidArguments, ex)
		}
	}
	limit := args.Limit
	if limit == 0 {
		limit = defaultHarnessHistoryLimit
	}
	if limit > maxHarnessHistoryLimit {
		limit = maxHarnessHistoryLimit
	}
	sets, err := r.mgr.QueryHistory(ctx, storage.HistoryFilter{
		Exercise:           ex,
		CustomExerciseName: strings.TrimSpace(args.CustomExerciseName),
		SinceUnixSec:       args.SinceUnixSec,
		UntilUnixSec:       args.UntilUnixSec,
		Limit:              limit,
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"sets":  sets,
		"count": len(sets),
	}, nil
}
