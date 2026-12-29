package coach

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/audio"
	"github.com/ekreke/mini-vbt/internal/harness"
	"github.com/ekreke/mini-vbt/internal/health"
	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
)

const (
	defaultMaxToolSteps     = 4
	maxHistoryMessages      = 12
	maxHistorySessions      = 8
	maxReviewKeyframes      = 2
	maxChatAttachedFrames   = 2
	defaultChatMaxTokens    = 512
	defaultReviewMaxTokens  = 320
	maxSpeechReplyRunes     = 140
	defaultHistorySessionID = "default"
)

var (
	reDeltaLoad    = regexp.MustCompile(`(?i)(?:加|增|加重|增加|提高|\+)\s*(\d+(?:\.\d+)?)\s*(?:kg|公斤|千克)?|(?:减|降|减重|减少|降低|-)\s*(\d+(?:\.\d+)?)\s*(?:kg|公斤|千克)?`)
	reAbsoluteLoad = regexp.MustCompile(`(?i)(?:(?:调到|调至|设为|改成|改为|重量|负荷|配重|load)\s*(?:为|到|成)?\s*(\d+(?:\.\d+)?)\s*(?:kg|公斤|千克)?|(\d+(?:\.\d+)?)\s*(?:kg|公斤|千克))`)
)

// AgentDeps bundles configuration and collaborators for constructing a CoachAgent.
type AgentDeps struct {
	Config         model.AgentConfig
	AudioConfig    model.AudioConfig
	LLM            llm.Provider
	Registry       *harness.Registry
	SessionManager *session.Manager
	Keyframes      *KeyframeStore
	Bus            *EventBus
	Audio          *audio.Dispatcher
	Health         *health.Service
}

type chatHistoryBucket struct {
	messages []llm.Message
}

// CoachAgent orchestrates multimodal REST coaching chat (with bounded tool-calling),
// deterministic + vision-augmented set reviews, load prescriptions, and realtime prompts.
type CoachAgent struct {
	cfg       model.AgentConfig
	audioCfg  model.AudioConfig
	llmProv   llm.Provider
	registry  *harness.Registry
	mgr       *session.Manager
	keyframes *KeyframeStore
	bus       *EventBus
	audioDisp *audio.Dispatcher
	healthSvc *health.Service

	historyMu    sync.Mutex
	histories    map[string]*chatHistoryBucket
	sessionOrder []string
}

// NewAgent constructs a CoachAgent with sanitized defaults and bounded per-session chat memory.
func NewAgent(deps AgentDeps) *CoachAgent {
	cfg := deps.Config
	if cfg.MaxToolSteps <= 0 {
		cfg.MaxToolSteps = defaultMaxToolSteps
	}
	return &CoachAgent{
		cfg:       cfg,
		audioCfg:  deps.AudioConfig,
		llmProv:   deps.LLM,
		registry:  deps.Registry,
		mgr:       deps.SessionManager,
		keyframes: deps.Keyframes,
		bus:       deps.Bus,
		audioDisp: deps.Audio,
		healthSvc: deps.Health,
		histories: make(map[string]*chatHistoryBucket, maxHistorySessions),
	}
}

// ReadinessContextFromHealth converts a Google Health ReadinessSnapshot into a lightweight ReadinessContext.
func ReadinessContextFromHealth(snap *health.ReadinessSnapshot) *ReadinessContext {
	if snap == nil {
		return nil
	}
	hasMetrics := snap.SyncedAtUnixSec > 0 ||
		snap.LatestHRBPM > 0 ||
		snap.RestingHRBPM > 0 ||
		snap.HRVRMSSDMS > 0 ||
		snap.SleepDurationMin > 0 ||
		(snap.NetworkState == "" && snap.ReadinessScore > 0)
	available := snap.NetworkState != health.NetworkStateOff && hasMetrics

	return &ReadinessContext{
		Available:        available,
		ReadinessScore:   snap.ReadinessScore,
		ReadinessLevel:   snap.ReadinessLevel,
		LatestHRBPM:      snap.LatestHRBPM,
		RestingHRBPM:     snap.RestingHRBPM,
		HRVRMSSDMS:       snap.HRVRMSSDMS,
		SleepDurationMin: snap.SleepDurationMin,
		IsStale:          snap.IsStale,
		Guidance:         strings.TrimSpace(snap.Guidance),
	}
}

// PrescribeCurrent computes an autoregulated LoadPrescription from the current training config,
// latest completed set summary (session report or recent history), and health readiness snapshot.
// When apply is true and SuggestedLoadKg > 0, it patches the pending session configuration.
func (a *CoachAgent) PrescribeCurrent(ctx context.Context, apply bool) (LoadPrescription, error) {
	if a.mgr == nil {
		return LoadPrescription{}, errors.New("coach: session manager is not configured")
	}

	cfg := a.mgr.Config()
	latestSummary, history := a.loadLatestSummaryAndHistory(ctx, cfg, "")
	readiness, _ := a.currentReadiness()

	rx := PrescribeNextSet(cfg, latestSummary, history, readiness)
	if apply && rx.SuggestedLoadKg > 0 {
		nextLoad := rx.SuggestedLoadKg
		if _, err := a.mgr.PatchConfig(model.TrainingSetConfigPatch{
			LoadKg: &nextLoad,
		}); err != nil {
			return rx, fmt.Errorf("coach: apply prescribed load: %w", err)
		}
		rx.Applied = true
	}
	return rx, nil
}

// Chat executes one user coaching turn with optional live/stored keyframe attachment,
// a bounded LLM ToolCall loop, offline/mock fallback, optional TTS synthesis, and EventBus publication.
func (a *CoachAgent) Chat(ctx context.Context, in ChatInput) (ChatResult, error) {
	if err := ctx.Err(); err != nil {
		return ChatResult{}, err
	}
	userText := strings.TrimSpace(in.Message)
	if userText == "" {
		return ChatResult{}, errors.New("coach: message must not be empty")
	}

	sessionKey := a.resolveSessionKey(in.SessionID)
	frames := a.collectChatKeyframes(in)
	kfIDs := extractKeyframeIDs(frames)

	var (
		res    ChatResult
		useLLM = a.llmProv != nil && a.llmProv.Capabilities().Chat && a.llmProv.Name() != "mock"
	)

	if useLLM {
		res = a.runLLMChatLoop(ctx, sessionKey, userText, in, frames, kfIDs)
	} else {
		res = a.fallbackChat(ctx, userText, in, kfIDs, nil)
	}

	if res.KeyframeIDs == nil && len(kfIDs) > 0 {
		res.KeyframeIDs = kfIDs
	}

	// Optionally auto-apply a generated prescription if requested by the caller.
	if in.AutoApplyPrescription && res.Prescription != nil && !res.Prescription.Applied && res.Prescription.SuggestedLoadKg > 0 && a.mgr != nil {
		load := res.Prescription.SuggestedLoadKg
		if _, err := a.mgr.PatchConfig(model.TrainingSetConfigPatch{LoadKg: &load}); err == nil {
			res.Prescription.Applied = true
		}
	}

	if strings.TrimSpace(res.Toast) == "" {
		res.Toast = buildChatToast(res)
	}

	// Persist text-only messages in bounded session memory so multi-turn follow-ups retain context without pinning JPEGs.
	a.appendHistory(sessionKey,
		llm.TextMessage(llm.RoleUser, userText),
		llm.TextMessage(llm.RoleAssistant, res.Reply),
	)

	// Synthesize short voice reply when explicitly requested.
	if a.audioDisp != nil && in.Speak && strings.TrimSpace(res.Reply) != "" {
		cue := a.audioDisp.Speak(ctx, audio.CueRequest{
			Text:     shortenForSpeech(res.Reply, maxSpeechReplyRunes),
			Priority: audio.PriorityNormal,
		})
		res.AudioID = cue.AudioID
	}

	if a.bus != nil {
		pubSessionID := strings.TrimSpace(in.SessionID)
		if pubSessionID == "" && a.mgr != nil {
			pubSessionID = a.mgr.LiveStatus().SessionID
		}
		ev := a.bus.Publish(CoachEvent{
			Kind:          EventCoachReply,
			SessionID:     pubSessionID,
			Text:          res.Reply,
			Toast:         res.Toast,
			AudioID:       res.AudioID,
			KeyframeIDs:   res.KeyframeIDs,
			Prescription:  res.Prescription,
			ExecutedTools: res.ExecutedTools,
			Meta: map[string]any{
				"model":         res.Model,
				"fallback_used": res.FallbackUsed,
			},
		})
		res.Event = &ev
	}

	return res, nil
}

// ReviewSet performs an automated post-set review combining deterministic VBT autoregulation,
// Google Health readiness modulation, optional Vision LLM form critique over captured keyframes,
// LCD toast formatting, optional TTS synthesis, and EventSetReviewed publication.
func (a *CoachAgent) ReviewSet(ctx context.Context, in SetReviewInput) (CoachEvent, error) {
	if err := ctx.Err(); err != nil {
		return CoachEvent{}, err
	}

	cfg := in.Config
	if cfg.Exercise == "" && a.mgr != nil {
		cfg = a.mgr.Config()
	}
	if cfg.Exercise == "" {
		cfg = model.DefaultTrainingSetConfig()
	}

	sessionID := strings.TrimSpace(in.SessionID)
	if sessionID == "" && a.mgr != nil {
		sessionID = a.mgr.LiveStatus().SessionID
	}

	readiness := in.Readiness
	if readiness == nil {
		readiness, _ = a.currentReadiness()
	}

	history := in.History
	if len(history) == 0 && a.mgr != nil {
		_, history = a.loadLatestSummaryAndHistory(ctx, cfg, sessionID)
	}

	rx := PrescribeNextSet(cfg, in.Summary, history, readiness)

	frames := a.collectReviewKeyframes(sessionID, in.Summary.SetIndex, in.KeyframeIDs)
	kfIDs := extractKeyframeIDs(frames)

	reviewText := ""
	usedVision := false
	fallbackUsed := false
	modelName := ""

	canUseVision := a.llmProv != nil &&
		a.llmProv.Capabilities().Vision &&
		a.llmProv.Name() != "mock" &&
		len(frames) > 0

	if canUseVision {
		visionReq := a.buildVisionReviewRequest(cfg, in.Summary, in.LatestROM, rx, readiness, frames)
		resp, err := a.llmProv.Chat(ctx, visionReq)
		if err == nil && strings.TrimSpace(resp.Content) != "" {
			reviewText = strings.TrimSpace(resp.Content)
			usedVision = true
			modelName = resp.Model
		} else {
			fallbackUsed = true
		}
	}

	if reviewText == "" {
		reviewText = buildRuleBasedSetReview(cfg, in.Summary, in.LatestROM, rx, readiness)
		if !usedVision {
			fallbackUsed = true
		}
	}

	vlThreshold := cfg.VelocityLossThresholdPct
	if vlThreshold <= 0 {
		vlThreshold = model.DefaultTrainingSetConfig().VelocityLossThresholdPct
	}
	urgent := in.Summary.EffectiveReps > 0 && (in.Summary.VelocityLossPct >= vlThreshold || !in.Summary.VLTargetMet)
	toast := buildSetReviewToast(cfg, in.Summary, rx, urgent)

	audioID := ""
	if a.audioDisp != nil && (in.Speak || a.audioCfg.SpeakSetReview) {
		prio := audio.PriorityNormal
		if urgent {
			prio = audio.PriorityUrgent
		}
		cue := a.audioDisp.Speak(ctx, audio.CueRequest{
			Text:     shortenForSpeech(reviewText, maxSpeechReplyRunes),
			Priority: prio,
		})
		audioID = cue.AudioID
	}

	ev := CoachEvent{
		Kind:         EventSetReviewed,
		SessionID:    sessionID,
		SetIndex:     in.Summary.SetIndex,
		Text:         reviewText,
		Toast:        toast,
		Urgent:       urgent,
		AudioID:      audioID,
		KeyframeIDs:  kfIDs,
		Prescription: &rx,
		Meta: map[string]any{
			"used_vision":   usedVision,
			"fallback_used": fallbackUsed,
			"model":         modelName,
		},
	}

	if a.bus != nil {
		ev = a.bus.Publish(ev)
	}
	return ev, nil
}

// BuildRealtimeSystemPrompt constructs a concise Chinese system prompt for MiniCPM-o-5.5
// full-duplex sessions incorporating persona, training config, live telemetry, and health readiness.
func (a *CoachAgent) BuildRealtimeSystemPrompt() string {
	var b strings.Builder
	persona := strings.TrimSpace(a.cfg.CoachPersona)
	if persona != "" {
		b.WriteString(persona)
		b.WriteString("\n")
	} else {
		b.WriteString("你是 Mini-VBT 实时语音与视觉力量教练，专业、干练、口语化，专注基于速度的力量训练（VBT）与动作安全。")
		b.WriteString("\n")
	}
	b.WriteString("回复规范：每次用 1-2 句简短中文直接回答，适合语音实时播报；优先关注速度衰减（VL%）与动作安全；用户要求改配重、开组、停组或查状态时直接调用工具。\n")
	a.writeContextSnapshot(&b)
	return strings.TrimSpace(b.String())
}

func (a *CoachAgent) buildChatSystemPrompt() string {
	var b strings.Builder
	persona := strings.TrimSpace(a.cfg.CoachPersona)
	if persona != "" {
		b.WriteString(persona)
		b.WriteString("\n")
	} else {
		b.WriteString("你是 Mini-VBT 专业力量与速度训练（VBT）AI 教练。")
		b.WriteString("\n")
	}
	b.WriteString("请使用简洁、专业的中文回答（通常 2-4 句），紧密结合实时速度、速度衰减（VL%）、关节活动度（ROM）和生理恢复数据。")
	b.WriteString("当用户请求查询状态、调整负荷/动作、开组、停组、结束训练或查看历史/恢复建议时，优先调用可用工具完成操作再汇报结果。\n")
	a.writeContextSnapshot(&b)
	return strings.TrimSpace(b.String())
}

func (a *CoachAgent) writeContextSnapshot(b *strings.Builder) {
	if a.mgr != nil {
		cfg := a.mgr.Config()
		live := a.mgr.LiveStatus()
		b.WriteString(fmt.Sprintf(
			"当前训练配置：动作=%s，负荷=%.1fkg，目标速度=%.2f-%.2fm/s，速度衰减阈值=%.0f%%，ROM=%t。\n",
			formatExerciseLabel(cfg.Exercise, cfg.CustomExerciseName),
			cfg.LoadKg,
			cfg.TargetMinVelocityMPS,
			cfg.TargetMaxVelocityMPS,
			cfg.VelocityLossThresholdPct,
			cfg.EnableROM,
		))
		b.WriteString(fmt.Sprintf(
			"实时遥测：session=%s，组次=%d，进行中=%t，阶段=%s，完成次数=%d，瞬时速度=%.2fm/s，最新均速=%.2fm/s，速度衰减=%.1f%%，建议停组=%t。\n",
			emptyFallback(live.SessionID, "idle"),
			live.SetIndex,
			live.SetActive,
			emptyFallback(string(live.Phase), string(model.PhaseIdle)),
			live.CompletedReps,
			live.InstantVelocityMPS,
			live.LatestMeanVelocityMPS,
			live.VelocityLossPct,
			live.StopRecommended,
		))
		if live.LatestROM != nil {
			b.WriteString(fmt.Sprintf("实时 ROM：%s。\n", formatROMSummary(live.LatestROM)))
		}
	}

	readiness, status := a.currentReadiness()
	if status != nil {
		b.WriteString(fmt.Sprintf(
			"Google Health 状态：provider=%s，网络=%s，待补传训练数=%d",
			status.Provider,
			status.NetworkState,
			status.PendingOutboxCount,
		))
		if readiness != nil && readiness.Available {
			b.WriteString(fmt.Sprintf(
				"，就绪度=%d/100(%s)",
				readiness.ReadinessScore,
				readiness.ReadinessLevel,
			))
			if readiness.LatestHRBPM > 0 {
				b.WriteString(fmt.Sprintf("，心率=%dbpm", readiness.LatestHRBPM))
			}
			if readiness.RestingHRBPM > 0 {
				b.WriteString(fmt.Sprintf("，静息心率=%dbpm", readiness.RestingHRBPM))
			}
			if readiness.HRVRMSSDMS > 0 {
				b.WriteString(fmt.Sprintf("，HRV=%.1fms", readiness.HRVRMSSDMS))
			}
			if readiness.SleepDurationMin > 0 {
				b.WriteString(fmt.Sprintf("，睡眠=%d分钟", readiness.SleepDurationMin))
			}
			if readiness.IsStale {
				b.WriteString("（数据偏旧/离线缓存）")
			}
			if readiness.Guidance != "" {
				b.WriteString("；建议：" + readiness.Guidance)
			}
		} else {
			b.WriteString("，暂无已同步生理恢复数据")
		}
		b.WriteString("。\n")
	}
}

func (a *CoachAgent) runLLMChatLoop(
	ctx context.Context,
	sessionKey string,
	userText string,
	in ChatInput,
	frames []KeyframeRecord,
	kfIDs []string,
) ChatResult {
	prior := a.getHistory(sessionKey)
	messages := make([]llm.Message, 0, len(prior)+2+a.cfg.MaxToolSteps*2)
	messages = append(messages, llm.TextMessage(llm.RoleSystem, a.buildChatSystemPrompt()))
	messages = append(messages, prior...)

	userParts := make([]llm.ContentPart, 0, 1+len(frames))
	userParts = append(userParts, llm.TextPart(userText))
	if a.llmProv.Capabilities().Vision {
		for _, kf := range frames {
			if len(kf.JPEG) > 0 {
				userParts = append(userParts, llm.JPEGImagePart(kf.JPEG))
			}
		}
	}
	messages = append(messages, llm.Message{
		Role:    llm.RoleUser,
		Content: userParts,
	})

	var tools []llm.ToolDefinition
	if a.registry != nil && a.llmProv.Capabilities().ToolCall {
		tools = a.registry.LLMToolDefinitions()
	}

	maxSteps := a.cfg.MaxToolSteps
	if maxSteps <= 0 {
		maxSteps = defaultMaxToolSteps
	}

	var (
		traces    []ToolExecutionTrace
		finalText string
		modelName string
	)

	for step := 0; step <= maxSteps; step++ {
		reqTools := tools
		if step == maxSteps {
			// Force a final natural-language answer once the tool-step budget is exhausted.
			reqTools = nil
		}

		resp, err := a.llmProv.Chat(ctx, llm.ChatRequest{
			Messages:  messages,
			Tools:     reqTools,
			MaxTokens: defaultChatMaxTokens,
		})
		if err != nil {
			fb := a.fallbackChat(ctx, userText, in, kfIDs, err)
			if len(traces) > 0 {
				fb.ExecutedTools = append(traces, fb.ExecutedTools...)
			}
			return fb
		}

		if resp.Model != "" {
			modelName = resp.Model
		}

		if len(resp.ToolCalls) == 0 || step == maxSteps || a.registry == nil {
			finalText = strings.TrimSpace(resp.Content)
			break
		}

		assistantMsg := llm.Message{
			Role:      llm.RoleAssistant,
			ToolCalls: resp.ToolCalls,
		}
		if strings.TrimSpace(resp.Content) != "" {
			assistantMsg.Content = []llm.ContentPart{llm.TextPart(resp.Content)}
		}
		messages = append(messages, assistantMsg)

		for _, tc := range resp.ToolCalls {
			trace, toolOutputJSON := a.invokeToolWithTrace(ctx, tc.Name, tc.ArgumentsJSON)
			traces = append(traces, trace)
			messages = append(messages, llm.Message{
				Role:       llm.RoleTool,
				ToolCallID: tc.ID,
				Content:    []llm.ContentPart{llm.TextPart(toolOutputJSON)},
			})
		}
	}

	if finalText == "" {
		if len(traces) > 0 {
			finalText = summarizeExecutedTools(traces)
		} else {
			finalText = "已收到你的训练指令，请问还需要调整配重或查看当前速度数据吗？"
		}
	}

	return ChatResult{
		Reply:         finalText,
		KeyframeIDs:   kfIDs,
		ExecutedTools: traces,
		Model:         modelName,
		FallbackUsed:  false,
	}
}

func (a *CoachAgent) invokeToolWithTrace(ctx context.Context, name string, argsJSON string) (ToolExecutionTrace, string) {
	trimmedArgs := strings.TrimSpace(argsJSON)
	if trimmedArgs == "" {
		trimmedArgs = "{}"
	}
	start := time.Now()
	trace := ToolExecutionTrace{
		Name:          name,
		ArgumentsJSON: trimmedArgs,
	}

	if a.registry == nil {
		trace.Error = "tool registry is not configured"
		trace.DurationMS = time.Since(start).Milliseconds()
		errPayload, _ := json.Marshal(map[string]string{"error": trace.Error})
		return trace, string(errPayload)
	}

	result, err := a.registry.Invoke(ctx, name, json.RawMessage(trimmedArgs))
	trace.DurationMS = time.Since(start).Milliseconds()
	if err != nil {
		trace.Error = err.Error()
		errPayload, _ := json.Marshal(map[string]string{"error": err.Error()})
		return trace, string(errPayload)
	}

	encoded, marshalErr := json.Marshal(result)
	if marshalErr != nil {
		trace.Error = marshalErr.Error()
		errPayload, _ := json.Marshal(map[string]string{"error": marshalErr.Error()})
		return trace, string(errPayload)
	}
	trace.ResultJSON = string(encoded)
	return trace, trace.ResultJSON
}

// fallbackChat handles practical coaching intents offline or when the remote LLM is mock/unavailable,
// invoking real harness tools so traces and training controls still work deterministically.
func (a *CoachAgent) fallbackChat(
	ctx context.Context,
	userText string,
	in ChatInput,
	kfIDs []string,
	llmErr error,
) ChatResult {
	res := ChatResult{
		KeyframeIDs:  kfIDs,
		Model:        "offline-fallback",
		FallbackUsed: true,
	}
	if a.llmProv != nil && a.llmProv.Name() == "mock" && llmErr == nil {
		res.Model = "mock"
	}

	lower := strings.ToLower(userText)

	// 1. Check explicit Google Health sync intent.
	if containsAny(lower, "同步", "sync") && containsAny(lower, "health", "google", "健康", "心率", "睡眠", "hrv") {
		if a.healthSvc != nil {
			snap := a.healthSvc.SyncReadiness(ctx, true)
			outbox := a.healthSvc.RetryOutbox(ctx, true)
			syncedOutbox := 0
			for _, item := range outbox {
				if item.Synced {
					syncedOutbox++
				}
			}
			res.Reply = fmt.Sprintf(
				"已完成 Google Health 同步（网络状态：%s）：就绪度 %d/100（%s），心率 %d bpm，静息心率 %d bpm，HRV %.1f ms，睡眠 %d 分钟；本次补传训练记录 %d 条。",
				snap.NetworkState, snap.ReadinessScore, snap.ReadinessLevel,
				snap.LatestHRBPM, snap.RestingHRBPM, snap.HRVRMSSDMS, snap.SleepDurationMin, syncedOutbox,
			)
			res.Toast = fmt.Sprintf("HEALTH %d/100 SYNCED", snap.ReadinessScore)
			return res
		}
		res.Reply = "当前未启用 Google Health 服务，无法执行健康数据同步。"
		res.Toast = "HEALTH OFF"
		return res
	}

	// 2. Check end-session / stop-set control intents.
	if containsAny(lower, "结束训练", "结束本次训练", "end session", "end_session") {
		if a.registry != nil {
			tr, _ := a.invokeToolWithTrace(ctx, "end_session", `{}`)
			res.ExecutedTools = append(res.ExecutedTools, tr)
			if tr.Error != "" {
				res.Reply = fmt.Sprintf("未能结束训练会话：%s。", tr.Error)
				res.Toast = "END SESSION ERR"
				return res
			}
			res.Reply = "已结束本次训练会话并生成训练报告。"
			res.Toast = "SESSION ENDED"
			return res
		}
	}

	if containsAny(lower, "停组", "停止本组", "结束本组", "停止当前组", "stop set", "stop_set") {
		if a.registry != nil {
			tr, _ := a.invokeToolWithTrace(ctx, "stop_set", `{}`)
			res.ExecutedTools = append(res.ExecutedTools, tr)
			if tr.Error != "" {
				res.Reply = fmt.Sprintf("未能停止当前训练组：%s。", tr.Error)
				res.Toast = "STOP SET ERR"
				return res
			}
			res.Reply = "已停止并保存当前训练组，可以查看本组速度汇总与下一组建议。"
			res.Toast = "SET STOPPED"
			return res
		}
	}

	// 3. Check config adjustment (load/exercise) and optional start_set intent.
	patch, hasPatch := a.parseConfigIntent(userText)
	wantStart := containsAny(lower, "开组", "开始新组", "开始下一组", "开始这一组", "开始训练", "start set", "start_set")
	if hasPatch || wantStart {
		var replyParts []string
		if hasPatch && a.registry != nil {
			argsBytes, _ := json.Marshal(patch)
			tr, _ := a.invokeToolWithTrace(ctx, "set_config", string(argsBytes))
			res.ExecutedTools = append(res.ExecutedTools, tr)
			if tr.Error != "" {
				replyParts = append(replyParts, fmt.Sprintf("配置更新失败：%s", tr.Error))
			} else if a.mgr != nil {
				cur := a.mgr.Config()
				replyParts = append(replyParts, fmt.Sprintf(
					"已将训练配置更新为 %s %.1f kg",
					formatExerciseLabel(cur.Exercise, cur.CustomExerciseName),
					cur.LoadKg,
				))
				res.Toast = fmt.Sprintf("CFG %skg", formatCompactKg(cur.LoadKg))
			}
		}
		if wantStart && a.registry != nil {
			tr, _ := a.invokeToolWithTrace(ctx, "start_set", `{}`)
			res.ExecutedTools = append(res.ExecutedTools, tr)
			if tr.Error != "" {
				replyParts = append(replyParts, fmt.Sprintf("开组失败：%s", tr.Error))
			} else if a.mgr != nil {
				live := a.mgr.LiveStatus()
				replyParts = append(replyParts, fmt.Sprintf("已开启第 %d 组，请做好准备并全力向心发力", live.SetIndex))
				res.Toast = fmt.Sprintf("SET#%d STARTED", live.SetIndex)
			}
		}
		if len(replyParts) > 0 {
			res.Reply = strings.Join(replyParts, "；") + "。"
			return res
		}
	}

	// 4. Check next-set load prescription intent.
	if containsAny(lower, "下一组", "配重", "处方", "加重", "减重", "重量建议", "prescribe", "next set") {
		if a.mgr != nil {
			rx, err := a.PrescribeCurrent(ctx, in.AutoApplyPrescription)
			if err == nil {
				res.Prescription = &rx
				appliedNote := ""
				if rx.Applied {
					appliedNote = "（已自动应用至下一组配置）"
				}
				res.Reply = fmt.Sprintf(
					"下一组建议负荷 %.1f kg（变化 %+.1f kg），建议组间休息 %d 秒%s。依据：%s",
					rx.SuggestedLoadKg, rx.DeltaLoadKg, rx.SuggestedRestSec, appliedNote, rx.Rationale,
				)
				res.Toast = fmt.Sprintf("NEXT %skg %ds", formatCompactKg(rx.SuggestedLoadKg), rx.SuggestedRestSec)
				return res
			}
		}
	}

	// 5. Check readiness / recovery / sleep / HR intent.
	if containsAny(lower, "恢复", "就绪", "睡眠", "心率", "hrv", "readiness", "recovery", "sleep", "heart rate") {
		var parts []string
		readiness, status := a.currentReadiness()
		hrArg := 0
		if readiness != nil && readiness.LatestHRBPM > 0 {
			hrArg = readiness.LatestHRBPM
		}
		if a.registry != nil {
			argsJSON := "{}"
			if hrArg > 0 {
				argsJSON = fmt.Sprintf(`{"current_hr_bpm":%d}`, hrArg)
			}
			tr, _ := a.invokeToolWithTrace(ctx, "get_recovery_advice", argsJSON)
			res.ExecutedTools = append(res.ExecutedTools, tr)
			if tr.Error == "" && tr.ResultJSON != "" {
				var adv model.RecoveryAdvice
				if json.Unmarshal([]byte(tr.ResultJSON), &adv) == nil && adv.AdviceText != "" {
					parts = append(parts, fmt.Sprintf("组间恢复建议休息 %d 秒：%s", adv.RecommendedRestSeconds, adv.AdviceText))
				}
			}
		}
		if readiness != nil && readiness.Available {
			staleTag := ""
			if readiness.IsStale {
				staleTag = "（缓存偏旧）"
			}
			parts = append(parts, fmt.Sprintf(
				"生理就绪度 %d/100（%s）%s，心率 %d bpm，静息心率 %d bpm，HRV %.1f ms，睡眠 %d 分钟",
				readiness.ReadinessScore, readiness.ReadinessLevel, staleTag,
				readiness.LatestHRBPM, readiness.RestingHRBPM, readiness.HRVRMSSDMS, readiness.SleepDurationMin,
			))
			res.Toast = fmt.Sprintf("READY %d/100", readiness.ReadinessScore)
		} else if status != nil {
			parts = append(parts, fmt.Sprintf("当前 Google Health 状态为 %s，暂无最新生理数据", status.NetworkState))
		}
		if len(parts) > 0 {
			res.Reply = strings.Join(parts, "；") + "。"
			return res
		}
	}

	// 6. Check history or report queries.
	if containsAny(lower, "历史", "记录", "history") && a.registry != nil {
		tr, _ := a.invokeToolWithTrace(ctx, "query_history", `{"limit":5}`)
		res.ExecutedTools = append(res.ExecutedTools, tr)
		if tr.Error == "" {
			var histResp struct {
				Count int                `json:"count"`
				Sets  []model.SetSummary `json:"sets"`
			}
			if json.Unmarshal([]byte(tr.ResultJSON), &histResp) == nil {
				if histResp.Count == 0 {
					res.Reply = "目前暂无历史训练组记录，开始训练后会自动保存每组速度数据。"
				} else {
					latest := histResp.Sets[0]
					res.Reply = fmt.Sprintf(
						"共查询到最近 %d 组历史记录，最近一组为 %s %.1f kg，完成 %d 次，均速 %.2f m/s，速度衰减 %.1f%%。",
						histResp.Count,
						formatExerciseLabel(latest.Exercise, latest.CustomExerciseName),
						latest.LoadKg, latest.EffectiveReps, latest.MeanVelocityMPS, latest.VelocityLossPct,
					)
				}
				res.Toast = fmt.Sprintf("HIST %d SETS", histResp.Count)
				return res
			}
		}
	}

	// 7. Default: query live telemetry via harness tool and return a concise coaching summary.
	if a.registry != nil {
		tr, _ := a.invokeToolWithTrace(ctx, "get_live_status", `{}`)
		res.ExecutedTools = append(res.ExecutedTools, tr)
		if tr.Error == "" {
			var statusResp struct {
				Telemetry model.LiveTelemetry `json:"telemetry"`
			}
			if json.Unmarshal([]byte(tr.ResultJSON), &statusResp) == nil {
				tel := statusResp.Telemetry
				var summary strings.Builder
				if tel.SetActive {
					summary.WriteString(fmt.Sprintf(
						"当前第 %d 组进行中，已完成 %d 次，瞬时速度 %.2f m/s，最新均速 %.2f m/s，速度衰减 %.1f%%。",
						tel.SetIndex, tel.CompletedReps, tel.InstantVelocityMPS, tel.LatestMeanVelocityMPS, tel.VelocityLossPct,
					))
					res.Toast = fmt.Sprintf("SET#%d %.2fm/s", tel.SetIndex, tel.LatestMeanVelocityMPS)
				} else {
					cfgText := ""
					if a.mgr != nil {
						cfg := a.mgr.Config()
						cfgText = fmt.Sprintf("当前待命配置为 %s %.1f kg（目标 %.2f-%.2f m/s）。",
							formatExerciseLabel(cfg.Exercise, cfg.CustomExerciseName),
							cfg.LoadKg, cfg.TargetMinVelocityMPS, cfg.TargetMaxVelocityMPS,
						)
					}
					summary.WriteString("当前未在记录训练组。" + cfgText)
					res.Toast = "COACH READY"
				}
				if len(kfIDs) > 0 {
					summary.WriteString(" 已附带当前画面快照（离线/Mock 模式暂不执行云端视觉分析）。")
				}
				res.Reply = summary.String()
				return res
			}
		}
	}

	res.Reply = "当前处于离线/本地教练模式，我可以帮你查询实时速度、调整配重、开组/停组或给出下一组负荷建议。"
	res.Toast = "COACH OFFLINE"
	return res
}

func (a *CoachAgent) parseConfigIntent(text string) (map[string]any, bool) {
	lower := strings.ToLower(text)
	patch := make(map[string]any)

	switch {
	case containsAny(lower, "深蹲", "squat"):
		patch["exercise"] = string(model.ExerciseSquat)
	case containsAny(lower, "卧推", "bench"):
		patch["exercise"] = string(model.ExerciseBenchPress)
	case containsAny(lower, "硬拉", "deadlift"):
		patch["exercise"] = string(model.ExerciseDeadlift)
	case containsAny(lower, "推举", "肩推", "overhead", "ohp"):
		patch["exercise"] = string(model.ExerciseOverheadPress)
	}

	currentLoad := 60.0
	if a.mgr != nil {
		currentLoad = a.mgr.Config().LoadKg
	}

	if m := reDeltaLoad.FindStringSubmatch(text); len(m) == 3 {
		if m[1] != "" {
			if delta, err := strconv.ParseFloat(m[1], 64); err == nil && delta > 0 {
				patch["load_kg"] = round2(currentLoad + delta)
			}
		} else if m[2] != "" {
			if delta, err := strconv.ParseFloat(m[2], 64); err == nil && delta > 0 {
				next := currentLoad - delta
				if currentLoad >= standardBarbellFloorKg && next < standardBarbellFloorKg {
					next = standardBarbellFloorKg
				} else if next < 0 {
					next = 0
				}
				patch["load_kg"] = round2(next)
			}
		}
	} else if m := reAbsoluteLoad.FindStringSubmatch(text); len(m) == 3 {
		raw := m[1]
		if raw == "" {
			raw = m[2]
		}
		if val, err := strconv.ParseFloat(raw, 64); err == nil && val >= 0 {
			patch["load_kg"] = round2(val)
		}
	}

	return patch, len(patch) > 0
}

func (a *CoachAgent) buildVisionReviewRequest(
	cfg model.TrainingSetConfig,
	summary model.SetSummary,
	rom *model.ROMMeasurement,
	rx LoadPrescription,
	readiness *ReadinessContext,
	frames []KeyframeRecord,
) llm.ChatRequest {
	sysPrompt := "你是 Mini-VBT 视觉姿态与速度力量教练。请结合训练关键帧图像、运动学数据、确定性负荷处方和生理恢复状态，用 2-3 句简练中文给出：（1）动作姿态点评；（2）速度与疲劳判断；（3）明确的下一组重量与休息建议。"

	var userInfo strings.Builder
	userInfo.WriteString(fmt.Sprintf(
		"训练动作：%s，第 %d 组，负荷 %.1f kg，有效次数 %d，平均速度 %.2f m/s，峰值速度 %.2f m/s，速度衰减 %.1f%%（目标区间 %.2f-%.2f m/s，VL 阈值 %.0f%%）。\n",
		formatExerciseLabel(summary.Exercise, summary.CustomExerciseName),
		summary.SetIndex, summary.LoadKg, summary.EffectiveReps,
		summary.MeanVelocityMPS, summary.PeakVelocityMPS, summary.VelocityLossPct,
		cfg.TargetMinVelocityMPS, cfg.TargetMaxVelocityMPS, cfg.VelocityLossThresholdPct,
	))
	if rom != nil {
		userInfo.WriteString("姿态 ROM 数据：" + formatROMSummary(rom) + "。\n")
	}
	userInfo.WriteString(fmt.Sprintf(
		"确定性负荷处方：建议下一组 %.1f kg（%+.1f kg），休息 %d 秒。依据：%s\n",
		rx.SuggestedLoadKg, rx.DeltaLoadKg, rx.SuggestedRestSec, rx.Rationale,
	))
	if readiness != nil && readiness.Available {
		userInfo.WriteString(fmt.Sprintf(
			"Google Health 就绪度：%d/100（%s），心率 %d bpm，静息心率 %d bpm，HRV %.1f ms，睡眠 %d 分钟。\n",
			readiness.ReadinessScore, readiness.ReadinessLevel,
			readiness.LatestHRBPM, readiness.RestingHRBPM, readiness.HRVRMSSDMS, readiness.SleepDurationMin,
		))
	}
	userInfo.WriteString("请基于附带的关键帧图像直接输出简洁中文复盘。")

	parts := make([]llm.ContentPart, 0, 1+len(frames))
	parts = append(parts, llm.TextPart(userInfo.String()))
	for _, kf := range frames {
		if len(kf.JPEG) > 0 {
			parts = append(parts, llm.JPEGImagePart(kf.JPEG))
		}
	}

	return llm.ChatRequest{
		Messages: []llm.Message{
			llm.TextMessage(llm.RoleSystem, sysPrompt),
			{
				Role:    llm.RoleUser,
				Content: parts,
			},
		},
		MaxTokens: defaultReviewMaxTokens,
	}
}

func buildRuleBasedSetReview(
	cfg model.TrainingSetConfig,
	summary model.SetSummary,
	rom *model.ROMMeasurement,
	rx LoadPrescription,
	readiness *ReadinessContext,
) string {
	var b strings.Builder
	b.WriteString(fmt.Sprintf(
		"第 %d 组 %s（%.1f kg）完成 %d 次，均速 %.2f m/s，峰速 %.2f m/s，速度衰减 %.1f%%。",
		summary.SetIndex,
		formatExerciseLabel(summary.Exercise, summary.CustomExerciseName),
		summary.LoadKg, summary.EffectiveReps,
		summary.MeanVelocityMPS, summary.PeakVelocityMPS, summary.VelocityLossPct,
	))
	if rom != nil {
		if romSummary := formatROMSummary(rom); romSummary != "" {
			b.WriteString(" " + romSummary + "。")
		}
	}
	b.WriteString(fmt.Sprintf(" 下一组建议 %.1f kg，休息 %d 秒。", rx.SuggestedLoadKg, rx.SuggestedRestSec))
	if readiness != nil && readiness.Available && rx.HealthAdjusted {
		b.WriteString(fmt.Sprintf("（已结合恢复度 %d/100 保守修正）", readiness.ReadinessScore))
	} else if summary.VelocityLossPct >= cfg.VelocityLossThresholdPct && cfg.VelocityLossThresholdPct > 0 {
		b.WriteString(" 注意疲劳已达衰减阈值，请充分恢复后再开下一组。")
	}
	return strings.TrimSpace(b.String())
}

func buildSetReviewToast(cfg model.TrainingSetConfig, summary model.SetSummary, rx LoadPrescription, urgent bool) string {
	if urgent {
		return sanitizeASCIIToast(fmt.Sprintf(
			"VL %.0f%% STOP! REST %ds",
			summary.VelocityLossPct,
			rx.SuggestedRestSec,
		))
	}
	setNum := summary.SetIndex
	if setNum <= 0 {
		setNum = 1
	}
	return sanitizeASCIIToast(fmt.Sprintf(
		"SET#%d %.2fm/s NEXT %skg %ds",
		setNum,
		summary.MeanVelocityMPS,
		formatCompactKg(rx.SuggestedLoadKg),
		rx.SuggestedRestSec,
	))
}

func buildChatToast(res ChatResult) string {
	if res.Prescription != nil && res.Prescription.SuggestedLoadKg > 0 {
		return sanitizeASCIIToast(fmt.Sprintf(
			"NEXT %skg %ds",
			formatCompactKg(res.Prescription.SuggestedLoadKg),
			res.Prescription.SuggestedRestSec,
		))
	}
	if len(res.ExecutedTools) > 0 {
		last := res.ExecutedTools[len(res.ExecutedTools)-1]
		return sanitizeASCIIToast("TOOL " + strings.ToUpper(strings.ReplaceAll(last.Name, "_", " ")))
	}
	return "COACH REPLY"
}

func (a *CoachAgent) loadLatestSummaryAndHistory(
	ctx context.Context,
	cfg model.TrainingSetConfig,
	sessionID string,
) (model.SetSummary, []model.SetSummary) {
	if a.mgr == nil {
		return model.SetSummary{
			Exercise:           cfg.Exercise,
			CustomExerciseName: cfg.CustomExerciseName,
			LoadKg:             cfg.LoadKg,
		}, nil
	}

	if report, err := a.mgr.ExportSessionReport(ctx, sessionID, false); err == nil && report != nil && len(report.Sets) > 0 {
		history := make([]model.SetSummary, len(report.Sets))
		copy(history, report.Sets)
		return history[len(history)-1], history
	}

	hist, err := a.mgr.QueryHistory(ctx, storage.HistoryFilter{
		Exercise:           cfg.Exercise,
		CustomExerciseName: cfg.CustomExerciseName,
		Limit:              8,
	})
	if err == nil && len(hist) > 0 {
		// QueryHistory returns newest-first; reverse into chronological order for fatigue trend analysis.
		latest := hist[0]
		chronological := make([]model.SetSummary, len(hist))
		for i := range hist {
			chronological[len(hist)-1-i] = hist[i]
		}
		return latest, chronological
	}

	live := a.mgr.LiveStatus()
	return model.SetSummary{
		SetIndex:           live.SetIndex,
		Exercise:           cfg.Exercise,
		CustomExerciseName: cfg.CustomExerciseName,
		LoadKg:             cfg.LoadKg,
		EffectiveReps:      live.CompletedReps,
		MeanVelocityMPS:    live.LatestMeanVelocityMPS,
		VelocityLossPct:    live.VelocityLossPct,
	}, nil
}

func (a *CoachAgent) currentReadiness() (*ReadinessContext, *health.SyncStatus) {
	if a.healthSvc == nil {
		return nil, nil
	}
	status := a.healthSvc.Status()
	snap := status.Readiness
	return ReadinessContextFromHealth(&snap), &status
}

func (a *CoachAgent) collectChatKeyframes(in ChatInput) []KeyframeRecord {
	if a.keyframes == nil {
		return nil
	}
	frames := make([]KeyframeRecord, 0, maxChatAttachedFrames)
	seen := make(map[string]struct{}, maxChatAttachedFrames)

	for _, id := range in.KeyframeIDs {
		if len(frames) >= maxChatAttachedFrames {
			break
		}
		id = strings.TrimSpace(id)
		if id == "" {
			continue
		}
		if _, dup := seen[id]; dup {
			continue
		}
		if kf, ok := a.keyframes.Get(id); ok && len(kf.JPEG) > 0 {
			frames = append(frames, kf)
			seen[kf.ID] = struct{}{}
		}
	}

	if in.IncludeLiveFrame && len(frames) < maxChatAttachedFrames {
		if latest, ok := a.keyframes.Latest(); ok && len(latest.JPEG) > 0 {
			if _, dup := seen[latest.ID]; !dup {
				frames = append(frames, latest)
			}
		}
	}
	return frames
}

func (a *CoachAgent) collectReviewKeyframes(sessionID string, setIndex int, explicitIDs []string) []KeyframeRecord {
	if a.keyframes == nil {
		return nil
	}
	if len(explicitIDs) > 0 {
		frames := make([]KeyframeRecord, 0, maxReviewKeyframes)
		seen := make(map[string]struct{}, maxReviewKeyframes)
		for _, id := range explicitIDs {
			if len(frames) >= maxReviewKeyframes {
				break
			}
			id = strings.TrimSpace(id)
			if _, dup := seen[id]; id == "" || dup {
				continue
			}
			if kf, ok := a.keyframes.Get(id); ok && len(kf.JPEG) > 0 {
				frames = append(frames, kf)
				seen[kf.ID] = struct{}{}
			}
		}
		if len(frames) > 0 {
			return frames
		}
	}

	filterSetIndex := setIndex
	if filterSetIndex <= 0 {
		filterSetIndex = -1
	}
	if kfs := a.keyframes.ForSet(sessionID, filterSetIndex, maxReviewKeyframes); len(kfs) > 0 {
		return kfs
	}
	if latest, ok := a.keyframes.Latest(); ok && len(latest.JPEG) > 0 {
		return []KeyframeRecord{latest}
	}
	return nil
}

func (a *CoachAgent) resolveSessionKey(requested string) string {
	if id := strings.TrimSpace(requested); id != "" {
		return id
	}
	if a.mgr != nil {
		if liveID := strings.TrimSpace(a.mgr.LiveStatus().SessionID); liveID != "" {
			return liveID
		}
	}
	return defaultHistorySessionID
}

func (a *CoachAgent) getHistory(sessionKey string) []llm.Message {
	a.historyMu.Lock()
	defer a.historyMu.Unlock()

	bucket, ok := a.histories[sessionKey]
	if !ok || len(bucket.messages) == 0 {
		return nil
	}
	out := make([]llm.Message, len(bucket.messages))
	copy(out, bucket.messages)
	return out
}

func (a *CoachAgent) appendHistory(sessionKey string, msgs ...llm.Message) {
	if len(msgs) == 0 {
		return
	}
	a.historyMu.Lock()
	defer a.historyMu.Unlock()

	bucket, ok := a.histories[sessionKey]
	if !ok {
		if len(a.sessionOrder) >= maxHistorySessions {
			evictKey := a.sessionOrder[0]
			a.sessionOrder = a.sessionOrder[1:]
			delete(a.histories, evictKey)
		}
		bucket = &chatHistoryBucket{}
		a.histories[sessionKey] = bucket
		a.sessionOrder = append(a.sessionOrder, sessionKey)
	} else {
		// Move sessionKey to most-recently-used position.
		for i, k := range a.sessionOrder {
			if k == sessionKey {
				a.sessionOrder = append(append(a.sessionOrder[:i], a.sessionOrder[i+1:]...), sessionKey)
				break
			}
		}
	}

	bucket.messages = append(bucket.messages, msgs...)
	if len(bucket.messages) > maxHistoryMessages {
		excess := len(bucket.messages) - maxHistoryMessages
		trimmed := make([]llm.Message, maxHistoryMessages)
		copy(trimmed, bucket.messages[excess:])
		bucket.messages = trimmed
	}
}

func extractKeyframeIDs(frames []KeyframeRecord) []string {
	if len(frames) == 0 {
		return nil
	}
	ids := make([]string, 0, len(frames))
	for _, kf := range frames {
		if kf.ID != "" {
			ids = append(ids, kf.ID)
		}
	}
	return ids
}

func summarizeExecutedTools(traces []ToolExecutionTrace) string {
	names := make([]string, 0, len(traces))
	for _, tr := range traces {
		if tr.Error != "" {
			names = append(names, fmt.Sprintf("%s（失败：%s）", tr.Name, tr.Error))
		} else {
			names = append(names, tr.Name)
		}
	}
	return "已执行训练操作：" + strings.Join(names, "、") + "。"
}

func formatExerciseLabel(ex model.ExerciseType, customName string) string {
	switch ex {
	case model.ExerciseSquat:
		return "深蹲(squat)"
	case model.ExerciseBenchPress:
		return "卧推(bench_press)"
	case model.ExerciseDeadlift:
		return "硬拉(deadlift)"
	case model.ExerciseOverheadPress:
		return "推举(overhead_press)"
	case model.ExerciseCustom:
		if strings.TrimSpace(customName) != "" {
			return fmt.Sprintf("自定义(%s)", strings.TrimSpace(customName))
		}
		return "自定义动作"
	default:
		if ex != "" {
			return string(ex)
		}
		return "未知动作"
	}
}

func formatROMSummary(rom *model.ROMMeasurement) string {
	if rom == nil {
		return ""
	}
	var parts []string
	if rom.HasValid(model.ROMValidLeftKnee) || rom.HasValid(model.ROMValidRightKnee) {
		parts = append(parts, fmt.Sprintf("膝角 L%.0f°/R%.0f°", rom.LeftKneeDeg, rom.RightKneeDeg))
	}
	if rom.HasValid(model.ROMValidLeftHip) || rom.HasValid(model.ROMValidRightHip) {
		parts = append(parts, fmt.Sprintf("髋角 L%.0f°/R%.0f°", rom.LeftHipDeg, rom.RightHipDeg))
	}
	if rom.HasValid(model.ROMValidSquatDepth) {
		parts = append(parts, fmt.Sprintf("下蹲深度 %.2fm", rom.SquatDepthM))
	}
	if rom.HasValid(model.ROMValidSymmetry) {
		parts = append(parts, fmt.Sprintf("对称性 %.0f%%", rom.SymmetryScore*100))
	}
	return strings.Join(parts, "，")
}

func formatCompactKg(kg float64) string {
	if math.Abs(kg-math.Round(kg)) < 1e-6 {
		return fmt.Sprintf("%.0f", math.Round(kg))
	}
	return fmt.Sprintf("%.1f", kg)
}

func sanitizeASCIIToast(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 32 && c <= 126 {
			b.WriteByte(c)
		}
	}
	out := strings.TrimSpace(b.String())
	if len(out) > 40 {
		out = strings.TrimSpace(out[:40])
	}
	return out
}

func shortenForSpeech(text string, maxRunes int) string {
	text = strings.TrimSpace(text)
	runes := []rune(text)
	if maxRunes <= 0 || len(runes) <= maxRunes {
		return text
	}
	return strings.TrimSpace(string(runes[:maxRunes])) + "。"
}

func containsAny(s string, keywords ...string) bool {
	for _, kw := range keywords {
		if kw != "" && strings.Contains(s, kw) {
			return true
		}
	}
	return false
}

func emptyFallback(val, fallback string) string {
	if strings.TrimSpace(val) == "" {
		return fallback
	}
	return val
}
