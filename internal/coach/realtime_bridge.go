package coach

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
	"github.com/ekreke/mini-vbt/internal/audio"
	"github.com/ekreke/mini-vbt/internal/harness"
	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	defaultRealtimeMaxSessionSec = 600
	defaultRealtimeVideoFPS      = 1
	realtimeBrowserReadLimit     = 8 * 1024 * 1024
	realtimeBrowserWriteTimeout  = 5 * time.Second
	realtimeToolInvokeTimeout    = 10 * time.Second
	realtimePromptTTSTimeout     = 3 * time.Second
	realtimePromptTTSText        = "你好，我是你的力量训练实时教练，准备好了就开始吧。"
)

// RealtimeStatus reports the current state and configuration of the full-duplex realtime coach bridge.
type RealtimeStatus struct {
	Active           bool   `json:"active"`
	Mode             string `json:"mode"`
	SessionID        string `json:"session_id,omitempty"`
	StartedAtUnixSec int64  `json:"started_at_unix_sec,omitempty"`
	MaxSessionSec    int    `json:"max_session_sec"`
	HasAPIKey        bool   `json:"has_api_key"`
	Model            string `json:"model"`
}

// RealtimeConnector dials an upstream ModelBest MAP realtime session.
// It defaults to llm.ConnectMAPRealtime and can be replaced in unit tests.
type RealtimeConnector func(ctx context.Context, cfg llm.RealtimeConnectConfig) (*llm.MAPRealtimeSession, error)

// RealtimeBridgeConfig holds configuration and collaborators for constructing a RealtimeBridge.
type RealtimeBridgeConfig struct {
	LLMConfig      model.LLMConfig
	AgentConfig    model.AgentConfig
	APIKey         string
	LLM            llm.Provider
	Agent          *CoachAgent
	Registry       *harness.Registry
	Bus            *EventBus
	Keyframes      *KeyframeStore
	AudioDisp      *audio.Dispatcher
	OnActiveChange func(active bool)
	Connector      RealtimeConnector
}

// RealtimeBridge bridges a browser WebSocket client to a ModelBest MAP MiniCPM-o-5.5
// full-duplex (o5_v5) session while injecting live VBT events and executing harness tools.
type RealtimeBridge struct {
	llmCfg         model.LLMConfig
	agentCfg       model.AgentConfig
	apiKey         string
	realtimeURL    string
	realtimeModel  string
	defaultMode    string
	maxSessionSec  int
	videoFPS       int
	llmProv        llm.Provider
	agent          *CoachAgent
	registry       *harness.Registry
	bus            *EventBus
	keyframes      *KeyframeStore
	audioDisp      *audio.Dispatcher
	onActiveChange func(active bool)
	connector      RealtimeConnector

	mu               sync.Mutex
	active           bool
	activeMode       string
	sessionID        string
	startedAtUnixSec int64
	activeCancel     context.CancelFunc
	activeUpstream   *llm.MAPRealtimeSession
	activeDone       chan struct{}

	promptWAVMu     sync.Mutex
	cachedPromptWAV []byte
}

// NewRealtimeBridge creates a RealtimeBridge with sanitized defaults for model, mode,
// session duration cap, video frame cadence, and upstream connector.
func NewRealtimeBridge(cfg RealtimeBridgeConfig) *RealtimeBridge {
	realtimeURL := strings.TrimSpace(cfg.LLMConfig.RealtimeURL)
	if realtimeURL == "" {
		realtimeURL = model.DefaultMAPRealtimeURL
	}
	realtimeModel := strings.TrimSpace(cfg.LLMConfig.RealtimeModel)
	if realtimeModel == "" {
		realtimeModel = model.DefaultMAPRealtimeModel
	}
	defaultMode := strings.ToLower(strings.TrimSpace(cfg.LLMConfig.RealtimeMode))
	if defaultMode != "omni" && defaultMode != "audio" {
		defaultMode = "omni"
	}
	maxSessionSec := cfg.AgentConfig.RealtimeMaxSessionSec
	if maxSessionSec <= 0 {
		maxSessionSec = defaultRealtimeMaxSessionSec
	}
	videoFPS := cfg.AgentConfig.RealtimeVideoFPS
	if videoFPS <= 0 {
		videoFPS = defaultRealtimeVideoFPS
	}
	connector := cfg.Connector
	if connector == nil {
		connector = llm.ConnectMAPRealtime
	}
	llmProv := cfg.LLM
	if llmProv == nil && cfg.Agent != nil {
		llmProv = cfg.Agent.llmProv
	}

	return &RealtimeBridge{
		llmCfg:         cfg.LLMConfig,
		agentCfg:       cfg.AgentConfig,
		apiKey:         strings.TrimSpace(cfg.APIKey),
		realtimeURL:    realtimeURL,
		realtimeModel:  realtimeModel,
		defaultMode:    defaultMode,
		maxSessionSec:  maxSessionSec,
		videoFPS:       videoFPS,
		llmProv:        llmProv,
		agent:          cfg.Agent,
		registry:       cfg.Registry,
		bus:            cfg.Bus,
		keyframes:      cfg.Keyframes,
		audioDisp:      cfg.AudioDisp,
		onActiveChange: cfg.OnActiveChange,
		connector:      connector,
	}
}

// Status returns a thread-safe snapshot of the current realtime bridge status.
func (b *RealtimeBridge) Status() RealtimeStatus {
	b.mu.Lock()
	defer b.mu.Unlock()

	mode := b.defaultMode
	if b.active && b.activeMode != "" {
		mode = b.activeMode
	}
	return RealtimeStatus{
		Active:           b.active,
		Mode:             mode,
		SessionID:        b.sessionID,
		StartedAtUnixSec: b.startedAtUnixSec,
		MaxSessionSec:    b.maxSessionSec,
		HasAPIKey:        b.apiKey != "",
		Model:            b.realtimeModel,
	}
}

// Close cleanly tears down any active realtime session and waits for its cleanup to complete.
func (b *RealtimeBridge) Close() error {
	b.mu.Lock()
	cancel := b.activeCancel
	upstream := b.activeUpstream
	done := b.activeDone
	b.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	var closeErr error
	if upstream != nil {
		closeErr = upstream.Close("bridge_close")
	}
	if done != nil {
		<-done
	}
	return closeErr
}

type browserInboundFrame struct {
	Type        string `json:"type"`
	AudioBase64 string `json:"audio_base64"`
	Content     string `json:"content"`
	EventID     string `json:"event_id"`
}

// ServeWS upgrades an HTTP request to a browser WebSocket and bridges full-duplex audio,
// optional live keyframes, proactive VBT events, and tool calls with ModelBest MAP.
func (b *RealtimeBridge) ServeWS(w http.ResponseWriter, r *http.Request) {
	conn, err := websocket.Accept(w, r, &websocket.AcceptOptions{
		InsecureSkipVerify: true,
	})
	if err != nil {
		return
	}
	defer conn.CloseNow()
	conn.SetReadLimit(realtimeBrowserReadLimit)

	var browserWriteMu sync.Mutex
	writeBrowserJSON := func(payload any) error {
		raw, err := json.Marshal(payload)
		if err != nil {
			return err
		}
		browserWriteMu.Lock()
		defer browserWriteMu.Unlock()
		writeCtx, cancel := context.WithTimeout(context.Background(), realtimeBrowserWriteTimeout)
		defer cancel()
		return conn.Write(writeCtx, websocket.MessageText, raw)
	}

	if b.apiKey == "" {
		_ = writeBrowserJSON(map[string]any{
			"type":    "error",
			"message": "未配置 MODELBEST_API_KEY，无法开启 MiniCPM-o-5.5 全双工语音教练模式；请先设置 MODELBEST_API_KEY，或使用 REST 对话与离线教练模式。",
		})
		_ = conn.Close(websocket.StatusPolicyViolation, "missing api key")
		return
	}

	mode, err := b.resolveMode(r.URL.Query().Get("mode"))
	if err != nil {
		_ = writeBrowserJSON(map[string]any{
			"type":    "error",
			"message": err.Error(),
		})
		_ = conn.Close(websocket.StatusPolicyViolation, "invalid mode")
		return
	}

	sessionCtx, sessionCancel := context.WithCancel(r.Context())
	doneCh := make(chan struct{})

	b.mu.Lock()
	if b.active {
		b.mu.Unlock()
		sessionCancel()
		_ = writeBrowserJSON(map[string]any{
			"type":    "error",
			"message": "已有全双工语音教练会话运行中，请先挂断后再开启",
		})
		_ = conn.Close(websocket.StatusPolicyViolation, "session already active")
		return
	}
	b.active = true
	b.activeMode = mode
	b.sessionID = ""
	b.startedAtUnixSec = time.Now().UTC().Unix()
	b.activeCancel = sessionCancel
	b.activeUpstream = nil
	b.activeDone = doneCh
	b.mu.Unlock()

	var (
		connected     bool
		activeSessID  string
		closeReasonMu sync.Mutex
		closeReason   = "session_ended"
	)
	setCloseReason := func(reason string) {
		reason = strings.TrimSpace(reason)
		if reason == "" {
			return
		}
		closeReasonMu.Lock()
		if closeReason == "session_ended" {
			closeReason = reason
		}
		closeReasonMu.Unlock()
	}
	getCloseReason := func() string {
		closeReasonMu.Lock()
		defer closeReasonMu.Unlock()
		return closeReason
	}

	defer func() {
		sessionCancel()
		b.mu.Lock()
		b.active = false
		b.activeMode = ""
		b.sessionID = ""
		b.startedAtUnixSec = 0
		b.activeCancel = nil
		b.activeUpstream = nil
		b.activeDone = nil
		b.mu.Unlock()

		if connected {
			if b.onActiveChange != nil {
				b.onActiveChange(false)
			}
			if b.bus != nil {
				b.bus.Publish(CoachEvent{
					Kind:      EventRealtimeState,
					SessionID: activeSessID,
					Text:      "全双工实时教练会话已结束",
					Toast:     "AI LIVE OFF",
					Meta: map[string]any{
						"active": false,
						"mode":   mode,
						"model":  b.realtimeModel,
						"reason": getCloseReason(),
					},
				})
			}
		}
		close(doneCh)
	}()

	promptWAV := b.resolvePromptWAV(sessionCtx)
	systemPrompt := "你是 Mini-VBT 实时语音与视觉力量教练，请用简短中文提供速度与安全提示。"
	if b.agent != nil {
		systemPrompt = b.agent.BuildRealtimeSystemPrompt()
	}
	var tools []llm.ToolDefinition
	if b.registry != nil {
		tools = b.registry.LLMToolDefinitions()
	}

	upstream, err := b.connector(sessionCtx, llm.RealtimeConnectConfig{
		URL:           b.realtimeURL,
		APIKey:        b.apiKey,
		Model:         b.realtimeModel,
		Mode:          mode,
		SystemPrompt:  systemPrompt,
		Tools:         tools,
		GenerateAudio: true,
		TTSPromptWAV:  promptWAV,
	})
	if err != nil {
		_ = writeBrowserJSON(map[string]any{
			"type":    "error",
			"message": fmt.Sprintf("连接全双工语音教练失败：%v", err),
		})
		_ = conn.Close(websocket.StatusInternalError, "upstream connect failed")
		return
	}

	activeSessID = upstream.SessionID()
	b.mu.Lock()
	b.sessionID = activeSessID
	b.activeUpstream = upstream
	b.mu.Unlock()
	connected = true

	// Subscribe to EventBus before exposing the live session so proactive VBT events are never missed.
	var (
		busCh    <-chan CoachEvent
		busUnsub func()
	)
	if b.bus != nil {
		busCh, busUnsub = b.bus.Subscribe()
		defer busUnsub()
	}

	if b.onActiveChange != nil {
		b.onActiveChange(true)
	}
	if b.bus != nil {
		b.bus.Publish(CoachEvent{
			Kind:      EventRealtimeState,
			SessionID: activeSessID,
			Text:      fmt.Sprintf("全双工实时教练已连接（%s / %s）", b.realtimeModel, mode),
			Toast:     "AI LIVE",
			Meta: map[string]any{
				"active":          true,
				"mode":            mode,
				"model":           b.realtimeModel,
				"max_session_sec": b.maxSessionSec,
			},
		})
	}

	var closedSent atomic.Bool
	sendClosedOnce := func(reason string) {
		if closedSent.CompareAndSwap(false, true) {
			_ = writeBrowserJSON(map[string]any{
				"type":   "closed",
				"reason": reason,
			})
		}
	}

	// Enforce a hard maximum session duration to protect user MAP credits.
	timeoutTimer := time.AfterFunc(time.Duration(b.maxSessionSec)*time.Second, func() {
		setCloseReason("max_session_timeout")
		sendClosedOnce("max_session_timeout")
		sessionCancel()
	})
	defer timeoutTimer.Stop()

	// Ensure upstream closes promptly whenever sessionCtx is canceled so the downstream reader exits cleanly.
	stopUpstreamCloser := context.AfterFunc(sessionCtx, func() {
		_ = upstream.Close(getCloseReason())
	})
	defer stopUpstreamCloser()

	var (
		loopWG sync.WaitGroup
		toolWG sync.WaitGroup
	)

	// Loop 1: Browser WebSocket -> MAP upstream.
	loopWG.Add(1)
	go func() {
		defer loopWG.Done()
		b.runBrowserToUpstreamLoop(sessionCtx, conn, upstream, mode, writeBrowserJSON, sendClosedOnce, setCloseReason, sessionCancel)
	}()

	// Loop 2: EventBus -> MAP proactive input.standalone_event.
	if busCh != nil {
		loopWG.Add(1)
		go func() {
			defer loopWG.Done()
			b.runEventBusToUpstreamLoop(sessionCtx, busCh, upstream, writeBrowserJSON)
		}()
	}

	// Loop 3: MAP upstream -> Browser WebSocket + async harness tool dispatch.
	loopWG.Add(1)
	go func() {
		defer loopWG.Done()
		b.runUpstreamToBrowserLoop(sessionCtx, upstream, mode, &toolWG, writeBrowserJSON, sendClosedOnce, setCloseReason, sessionCancel)
	}()

	loopWG.Wait()
	toolWG.Wait()

	_ = upstream.Close(getCloseReason())
}

func (b *RealtimeBridge) runBrowserToUpstreamLoop(
	sessionCtx context.Context,
	conn *websocket.Conn,
	upstream *llm.MAPRealtimeSession,
	mode string,
	writeBrowserJSON func(any) error,
	sendClosedOnce func(string),
	setCloseReason func(string),
	sessionCancel context.CancelFunc,
) {
	minVideoInterval := time.Second / time.Duration(b.videoFPS)
	var lastVideoSent time.Time

	maybeAttachVideoFrame := func() [][]byte {
		if mode != "omni" || b.keyframes == nil {
			return nil
		}
		now := time.Now()
		if !lastVideoSent.IsZero() && now.Sub(lastVideoSent) < minVideoInterval {
			return nil
		}
		kf, ok := b.keyframes.Latest()
		if !ok || len(kf.JPEG) == 0 {
			return nil
		}
		lastVideoSent = now
		return [][]byte{kf.JPEG}
	}

	for {
		msgType, data, err := conn.Read(sessionCtx)
		if err != nil {
			setCloseReason("browser_disconnected")
			sessionCancel()
			return
		}
		if msgType != websocket.MessageText && msgType != websocket.MessageBinary {
			continue
		}

		var frame browserInboundFrame
		if err := json.Unmarshal(data, &frame); err != nil {
			_ = writeBrowserJSON(map[string]any{
				"type":    "warning",
				"message": fmt.Sprintf("invalid browser json frame: %v", err),
			})
			continue
		}

		switch strings.ToLower(strings.TrimSpace(frame.Type)) {
		case "audio_f32":
			pcmF32, err := decodeBase64Payload(frame.AudioBase64)
			if err != nil {
				_ = writeBrowserJSON(map[string]any{
					"type":    "warning",
					"message": fmt.Sprintf("invalid audio_f32 base64: %v", err),
				})
				continue
			}
			frames := maybeAttachVideoFrame()
			if err := upstream.SendAudioFloat32(sessionCtx, pcmF32, frames); err != nil {
				if errors.Is(err, llm.ErrRealtimeSessionClosed) || sessionCtx.Err() != nil {
					return
				}
				_ = writeBrowserJSON(map[string]any{
					"type":    "warning",
					"message": fmt.Sprintf("send audio_f32 failed: %v", err),
				})
			}

		case "audio_pcm16":
			pcm16, err := decodeBase64Payload(frame.AudioBase64)
			if err != nil {
				_ = writeBrowserJSON(map[string]any{
					"type":    "warning",
					"message": fmt.Sprintf("invalid audio_pcm16 base64: %v", err),
				})
				continue
			}
			frames := maybeAttachVideoFrame()
			if err := upstream.SendAudioPCM16(sessionCtx, pcm16, frames); err != nil {
				if errors.Is(err, llm.ErrRealtimeSessionClosed) || sessionCtx.Err() != nil {
					return
				}
				_ = writeBrowserJSON(map[string]any{
					"type":    "warning",
					"message": fmt.Sprintf("send audio_pcm16 failed: %v", err),
				})
			}

		case "standalone_event":
			content := strings.TrimSpace(frame.Content)
			if content == "" {
				continue
			}
			if err := upstream.SendStandaloneEvent(sessionCtx, frame.EventID, content); err != nil {
				if errors.Is(err, llm.ErrRealtimeSessionClosed) || sessionCtx.Err() != nil {
					return
				}
				_ = writeBrowserJSON(map[string]any{
					"type":    "warning",
					"message": fmt.Sprintf("send standalone_event failed: %v", err),
				})
			}

		case "stop":
			setCloseReason("client_stop")
			sendClosedOnce("client_stop")
			sessionCancel()
			return
		}
	}
}

func (b *RealtimeBridge) runEventBusToUpstreamLoop(
	sessionCtx context.Context,
	busCh <-chan CoachEvent,
	upstream *llm.MAPRealtimeSession,
	writeBrowserJSON func(any) error,
) {
	for {
		select {
		case <-sessionCtx.Done():
			return
		case ev, ok := <-busCh:
			if !ok {
				return
			}
			msg, shouldForward := formatProactiveStandaloneEvent(ev)
			if !shouldForward {
				continue
			}
			if err := upstream.SendStandaloneEvent(sessionCtx, ev.ID, msg); err != nil {
				if errors.Is(err, llm.ErrRealtimeSessionClosed) || sessionCtx.Err() != nil {
					return
				}
				continue
			}
			_ = writeBrowserJSON(map[string]any{
				"type":     "standalone_event",
				"kind":     string(ev.Kind),
				"event_id": ev.ID,
				"text":     msg,
			})
		}
	}
}

func (b *RealtimeBridge) runUpstreamToBrowserLoop(
	sessionCtx context.Context,
	upstream *llm.MAPRealtimeSession,
	mode string,
	toolWG *sync.WaitGroup,
	writeBrowserJSON func(any) error,
	sendClosedOnce func(string),
	setCloseReason func(string),
	sessionCancel context.CancelFunc,
) {
	for {
		select {
		case <-sessionCtx.Done():
			return
		case ev, ok := <-upstream.Events():
			if !ok {
				reason := "upstream_closed"
				setCloseReason(reason)
				sendClosedOnce(reason)
				sessionCancel()
				return
			}

			switch ev.Type {
			case llm.RealtimeEventReady:
				_ = writeBrowserJSON(map[string]any{
					"type":            "ready",
					"session_id":      ev.SessionID,
					"mode":            mode,
					"model":           b.realtimeModel,
					"max_session_sec": b.maxSessionSec,
				})

			case llm.RealtimeEventThinkDelta:
				_ = writeBrowserJSON(map[string]any{
					"type": "think_delta",
					"text": ev.Text,
				})

			case llm.RealtimeEventSpokenDelta:
				_ = writeBrowserJSON(map[string]any{
					"type":         "spoken_delta",
					"text":         ev.Text,
					"audio_base64": ev.AudioBase64,
					"sample_rate":  ev.SampleRate,
				})

			case llm.RealtimeEventTurnDone:
				_ = writeBrowserJSON(map[string]any{
					"type":   "turn_done",
					"reason": ev.Reason,
				})

			case llm.RealtimeEventToolCall:
				toolEv := ev
				toolWG.Add(1)
				go func() {
					defer toolWG.Done()
					b.executeRealtimeToolCall(sessionCtx, upstream, toolEv, writeBrowserJSON)
				}()

			case llm.RealtimeEventWarning:
				msg := strings.TrimSpace(ev.Error)
				if msg == "" {
					msg = strings.TrimSpace(ev.Reason)
				}
				_ = writeBrowserJSON(map[string]any{
					"type":    "warning",
					"message": msg,
				})

			case llm.RealtimeEventClosed:
				reason := strings.TrimSpace(ev.Reason)
				if reason == "" {
					reason = "upstream_closed"
				}
				setCloseReason(reason)
				sendClosedOnce(reason)
				sessionCancel()
				return
			}
		}
	}
}

func (b *RealtimeBridge) executeRealtimeToolCall(
	sessionCtx context.Context,
	upstream *llm.MAPRealtimeSession,
	ev llm.RealtimeEvent,
	writeBrowserJSON func(any) error,
) {
	toolCtx, cancel := context.WithTimeout(sessionCtx, realtimeToolInvokeTimeout)
	defer cancel()

	argsJSON := strings.TrimSpace(ev.ToolArgsJSON)
	if argsJSON == "" {
		argsJSON = "{}"
	}

	start := time.Now()
	trace := ToolExecutionTrace{
		Name:          ev.ToolName,
		ArgumentsJSON: argsJSON,
	}

	var outJSON string
	switch {
	case ev.ToolName == "" && ev.Error != "":
		trace.Error = ev.Error
		outJSON = marshalToolErrorJSON(ev.Error)
	case b.registry == nil:
		trace.Error = "tool registry is not configured"
		outJSON = marshalToolErrorJSON(trace.Error)
	default:
		res, err := b.registry.Invoke(toolCtx, ev.ToolName, json.RawMessage(argsJSON))
		trace.DurationMS = time.Since(start).Milliseconds()
		if err != nil {
			trace.Error = err.Error()
			outJSON = marshalToolErrorJSON(err.Error())
		} else {
			encoded, marshalErr := json.Marshal(res)
			if marshalErr != nil {
				trace.Error = marshalErr.Error()
				outJSON = marshalToolErrorJSON(marshalErr.Error())
			} else {
				trace.ResultJSON = string(encoded)
				outJSON = trace.ResultJSON
			}
		}
	}
	if trace.DurationMS == 0 {
		trace.DurationMS = time.Since(start).Milliseconds()
	}

	if strings.TrimSpace(ev.ToolCallID) != "" {
		_ = upstream.SendToolResult(toolCtx, ev.ToolCallID, outJSON)
	}

	_ = writeBrowserJSON(map[string]any{
		"type":         "tool_trace",
		"tool_call_id": ev.ToolCallID,
		"tool":         trace,
	})
}

func (b *RealtimeBridge) resolveMode(queryMode string) (string, error) {
	mode := strings.ToLower(strings.TrimSpace(queryMode))
	if mode == "" {
		return b.defaultMode, nil
	}
	if mode != "omni" && mode != "audio" {
		return "", fmt.Errorf("不支持的实时模式 %q，仅支持 omni 或 audio", queryMode)
	}
	return mode, nil
}

// resolvePromptWAV synthesizes and caches a 16 kHz mono VoxCPM2 voice reference WAV once when a
// real speech provider is configured, falling back silently to DefaultRealtimePromptWAV16k on any error.
func (b *RealtimeBridge) resolvePromptWAV(ctx context.Context) []byte {
	b.promptWAVMu.Lock()
	if len(b.cachedPromptWAV) > 0 {
		cached := make([]byte, len(b.cachedPromptWAV))
		copy(cached, b.cachedPromptWAV)
		b.promptWAVMu.Unlock()
		return cached
	}
	b.promptWAVMu.Unlock()

	if b.llmProv != nil && b.llmProv.Capabilities().AudioSpeech && b.llmProv.Name() != "mock" {
		ttsCtx, cancel := context.WithTimeout(ctx, realtimePromptTTSTimeout)
		resp, err := b.llmProv.SynthesizeSpeech(ttsCtx, llm.SpeechRequest{
			Input:          realtimePromptTTSText,
			Voice:          strings.TrimSpace(b.llmCfg.Voice),
			ResponseFormat: "wav",
		})
		cancel()

		if err == nil && len(resp.AudioWAV) > 0 {
			if resampled, rerr := llm.ResampleWAVTo16kMono(resp.AudioWAV); rerr == nil && len(resampled) > 0 {
				b.promptWAVMu.Lock()
				b.cachedPromptWAV = resampled
				b.promptWAVMu.Unlock()

				out := make([]byte, len(resampled))
				copy(out, resampled)
				return out
			}
		}
	}

	return llm.DefaultRealtimePromptWAV16k()
}

func formatProactiveStandaloneEvent(ev CoachEvent) (string, bool) {
	text := strings.TrimSpace(ev.Text)

	switch ev.Kind {
	case EventVLStopRecommended:
		if text != "" {
			if strings.HasPrefix(text, "训练事件") {
				return text, true
			}
			return "训练事件：" + text, true
		}
		var b strings.Builder
		b.WriteString("训练事件：")
		if ev.RepIndex > 0 {
			b.WriteString(fmt.Sprintf("第%d次动作", ev.RepIndex))
		} else {
			b.WriteString("当前组动作")
		}
		if mv, ok := metaFloat(ev.Meta, "mean_velocity_mps"); ok && mv > 0 {
			b.WriteString(fmt.Sprintf("均速%.2fm/s，", mv))
		}
		if vl, ok := metaFloat(ev.Meta, "velocity_loss_pct"); ok && vl > 0 {
			b.WriteString(fmt.Sprintf("掉速%.0f%%已超阈值，", vl))
		} else {
			b.WriteString("速度衰减已超阈值，")
		}
		b.WriteString("请立即提醒放回杠铃。")
		return b.String(), true

	case EventRepCompleted:
		if text != "" {
			if strings.HasPrefix(text, "训练事件") {
				return text, true
			}
			return "训练事件：" + text, true
		}
		var b strings.Builder
		b.WriteString("训练事件：")
		if ev.RepIndex > 0 {
			b.WriteString(fmt.Sprintf("完成第%d次动作", ev.RepIndex))
		} else {
			b.WriteString("完成一次有效动作")
		}
		if mv, ok := metaFloat(ev.Meta, "mean_velocity_mps"); ok && mv > 0 {
			b.WriteString(fmt.Sprintf("，均速%.2fm/s", mv))
		}
		if vl, ok := metaFloat(ev.Meta, "velocity_loss_pct"); ok {
			b.WriteString(fmt.Sprintf("，掉速%.0f%%", vl))
		}
		b.WriteString("。")
		return b.String(), true

	case EventSetReviewed:
		if text != "" {
			if strings.HasPrefix(text, "训练事件") {
				return text, true
			}
			return "训练事件（本组复盘）：" + text, true
		}
		if ev.Prescription != nil && ev.Prescription.SuggestedLoadKg > 0 {
			return fmt.Sprintf(
				"训练事件（本组复盘）：第%d组已完成，下一组建议%.1fkg，休息%d秒。",
				ev.SetIndex,
				ev.Prescription.SuggestedLoadKg,
				ev.Prescription.SuggestedRestSec,
			), true
		}
		return fmt.Sprintf("训练事件（本组复盘）：第%d组已完成，请向训练者简短总结。", ev.SetIndex), true

	default:
		return "", false
	}
}

func metaFloat(meta map[string]any, key string) (float64, bool) {
	if meta == nil {
		return 0, false
	}
	v, ok := meta[key]
	if !ok {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	default:
		return 0, false
	}
}

func decodeBase64Payload(raw string) ([]byte, error) {
	trimmed := strings.TrimSpace(raw)
	if idx := strings.Index(trimmed, ";base64,"); idx != -1 && strings.HasPrefix(trimmed, "data:") {
		trimmed = trimmed[idx+len(";base64,"):]
	}
	if trimmed == "" {
		return nil, errors.New("empty base64 payload")
	}
	return base64.StdEncoding.DecodeString(trimmed)
}

func marshalToolErrorJSON(msg string) string {
	encoded, _ := json.Marshal(map[string]string{"error": msg})
	return string(encoded)
}
