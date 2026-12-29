package llm

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// DefaultMAPRealtimeConnectTimeout bounds WebSocket dial and session.created handshake.
	DefaultMAPRealtimeConnectTimeout = 15 * time.Second
	// DefaultMAPRealtimeReadLimit caps inbound WebSocket frame size at 16 MiB.
	DefaultMAPRealtimeReadLimit = 16 * 1024 * 1024
	// DefaultMAPRealtimeInputSampleRate is the required upstream PCM sample rate (16 kHz).
	DefaultMAPRealtimeInputSampleRate = 16000
	// DefaultMAPRealtimeOutputSampleRate is the default downstream spoken PCM sample rate (24 kHz).
	DefaultMAPRealtimeOutputSampleRate = 24000
	// DefaultMAPRealtimeMaxSliceNums is the default video slice count sent with video_frames.
	DefaultMAPRealtimeMaxSliceNums = 2
	// DefaultMAPRealtimeEventBuffer is the default channel buffer capacity for downstream events.
	DefaultMAPRealtimeEventBuffer = 128
	// DefaultMAPRealtimeDecodingPolicy is the verified o5_v5 FC decoding policy.
	DefaultMAPRealtimeDecodingPolicy = "constrained_decoding"
)

var (
	// ErrRealtimeSessionClosed indicates an operation was attempted on a closed realtime session.
	ErrRealtimeSessionClosed = errors.New("llm: realtime session closed")

	// zeroArgFunctionRe recovers zero-argument tool calls when the server emits a malformed empty <param name=""></param>.
	zeroArgFunctionRe = regexp.MustCompile(`(?s)^<function\s+name="([^"]+)"\s*>\s*(?:<param\s+name=""\s*>\s*</param>\s*|<param\s+name=""\s*/>\s*)*</function>$`)
)

// RealtimeEventType classifies normalized downstream events emitted by MAPRealtimeSession.
type RealtimeEventType string

const (
	RealtimeEventReady       RealtimeEventType = "ready"
	RealtimeEventThinkDelta  RealtimeEventType = "think_delta"
	RealtimeEventSpokenDelta RealtimeEventType = "spoken_delta"
	RealtimeEventTurnDone    RealtimeEventType = "turn_done"
	RealtimeEventToolCall    RealtimeEventType = "tool_call"
	RealtimeEventWarning     RealtimeEventType = "warning"
	RealtimeEventClosed      RealtimeEventType = "closed"
)

// RealtimeEvent represents a normalized downstream frame from the ModelBest MAP o5_v5 protocol.
type RealtimeEvent struct {
	Type         RealtimeEventType `json:"type"`
	SessionID    string            `json:"session_id,omitempty"`
	Text         string            `json:"text,omitempty"`
	AudioBase64  string            `json:"audio_base64,omitempty"`
	AudioBytes   []byte            `json:"audio_bytes,omitempty"`
	SampleRate   int               `json:"sample_rate,omitempty"`
	ToolCallID   string            `json:"tool_call_id,omitempty"`
	ToolName     string            `json:"tool_name,omitempty"`
	ToolArgsJSON string            `json:"tool_args_json,omitempty"`
	Reason       string            `json:"reason,omitempty"`
	Error        string            `json:"error,omitempty"`
	RawType      string            `json:"raw_type,omitempty"`
}

// RealtimeConnectConfig configures a ModelBest MAP MiniCPM-o-5.5 full-duplex (o5_v5) session.
type RealtimeConnectConfig struct {
	// URL is the WebSocket endpoint URL (defaults to model.DefaultMAPRealtimeURL).
	URL string
	// APIKey is the Bearer token for Authorization header authentication (required).
	APIKey string
	// Model is the realtime model ID query parameter (defaults to model.DefaultMAPRealtimeModel).
	Model string
	// Mode is the realtime mode query parameter ("omni" or "audio"; defaults to "omni").
	Mode string
	// SystemPrompt sets the initial system text segment sent in session.init.
	SystemPrompt string
	// Tools declares callable function schemas exposed to the model in session.init.
	Tools []ToolDefinition
	// GenerateAudio enables synthesized audio responses in session.init.
	GenerateAudio bool
	// TTSPromptWAVBase64 provides an optional base64-encoded 16 kHz mono PCM16 reference WAV.
	TTSPromptWAVBase64 string
	// TTSPromptWAV provides optional raw 16 kHz mono PCM16 reference WAV bytes (used if TTSPromptWAVBase64 is empty).
	TTSPromptWAV []byte
	// DecodingPolicy overrides the o5_v5 decoding policy (defaults to "constrained_decoding").
	DecodingPolicy string
	// AutoExecuteTools controls server-side tool auto-execution (defaults to false).
	AutoExecuteTools bool
	// MaxSliceNums sets max_slice_nums when video frames are attached (defaults to 2).
	MaxSliceNums int
	// ConnectTimeout bounds the dial + session.created handshake (defaults to 15s).
	ConnectTimeout time.Duration
	// EventBufferSize sets the Events() channel capacity (defaults to 128).
	EventBufferSize int
	// HTTPClient optionally overrides the HTTP client used during WebSocket dialing.
	HTTPClient *http.Client
}

// MAPRealtimeClient dials ModelBest MAP full-duplex realtime WebSocket sessions.
type MAPRealtimeClient struct {
	httpClient *http.Client
}

// NewMAPRealtimeClient constructs a MAPRealtimeClient using an optional custom HTTP client.
func NewMAPRealtimeClient(httpClient *http.Client) *MAPRealtimeClient {
	return &MAPRealtimeClient{httpClient: httpClient}
}

// Connect dials the MAP realtime endpoint, performs the o5_v5 session.init handshake,
// and waits for session.created before returning an active MAPRealtimeSession.
func (c *MAPRealtimeClient) Connect(ctx context.Context, cfg RealtimeConnectConfig) (*MAPRealtimeSession, error) {
	if cfg.HTTPClient == nil && c != nil {
		cfg.HTTPClient = c.httpClient
	}
	return ConnectMAPRealtime(ctx, cfg)
}

// MAPRealtimeSession manages one live full-duplex WebSocket connection to ModelBest MAP o5_v5.
type MAPRealtimeSession struct {
	conn         *websocket.Conn
	sessionID    string
	maxSliceNums int

	writeMu sync.Mutex
	closed  bool

	closeOnce   sync.Once
	closeErr    error
	stateMu     sync.Mutex
	closeReason string

	sessionCtx    context.Context
	sessionCancel context.CancelFunc
	events        chan RealtimeEvent
	doneCh        chan struct{}

	inputSeq atomic.Uint64
	eventSeq atomic.Uint64
}

type mapRealtimeSessionInitMsg struct {
	Type    string                       `json:"type"`
	Payload mapRealtimeSessionInitConfig `json:"payload"`
}

type mapRealtimeSessionInitConfig struct {
	FCDuplex        bool                        `json:"fc_duplex"`
	ProtocolVersion string                      `json:"protocol_version"`
	GenerateAudio   bool                        `json:"generate_audio"`
	TTSPromptAudio  *mapRealtimeTTSPromptAudio  `json:"tts_prompt_audio,omitempty"`
	System          mapRealtimeSystemConfig     `json:"system"`
	Config          mapRealtimeDecodingSettings `json:"config"`
}

type mapRealtimeTTSPromptAudio struct {
	Source string `json:"source"`
	Format string `json:"format"`
	Data   string `json:"data"`
}

type mapRealtimeSystemConfig struct {
	Segments []mapRealtimeSegment  `json:"segments"`
	Tools    []mapRealtimeToolSpec `json:"tools,omitempty"`
}

type mapRealtimeSegment struct {
	Kind string `json:"kind"`
	Text string `json:"text"`
}

type mapRealtimeToolSpec struct {
	Type     string                  `json:"type"`
	Function mapRealtimeFunctionSpec `json:"function"`
}

type mapRealtimeFunctionSpec struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type mapRealtimeDecodingSettings struct {
	DecodingPolicy   string `json:"decoding_policy"`
	AutoExecuteTools bool   `json:"auto_execute_tools"`
}

type mapRealtimeInputAppendMsg struct {
	Type  string                 `json:"type"`
	Input mapRealtimeInputObject `json:"input"`
}

type mapRealtimeInputObject struct {
	InputID      string   `json:"input_id"`
	AudioBase64  string   `json:"audio_base64"`
	SampleRate   int      `json:"sample_rate"`
	VideoFrames  []string `json:"video_frames,omitempty"`
	MaxSliceNums int      `json:"max_slice_nums,omitempty"`
}

type mapRealtimeToolResultMsg struct {
	Type       string `json:"type"`
	ToolCallID string `json:"tool_call_id"`
	Content    string `json:"content"`
}

type mapRealtimeStandaloneEventMsg struct {
	Type    string `json:"type"`
	EventID string `json:"event_id"`
	Content string `json:"content"`
}

type mapRealtimeSessionCloseMsg struct {
	Type   string `json:"type"`
	Reason string `json:"reason"`
}

type mapRealtimeSessionMeta struct {
	ID        string `json:"id"`
	SessionID string `json:"session_id"`
}

type mapRealtimeStep struct {
	Kind        string `json:"kind"`
	Text        string `json:"text"`
	AudioBase64 string `json:"audio_base64"`
	Audio       string `json:"audio"`
	Data        string `json:"data"`
	SampleRate  int    `json:"sample_rate"`
}

type mapRealtimeToolCallBody struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

type mapRealtimeDownstreamFrame struct {
	Type        string                   `json:"type"`
	SessionID   string                   `json:"session_id"`
	Session     *mapRealtimeSessionMeta  `json:"session"`
	Payload     *mapRealtimeSessionMeta  `json:"payload"`
	Steps       []mapRealtimeStep        `json:"steps"`
	Text        string                   `json:"text"`
	Delta       string                   `json:"delta"`
	AudioBase64 string                   `json:"audio_base64"`
	Audio       string                   `json:"audio"`
	SampleRate  int                      `json:"sample_rate"`
	Reason      string                   `json:"reason"`
	ToolCallID  string                   `json:"tool_call_id"`
	Call        *mapRealtimeToolCallBody `json:"call"`
	FullText    string                   `json:"full_text"`
	Error       json.RawMessage          `json:"error"`
	Message     string                   `json:"message"`
	Warning     string                   `json:"warning"`
	Detail      string                   `json:"detail"`
	Code        string                   `json:"code"`
}

// Connect dials a ModelBest MAP MiniCPM-o-5.5 o5_v5 realtime session and waits for session.created.
func Connect(ctx context.Context, cfg RealtimeConnectConfig) (*MAPRealtimeSession, error) {
	return ConnectMAPRealtime(ctx, cfg)
}

// ConnectMAPRealtime dials the ModelBest MAP realtime WebSocket endpoint, sends the o5_v5
// session.init payload, waits for session.created (ignoring session.queue_done), and starts
// the background reader goroutine.
func ConnectMAPRealtime(ctx context.Context, cfg RealtimeConnectConfig) (*MAPRealtimeSession, error) {
	apiKey := strings.TrimSpace(cfg.APIKey)
	if apiKey == "" {
		return nil, ErrMissingAPIKey
	}

	wsURL, err := buildRealtimeURL(cfg.URL, cfg.Model, cfg.Mode)
	if err != nil {
		return nil, err
	}

	initMsg, err := buildSessionInitMessage(cfg)
	if err != nil {
		return nil, err
	}

	connectTimeout := cfg.ConnectTimeout
	if connectTimeout <= 0 {
		connectTimeout = DefaultMAPRealtimeConnectTimeout
	}
	handshakeCtx, handshakeCancel := context.WithTimeout(ctx, connectTimeout)
	defer handshakeCancel()

	headers := http.Header{}
	headers.Set("Authorization", "Bearer "+apiKey)

	dialOpts := &websocket.DialOptions{
		HTTPHeader: headers,
		HTTPClient: cfg.HTTPClient,
	}

	conn, _, err := websocket.Dial(handshakeCtx, wsURL, dialOpts)
	if err != nil {
		return nil, fmt.Errorf("llm: dial map realtime %s: %w", redactURLForLog(wsURL), err)
	}
	conn.SetReadLimit(DefaultMAPRealtimeReadLimit)

	rawInit, err := json.Marshal(initMsg)
	if err != nil {
		_ = conn.CloseNow()
		return nil, fmt.Errorf("llm: encode session.init: %w", err)
	}
	if err := conn.Write(handshakeCtx, websocket.MessageText, rawInit); err != nil {
		_ = conn.CloseNow()
		return nil, fmt.Errorf("llm: send session.init: %w", err)
	}

	sessionID, err := waitForSessionCreated(handshakeCtx, conn)
	if err != nil {
		_ = conn.CloseNow()
		return nil, err
	}

	maxSliceNums := cfg.MaxSliceNums
	if maxSliceNums <= 0 {
		maxSliceNums = DefaultMAPRealtimeMaxSliceNums
	}
	bufSize := cfg.EventBufferSize
	if bufSize <= 0 {
		bufSize = DefaultMAPRealtimeEventBuffer
	}

	sessionCtx, sessionCancel := context.WithCancel(context.Background())
	sess := &MAPRealtimeSession{
		conn:          conn,
		sessionID:     sessionID,
		maxSliceNums:  maxSliceNums,
		sessionCtx:    sessionCtx,
		sessionCancel: sessionCancel,
		events:        make(chan RealtimeEvent, bufSize),
		doneCh:        make(chan struct{}),
	}

	// Deliver the initial ready event so consumers reading Events() observe session creation first.
	sess.events <- RealtimeEvent{
		Type:      RealtimeEventReady,
		SessionID: sessionID,
		RawType:   "session.created",
	}

	go sess.readLoop()
	return sess, nil
}

// SessionID returns the session identifier assigned by the server in session.created.
func (s *MAPRealtimeSession) SessionID() string {
	return s.sessionID
}

// Events returns the read-only channel of normalized downstream RealtimeEvents.
// The channel is closed after the background reader exits.
func (s *MAPRealtimeSession) Events() <-chan RealtimeEvent {
	return s.events
}

// SendAudioFloat32 sends a 16 kHz mono float32 little-endian PCM audio chunk with optional raw JPEG video frames.
func (s *MAPRealtimeSession) SendAudioFloat32(ctx context.Context, pcmF32Bytes []byte, videoFramesJPEG [][]byte) error {
	if len(pcmF32Bytes) == 0 {
		return fmt.Errorf("%w: float32 pcm payload must not be empty", ErrInvalidAudio)
	}
	if len(pcmF32Bytes)%4 != 0 {
		return fmt.Errorf("%w: float32 pcm length %d is not a multiple of 4 bytes", ErrInvalidAudio, len(pcmF32Bytes))
	}

	var encodedFrames []string
	maxSliceNums := 0
	if len(videoFramesJPEG) > 0 {
		encodedFrames = make([]string, 0, len(videoFramesJPEG))
		for i, frame := range videoFramesJPEG {
			if len(frame) == 0 {
				return fmt.Errorf("llm: video frame %d must not be empty", i)
			}
			if len(frame) > MaxJPEGBytes {
				return fmt.Errorf("llm: video frame %d (%d bytes) exceeds limit %d bytes", i, len(frame), MaxJPEGBytes)
			}
			encodedFrames = append(encodedFrames, base64.StdEncoding.EncodeToString(frame))
		}
		maxSliceNums = s.maxSliceNums
	}

	seq := s.inputSeq.Add(1)
	msg := mapRealtimeInputAppendMsg{
		Type: "input.append",
		Input: mapRealtimeInputObject{
			InputID:      fmt.Sprintf("input_%06d", seq),
			AudioBase64:  base64.StdEncoding.EncodeToString(pcmF32Bytes),
			SampleRate:   DefaultMAPRealtimeInputSampleRate,
			VideoFrames:  encodedFrames,
			MaxSliceNums: maxSliceNums,
		},
	}
	return s.writeJSON(ctx, msg)
}

// SendAudioPCM16 converts 16 kHz mono int16 little-endian PCM to float32 LE and sends an input.append frame.
func (s *MAPRealtimeSession) SendAudioPCM16(ctx context.Context, pcm16Bytes []byte, videoFramesJPEG [][]byte) error {
	pcmF32, err := PCM16ToFloat32LE(pcm16Bytes)
	if err != nil {
		return err
	}
	return s.SendAudioFloat32(ctx, pcmF32, videoFramesJPEG)
}

// SendToolResult returns a tool execution result to the model using input.tool_result.
func (s *MAPRealtimeSession) SendToolResult(ctx context.Context, toolCallID, content string) error {
	id := strings.TrimSpace(toolCallID)
	if id == "" {
		return errors.New("llm: tool_call_id must not be empty")
	}
	msg := mapRealtimeToolResultMsg{
		Type:       "input.tool_result",
		ToolCallID: id,
		Content:    content,
	}
	return s.writeJSON(ctx, msg)
}

// SendStandaloneEvent injects an out-of-band text event into the active duplex session.
func (s *MAPRealtimeSession) SendStandaloneEvent(ctx context.Context, eventID, content string) error {
	id := strings.TrimSpace(eventID)
	if id == "" {
		seq := s.eventSeq.Add(1)
		id = fmt.Sprintf("ev_%06d", seq)
	}
	msg := mapRealtimeStandaloneEventMsg{
		Type:    "input.standalone_event",
		EventID: id,
		Content: content,
	}
	return s.writeJSON(ctx, msg)
}

// Close is idempotent: it sends session.close best-effort, closes the WebSocket connection,
// cancels the session reader context, and waits for readLoop to exit cleanly.
func (s *MAPRealtimeSession) Close(reason string) error {
	reason = strings.TrimSpace(reason)
	if reason == "" {
		reason = "client_close"
	}

	s.closeOnce.Do(func() {
		s.stateMu.Lock()
		s.closeReason = reason
		s.stateMu.Unlock()

		// Best-effort send of session.close before closing the socket.
		s.writeMu.Lock()
		alreadyClosed := s.closed
		s.closed = true
		if !alreadyClosed {
			closeMsg, marshalErr := json.Marshal(mapRealtimeSessionCloseMsg{
				Type:   "session.close",
				Reason: reason,
			})
			if marshalErr == nil {
				writeCtx, cancel := context.WithTimeout(context.Background(), time.Second)
				_ = s.conn.Write(writeCtx, websocket.MessageText, closeMsg)
				cancel()
			}
		}
		s.writeMu.Unlock()

		err := s.conn.Close(websocket.StatusNormalClosure, reason)
		s.sessionCancel()
		<-s.doneCh

		if err != nil && !isBenignWSCloseErr(err) {
			s.closeErr = err
		}
	})

	return s.closeErr
}

func (s *MAPRealtimeSession) writeJSON(ctx context.Context, payload any) error {
	raw, err := json.Marshal(payload)
	if err != nil {
		return fmt.Errorf("llm: encode realtime frame: %w", err)
	}

	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if s.closed || s.sessionCtx.Err() != nil {
		return ErrRealtimeSessionClosed
	}
	if err := s.conn.Write(ctx, websocket.MessageText, raw); err != nil {
		return fmt.Errorf("llm: write realtime frame: %w", err)
	}
	return nil
}

func (s *MAPRealtimeSession) readLoop() {
	defer close(s.doneCh)
	defer close(s.events)

	closedEmitted := false
	emitClosed := func(reason string, rawType string) {
		if closedEmitted {
			return
		}
		closedEmitted = true
		ev := RealtimeEvent{
			Type:    RealtimeEventClosed,
			Reason:  reason,
			RawType: rawType,
		}
		if s.sessionCtx.Err() != nil {
			// Avoid blocking shutdown if the consumer is no longer draining Events().
			select {
			case s.events <- ev:
			default:
			}
			return
		}
		select {
		case s.events <- ev:
		case <-s.sessionCtx.Done():
		}
	}

	for {
		msgType, data, err := s.conn.Read(s.sessionCtx)
		if err != nil {
			reason := s.getCloseReason()
			if reason == "" {
				if status := websocket.CloseStatus(err); status != -1 {
					reason = fmt.Sprintf("ws_closed_%d", status)
				} else {
					reason = err.Error()
				}
			}
			emitClosed(reason, "")
			return
		}
		if msgType != websocket.MessageText && msgType != websocket.MessageBinary {
			continue
		}

		ev, ok, terminal := parseDownstreamFrame(data)
		if !ok {
			continue
		}
		if terminal {
			emitClosed(ev.Reason, ev.RawType)
			s.writeMu.Lock()
			s.closed = true
			s.writeMu.Unlock()
			_ = s.conn.CloseNow()
			return
		}

		select {
		case s.events <- ev:
		case <-s.sessionCtx.Done():
			emitClosed(s.getCloseReason(), "")
			return
		}
	}
}

func (s *MAPRealtimeSession) getCloseReason() string {
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	return s.closeReason
}

func buildRealtimeURL(rawURL, modelID, mode string) (string, error) {
	base := strings.TrimSpace(rawURL)
	if base == "" {
		base = model.DefaultMAPRealtimeURL
	}
	u, err := url.Parse(base)
	if err != nil {
		return "", fmt.Errorf("llm: parse realtime url: %w", err)
	}
	switch strings.ToLower(u.Scheme) {
	case "http":
		u.Scheme = "ws"
	case "https":
		u.Scheme = "wss"
	case "ws", "wss":
	default:
		return "", fmt.Errorf("llm: unsupported realtime url scheme %q", u.Scheme)
	}

	q := u.Query()
	m := strings.TrimSpace(modelID)
	if m == "" {
		m = q.Get("model")
	}
	if m == "" {
		m = model.DefaultMAPRealtimeModel
	}
	q.Set("model", m)

	md := strings.TrimSpace(mode)
	if md == "" {
		md = q.Get("mode")
	}
	if md == "" {
		md = "omni"
	}
	q.Set("mode", md)

	u.RawQuery = q.Encode()
	return u.String(), nil
}

func buildSessionInitMessage(cfg RealtimeConnectConfig) (mapRealtimeSessionInitMsg, error) {
	decodingPolicy := strings.TrimSpace(cfg.DecodingPolicy)
	if decodingPolicy == "" {
		decodingPolicy = DefaultMAPRealtimeDecodingPolicy
	}

	segments := make([]mapRealtimeSegment, 0, 1)
	if cfg.SystemPrompt != "" {
		segments = append(segments, mapRealtimeSegment{
			Kind: "text",
			Text: cfg.SystemPrompt,
		})
	}

	var tools []mapRealtimeToolSpec
	if len(cfg.Tools) > 0 {
		tools = make([]mapRealtimeToolSpec, 0, len(cfg.Tools))
		for _, t := range cfg.Tools {
			params := t.ParametersJSON
			if len(params) == 0 {
				params = json.RawMessage(`{"type":"object","properties":{}}`)
			}
			tools = append(tools, mapRealtimeToolSpec{
				Type: "function",
				Function: mapRealtimeFunctionSpec{
					Name:        t.Name,
					Description: t.Description,
					Parameters:  params,
				},
			})
		}
	}

	var promptAudio *mapRealtimeTTSPromptAudio
	promptB64 := strings.TrimSpace(cfg.TTSPromptWAVBase64)
	if idx := strings.Index(promptB64, ";base64,"); idx != -1 && strings.HasPrefix(promptB64, "data:") {
		promptB64 = promptB64[idx+len(";base64,"):]
	}
	if promptB64 != "" {
		promptAudio = &mapRealtimeTTSPromptAudio{
			Source: "base64",
			Format: "wav",
			Data:   promptB64,
		}
	} else if len(cfg.TTSPromptWAV) > 0 {
		if err := ValidateWAVHeader(cfg.TTSPromptWAV); err != nil {
			return mapRealtimeSessionInitMsg{}, err
		}
		promptAudio = &mapRealtimeTTSPromptAudio{
			Source: "base64",
			Format: "wav",
			Data:   base64.StdEncoding.EncodeToString(cfg.TTSPromptWAV),
		}
	} else if cfg.GenerateAudio {
		promptAudio = &mapRealtimeTTSPromptAudio{
			Source: "base64",
			Format: "wav",
			Data:   base64.StdEncoding.EncodeToString(DefaultRealtimePromptWAV16k()),
		}
	}

	return mapRealtimeSessionInitMsg{
		Type: "session.init",
		Payload: mapRealtimeSessionInitConfig{
			FCDuplex:        true,
			ProtocolVersion: "5",
			GenerateAudio:   cfg.GenerateAudio,
			TTSPromptAudio:  promptAudio,
			System: mapRealtimeSystemConfig{
				Segments: segments,
				Tools:    tools,
			},
			Config: mapRealtimeDecodingSettings{
				DecodingPolicy:   decodingPolicy,
				AutoExecuteTools: cfg.AutoExecuteTools,
			},
		},
	}, nil
}

func waitForSessionCreated(ctx context.Context, conn *websocket.Conn) (string, error) {
	for {
		msgType, data, err := conn.Read(ctx)
		if err != nil {
			return "", fmt.Errorf("llm: waiting for session.created: %w", err)
		}
		if msgType != websocket.MessageText && msgType != websocket.MessageBinary {
			continue
		}

		var frame mapRealtimeDownstreamFrame
		if err := json.Unmarshal(data, &frame); err != nil {
			return "", fmt.Errorf("llm: decode handshake frame: %w", err)
		}

		switch frame.Type {
		case "session.queue_done":
			continue
		case "session.created":
			return extractSessionID(frame), nil
		case "error":
			return "", fmt.Errorf("%w: realtime handshake error: %s", ErrProviderHTTP, extractFrameErrorMessage(frame, data))
		case "session.closed":
			reason := strings.TrimSpace(frame.Reason)
			if reason == "" {
				reason = "closed before session.created"
			}
			return "", fmt.Errorf("%w: realtime session closed during handshake: %s", ErrProviderHTTP, reason)
		}
	}
}

func extractSessionID(frame mapRealtimeDownstreamFrame) string {
	if frame.SessionID != "" {
		return frame.SessionID
	}
	if frame.Session != nil {
		if frame.Session.ID != "" {
			return frame.Session.ID
		}
		if frame.Session.SessionID != "" {
			return frame.Session.SessionID
		}
	}
	if frame.Payload != nil {
		if frame.Payload.SessionID != "" {
			return frame.Payload.SessionID
		}
		if frame.Payload.ID != "" {
			return frame.Payload.ID
		}
	}
	return ""
}

func parseDownstreamFrame(data []byte) (RealtimeEvent, bool, bool) {
	var frame mapRealtimeDownstreamFrame
	if err := json.Unmarshal(data, &frame); err != nil {
		return RealtimeEvent{
			Type:  RealtimeEventWarning,
			Error: fmt.Sprintf("decode realtime frame: %v", err),
		}, true, false
	}

	switch frame.Type {
	case "session.queue_done":
		return RealtimeEvent{}, false, false

	case "session.created":
		return RealtimeEvent{
			Type:      RealtimeEventReady,
			SessionID: extractSessionID(frame),
			RawType:   frame.Type,
		}, true, false

	case "response.think.delta":
		text := extractStepText(frame.Steps)
		if text == "" {
			text = firstNonEmpty(frame.Text, frame.Delta)
		}
		if text == "" {
			return RealtimeEvent{}, false, false
		}
		return RealtimeEvent{
			Type:    RealtimeEventThinkDelta,
			Text:    text,
			RawType: frame.Type,
		}, true, false

	case "response.spoken.delta", "response.output_text.delta", "response.audio.delta":
		return parseSpokenDeltaFrame(frame)

	case "response.spoken.end":
		if frame.Reason != "turn_eos" {
			return RealtimeEvent{}, false, false
		}
		return RealtimeEvent{
			Type:    RealtimeEventTurnDone,
			Reason:  frame.Reason,
			RawType: frame.Type,
		}, true, false

	case "response.done":
		reason := strings.TrimSpace(frame.Reason)
		if reason == "" {
			reason = "done"
		}
		return RealtimeEvent{
			Type:    RealtimeEventTurnDone,
			Reason:  reason,
			RawType: frame.Type,
		}, true, false

	case "response.tool_call.done":
		return parseToolCallDoneFrame(frame), true, false

	case "response.warning", "error":
		return RealtimeEvent{
			Type:    RealtimeEventWarning,
			Error:   extractFrameErrorMessage(frame, data),
			Reason:  frame.Code,
			RawType: frame.Type,
		}, true, false

	case "session.closed":
		reason := strings.TrimSpace(frame.Reason)
		if reason == "" {
			reason = "server_closed"
		}
		return RealtimeEvent{
			Type:    RealtimeEventClosed,
			Reason:  reason,
			RawType: frame.Type,
		}, true, true

	default:
		return RealtimeEvent{}, false, false
	}
}

func parseSpokenDeltaFrame(frame mapRealtimeDownstreamFrame) (RealtimeEvent, bool, bool) {
	text := extractStepText(frame.Steps)
	if text == "" {
		if frame.Type == "response.output_text.delta" {
			text = firstNonEmpty(frame.Delta, frame.Text)
		} else {
			text = frame.Text
		}
	}

	audioB64 := firstNonEmpty(frame.AudioBase64, frame.Audio)
	if audioB64 == "" && frame.Type == "response.audio.delta" {
		audioB64 = frame.Delta
	}

	sampleRate := frame.SampleRate
	var audioBytes []byte
	if audioB64 != "" {
		decoded, err := base64.StdEncoding.DecodeString(audioB64)
		if err != nil {
			return RealtimeEvent{
				Type:    RealtimeEventWarning,
				Error:   fmt.Sprintf("decode spoken audio base64: %v", err),
				RawType: frame.Type,
			}, true, false
		}
		audioBytes = decoded
	} else {
		audioChunks := 0
		singleB64 := ""
		for _, step := range frame.Steps {
			if step.Kind != "audio" {
				continue
			}
			chunkB64 := firstNonEmpty(step.AudioBase64, step.Audio, step.Data)
			if chunkB64 == "" {
				continue
			}
			decoded, err := base64.StdEncoding.DecodeString(chunkB64)
			if err != nil {
				return RealtimeEvent{
					Type:    RealtimeEventWarning,
					Error:   fmt.Sprintf("decode step spoken audio base64: %v", err),
					RawType: frame.Type,
				}, true, false
			}
			audioBytes = append(audioBytes, decoded...)
			audioChunks++
			if audioChunks == 1 {
				singleB64 = chunkB64
			}
			if sampleRate == 0 && step.SampleRate > 0 {
				sampleRate = step.SampleRate
			}
		}
		if len(audioBytes) > 0 {
			if audioChunks == 1 {
				audioB64 = singleB64
			} else {
				// Re-encode merged raw PCM bytes so multi-chunk base64 padding never corrupts clients.
				audioB64 = base64.StdEncoding.EncodeToString(audioBytes)
			}
		}
	}

	if text == "" && len(audioBytes) == 0 {
		return RealtimeEvent{}, false, false
	}
	if sampleRate <= 0 {
		sampleRate = DefaultMAPRealtimeOutputSampleRate
	}

	return RealtimeEvent{
		Type:        RealtimeEventSpokenDelta,
		Text:        text,
		AudioBase64: audioB64,
		AudioBytes:  audioBytes,
		SampleRate:  sampleRate,
		RawType:     frame.Type,
	}, true, false
}

func parseToolCallDoneFrame(frame mapRealtimeDownstreamFrame) RealtimeEvent {
	ev := RealtimeEvent{
		Type:       RealtimeEventToolCall,
		ToolCallID: frame.ToolCallID,
		Error:      parseFlexibleError(frame.Error),
		RawType:    frame.Type,
	}

	if frame.Call != nil && strings.TrimSpace(frame.Call.Name) != "" {
		ev.ToolName = strings.TrimSpace(frame.Call.Name)
		ev.ToolArgsJSON = normalizeToolArgsJSON(frame.Call.Arguments)
		return ev
	}

	// Recover zero-argument tool calls when the server reports an empty <param name=""></param> parse error.
	if name, ok := recoverZeroArgToolCall(frame.FullText); ok {
		ev.ToolName = name
		ev.ToolArgsJSON = "{}"
		ev.Error = ""
	}
	return ev
}

func recoverZeroArgToolCall(fullText string) (string, bool) {
	trimmed := strings.TrimSpace(fullText)
	if trimmed == "" {
		return "", false
	}
	m := zeroArgFunctionRe.FindStringSubmatch(trimmed)
	if len(m) != 2 {
		return "", false
	}
	name := strings.TrimSpace(m[1])
	if name == "" {
		return "", false
	}
	return name, true
}

func normalizeToolArgsJSON(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "{}"
	}
	var asString string
	if err := json.Unmarshal(raw, &asString); err == nil {
		asString = strings.TrimSpace(asString)
		if asString == "" {
			return "{}"
		}
		return asString
	}
	return trimmed
}

func parseFlexibleError(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return ""
	}
	var str string
	if err := json.Unmarshal(raw, &str); err == nil {
		return strings.TrimSpace(str)
	}
	var obj struct {
		Message string `json:"message"`
		Error   string `json:"error"`
		Detail  string `json:"detail"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil {
		if msg := firstNonEmpty(obj.Message, obj.Error, obj.Detail); msg != "" {
			return msg
		}
	}
	return trimmed
}

func extractFrameErrorMessage(frame mapRealtimeDownstreamFrame, raw []byte) string {
	if msg := parseFlexibleError(frame.Error); msg != "" {
		return msg
	}
	if msg := firstNonEmpty(frame.Message, frame.Warning, frame.Detail); msg != "" {
		return msg
	}
	return strings.TrimSpace(string(raw))
}

func extractStepText(steps []mapRealtimeStep) string {
	if len(steps) == 0 {
		return ""
	}
	var b strings.Builder
	for _, step := range steps {
		if step.Kind == "text" && step.Text != "" {
			b.WriteString(step.Text)
		}
	}
	return b.String()
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

func redactURLForLog(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil {
		return "<invalid-url>"
	}
	u.User = nil
	return u.String()
}

func isBenignWSCloseErr(err error) bool {
	if err == nil {
		return true
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, io.EOF) || errors.Is(err, net.ErrClosed) {
		return true
	}
	if status := websocket.CloseStatus(err); status == websocket.StatusNormalClosure || status == websocket.StatusGoingAway {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "already wrote close") ||
		strings.Contains(msg, "use of closed network connection") ||
		strings.Contains(msg, "broken pipe") ||
		strings.Contains(msg, "connection reset by peer")
}

// PCM16ToFloat32LE converts mono/interleaved int16 little-endian PCM bytes into float32 LE samples in [-1.0, 1.0).
func PCM16ToFloat32LE(pcm16Bytes []byte) ([]byte, error) {
	if len(pcm16Bytes) == 0 {
		return nil, fmt.Errorf("%w: pcm16 payload must not be empty", ErrInvalidAudio)
	}
	if len(pcm16Bytes)%2 != 0 {
		return nil, fmt.Errorf("%w: pcm16 length %d is not a multiple of 2 bytes", ErrInvalidAudio, len(pcm16Bytes))
	}
	nSamples := len(pcm16Bytes) / 2
	out := make([]byte, nSamples*4)
	for i := 0; i < nSamples; i++ {
		sample := int16(binary.LittleEndian.Uint16(pcm16Bytes[i*2 : i*2+2]))
		f := float32(sample) / 32768.0
		binary.LittleEndian.PutUint32(out[i*4:i*4+4], math.Float32bits(f))
	}
	return out, nil
}

// DefaultRealtimePromptWAV16k returns a valid 1-second 16 kHz mono PCM16 WAV reference buffer
// suitable as a default tts_prompt_audio payload when generate_audio is enabled.
func DefaultRealtimePromptWAV16k() []byte {
	samples := make([]int16, DefaultMAPRealtimeInputSampleRate)
	return encodePCM16MonoWAV(samples, DefaultMAPRealtimeInputSampleRate)
}

// ResampleWAVTo16kMono decodes a standard PCM16 WAV buffer of any sample rate (e.g. 16 kHz, 24 kHz, 44.1 kHz)
// and channel count, mixes down to mono if needed, and linearly resamples it to a 16 kHz mono PCM16 WAV.
func ResampleWAVTo16kMono(wav []byte) ([]byte, error) {
	if err := ValidateWAVHeader(wav); err != nil {
		return nil, err
	}

	var (
		fmtFound      bool
		dataFound     bool
		audioFormat   uint16
		numChannels   uint16
		sampleRate    uint32
		bitsPerSample uint16
		pcmData       []byte
	)

	offset := 12
	for offset+8 <= len(wav) {
		chunkID := string(wav[offset : offset+4])
		chunkSize := binary.LittleEndian.Uint32(wav[offset+4 : offset+8])
		dataStart := offset + 8

		var chunkEnd int
		if chunkID == "data" && chunkSize == 0xFFFFFFFF {
			chunkEnd = len(wav)
		} else {
			if uint64(dataStart)+uint64(chunkSize) > uint64(len(wav)) {
				return nil, fmt.Errorf("%w: wav chunk %q length %d exceeds buffer size %d", ErrInvalidAudio, chunkID, chunkSize, len(wav))
			}
			chunkEnd = dataStart + int(chunkSize)
		}

		chunkBody := wav[dataStart:chunkEnd]
		switch chunkID {
		case "fmt ":
			if len(chunkBody) < 16 {
				return nil, fmt.Errorf("%w: wav fmt chunk too short (%d bytes)", ErrInvalidAudio, len(chunkBody))
			}
			audioFormat = binary.LittleEndian.Uint16(chunkBody[0:2])
			numChannels = binary.LittleEndian.Uint16(chunkBody[2:4])
			sampleRate = binary.LittleEndian.Uint32(chunkBody[4:8])
			bitsPerSample = binary.LittleEndian.Uint16(chunkBody[14:16])
			fmtFound = true
		case "data":
			pcmData = chunkBody
			dataFound = true
		}

		offset = chunkEnd
		if chunkSize%2 == 1 && offset < len(wav) {
			offset++
		}
	}

	if !fmtFound || !dataFound {
		return nil, fmt.Errorf("%w: wav missing fmt or data chunk", ErrInvalidAudio)
	}
	if audioFormat != 1 {
		return nil, fmt.Errorf("%w: unsupported wav audio format %d (want PCM=1)", ErrInvalidAudio, audioFormat)
	}
	if bitsPerSample != 16 {
		return nil, fmt.Errorf("%w: unsupported wav bits_per_sample %d (want 16)", ErrInvalidAudio, bitsPerSample)
	}
	if numChannels == 0 || sampleRate == 0 {
		return nil, fmt.Errorf("%w: invalid wav channels=%d sample_rate=%d", ErrInvalidAudio, numChannels, sampleRate)
	}

	frameBytes := int(numChannels) * 2
	if len(pcmData) < frameBytes {
		return nil, fmt.Errorf("%w: wav data chunk contains no complete samples", ErrInvalidAudio)
	}
	nFrames := len(pcmData) / frameBytes
	mono := make([]float64, nFrames)
	for i := 0; i < nFrames; i++ {
		var sum float64
		base := i * frameBytes
		for ch := 0; ch < int(numChannels); ch++ {
			off := base + ch*2
			sum += float64(int16(binary.LittleEndian.Uint16(pcmData[off : off+2])))
		}
		mono[i] = sum / float64(numChannels)
	}

	const targetRate = DefaultMAPRealtimeInputSampleRate
	if sampleRate == targetRate {
		outSamples := make([]int16, nFrames)
		for i, v := range mono {
			outSamples[i] = clampInt16(math.Round(v))
		}
		return encodePCM16MonoWAV(outSamples, targetRate), nil
	}

	outLen := int(math.Round(float64(nFrames) * float64(targetRate) / float64(sampleRate)))
	if outLen < 1 {
		outLen = 1
	}
	outSamples := make([]int16, outLen)
	ratio := float64(sampleRate) / float64(targetRate)
	for i := 0; i < outLen; i++ {
		srcPos := float64(i) * ratio
		idx := int(srcPos)
		if idx >= nFrames-1 {
			outSamples[i] = clampInt16(math.Round(mono[nFrames-1]))
			continue
		}
		frac := srcPos - float64(idx)
		interp := mono[idx]*(1.0-frac) + mono[idx+1]*frac
		outSamples[i] = clampInt16(math.Round(interp))
	}

	return encodePCM16MonoWAV(outSamples, targetRate), nil
}

func clampInt16(v float64) int16 {
	if v > math.MaxInt16 {
		return math.MaxInt16
	}
	if v < math.MinInt16 {
		return math.MinInt16
	}
	return int16(v)
}

func encodePCM16MonoWAV(samples []int16, sampleRate int) []byte {
	const (
		numChannels   = 1
		bitsPerSample = 16
	)
	dataLen := len(samples) * 2
	buf := make([]byte, 44+dataLen)
	copy(buf[0:4], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:8], uint32(36+dataLen))
	copy(buf[8:12], "WAVE")
	copy(buf[12:16], "fmt ")
	binary.LittleEndian.PutUint32(buf[16:20], 16)
	binary.LittleEndian.PutUint16(buf[20:22], 1)
	binary.LittleEndian.PutUint16(buf[22:24], numChannels)
	binary.LittleEndian.PutUint32(buf[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(buf[28:32], uint32(sampleRate*numChannels*(bitsPerSample/8)))
	binary.LittleEndian.PutUint16(buf[32:34], numChannels*(bitsPerSample/8))
	binary.LittleEndian.PutUint16(buf[34:36], bitsPerSample)
	copy(buf[36:40], "data")
	binary.LittleEndian.PutUint32(buf[40:44], uint32(dataLen))
	for i, s := range samples {
		binary.LittleEndian.PutUint16(buf[44+i*2:44+i*2+2], uint16(s))
	}
	return buf
}
