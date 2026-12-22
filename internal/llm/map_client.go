package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

// MAPConfig configures the ModelBest MAP client (https://api.modelbest.cn/v1).
type MAPConfig struct {
	BaseURL     string
	APIKey      string
	ChatModel   string
	VisionModel string
	SpeechModel string
	Voice       string
	Timeout     time.Duration
	HTTPClient  *http.Client
}

// MAPClient implements Provider for ModelBest MAP (MiniCPM5 / MiniCPM-V / VoxCPM2).
// It reuses OpenAICompatClient for Chat, Vision (base64 JPEG), ToolCall, and ListModels,
// and implements MAP's SSE speech.audio.delta -> speech.audio.done streaming protocol for VoxCPM2.
type MAPClient struct {
	*OpenAICompatClient
}

// NewMAPClient creates a ModelBest MAP client defaulting BaseURL to https://api.modelbest.cn/v1.
func NewMAPClient(cfg MAPConfig) (*MAPClient, error) {
	base := strings.TrimSpace(cfg.BaseURL)
	if base == "" {
		base = model.DefaultMAPBaseURL
	}
	oai, err := NewOpenAICompatClient(OpenAICompatConfig{
		BaseURL:     base,
		APIKey:      cfg.APIKey,
		ChatModel:   cfg.ChatModel,
		VisionModel: cfg.VisionModel,
		SpeechModel: cfg.SpeechModel,
		Voice:       cfg.Voice,
		Timeout:     cfg.Timeout,
		HTTPClient:  cfg.HTTPClient,
	})
	if err != nil {
		return nil, err
	}
	return &MAPClient{OpenAICompatClient: oai}, nil
}

// Name returns "map".
func (c *MAPClient) Name() string {
	return "map"
}

type mapSpeechPayload struct {
	Model          string   `json:"model"`
	Input          string   `json:"input"`
	Voice          string   `json:"voice,omitempty"`
	ResponseFormat string   `json:"response_format,omitempty"`
	Stream         bool     `json:"stream"`
	RefAudio       string   `json:"ref_audio,omitempty"`
	RefText        string   `json:"ref_text,omitempty"`
	CFGValue       *float64 `json:"cfg_value,omitempty"`
	Denoise        *bool    `json:"denoise,omitempty"`
	DoNormalize    *bool    `json:"do_normalize,omitempty"`
}

type mapSpeechSSEData struct {
	Type  string `json:"type"`
	Audio string `json:"audio"`
	Error any    `json:"error,omitempty"`
}

// SynthesizeSpeech invokes POST /audio/speech on ModelBest MAP, sequentially decodes all
// speech.audio.delta base64 chunks until speech.audio.done, and validates the resulting WAV header.
func (c *MAPClient) SynthesizeSpeech(ctx context.Context, req SpeechRequest) (SpeechResponse, error) {
	if strings.TrimSpace(req.Input) == "" {
		return SpeechResponse{}, errors.New("llm: speech input text must not be empty")
	}
	modelID := req.Model
	if modelID == "" {
		modelID = c.speechModel
	}
	if modelID == "" {
		return SpeechResponse{}, errors.New("llm: speech model id is required for map client")
	}
	voice := req.Voice
	if voice == "" {
		voice = c.voice
	}

	payload := mapSpeechPayload{
		Model:          modelID,
		Input:          req.Input,
		Voice:          voice,
		ResponseFormat: "wav",
		Stream:         true,
		RefText:        req.RefText,
		CFGValue:       req.CFGValue,
		Denoise:        req.Denoise,
		DoNormalize:    req.DoNormalize,
	}
	if len(req.RefAudioWAV) > 0 {
		refURI, err := EncodeWAVDataURI(req.RefAudioWAV)
		if err != nil {
			return SpeechResponse{}, err
		}
		payload.RefAudio = refURI
	}

	rawBody, err := json.Marshal(payload)
	if err != nil {
		return SpeechResponse{}, fmt.Errorf("llm: encode map speech request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/audio/speech", bytes.NewReader(rawBody))
	if err != nil {
		return SpeechResponse{}, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return SpeechResponse{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return SpeechResponse{}, readHTTPError(resp)
	}

	audioWAV, err := parseMAPSpeechSSE(resp.Body)
	if err != nil {
		return SpeechResponse{}, err
	}
	if err := ValidateWAVHeader(audioWAV); err != nil {
		return SpeechResponse{}, err
	}

	return SpeechResponse{
		AudioWAV: audioWAV,
		Format:   "wav",
		Model:    modelID,
	}, nil
}

type mapSSELimits struct {
	maxAudioBytes  int
	maxLineBytes   int
	maxEventBytes  int
	maxStreamBytes int64
}

func defaultMAPSSELimits() mapSSELimits {
	return mapSSELimits{
		maxAudioBytes:  MaxSpeechResponseBytes,
		maxLineBytes:   MaxSpeechSSELineBytes,
		maxEventBytes:  MaxSpeechSSEEventBytes,
		maxStreamBytes: MaxSpeechSSEStreamBytes,
	}
}

var errSSEStreamLimitExceeded = errors.New("sse stream byte limit exceeded")

type boundedStreamReader struct {
	r     io.Reader
	limit int64
	read  int64
}

func (b *boundedStreamReader) Read(p []byte) (int, error) {
	if b.read > b.limit {
		return 0, errSSEStreamLimitExceeded
	}
	remaining := b.limit - b.read + 1
	if int64(len(p)) > remaining {
		p = p[:int(remaining)]
	}
	n, err := b.r.Read(p)
	b.read += int64(n)
	if b.read > b.limit {
		return n, errSSEStreamLimitExceeded
	}
	return n, err
}

// readBoundedLine reads one '\n'-delimited line without exceeding maxBytes in memory.
func readBoundedLine(reader *bufio.Reader, maxBytes int) (string, error) {
	var buf []byte
	for {
		frag, err := reader.ReadSlice('\n')
		if len(buf)+len(frag) > maxBytes {
			return "", fmt.Errorf("%w: sse line exceeded %d bytes", ErrInvalidAudio, maxBytes)
		}
		buf = append(buf, frag...)
		if err == nil {
			return string(buf), nil
		}
		if errors.Is(err, bufio.ErrBufferFull) {
			continue
		}
		return string(buf), err
	}
}

// estimatedBase64DecodedLen computes the decoded byte length before allocating or decoding.
func estimatedBase64DecodedLen(s string) int {
	n := len(s)
	if n == 0 {
		return 0
	}
	est := base64.StdEncoding.DecodedLen(n)
	if strings.HasSuffix(s, "==") {
		est -= 2
	} else if strings.HasSuffix(s, "=") {
		est--
	}
	if est < 0 {
		return 0
	}
	return est
}

// parseMAPSpeechSSE reads SSE frames line-by-line, concatenating speech.audio.delta payloads
// in order until speech.audio.done is observed.
func parseMAPSpeechSSE(r io.Reader) ([]byte, error) {
	return parseMAPSpeechSSEWithLimits(r, defaultMAPSSELimits())
}

func parseMAPSpeechSSEWithLimits(r io.Reader, limits mapSSELimits) ([]byte, error) {
	limited := &boundedStreamReader{
		r:     r,
		limit: limits.maxStreamBytes,
	}
	bufSize := 64 * 1024
	if limits.maxLineBytes > 0 && limits.maxLineBytes < bufSize {
		bufSize = limits.maxLineBytes
	}
	if bufSize < 256 {
		bufSize = 256
	}
	reader := bufio.NewReaderSize(limited, bufSize)
	var out bytes.Buffer
	var eventName string
	var dataLines []string
	eventBytes := 0
	doneSeen := false

	flushEvent := func() error {
		if len(dataLines) == 0 {
			eventName = ""
			eventBytes = 0
			return nil
		}
		raw := strings.TrimSpace(strings.Join(dataLines, "\n"))
		ev := eventName
		eventName = ""
		dataLines = dataLines[:0]
		eventBytes = 0

		if raw == "" || raw == "[DONE]" {
			if ev == "speech.audio.done" || raw == "[DONE]" {
				doneSeen = true
			}
			return nil
		}

		var msg mapSpeechSSEData
		if err := json.Unmarshal([]byte(raw), &msg); err != nil {
			return fmt.Errorf("llm: parse map speech sse payload: %w", err)
		}
		typ := msg.Type
		if typ == "" {
			typ = ev
		}

		switch typ {
		case "speech.audio.delta":
			if msg.Audio == "" {
				return nil
			}
			// Check estimated decoded size before allocating/decoding base64.
			estLen := estimatedBase64DecodedLen(msg.Audio)
			if out.Len()+estLen > limits.maxAudioBytes {
				return fmt.Errorf("%w: sse speech payload exceeded %d bytes", ErrInvalidAudio, limits.maxAudioBytes)
			}
			chunk, err := base64.StdEncoding.DecodeString(msg.Audio)
			if err != nil {
				return fmt.Errorf("%w: decode speech.audio.delta base64: %v", ErrInvalidAudio, err)
			}
			if out.Len()+len(chunk) > limits.maxAudioBytes {
				return fmt.Errorf("%w: sse speech payload exceeded %d bytes", ErrInvalidAudio, limits.maxAudioBytes)
			}
			out.Write(chunk)
		case "speech.audio.done":
			doneSeen = true
		case "error":
			return fmt.Errorf("%w: sse error event: %s", ErrProviderHTTP, raw)
		default:
			if msg.Error != nil {
				return fmt.Errorf("%w: sse error payload: %s", ErrProviderHTTP, raw)
			}
		}
		return nil
	}

	for {
		line, err := readBoundedLine(reader, limits.maxLineBytes)
		if err != nil && !errors.Is(err, io.EOF) {
			if errors.Is(err, errSSEStreamLimitExceeded) {
				return nil, fmt.Errorf("%w: sse response stream exceeded %d bytes", ErrInvalidAudio, limits.maxStreamBytes)
			}
			if errors.Is(err, ErrInvalidAudio) {
				return nil, err
			}
			return nil, fmt.Errorf("llm: read map speech sse stream: %w", err)
		}

		trimmed := strings.TrimRight(line, "\r\n")
		switch {
		case trimmed == "":
			if flushErr := flushEvent(); flushErr != nil {
				return nil, flushErr
			}
			if doneSeen {
				return out.Bytes(), nil
			}
		case strings.HasPrefix(trimmed, ":"):
			// SSE comment / heartbeat line.
		case strings.HasPrefix(trimmed, "event:"):
			eventName = strings.TrimSpace(strings.TrimPrefix(trimmed, "event:"))
		case strings.HasPrefix(trimmed, "data:"):
			payload := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
			added := len(payload)
			if len(dataLines) > 0 {
				added++ // account for '\n' separator on join
			}
			if eventBytes+added > limits.maxEventBytes {
				return nil, fmt.Errorf("%w: sse event payload exceeded %d bytes", ErrInvalidAudio, limits.maxEventBytes)
			}
			eventBytes += added
			dataLines = append(dataLines, payload)
		}

		if errors.Is(err, io.EOF) {
			if flushErr := flushEvent(); flushErr != nil {
				return nil, flushErr
			}
			break
		}
	}

	if !doneSeen {
		return nil, fmt.Errorf("%w: stream ended before speech.audio.done", ErrIncompleteAudioStream)
	}
	return out.Bytes(), nil
}
