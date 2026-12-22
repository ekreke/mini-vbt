package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// OpenAICompatConfig configures a generic OpenAI-compatible multimodal LLM client.
type OpenAICompatConfig struct {
	BaseURL     string
	APIKey      string
	ChatModel   string
	VisionModel string
	SpeechModel string
	Voice       string
	Timeout     time.Duration
	HTTPClient  *http.Client
}

// OpenAICompatClient implements Provider against standard OpenAI-compatible REST endpoints:
// POST /chat/completions, POST /audio/speech, and GET /models.
type OpenAICompatClient struct {
	baseURL     string
	apiKey      string
	chatModel   string
	visionModel string
	speechModel string
	voice       string
	httpClient  *http.Client
}

// NewOpenAICompatClient validates cfg and creates an OpenAICompatClient with TLS verification intact.
func NewOpenAICompatClient(cfg OpenAICompatConfig) (*OpenAICompatClient, error) {
	base := strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	if base == "" {
		return nil, errors.New("llm: openai_compat base_url must not be empty")
	}
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, ErrMissingAPIKey
	}
	hc := cfg.HTTPClient
	if hc == nil {
		timeout := cfg.Timeout
		if timeout <= 0 {
			timeout = 15 * time.Second
		}
		hc = &http.Client{Timeout: timeout}
	}
	voice := cfg.Voice
	if voice == "" {
		voice = "default"
	}
	return &OpenAICompatClient{
		baseURL:     base,
		apiKey:      cfg.APIKey,
		chatModel:   cfg.ChatModel,
		visionModel: cfg.VisionModel,
		speechModel: cfg.SpeechModel,
		voice:       voice,
		httpClient:  hc,
	}, nil
}

// Name returns "openai_compat".
func (c *OpenAICompatClient) Name() string {
	return "openai_compat"
}

// Capabilities reports multimodal capabilities supported by OpenAI-compatible endpoints.
func (c *OpenAICompatClient) Capabilities() Capabilities {
	return Capabilities{
		Chat:        true,
		Vision:      true,
		AudioSpeech: true,
		ToolCall:    true,
	}
}

type oaiChatPayload struct {
	Model       string         `json:"model"`
	Messages    []oaiMessage   `json:"messages"`
	Tools       []oaiToolSpec  `json:"tools,omitempty"`
	MaxTokens   int            `json:"max_tokens,omitempty"`
	Temperature *float64       `json:"temperature,omitempty"`
}

type oaiMessage struct {
	Role       string        `json:"role"`
	Content    any           `json:"content,omitempty"`
	ToolCallID string        `json:"tool_call_id,omitempty"`
	ToolCalls  []oaiToolCall `json:"tool_calls,omitempty"`
}

type oaiContentPart struct {
	Type     string       `json:"type"`
	Text     string       `json:"text,omitempty"`
	ImageURL *oaiImageURL `json:"image_url,omitempty"`
}

type oaiImageURL struct {
	URL string `json:"url"`
}

type oaiToolSpec struct {
	Type     string          `json:"type"`
	Function oaiFunctionSpec `json:"function"`
}

type oaiFunctionSpec struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type oaiToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type oaiChatResponse struct {
	Model   string `json:"model"`
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Role      string        `json:"role"`
			Content   string        `json:"content"`
			ToolCalls []oaiToolCall `json:"tool_calls"`
		} `json:"message"`
	} `json:"choices"`
	Usage TokenUsage `json:"usage"`
}

// Chat sends a text, vision (base64 JPEG), or tool-calling request to /chat/completions.
func (c *OpenAICompatClient) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	if len(req.Messages) == 0 {
		return ChatResponse{}, errors.New("llm: chat messages must not be empty")
	}

	modelID := req.Model
	if modelID == "" {
		if req.HasVisionParts() && c.visionModel != "" {
			modelID = c.visionModel
		} else {
			modelID = c.chatModel
		}
	}
	if modelID == "" {
		return ChatResponse{}, errors.New("llm: model id is required for chat request")
	}

	wireMsgs := make([]oaiMessage, 0, len(req.Messages))
	for _, msg := range req.Messages {
		wm, err := encodeOAIMessage(msg)
		if err != nil {
			return ChatResponse{}, err
		}
		wireMsgs = append(wireMsgs, wm)
	}

	var wireTools []oaiToolSpec
	if len(req.Tools) > 0 {
		wireTools = make([]oaiToolSpec, 0, len(req.Tools))
		for _, td := range req.Tools {
			wireTools = append(wireTools, oaiToolSpec{
				Type: "function",
				Function: oaiFunctionSpec{
					Name:        td.Name,
					Description: td.Description,
					Parameters:  td.ParametersJSON,
				},
			})
		}
	}

	payload := oaiChatPayload{
		Model:       modelID,
		Messages:    wireMsgs,
		Tools:       wireTools,
		MaxTokens:   req.MaxTokens,
		Temperature: req.Temperature,
	}

	respBody, err := c.doJSONRequest(ctx, http.MethodPost, "/chat/completions", payload)
	if err != nil {
		return ChatResponse{}, err
	}

	var parsed oaiChatResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return ChatResponse{}, fmt.Errorf("llm: decode chat response: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return ChatResponse{}, errors.New("llm: empty choices in chat response")
	}

	choice := parsed.Choices[0]
	out := ChatResponse{
		Content:      choice.Message.Content,
		Model:        parsed.Model,
		FinishReason: choice.FinishReason,
		Usage:        parsed.Usage,
	}
	if out.Model == "" {
		out.Model = modelID
	}
	if len(choice.Message.ToolCalls) > 0 {
		out.ToolCalls = make([]ToolCall, 0, len(choice.Message.ToolCalls))
		for _, tc := range choice.Message.ToolCalls {
			out.ToolCalls = append(out.ToolCalls, ToolCall{
				ID:            tc.ID,
				Name:          tc.Function.Name,
				ArgumentsJSON: tc.Function.Arguments,
			})
		}
	}
	return out, nil
}

// SynthesizeSpeech calls the standard OpenAI binary /audio/speech endpoint and validates WAV output.
func (c *OpenAICompatClient) SynthesizeSpeech(ctx context.Context, req SpeechRequest) (SpeechResponse, error) {
	if strings.TrimSpace(req.Input) == "" {
		return SpeechResponse{}, errors.New("llm: speech input text must not be empty")
	}
	modelID := req.Model
	if modelID == "" {
		modelID = c.speechModel
	}
	if modelID == "" {
		return SpeechResponse{}, errors.New("llm: speech model id is required")
	}
	voice := req.Voice
	if voice == "" {
		voice = c.voice
	}
	format := req.ResponseFormat
	if format == "" {
		format = "wav"
	}

	payload := map[string]any{
		"model":           modelID,
		"input":           req.Input,
		"voice":           voice,
		"response_format": format,
	}
	rawBody, err := json.Marshal(payload)
	if err != nil {
		return SpeechResponse{}, fmt.Errorf("llm: encode speech request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/audio/speech", bytes.NewReader(rawBody))
	if err != nil {
		return SpeechResponse{}, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return SpeechResponse{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return SpeechResponse{}, readHTTPError(resp)
	}

	audioBytes, err := io.ReadAll(io.LimitReader(resp.Body, MaxSpeechResponseBytes+1))
	if err != nil {
		return SpeechResponse{}, fmt.Errorf("llm: read speech audio: %w", err)
	}
	if len(audioBytes) > MaxSpeechResponseBytes {
		return SpeechResponse{}, fmt.Errorf("%w: response exceeded %d bytes", ErrInvalidAudio, MaxSpeechResponseBytes)
	}
	if format == "wav" {
		if err := ValidateWAVHeader(audioBytes); err != nil {
			return SpeechResponse{}, err
		}
	}

	return SpeechResponse{
		AudioWAV: audioBytes,
		Format:   format,
		Model:    modelID,
	}, nil
}

// ListModels queries GET /models and returns available model identifiers.
func (c *OpenAICompatClient) ListModels(ctx context.Context) ([]string, error) {
	body, err := c.doJSONRequest(ctx, http.MethodGet, "/models", nil)
	if err != nil {
		return nil, err
	}
	var parsed struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("llm: decode models response: %w", err)
	}
	ids := make([]string, 0, len(parsed.Data))
	for _, item := range parsed.Data {
		if item.ID != "" {
			ids = append(ids, item.ID)
		}
	}
	return ids, nil
}

func (c *OpenAICompatClient) doJSONRequest(ctx context.Context, method, path string, payload any) ([]byte, error) {
	var bodyReader io.Reader
	if payload != nil {
		raw, err := json.Marshal(payload)
		if err != nil {
			return nil, fmt.Errorf("llm: marshal request: %w", err)
		}
		bodyReader = bytes.NewReader(raw)
	}

	httpReq, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, bodyReader)
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	if payload != nil {
		httpReq.Header.Set("Content-Type", "application/json")
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, readHTTPError(resp)
	}

	const maxJSONBytes = 4 * 1024 * 1024
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, maxJSONBytes+1))
	if err != nil {
		return nil, fmt.Errorf("llm: read response body: %w", err)
	}
	if len(respBody) > maxJSONBytes {
		return nil, fmt.Errorf("llm: response body exceeded %d bytes", maxJSONBytes)
	}
	return respBody, nil
}

func readHTTPError(resp *http.Response) error {
	const maxErrBody = 4096
	snippet, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrBody))
	return &ProviderHTTPError{
		StatusCode: resp.StatusCode,
		Body:       strings.TrimSpace(string(snippet)),
	}
}

func encodeOAIMessage(msg Message) (oaiMessage, error) {
	wm := oaiMessage{
		Role:       string(msg.Role),
		ToolCallID: msg.ToolCallID,
	}
	if len(msg.ToolCalls) > 0 {
		wm.ToolCalls = make([]oaiToolCall, 0, len(msg.ToolCalls))
		for _, tc := range msg.ToolCalls {
			var otc oaiToolCall
			otc.ID = tc.ID
			otc.Type = "function"
			otc.Function.Name = tc.Name
			otc.Function.Arguments = tc.ArgumentsJSON
			wm.ToolCalls = append(wm.ToolCalls, otc)
		}
	}

	if len(msg.Content) == 0 {
		return wm, nil
	}
	if len(msg.Content) == 1 && msg.Content[0].Type == PartTypeText {
		wm.Content = msg.Content[0].Text
		return wm, nil
	}

	parts := make([]oaiContentPart, 0, len(msg.Content))
	for _, p := range msg.Content {
		switch p.Type {
		case PartTypeText:
			parts = append(parts, oaiContentPart{
				Type: "text",
				Text: p.Text,
			})
		case PartTypeImageJPEG:
			uri, err := EncodeJPEGDataURI(p.ImageBytes)
			if err != nil {
				return oaiMessage{}, err
			}
			parts = append(parts, oaiContentPart{
				Type:     "image_url",
				ImageURL: &oaiImageURL{URL: uri},
			})
		default:
			return oaiMessage{}, fmt.Errorf("%w: message part type %q", ErrUnsupportedCapability, p.Type)
		}
	}
	wm.Content = parts
	return wm, nil
}
