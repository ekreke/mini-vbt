package llm

import (
	"context"
	"strings"
	"sync"
)

// MockClient is a concurrency-safe in-memory Provider double for offline tests and local development.
type MockClient struct {
	mu       sync.Mutex
	ChatFn   func(ctx context.Context, req ChatRequest) (ChatResponse, error)
	SpeechFn func(ctx context.Context, req SpeechRequest) (SpeechResponse, error)
	Models   []string

	chatHistory   []ChatRequest
	speechHistory []SpeechRequest
}

// NewMockClient creates a MockClient with deterministic default responses for Chat, Vision, Audio, and ToolCall.
func NewMockClient() *MockClient {
	return &MockClient{
		Models: []string{"mock-minicpm5", "mock-minicpm-v", "mock-voxcpm2"},
	}
}

// Name returns "mock".
func (m *MockClient) Name() string {
	return "mock"
}

// Capabilities declares full multimodal support for testing.
func (m *MockClient) Capabilities() Capabilities {
	return Capabilities{
		Chat:        true,
		Vision:      true,
		AudioSpeech: true,
		ToolCall:    true,
	}
}

// Chat records the request and delegates to ChatFn or returns a deterministic coaching reply.
func (m *MockClient) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	if err := ctx.Err(); err != nil {
		return ChatResponse{}, err
	}
	m.mu.Lock()
	m.chatHistory = append(m.chatHistory, req)
	fn := m.ChatFn
	m.mu.Unlock()

	if fn != nil {
		return fn(ctx, req)
	}

	modelName := req.Model
	if modelName == "" {
		if req.HasVisionParts() {
			modelName = "mock-minicpm-v"
		} else {
			modelName = "mock-minicpm5"
		}
	}

	var b strings.Builder
	if req.HasVisionParts() {
		b.WriteString("姿态评估：躯干稳定，下蹲深度与膝踝对齐良好。")
	} else {
		b.WriteString("训练表现稳定，注意控制组间恢复并保持向心爆发发力。")
	}

	return ChatResponse{
		Content:      b.String(),
		Model:        modelName,
		FinishReason: "stop",
		Usage: TokenUsage{
			PromptTokens:     32,
			CompletionTokens: 24,
			TotalTokens:      56,
		},
	}, nil
}

// SynthesizeSpeech records the request and returns a valid minimal PCM WAV buffer by default.
func (m *MockClient) SynthesizeSpeech(ctx context.Context, req SpeechRequest) (SpeechResponse, error) {
	if err := ctx.Err(); err != nil {
		return SpeechResponse{}, err
	}
	m.mu.Lock()
	m.speechHistory = append(m.speechHistory, req)
	fn := m.SpeechFn
	m.mu.Unlock()

	if fn != nil {
		return fn(ctx, req)
	}

	modelName := req.Model
	if modelName == "" {
		modelName = "mock-voxcpm2"
	}
	return SpeechResponse{
		AudioWAV: MinimalSilenceWAV(),
		Format:   "wav",
		Model:    modelName,
	}, nil
}

// ListModels returns a copy of the configured mock model IDs.
func (m *MockClient) ListModels(ctx context.Context) ([]string, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]string, len(m.Models))
	copy(out, m.Models)
	return out, nil
}

// ChatHistory returns a copy of all ChatRequests received by this mock.
func (m *MockClient) ChatHistory() []ChatRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]ChatRequest, len(m.chatHistory))
	copy(out, m.chatHistory)
	return out
}

// SpeechHistory returns a copy of all SpeechRequests received by this mock.
func (m *MockClient) SpeechHistory() []SpeechRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]SpeechRequest, len(m.speechHistory))
	copy(out, m.speechHistory)
	return out
}
