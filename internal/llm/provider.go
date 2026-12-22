package llm

import (
	"context"
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

var (
	// ErrUnsupportedCapability indicates the selected provider does not support the requested modality.
	ErrUnsupportedCapability = errors.New("llm: unsupported capability")
	// ErrMissingAPIKey indicates an authenticated remote provider was constructed without an API key.
	ErrMissingAPIKey = errors.New("llm: missing api key")
	// ErrInvalidAudio indicates synthesized or reference audio failed WAV integrity checks.
	ErrInvalidAudio = errors.New("llm: invalid audio payload")
	// ErrIncompleteAudioStream indicates an SSE speech stream ended before speech.audio.done arrived.
	ErrIncompleteAudioStream = errors.New("llm: incomplete sse speech stream")
	// ErrProviderHTTP wraps non-2xx HTTP responses from remote model endpoints.
	ErrProviderHTTP = errors.New("llm: provider http error")
)

// Capabilities declares which multimodal features a Provider supports.
type Capabilities struct {
	Chat        bool
	Vision      bool
	AudioSpeech bool
	ToolCall    bool
}

// Provider is the unified multimodal LLM interface abstracting ModelBest MAP, OpenAI-compatible
// backends, and local test doubles.
type Provider interface {
	// Name returns a stable short identifier for logging and diagnostics.
	Name() string
	// Capabilities reports supported modalities for this provider.
	Capabilities() Capabilities
	// Chat executes text, vision (base64 JPEG), or tool-calling inference.
	Chat(ctx context.Context, req ChatRequest) (ChatResponse, error)
	// SynthesizeSpeech converts text to validated WAV audio.
	SynthesizeSpeech(ctx context.Context, req SpeechRequest) (SpeechResponse, error)
	// ListModels queries the provider for available model IDs.
	ListModels(ctx context.Context) ([]string, error)
}

// ProviderHTTPError provides structured HTTP failure details without leaking credentials.
type ProviderHTTPError struct {
	StatusCode int
	Body       string
}

func (e *ProviderHTTPError) Error() string {
	return fmt.Sprintf("%s: status %d: %s", ErrProviderHTTP.Error(), e.StatusCode, e.Body)
}

func (e *ProviderHTTPError) Unwrap() error {
	return ErrProviderHTTP
}

// NewProvider constructs a Provider from LLMConfig. If apiKey is empty and cfg.APIKeyEnv is set,
// NewProvider reads the credential from the named environment variable.
func NewProvider(cfg model.LLMConfig, apiKey string) (Provider, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if apiKey == "" && cfg.APIKeyEnv != "" {
		apiKey = os.Getenv(cfg.APIKeyEnv)
	}
	timeout := time.Duration(cfg.TimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = 15 * time.Second
	}

	switch cfg.Provider {
	case "", model.LLMProviderMock:
		return NewMockClient(), nil
	case model.LLMProviderMAP:
		return NewMAPClient(MAPConfig{
			BaseURL:     cfg.BaseURL,
			APIKey:      apiKey,
			ChatModel:   cfg.ChatModel,
			VisionModel: cfg.VisionModel,
			SpeechModel: cfg.SpeechModel,
			Voice:       cfg.Voice,
			Timeout:     timeout,
		})
	case model.LLMProviderOpenAICompat:
		return NewOpenAICompatClient(OpenAICompatConfig{
			BaseURL:     cfg.BaseURL,
			APIKey:      apiKey,
			ChatModel:   cfg.ChatModel,
			VisionModel: cfg.VisionModel,
			SpeechModel: cfg.SpeechModel,
			Voice:       cfg.Voice,
			Timeout:     timeout,
		})
	default:
		return nil, fmt.Errorf("llm: unsupported provider %q", cfg.Provider)
	}
}
