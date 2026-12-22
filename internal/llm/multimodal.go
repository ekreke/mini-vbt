package llm

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
)

const (
	// MaxJPEGBytes caps outbound vision frame payloads to protect board memory.
	MaxJPEGBytes = 8 * 1024 * 1024
	// MaxRefWAVBytes enforces the ModelBest MAP 5 MiB limit for reference audio cloning.
	MaxRefWAVBytes = 5 * 1024 * 1024
	// MaxSpeechResponseBytes bounds decoded TTS output size to 16 MiB.
	MaxSpeechResponseBytes = 16 * 1024 * 1024
	// MaxSpeechSSELineBytes caps a single SSE line to 512 KiB to protect board memory.
	MaxSpeechSSELineBytes = 512 * 1024
	// MaxSpeechSSEEventBytes caps cumulative data payload bytes for one SSE event to 1 MiB.
	MaxSpeechSSEEventBytes = 1 * 1024 * 1024
	// MaxSpeechSSEStreamBytes caps total raw SSE response stream bytes to 24 MiB.
	MaxSpeechSSEStreamBytes = 24 * 1024 * 1024
)

// Role identifies the speaker role in a multimodal conversation message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// PartType identifies the modality of one ContentPart.
type PartType string

const (
	PartTypeText      PartType = "text"
	PartTypeImageJPEG PartType = "image_jpeg"
	PartTypeAudioWAV  PartType = "audio_wav"
)

// ContentPart represents a single text, image, or audio element within a Message.
type ContentPart struct {
	Type       PartType `json:"type"`
	Text       string   `json:"text,omitempty"`
	ImageBytes []byte   `json:"image_bytes,omitempty"`
	AudioBytes []byte   `json:"audio_bytes,omitempty"`
}

// TextPart constructs a plain-text ContentPart.
func TextPart(text string) ContentPart {
	return ContentPart{Type: PartTypeText, Text: text}
}

// JPEGImagePart constructs a JPEG image ContentPart for vision-capable models.
func JPEGImagePart(jpegBytes []byte) ContentPart {
	return ContentPart{Type: PartTypeImageJPEG, ImageBytes: jpegBytes}
}

// ToolDefinition describes a callable tool schema exposed to the model.
type ToolDefinition struct {
	Name           string          `json:"name"`
	Description    string          `json:"description"`
	ParametersJSON json.RawMessage `json:"parameters"`
}

// ToolCall represents a structured tool invocation returned by the model.
type ToolCall struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	ArgumentsJSON string `json:"arguments"`
}

// Message represents one turn in a multimodal chat conversation.
type Message struct {
	Role       Role          `json:"role"`
	Content    []ContentPart `json:"content,omitempty"`
	ToolCallID string        `json:"tool_call_id,omitempty"`
	ToolCalls  []ToolCall    `json:"tool_calls,omitempty"`
}

// TextMessage constructs a single-part text Message.
func TextMessage(role Role, text string) Message {
	return Message{
		Role:    role,
		Content: []ContentPart{TextPart(text)},
	}
}

// TokenUsage captures optional token accounting returned by LLM endpoints.
type TokenUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// ChatRequest configures a text, vision, or tool-calling chat completion request.
type ChatRequest struct {
	Model       string           `json:"model,omitempty"`
	Messages    []Message        `json:"messages"`
	Tools       []ToolDefinition `json:"tools,omitempty"`
	MaxTokens   int              `json:"max_tokens,omitempty"`
	Temperature *float64         `json:"temperature,omitempty"`
}

// HasVisionParts reports whether any message in the request carries an image part.
func (r ChatRequest) HasVisionParts() bool {
	for _, msg := range r.Messages {
		for _, part := range msg.Content {
			if part.Type == PartTypeImageJPEG {
				return true
			}
		}
	}
	return false
}

// ChatResponse holds the assistant reply, optional tool calls, and usage stats.
type ChatResponse struct {
	Content      string     `json:"content"`
	ToolCalls    []ToolCall `json:"tool_calls,omitempty"`
	Model        string     `json:"model"`
	FinishReason string     `json:"finish_reason,omitempty"`
	Usage        TokenUsage `json:"usage,omitempty"`
}

// SpeechRequest configures text-to-speech synthesis (e.g. VoxCPM2 or OpenAI /audio/speech).
type SpeechRequest struct {
	Model          string   `json:"model,omitempty"`
	Input          string   `json:"input"`
	Voice          string   `json:"voice,omitempty"`
	ResponseFormat string   `json:"response_format,omitempty"`
	RefAudioWAV    []byte   `json:"ref_audio_wav,omitempty"`
	RefText        string   `json:"ref_text,omitempty"`
	CFGValue       *float64 `json:"cfg_value,omitempty"`
	Denoise        *bool    `json:"denoise,omitempty"`
	DoNormalize    *bool    `json:"do_normalize,omitempty"`
}

// SpeechResponse holds validated synthesized audio bytes.
type SpeechResponse struct {
	AudioWAV []byte `json:"audio_wav"`
	Format   string `json:"format"`
	Model    string `json:"model"`
}

// EncodeJPEGDataURI encodes raw JPEG bytes into a standard base64 Data URI.
func EncodeJPEGDataURI(jpegBytes []byte) (string, error) {
	if len(jpegBytes) == 0 {
		return "", errors.New("llm: jpeg payload must not be empty")
	}
	if len(jpegBytes) > MaxJPEGBytes {
		return "", fmt.Errorf("llm: jpeg payload %d bytes exceeds limit %d bytes", len(jpegBytes), MaxJPEGBytes)
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpegBytes), nil
}

// EncodeWAVDataURI validates and encodes reference WAV audio into a base64 Data URI (<= 5 MiB).
func EncodeWAVDataURI(wavBytes []byte) (string, error) {
	if err := ValidateWAVHeader(wavBytes); err != nil {
		return "", err
	}
	if len(wavBytes) > MaxRefWAVBytes {
		return "", fmt.Errorf("llm: reference wav %d bytes exceeds 5 MiB limit", len(wavBytes))
	}
	return "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(wavBytes), nil
}

// ValidateWAVHeader verifies that data begins with a valid RIFF/WAVE header (>= 44 bytes).
func ValidateWAVHeader(data []byte) error {
	if len(data) < 44 {
		return fmt.Errorf("%w: length %d < 44 bytes", ErrInvalidAudio, len(data))
	}
	if string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return fmt.Errorf("%w: missing RIFF/WAVE header magic", ErrInvalidAudio)
	}
	return nil
}

// MinimalSilenceWAV returns a valid 16kHz 16-bit mono PCM WAV buffer with short silence
// for deterministic mock responses and audio pipeline tests.
func MinimalSilenceWAV() []byte {
	const (
		sampleRate    = 16000
		numChannels   = 1
		bitsPerSample = 16
		dataLen       = 32 // 1ms of silence
	)
	buf := make([]byte, 44+dataLen)
	copy(buf[0:4], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:8], uint32(36+dataLen))
	copy(buf[8:12], "WAVE")
	copy(buf[12:16], "fmt ")
	binary.LittleEndian.PutUint32(buf[16:20], 16) // PCM fmt chunk size
	binary.LittleEndian.PutUint16(buf[20:22], 1)  // PCM format
	binary.LittleEndian.PutUint16(buf[22:24], numChannels)
	binary.LittleEndian.PutUint32(buf[24:28], sampleRate)
	binary.LittleEndian.PutUint32(buf[28:32], sampleRate*numChannels*(bitsPerSample/8))
	binary.LittleEndian.PutUint16(buf[32:34], numChannels*(bitsPerSample/8))
	binary.LittleEndian.PutUint16(buf[34:36], bitsPerSample)
	copy(buf[36:40], "data")
	binary.LittleEndian.PutUint32(buf[40:44], dataLen)
	return buf
}
