package llm

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ekreke/mini-vbt/internal/model"
)

func TestMockClient_ChatVisionAudioAndHistory(t *testing.T) {
	ctx := context.Background()
	mc := NewMockClient()

	resp, err := mc.Chat(ctx, ChatRequest{
		Messages: []Message{
			TextMessage(RoleUser, "评估这组深蹲"),
		},
	})
	if err != nil || resp.Content == "" {
		t.Fatalf("MockClient.Chat failed: resp=%+v err=%v", resp, err)
	}

	visionResp, err := mc.Chat(ctx, ChatRequest{
		Messages: []Message{
			{
				Role: RoleUser,
				Content: []ContentPart{
					TextPart("查看关键帧"),
					JPEGImagePart([]byte{0xFF, 0xD8, 0xFF, 0xD9}),
				},
			},
		},
	})
	if err != nil || visionResp.Model != "mock-minicpm-v" {
		t.Fatalf("MockClient vision chat unexpected: resp=%+v err=%v", visionResp, err)
	}

	audioResp, err := mc.SynthesizeSpeech(ctx, SpeechRequest{Input: "请停组休息"})
	if err != nil {
		t.Fatalf("MockClient.SynthesizeSpeech failed: %v", err)
	}
	if err := ValidateWAVHeader(audioResp.AudioWAV); err != nil {
		t.Fatalf("mock WAV failed header check: %v", err)
	}
	if len(mc.ChatHistory()) != 2 || len(mc.SpeechHistory()) != 1 {
		t.Fatalf("unexpected mock history counts: chat=%d speech=%d", len(mc.ChatHistory()), len(mc.SpeechHistory()))
	}
}

func TestOpenAICompatClient_ChatVisionToolCallAndModels(t *testing.T) {
	var capturedAuth string
	var sawVisionURI bool
	var sawToolSpec bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		capturedAuth = r.Header.Get("Authorization")
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"MiniCPM5"},{"id":"MiniCPM-V"},{"id":"VoxCPM2"}]}`))
		case "/v1/chat/completions":
			var req map[string]any
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			raw, _ := json.Marshal(req)
			if strings.Contains(string(raw), "data:image/jpeg;base64,") {
				sawVisionURI = true
			}
			if _, ok := req["tools"]; ok {
				sawToolSpec = true
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"model": "MiniCPM-V",
				"choices": [{
					"finish_reason": "tool_calls",
					"message": {
						"role": "assistant",
						"content": "膝盖略内扣，建议减重并注意外展。",
						"tool_calls": [{
							"id": "call_1",
							"type": "function",
							"function": {"name": "get_recovery_advice", "arguments": "{\"current_hr_bpm\":132}"}
						}]
					}
				}],
				"usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165}
			}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	client, err := NewOpenAICompatClient(OpenAICompatConfig{
		BaseURL:     srv.URL + "/v1",
		APIKey:      "test-secret-key",
		ChatModel:   "MiniCPM5",
		VisionModel: "MiniCPM-V",
		HTTPClient:  srv.Client(),
	})
	if err != nil {
		t.Fatalf("NewOpenAICompatClient failed: %v", err)
	}

	models, err := client.ListModels(context.Background())
	if err != nil || len(models) != 3 {
		t.Fatalf("ListModels got (%v, %v), want 3 models", models, err)
	}
	if capturedAuth != "Bearer test-secret-key" {
		t.Fatalf("unexpected Authorization header: %q", capturedAuth)
	}

	resp, err := client.Chat(context.Background(), ChatRequest{
		Messages: []Message{
			{
				Role: RoleUser,
				Content: []ContentPart{
					TextPart("评估深蹲姿态"),
					JPEGImagePart([]byte{0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10}),
				},
			},
		},
		Tools: []ToolDefinition{
			{
				Name:           "get_recovery_advice",
				Description:    "Get inter-set recovery advice",
				ParametersJSON: json.RawMessage(`{"type":"object","properties":{"current_hr_bpm":{"type":"integer"}}}`),
			},
		},
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if !sawVisionURI || !sawToolSpec {
		t.Fatalf("expected vision Data URI (%v) and tool spec (%v) in wire payload", sawVisionURI, sawToolSpec)
	}
	if len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Name != "get_recovery_advice" {
		t.Fatalf("unexpected tool calls: %+v", resp.ToolCalls)
	}
	if resp.Usage.TotalTokens != 165 {
		t.Fatalf("unexpected token usage: %+v", resp.Usage)
	}
}

func TestMAPClient_VoxCPM2SSEReassemblyAndErrorHandling(t *testing.T) {
	fullWAV := MinimalSilenceWAV()
	// Split the valid WAV into 3 uneven chunks to verify ordered SSE reassembly.
	c1 := base64.StdEncoding.EncodeToString(fullWAV[:15])
	c2 := base64.StdEncoding.EncodeToString(fullWAV[15:44])
	c3 := base64.StdEncoding.EncodeToString(fullWAV[44:])

	t.Run("ordered_sse_wav_success", func(t *testing.T) {
		var sawStreamTrue bool
		var sawRefAudioURI bool
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/audio/speech" {
				http.NotFound(w, r)
				return
			}
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			if s, ok := body["stream"].(bool); ok && s {
				sawStreamTrue = true
			}
			if ra, ok := body["ref_audio"].(string); ok && strings.HasPrefix(ra, "data:audio/wav;base64,") {
				sawRefAudioURI = true
			}

			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprintf(w, "event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":%q}\n\n", c1)
			_, _ = fmt.Fprintf(w, "event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":%q}\n\n", c2)
			_, _ = fmt.Fprintf(w, "event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":%q}\n\n", c3)
			_, _ = fmt.Fprint(w, "event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\"}\n\n")
		}))
		defer srv.Close()

		client, err := NewMAPClient(MAPConfig{
			BaseURL:     srv.URL + "/v1",
			APIKey:      "map-test-key",
			SpeechModel: "VoxCPM2",
			HTTPClient:  srv.Client(),
		})
		if err != nil {
			t.Fatalf("NewMAPClient failed: %v", err)
		}

		res, err := client.SynthesizeSpeech(context.Background(), SpeechRequest{
			Input:       "(干脆、简短)速度流失达到20%，建议停组休息。",
			RefAudioWAV: fullWAV,
			RefText:     "测试参考文本",
		})
		if err != nil {
			t.Fatalf("MAPClient.SynthesizeSpeech failed: %v", err)
		}
		if !sawStreamTrue || !sawRefAudioURI {
			t.Fatalf("expected stream=true (%v) and ref_audio Data URI (%v)", sawStreamTrue, sawRefAudioURI)
		}
		if len(res.AudioWAV) != len(fullWAV) {
			t.Fatalf("reassembled WAV length got %d, want %d", len(res.AudioWAV), len(fullWAV))
		}
		if err := ValidateWAVHeader(res.AudioWAV); err != nil {
			t.Fatalf("reassembled WAV header invalid: %v", err)
		}
	})

	t.Run("incomplete_stream_missing_done", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprintf(w, "event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":%q}\n\n", c1)
		}))
		defer srv.Close()

		client, _ := NewMAPClient(MAPConfig{
			BaseURL:     srv.URL + "/v1",
			APIKey:      "map-test-key",
			SpeechModel: "VoxCPM2",
			HTTPClient:  srv.Client(),
		})
		_, err := client.SynthesizeSpeech(context.Background(), SpeechRequest{Input: "测试截断流"})
		if !errors.Is(err, ErrIncompleteAudioStream) {
			t.Fatalf("expected ErrIncompleteAudioStream, got %v", err)
		}
	})

	t.Run("corrupted_wav_header_rejected", func(t *testing.T) {
		badChunk := base64.StdEncoding.EncodeToString([]byte("NOT_A_WAV_HEADER_012345678901234567890123456789"))
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprintf(w, "event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":%q}\n\n", badChunk)
			_, _ = fmt.Fprint(w, "event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\"}\n\n")
		}))
		defer srv.Close()

		client, _ := NewMAPClient(MAPConfig{
			BaseURL:     srv.URL + "/v1",
			APIKey:      "map-test-key",
			SpeechModel: "VoxCPM2",
			HTTPClient:  srv.Client(),
		})
		_, err := client.SynthesizeSpeech(context.Background(), SpeechRequest{Input: "测试坏WAV"})
		if !errors.Is(err, ErrInvalidAudio) {
			t.Fatalf("expected ErrInvalidAudio, got %v", err)
		}
	})

	t.Run("http_401_does_not_leak_key", func(t *testing.T) {
		secret := "super-secret-api-key-999"
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, `{"error":"invalid_api_key"}`, http.StatusUnauthorized)
		}))
		defer srv.Close()

		client, _ := NewMAPClient(MAPConfig{
			BaseURL:    srv.URL + "/v1",
			APIKey:     secret,
			ChatModel:  "MiniCPM5",
			HTTPClient: srv.Client(),
		})
		_, err := client.Chat(context.Background(), ChatRequest{
			Messages: []Message{TextMessage(RoleUser, "hi")},
		})
		if !errors.Is(err, ErrProviderHTTP) {
			t.Fatalf("expected ErrProviderHTTP, got %v", err)
		}
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("error message leaked api key: %v", err)
		}
	})
}

func TestNewProvider_Factory(t *testing.T) {
	p, err := NewProvider(model.DefaultLLMConfig(), "")
	if err != nil || p.Name() != "mock" {
		t.Fatalf("default provider got (%v, %v), want mock", p, err)
	}

	mapCfg := model.DefaultLLMConfig()
	mapCfg.Provider = model.LLMProviderMAP
	mapCfg.APIKeyEnv = ""
	if _, err := NewProvider(mapCfg, ""); !errors.Is(err, ErrMissingAPIKey) {
		t.Fatalf("expected ErrMissingAPIKey for MAP without key, got %v", err)
	}
}

func TestMAPClient_SSEMemoryBounds(t *testing.T) {
	t.Run("line_length_limit", func(t *testing.T) {
		longLine := "data: " + strings.Repeat("a", 512) + "\n\n"
		_, err := parseMAPSpeechSSEWithLimits(strings.NewReader(longLine), mapSSELimits{
			maxAudioBytes:  4096,
			maxLineBytes:   256,
			maxEventBytes:  4096,
			maxStreamBytes: 8192,
		})
		if !errors.Is(err, ErrInvalidAudio) {
			t.Fatalf("expected ErrInvalidAudio on oversized SSE line, got %v", err)
		}
	})

	t.Run("event_cumulative_limit", func(t *testing.T) {
		var b strings.Builder
		for i := 0; i < 6; i++ {
			b.WriteString("data: " + strings.Repeat("x", 60) + "\n")
		}
		b.WriteString("\n")
		_, err := parseMAPSpeechSSEWithLimits(strings.NewReader(b.String()), mapSSELimits{
			maxAudioBytes:  4096,
			maxLineBytes:   256,
			maxEventBytes:  256,
			maxStreamBytes: 8192,
		})
		if !errors.Is(err, ErrInvalidAudio) {
			t.Fatalf("expected ErrInvalidAudio on oversized cumulative SSE event, got %v", err)
		}
	})

	t.Run("total_stream_limit", func(t *testing.T) {
		// Repeated comment heartbeats exceeding total stream budget must fail fast.
		heartbeat := strings.Repeat(": keep-alive\n", 100)
		_, err := parseMAPSpeechSSEWithLimits(strings.NewReader(heartbeat), mapSSELimits{
			maxAudioBytes:  4096,
			maxLineBytes:   256,
			maxEventBytes:  512,
			maxStreamBytes: 300,
		})
		if !errors.Is(err, ErrInvalidAudio) {
			t.Fatalf("expected ErrInvalidAudio on oversized SSE stream, got %v", err)
		}
	})

	t.Run("pre_decode_base64_limit", func(t *testing.T) {
		// 120 raw bytes encodes to 160 base64 chars; maxAudioBytes=64 must reject before decoding.
		chunkB64 := base64.StdEncoding.EncodeToString(make([]byte, 120))
		frame := fmt.Sprintf("event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":%q}\n\nevent: speech.audio.done\ndata: {\"type\":\"speech.audio.done\"}\n\n", chunkB64)
		_, err := parseMAPSpeechSSEWithLimits(strings.NewReader(frame), mapSSELimits{
			maxAudioBytes:  64,
			maxLineBytes:   1024,
			maxEventBytes:  1024,
			maxStreamBytes: 4096,
		})
		if !errors.Is(err, ErrInvalidAudio) {
			t.Fatalf("expected ErrInvalidAudio before decoding oversized base64 chunk, got %v", err)
		}
	})
}
