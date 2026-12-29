package coach

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/audio"
	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/harness"
	"github.com/ekreke/mini-vbt/internal/health"
	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
)

// fakeMultimodalProvider simulates a remote MAP-like LLM provider supporting Chat, Vision, ToolCall, and TTS.
type fakeMultimodalProvider struct {
	mu           sync.Mutex
	name         string
	caps         llm.Capabilities
	chatFn       func(ctx context.Context, callIdx int, req llm.ChatRequest) (llm.ChatResponse, error)
	speechFn     func(ctx context.Context, req llm.SpeechRequest) (llm.SpeechResponse, error)
	chatRequests []llm.ChatRequest
	speechReqs   []llm.SpeechRequest
}

func newFakeProvider(chatFn func(ctx context.Context, callIdx int, req llm.ChatRequest) (llm.ChatResponse, error)) *fakeMultimodalProvider {
	return &fakeMultimodalProvider{
		name: "fake-map",
		caps: llm.Capabilities{
			Chat:        true,
			Vision:      true,
			AudioSpeech: true,
			ToolCall:    true,
		},
		chatFn: chatFn,
	}
}

func (f *fakeMultimodalProvider) Name() string {
	if f.name == "" {
		return "fake-map"
	}
	return f.name
}

func (f *fakeMultimodalProvider) Capabilities() llm.Capabilities {
	return f.caps
}

func (f *fakeMultimodalProvider) Chat(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
	f.mu.Lock()
	idx := len(f.chatRequests)
	f.chatRequests = append(f.chatRequests, req)
	fn := f.chatFn
	f.mu.Unlock()

	if fn != nil {
		return fn(ctx, idx, req)
	}
	return llm.ChatResponse{
		Content: "测试回复",
		Model:   "MiniCPM5-15B-A2.5B",
	}, nil
}

func (f *fakeMultimodalProvider) SynthesizeSpeech(ctx context.Context, req llm.SpeechRequest) (llm.SpeechResponse, error) {
	f.mu.Lock()
	f.speechReqs = append(f.speechReqs, req)
	fn := f.speechFn
	f.mu.Unlock()

	if fn != nil {
		return fn(ctx, req)
	}
	return llm.SpeechResponse{
		AudioWAV: llm.MinimalSilenceWAV(),
		Format:   "wav",
		Model:    "VoxCPM2",
	}, nil
}

func (f *fakeMultimodalProvider) ListModels(_ context.Context) ([]string, error) {
	return []string{"MiniCPM5-15B-A2.5B", "MiniCPM-V-4.7-35B-A3B", "VoxCPM2"}, nil
}

func (f *fakeMultimodalProvider) Requests() []llm.ChatRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]llm.ChatRequest, len(f.chatRequests))
	copy(out, f.chatRequests)
	return out
}

func (f *fakeMultimodalProvider) SpeechCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.speechReqs)
}

type agentTestEnv struct {
	mgr       *session.Manager
	registry  *harness.Registry
	keyframes *KeyframeStore
	bus       *EventBus
	audioDisp *audio.Dispatcher
	healthSvc *health.Service
	cleanup   func()
}

func newAgentTestEnv(t *testing.T, llmProv llm.Provider) *agentTestEnv {
	t.Helper()
	ctx := context.Background()

	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := session.NewManager(store, session.WithClock(clk))
	if err != nil {
		_ = store.Close()
		t.Fatalf("NewManager failed: %v", err)
	}

	reg, err := harness.NewRegistry(mgr, nil)
	if err != nil {
		_ = store.Close()
		t.Fatalf("NewRegistry failed: %v", err)
	}

	healthCfg := model.DefaultGoogleHealthConfig()
	healthCfg.Provider = model.GoogleHealthProviderMock
	healthCfg.StateFile = filepath.Join(t.TempDir(), "health_state.json")
	healthSvc, err := health.NewService(healthCfg)
	if err != nil {
		_ = store.Close()
		t.Fatalf("health.NewService failed: %v", err)
	}

	audioCfg := model.DefaultAudioConfig()
	audioDisp := audio.NewDispatcher(audioCfg, llmProv, nil)

	return &agentTestEnv{
		mgr:       mgr,
		registry:  reg,
		keyframes: NewKeyframeStore(12, 72),
		bus:       NewEventBus(),
		audioDisp: audioDisp,
		healthSvc: healthSvc,
		cleanup: func() {
			_ = audioDisp.Close()
			_ = store.Close()
		},
	}
}

func makeTestRGBFrame(w, h int, r, g, b byte) []byte {
	buf := make([]byte, w*h*3)
	for i := 0; i < len(buf); i += 3 {
		buf[i] = r
		buf[i+1] = g
		buf[i+2] = b
	}
	return buf
}

func TestCoachAgent_MultiStepToolCallLoopAndHistory(t *testing.T) {
	fake := newFakeProvider(func(_ context.Context, callIdx int, req llm.ChatRequest) (llm.ChatResponse, error) {
		switch callIdx {
		case 0:
			if len(req.Tools) == 0 {
				return llm.ChatResponse{}, errors.New("expected tools to be advertised on step 0")
			}
			return llm.ChatResponse{
				Model: "MiniCPM5-15B-A2.5B",
				ToolCalls: []llm.ToolCall{
					{
						ID:            "call-1",
						Name:          "set_config",
						ArgumentsJSON: `{"exercise":"squat","load_kg":95}`,
					},
				},
			}, nil
		case 1:
			// Verify the tool execution output from step 0 was appended as RoleTool.
			last := req.Messages[len(req.Messages)-1]
			if last.Role != llm.RoleTool || last.ToolCallID != "call-1" {
				return llm.ChatResponse{}, fmt.Errorf("expected RoleTool call-1, got role=%s id=%s", last.Role, last.ToolCallID)
			}
			return llm.ChatResponse{
				Model: "MiniCPM5-15B-A2.5B",
				ToolCalls: []llm.ToolCall{
					{
						ID:            "call-2",
						Name:          "start_set",
						ArgumentsJSON: `{"session_id":"sess-tool-1"}`,
					},
				},
			}, nil
		case 2:
			last := req.Messages[len(req.Messages)-1]
			if last.Role != llm.RoleTool || last.ToolCallID != "call-2" {
				return llm.ChatResponse{}, fmt.Errorf("expected RoleTool call-2, got role=%s id=%s", last.Role, last.ToolCallID)
			}
			return llm.ChatResponse{
				Model:   "MiniCPM5-15B-A2.5B",
				Content: "已把深蹲负荷调整到 95 kg 并为你开启第 1 组，全力向上发力！",
			}, nil
		default:
			// Follow-up turn should include prior user & assistant history messages.
			foundPriorUser := false
			foundPriorAssistant := false
			for _, m := range req.Messages {
				if m.Role == llm.RoleUser && len(m.Content) > 0 && strings.Contains(m.Content[0].Text, "95 公斤") {
					foundPriorUser = true
				}
				if m.Role == llm.RoleAssistant && len(m.Content) > 0 && strings.Contains(m.Content[0].Text, "开启第 1 组") {
					foundPriorAssistant = true
				}
			}
			if !foundPriorUser || !foundPriorAssistant {
				return llm.ChatResponse{}, errors.New("missing prior multi-turn chat history")
			}
			return llm.ChatResponse{
				Model:   "MiniCPM5-15B-A2.5B",
				Content: "收到，完成这一组后我会结合速度衰减给你下一组配重建议。",
			}, nil
		}
	})

	env := newAgentTestEnv(t, fake)
	defer env.cleanup()

	subCh, unsub := env.bus.Subscribe()
	defer unsub()

	agent := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		AudioConfig:    model.DefaultAudioConfig(),
		LLM:            fake,
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Audio:          env.audioDisp,
		Health:         env.healthSvc,
	})

	res, err := agent.Chat(context.Background(), ChatInput{
		SessionID: "sess-tool-1",
		Message:   "帮我把深蹲调到 95 公斤并开组",
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if res.FallbackUsed {
		t.Fatalf("expected LLM path, got fallback: %+v", res)
	}
	if len(res.ExecutedTools) != 2 {
		t.Fatalf("ExecutedTools len = %d, want 2 (%+v)", len(res.ExecutedTools), res.ExecutedTools)
	}
	if res.ExecutedTools[0].Name != "set_config" || res.ExecutedTools[0].Error != "" {
		t.Fatalf("unexpected first tool trace: %+v", res.ExecutedTools[0])
	}
	if res.ExecutedTools[1].Name != "start_set" || res.ExecutedTools[1].Error != "" {
		t.Fatalf("unexpected second tool trace: %+v", res.ExecutedTools[1])
	}

	if gotLoad := env.mgr.Config().LoadKg; gotLoad != 95.0 {
		t.Fatalf("mgr.Config().LoadKg = %.1f, want 95.0", gotLoad)
	}
	live := env.mgr.LiveStatus()
	if !live.SetActive || live.SessionID != "sess-tool-1" || live.SetIndex != 1 {
		t.Fatalf("unexpected live status after tool calls: %+v", live)
	}

	select {
	case ev := <-subCh:
		if ev.Kind != EventCoachReply || len(ev.ExecutedTools) != 2 {
			t.Fatalf("unexpected bus event: %+v", ev)
		}
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for EventCoachReply")
	}

	// Second turn in the same session verifies multi-turn memory.
	res2, err := agent.Chat(context.Background(), ChatInput{
		SessionID: "sess-tool-1",
		Message:   "好的，我准备好了",
	})
	if err != nil {
		t.Fatalf("second Chat failed: %v", err)
	}
	if res2.FallbackUsed || !strings.Contains(res2.Reply, "配重建议") {
		t.Fatalf("unexpected second Chat result: %+v", res2)
	}
}

func TestCoachAgent_ChatWithLiveFrameAttachmentAndSpeech(t *testing.T) {
	var seenImage []byte
	fake := newFakeProvider(func(_ context.Context, _ int, req llm.ChatRequest) (llm.ChatResponse, error) {
		if !req.HasVisionParts() {
			return llm.ChatResponse{}, errors.New("expected HasVisionParts() == true")
		}
		for _, msg := range req.Messages {
			for _, part := range msg.Content {
				if part.Type == llm.PartTypeImageJPEG {
					seenImage = append([]byte(nil), part.ImageBytes...)
				}
			}
		}
		return llm.ChatResponse{
			Model:   "MiniCPM-V-4.7-35B-A3B",
			Content: "从画面看你的躯干角度稳定，杠铃轨迹垂直。",
		}, nil
	})

	env := newAgentTestEnv(t, fake)
	defer env.cleanup()

	storedKF, err := env.keyframes.StoreRGB24(KeyframeRecord{
		SessionID: "sess-vis-1",
		SetIndex:  1,
		Tag:       KeyframeTagLive,
	}, 16, 16, makeTestRGBFrame(16, 16, 180, 90, 40))
	if err != nil {
		t.Fatalf("StoreRGB24 failed: %v", err)
	}

	agent := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		AudioConfig:    model.DefaultAudioConfig(),
		LLM:            fake,
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Audio:          env.audioDisp,
		Health:         env.healthSvc,
	})

	res, err := agent.Chat(context.Background(), ChatInput{
		SessionID:        "sess-vis-1",
		Message:          "帮我看看我现在的深蹲准备姿势",
		IncludeLiveFrame: true,
		Speak:            true,
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if !bytes.Equal(seenImage, storedKF.JPEG) {
		t.Fatalf("attached JPEG bytes mismatch: got %d bytes, want %d bytes", len(seenImage), len(storedKF.JPEG))
	}
	if len(res.KeyframeIDs) != 1 || res.KeyframeIDs[0] != storedKF.ID {
		t.Fatalf("KeyframeIDs = %v, want [%s]", res.KeyframeIDs, storedKF.ID)
	}
	if res.AudioID == "" {
		t.Fatal("expected AudioID when Speak is true")
	}
	if wav, ok := env.audioDisp.GetWAV(res.AudioID); !ok || len(wav) < 44 {
		t.Fatalf("expected cached WAV for AudioID %q, ok=%v len=%d", res.AudioID, ok, len(wav))
	}
}

func TestCoachAgent_ReviewSetWithVisionHealthReadinessAndAudio(t *testing.T) {
	var visionFramesCount int
	var promptText string
	fake := newFakeProvider(func(_ context.Context, _ int, req llm.ChatRequest) (llm.ChatResponse, error) {
		if !req.HasVisionParts() {
			return llm.ChatResponse{}, errors.New("expected vision parts in ReviewSet request")
		}
		for _, msg := range req.Messages {
			if msg.Role != llm.RoleUser {
				continue
			}
			for _, part := range msg.Content {
				if part.Type == llm.PartTypeImageJPEG {
					visionFramesCount++
				}
				if part.Type == llm.PartTypeText {
					promptText += part.Text
				}
			}
		}
		return llm.ChatResponse{
			Model:   "MiniCPM-V-4.7-35B-A3B",
			Content: "下蹲深度到位、脊柱保持中立；结合今日恢复度偏低，下一组建议适当保守并充分休息。",
		}, nil
	})

	env := newAgentTestEnv(t, fake)
	defer env.cleanup()

	// Seed low physiological readiness in healthSvc so PrescribeNextSet applies health adjustment.
	env.healthSvc.IngestLocalSnapshot(context.Background(), health.LocalIngestRequest{
		SessionID:        "sess-rev-1",
		Source:           "wearable_test",
		LatestHRBPM:      116,
		RestingHRBPM:     78,
		HRVRMSSDMS:       22.0,
		SleepDurationMin: 240,
	})

	kf1, err := env.keyframes.StoreRGB24(KeyframeRecord{
		SessionID: "sess-rev-1",
		SetIndex:  1,
		RepIndex:  1,
		Tag:       KeyframeTagRepBottom,
	}, 16, 16, makeTestRGBFrame(16, 16, 40, 120, 200))
	if err != nil {
		t.Fatalf("StoreRGB24 kf1 failed: %v", err)
	}
	kf2, err := env.keyframes.StoreRGB24(KeyframeRecord{
		SessionID: "sess-rev-1",
		SetIndex:  1,
		RepIndex:  3,
		Tag:       KeyframeTagSetEnd,
	}, 16, 16, makeTestRGBFrame(16, 16, 200, 120, 40))
	if err != nil {
		t.Fatalf("StoreRGB24 kf2 failed: %v", err)
	}

	subCh, unsub := env.bus.Subscribe()
	defer unsub()

	audioCfg := model.DefaultAudioConfig()
	audioCfg.SpeakSetReview = true

	agent := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		AudioConfig:    audioCfg,
		LLM:            fake,
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Audio:          env.audioDisp,
		Health:         env.healthSvc,
	})

	cfg := model.DefaultTrainingSetConfig()
	cfg.LoadKg = 100.0
	summary := model.SetSummary{
		SetIndex:        1,
		Exercise:        model.ExerciseSquat,
		LoadKg:          100.0,
		EffectiveReps:   5,
		MeanVelocityMPS: 0.65,
		PeakVelocityMPS: 0.92,
		VelocityLossPct: 10.5,
		VLTargetMet:     true,
	}

	ev, err := agent.ReviewSet(context.Background(), SetReviewInput{
		SessionID: "sess-rev-1",
		Config:    cfg,
		Summary:   summary,
		LatestROM: &model.ROMMeasurement{
			LeftKneeDeg:  92,
			RightKneeDeg: 94,
			SquatDepthM:  0.42,
			ValidMask:    model.ROMValidLeftKnee | model.ROMValidRightKnee | model.ROMValidSquatDepth,
		},
	})
	if err != nil {
		t.Fatalf("ReviewSet failed: %v", err)
	}

	if visionFramesCount != 2 {
		t.Fatalf("visionFramesCount = %d, want 2", visionFramesCount)
	}
	if !strings.Contains(promptText, "Google Health") || !strings.Contains(promptText, "100.0 kg") {
		t.Fatalf("expected kinematics and health readiness in vision prompt, got: %s", promptText)
	}
	if ev.Kind != EventSetReviewed {
		t.Fatalf("ev.Kind = %q, want %q", ev.Kind, EventSetReviewed)
	}
	if ev.Prescription == nil {
		t.Fatal("expected deterministic Prescription on EventSetReviewed")
	}
	if !ev.Prescription.HealthAdjusted {
		t.Fatalf("expected HealthAdjusted == true for low readiness, got %+v", ev.Prescription)
	}
	if ev.Prescription.SuggestedLoadKg >= 100.0 {
		t.Fatalf("expected conservative load reduction below 100 kg due to low readiness, got %.1f", ev.Prescription.SuggestedLoadKg)
	}
	if len(ev.KeyframeIDs) != 2 || ev.KeyframeIDs[0] != kf1.ID || ev.KeyframeIDs[1] != kf2.ID {
		t.Fatalf("KeyframeIDs = %v, want [%s %s]", ev.KeyframeIDs, kf1.ID, kf2.ID)
	}
	if ev.AudioID == "" || fake.SpeechCount() != 1 {
		t.Fatalf("expected audio synthesis via SpeakSetReview: audioID=%q speechCount=%d", ev.AudioID, fake.SpeechCount())
	}
	if ev.Toast == "" || !isPrintableASCII(ev.Toast) {
		t.Fatalf("expected printable ASCII toast, got %q", ev.Toast)
	}
	if usedVision, _ := ev.Meta["used_vision"].(bool); !usedVision {
		t.Fatalf("expected meta used_vision=true, got %+v", ev.Meta)
	}

	select {
	case published := <-subCh:
		if published.ID != ev.ID || published.Kind != EventSetReviewed {
			t.Fatalf("unexpected published event: %+v", published)
		}
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for EventSetReviewed on EventBus")
	}
}

func TestCoachAgent_ReviewSetUrgentVLAndVisionFallback(t *testing.T) {
	failing := newFakeProvider(func(_ context.Context, _ int, _ llm.ChatRequest) (llm.ChatResponse, error) {
		return llm.ChatResponse{}, errors.New("vision timeout")
	})
	env := newAgentTestEnv(t, failing)
	defer env.cleanup()

	_, _ = env.keyframes.StoreRGB24(KeyframeRecord{
		SessionID: "sess-vl",
		SetIndex:  2,
		Tag:       KeyframeTagSetEnd,
	}, 8, 8, makeTestRGBFrame(8, 8, 255, 0, 0))

	agent := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		AudioConfig:    model.AudioConfig{Mode: model.AudioModeWeb, UseCloudTTS: true, SpeakSetReview: false},
		LLM:            failing,
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Audio:          env.audioDisp,
		Health:         env.healthSvc,
	})

	cfg := model.DefaultTrainingSetConfig()
	cfg.LoadKg = 100
	cfg.VelocityLossThresholdPct = 20

	ev, err := agent.ReviewSet(context.Background(), SetReviewInput{
		SessionID: "sess-vl",
		Config:    cfg,
		Summary: model.SetSummary{
			SetIndex:        2,
			Exercise:        model.ExerciseSquat,
			LoadKg:          100,
			EffectiveReps:   6,
			MeanVelocityMPS: 0.44,
			PeakVelocityMPS: 0.72,
			VelocityLossPct: 26.0,
			VLTargetMet:     false,
		},
	})
	if err != nil {
		t.Fatalf("ReviewSet fallback failed: %v", err)
	}
	if !ev.Urgent {
		t.Fatal("expected Urgent == true when VL% exceeds threshold")
	}
	if !strings.Contains(ev.Toast, "STOP!") || !isPrintableASCII(ev.Toast) {
		t.Fatalf("expected urgent ASCII STOP toast, got %q", ev.Toast)
	}
	if ev.Text == "" || !strings.Contains(ev.Text, "下一组建议") {
		t.Fatalf("expected rule-based Chinese review text, got %q", ev.Text)
	}
	if fb, _ := ev.Meta["fallback_used"].(bool); !fb {
		t.Fatalf("expected fallback_used=true, got %+v", ev.Meta)
	}
}

func TestCoachAgent_OfflineAndMockFallbackExecutesRealTools(t *testing.T) {
	mockLLM := llm.NewMockClient()
	env := newAgentTestEnv(t, mockLLM)
	defer env.cleanup()

	// Seed initial config at 80 kg.
	if _, err := env.mgr.PatchConfig(model.TrainingSetConfigPatch{
		LoadKg: ptrFloat64(80.0),
	}); err != nil {
		t.Fatalf("PatchConfig failed: %v", err)
	}

	agent := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		AudioConfig:    model.DefaultAudioConfig(),
		LLM:            mockLLM,
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Audio:          env.audioDisp,
		Health:         env.healthSvc,
	})

	// 1. Relative load decrease + start set in one natural Chinese prompt.
	res, err := agent.Chat(context.Background(), ChatInput{
		Message: "那下一组减 5 公斤帮我开组",
	})
	if err != nil {
		t.Fatalf("mock fallback Chat failed: %v", err)
	}
	if !res.FallbackUsed {
		t.Fatal("expected FallbackUsed == true for mock provider")
	}
	if len(res.ExecutedTools) != 2 || res.ExecutedTools[0].Name != "set_config" || res.ExecutedTools[1].Name != "start_set" {
		t.Fatalf("expected set_config + start_set traces, got %+v", res.ExecutedTools)
	}
	if gotLoad := env.mgr.Config().LoadKg; gotLoad != 75.0 {
		t.Fatalf("LoadKg = %.1f, want 75.0", gotLoad)
	}
	if !env.mgr.LiveStatus().SetActive {
		t.Fatal("expected active set after fallback start_set")
	}

	// 2. Sync Google Health via fallback.
	resSync, err := agent.Chat(context.Background(), ChatInput{
		Message: "帮我同步一下 Google Health 数据",
	})
	if err != nil {
		t.Fatalf("health sync Chat failed: %v", err)
	}
	if !strings.Contains(resSync.Reply, "Google Health") || !strings.Contains(resSync.Reply, "就绪度") {
		t.Fatalf("unexpected health sync reply: %q", resSync.Reply)
	}

	// 3. Recovery / readiness query executes get_recovery_advice tool.
	resRec, err := agent.Chat(context.Background(), ChatInput{
		Message: "我现在恢复度怎么样，心率正常吗",
	})
	if err != nil {
		t.Fatalf("recovery Chat failed: %v", err)
	}
	if len(resRec.ExecutedTools) != 1 || resRec.ExecutedTools[0].Name != "get_recovery_advice" {
		t.Fatalf("expected get_recovery_advice trace, got %+v", resRec.ExecutedTools)
	}

	// 4. Stop set via fallback.
	resStop, err := agent.Chat(context.Background(), ChatInput{
		Message: "停组",
	})
	if err != nil {
		t.Fatalf("stop set Chat failed: %v", err)
	}
	if len(resStop.ExecutedTools) != 1 || resStop.ExecutedTools[0].Name != "stop_set" {
		t.Fatalf("expected stop_set trace, got %+v", resStop.ExecutedTools)
	}
	if env.mgr.LiveStatus().SetActive {
		t.Fatal("expected set to be stopped")
	}

	// 5. Remote LLM error gracefully degrades to fallback without failing Chat.
	errLLM := newFakeProvider(func(_ context.Context, _ int, _ llm.ChatRequest) (llm.ChatResponse, error) {
		return llm.ChatResponse{}, errors.New("upstream 503")
	})
	agentWithErr := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		LLM:            errLLM,
		Registry:       env.registry,
		SessionManager: env.mgr,
		Bus:            env.bus,
		Health:         env.healthSvc,
	})
	resDegraded, err := agentWithErr.Chat(context.Background(), ChatInput{
		Message: "现在训练状态如何",
	})
	if err != nil {
		t.Fatalf("degraded Chat should not return error, got: %v", err)
	}
	if !resDegraded.FallbackUsed || len(resDegraded.ExecutedTools) == 0 || resDegraded.ExecutedTools[0].Name != "get_live_status" {
		t.Fatalf("expected degraded get_live_status fallback, got %+v", resDegraded)
	}
}

func TestCoachAgent_PrescribeCurrentAndRealtimePrompt(t *testing.T) {
	env := newAgentTestEnv(t, llm.NewMockClient())
	defer env.cleanup()

	// Sync mock readiness so BuildRealtimeSystemPrompt and PrescribeCurrent see live health data.
	env.healthSvc.SyncReadiness(context.Background(), true)

	// Start and stop a set so session history exists.
	cfg := model.DefaultTrainingSetConfig()
	cfg.LoadKg = 90.0
	if err := env.mgr.SetConfig(cfg); err != nil {
		t.Fatalf("SetConfig failed: %v", err)
	}
	if _, _, _, err := env.mgr.StartSet(context.Background(), "sess-rx-1", nil); err != nil {
		t.Fatalf("StartSet failed: %v", err)
	}
	if _, err := env.mgr.StopSet(context.Background()); err != nil {
		t.Fatalf("StopSet failed: %v", err)
	}

	agentCfg := model.DefaultAgentConfig()
	agentCfg.CoachPersona = "你是硬核力量举 VBT 教练"
	agent := NewAgent(AgentDeps{
		Config:         agentCfg,
		LLM:            llm.NewMockClient(),
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Health:         env.healthSvc,
	})

	rxDry, err := agent.PrescribeCurrent(context.Background(), false)
	if err != nil {
		t.Fatalf("PrescribeCurrent(false) failed: %v", err)
	}
	if rxDry.Applied || rxDry.SuggestedLoadKg <= 0 {
		t.Fatalf("unexpected dry prescription: %+v", rxDry)
	}

	rxApplied, err := agent.PrescribeCurrent(context.Background(), true)
	if err != nil {
		t.Fatalf("PrescribeCurrent(true) failed: %v", err)
	}
	if !rxApplied.Applied {
		t.Fatalf("expected Applied=true, got %+v", rxApplied)
	}
	if got := env.mgr.Config().LoadKg; got != rxApplied.SuggestedLoadKg {
		t.Fatalf("mgr.Config().LoadKg = %.1f, want %.1f", got, rxApplied.SuggestedLoadKg)
	}

	prompt := agent.BuildRealtimeSystemPrompt()
	for _, want := range []string{"硬核力量举 VBT 教练", "深蹲(squat)", "Google Health", "就绪度="} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("BuildRealtimeSystemPrompt missing %q:\n%s", want, prompt)
		}
	}
}

func TestCoachAgent_ReadinessHelperAndBoundedHistoryConcurrency(t *testing.T) {
	if got := ReadinessContextFromHealth(nil); got != nil {
		t.Fatalf("ReadinessContextFromHealth(nil) = %+v, want nil", got)
	}
	unsynced := ReadinessContextFromHealth(&health.ReadinessSnapshot{
		NetworkState:   health.NetworkStateUnconfigured,
		ReadinessScore: 60,
		ReadinessLevel: health.ReadinessLevelModerate,
	})
	if unsynced == nil || unsynced.Available {
		t.Fatalf("expected unsynced snapshot Available=false, got %+v", unsynced)
	}

	env := newAgentTestEnv(t, llm.NewMockClient())
	defer env.cleanup()

	agent := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		LLM:            llm.NewMockClient(),
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Health:         env.healthSvc,
	})

	// Exercise bounded session eviction (> 8 sessions) and bounded message ring (> 12 messages) concurrently.
	var wg sync.WaitGroup
	for s := 0; s < 12; s++ {
		sessID := fmt.Sprintf("sess-conc-%d", s)
		wg.Add(1)
		go func(id string) {
			defer wg.Done()
			for turn := 0; turn < 8; turn++ {
				if _, err := agent.Chat(context.Background(), ChatInput{
					SessionID: id,
					Message:   fmt.Sprintf("状态检查 #%d", turn),
				}); err != nil {
					t.Errorf("concurrent Chat failed: %v", err)
				}
			}
		}(sessID)
	}
	wg.Wait()

	agent.historyMu.Lock()
	numSessions := len(agent.histories)
	for id, bucket := range agent.histories {
		if len(bucket.messages) > maxHistoryMessages {
			t.Errorf("session %s retained %d messages, want <= %d", id, len(bucket.messages), maxHistoryMessages)
		}
	}
	agent.historyMu.Unlock()

	if numSessions > maxHistorySessions {
		t.Fatalf("retained %d sessions, want <= %d", numSessions, maxHistorySessions)
	}
}

func isPrintableASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < 32 || s[i] > 126 {
			return false
		}
	}
	return true
}

func ptrFloat64(v float64) *float64 {
	return &v
}
