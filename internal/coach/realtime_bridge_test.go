package coach

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/ekreke/mini-vbt/internal/audio"
	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
)

func makeTestFloat32PCM(nSamples int) []byte {
	buf := make([]byte, nSamples*4)
	for i := 0; i < nSamples; i++ {
		val := float32(math.Sin(float64(i) * 0.1))
		binary.LittleEndian.PutUint32(buf[i*4:i*4+4], math.Float32bits(val))
	}
	return buf
}

func wsURLFromHTTP(httpURL, pathAndQuery string) string {
	wsBase := strings.Replace(httpURL, "http://", "ws://", 1)
	return wsBase + pathAndQuery
}

func readBrowserFrame(t *testing.T, ctx context.Context, conn *websocket.Conn) map[string]any {
	t.Helper()
	_, raw, err := conn.Read(ctx)
	if err != nil {
		t.Fatalf("read browser ws frame: %v", err)
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("unmarshal browser ws frame %q: %v", string(raw), err)
	}
	return out
}

func waitForBrowserFrameType(t *testing.T, ctx context.Context, conn *websocket.Conn, wantType string) map[string]any {
	t.Helper()
	for {
		frame := readBrowserFrame(t, ctx, conn)
		if frame["type"] == wantType {
			return frame
		}
	}
}

func writeWSJSON(t *testing.T, ctx context.Context, conn *websocket.Conn, payload any) {
	t.Helper()
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal ws json: %v", err)
	}
	if err := conn.Write(ctx, websocket.MessageText, raw); err != nil {
		t.Fatalf("write ws json: %v", err)
	}
}

func TestRealtimeBridge_EndToEndAudioVideoEventsToolsAndSingleSession(t *testing.T) {
	fakeProv := newFakeProvider(nil)
	env := newAgentTestEnv(t, fakeProv)
	defer env.cleanup()

	// Seed a live JPEG keyframe so omni mode attaches video_frames on input.append.
	kfRec, err := env.keyframes.StoreRGB24(KeyframeRecord{
		SessionID: "sess-vbt-1",
		SetIndex:  1,
		Tag:       KeyframeTagLive,
	}, 16, 16, makeTestRGBFrame(16, 16, 200, 120, 40))
	if err != nil {
		t.Fatalf("StoreRGB24 failed: %v", err)
	}

	agent := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		AudioConfig:    model.DefaultAudioConfig(),
		LLM:            fakeProv,
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Audio:          env.audioDisp,
		Health:         env.healthSvc,
	})

	// Channels capturing what the fake upstream MAP server receives.
	var (
		mapAppendCh     = make(chan map[string]any, 8)
		mapStandaloneCh = make(chan map[string]any, 8)
		mapToolResultCh = make(chan map[string]any, 8)
		mapInitCh       = make(chan map[string]any, 2)
		mapModeCh       = make(chan string, 2)
		triggerDownCh   = make(chan struct{}, 1)
	)

	spokenAudioRaw := makeTestFloat32PCM(8)
	spokenAudioB64 := base64.StdEncoding.EncodeToString(spokenAudioRaw)

	fakeMAPServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mapModeCh <- r.URL.Query().Get("mode")
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Errorf("fake MAP accept: %v", err)
			return
		}
		defer conn.CloseNow()
		conn.SetReadLimit(llm.DefaultMAPRealtimeReadLimit)

		ctx := r.Context()
		_, initRaw, err := conn.Read(ctx)
		if err != nil {
			t.Errorf("fake MAP read session.init: %v", err)
			return
		}
		var initFrame map[string]any
		if err := json.Unmarshal(initRaw, &initFrame); err != nil {
			t.Errorf("fake MAP unmarshal session.init: %v", err)
			return
		}
		mapInitCh <- initFrame

		writeWSJSON(t, ctx, conn, map[string]any{
			"type":       "session.created",
			"session_id": "map-sess-42",
		})

		var serverWriteMu sync.Mutex
		sendDown := func(payload any) {
			raw, _ := json.Marshal(payload)
			serverWriteMu.Lock()
			_ = conn.Write(ctx, websocket.MessageText, raw)
			serverWriteMu.Unlock()
		}

		// Background emitter triggered after standalone event arrives.
		go func() {
			select {
			case <-ctx.Done():
				return
			case <-triggerDownCh:
			}
			sendDown(map[string]any{
				"type": "response.think.delta",
				"steps": []map[string]any{
					{"kind": "text", "text": "掉速超阈值，先调轻重量并提醒放回杠铃。"},
				},
			})
			sendDown(map[string]any{
				"type": "response.spoken.delta",
				"steps": []map[string]any{
					{"kind": "text", "text": "掉速超标了，立即放回杠铃！"},
				},
				"audio_base64": spokenAudioB64,
				"sample_rate":  24000,
			})
			sendDown(map[string]any{
				"type":         "response.tool_call.done",
				"tool_call_id": "tc_set_cfg_1",
				"call": map[string]any{
					"name":      "set_config",
					"arguments": map[string]any{"load_kg": 75.0},
				},
			})
			sendDown(map[string]any{
				"type":   "response.spoken.end",
				"reason": "turn_eos",
			})
		}()

		for {
			_, raw, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg map[string]any
			if err := json.Unmarshal(raw, &msg); err != nil {
				continue
			}
			switch msg["type"] {
			case "input.append":
				mapAppendCh <- msg
			case "input.standalone_event":
				mapStandaloneCh <- msg
				select {
				case triggerDownCh <- struct{}{}:
				default:
				}
			case "input.tool_result":
				mapToolResultCh <- msg
			case "session.close":
				return
			}
		}
	}))
	defer fakeMAPServer.Close()

	var (
		activeMu      sync.Mutex
		activeChanges []bool
	)

	llmCfg := model.DefaultLLMConfig()
	llmCfg.RealtimeURL = wsURLFromHTTP(fakeMAPServer.URL, "/v1/realtime")
	llmCfg.RealtimeModel = model.DefaultMAPRealtimeModel
	llmCfg.RealtimeMode = "omni"

	bridge := NewRealtimeBridge(RealtimeBridgeConfig{
		LLMConfig:   llmCfg,
		AgentConfig: model.DefaultAgentConfig(),
		APIKey:      "test-map-key",
		Agent:       agent,
		Registry:    env.registry,
		Bus:         env.bus,
		Keyframes:   env.keyframes,
		AudioDisp:   env.audioDisp,
		OnActiveChange: func(active bool) {
			activeMu.Lock()
			activeChanges = append(activeChanges, active)
			activeMu.Unlock()
		},
	})
	defer func() { _ = bridge.Close() }()

	handler := NewHTTPHandler(agent, bridge, env.bus, env.keyframes, env.audioDisp)
	apiServer := httptest.NewServer(handler)
	defer apiServer.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	// 1. Connect primary browser client in omni mode.
	browserConn, _, err := websocket.Dial(ctx, wsURLFromHTTP(apiServer.URL, "/v1/agent/realtime?mode=omni"), nil)
	if err != nil {
		t.Fatalf("dial browser realtime ws: %v", err)
	}
	defer browserConn.CloseNow()

	readyFrame := waitForBrowserFrameType(t, ctx, browserConn, "ready")
	if readyFrame["session_id"] != "map-sess-42" {
		t.Fatalf("unexpected ready session_id: %#v", readyFrame)
	}
	if readyFrame["mode"] != "omni" {
		t.Fatalf("unexpected ready mode: %#v", readyFrame)
	}

	// Verify MAP received session.init with omni mode and tools.
	select {
	case mode := <-mapModeCh:
		if mode != "omni" {
			t.Fatalf("expected MAP query mode=omni, got %q", mode)
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for MAP mode")
	}
	select {
	case initFrame := <-mapInitCh:
		if initFrame["type"] != "session.init" {
			t.Fatalf("expected session.init, got %#v", initFrame["type"])
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for session.init")
	}

	// Verify realtime status reports active session.
	status := bridge.Status()
	if !status.Active || status.SessionID != "map-sess-42" || status.Mode != "omni" || !status.HasAPIKey {
		t.Fatalf("unexpected active RealtimeStatus: %+v", status)
	}

	// 2. Single-session guard rejects a second concurrent connection cleanly.
	secondConn, _, err := websocket.Dial(ctx, wsURLFromHTTP(apiServer.URL, "/v1/agent/realtime?mode=audio"), nil)
	if err != nil {
		t.Fatalf("dial second browser ws: %v", err)
	}
	errFrame := waitForBrowserFrameType(t, ctx, secondConn, "error")
	errMsg, _ := errFrame["message"].(string)
	if !strings.Contains(errMsg, "已有全双工语音教练会话运行中") {
		t.Fatalf("expected single-session rejection message, got %q", errMsg)
	}
	_ = secondConn.CloseNow()

	// 3. Send audio_f32 from browser and verify MAP receives input.append with video_frames.
	pcmF32 := makeTestFloat32PCM(160)
	writeWSJSON(t, ctx, browserConn, map[string]any{
		"type":         "audio_f32",
		"audio_base64": base64.StdEncoding.EncodeToString(pcmF32),
	})

	select {
	case appFrame := <-mapAppendCh:
		inputObj, _ := appFrame["input"].(map[string]any)
		if inputObj == nil {
			t.Fatalf("missing input object in input.append: %#v", appFrame)
		}
		vFrames, _ := inputObj["video_frames"].([]any)
		if len(vFrames) != 1 {
			t.Fatalf("expected 1 JPEG video frame attached in omni mode, got %d (%#v)", len(vFrames), vFrames)
		}
		wantFrameB64 := base64.StdEncoding.EncodeToString(kfRec.JPEG)
		if vFrames[0] != wantFrameB64 {
			t.Fatalf("attached video frame did not match latest KeyframeStore JPEG")
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for MAP input.append")
	}

	// 4. Publish EventVLStopRecommended on EventBus -> injected into MAP + browser notified.
	env.bus.Publish(CoachEvent{
		Kind:     EventVLStopRecommended,
		SetIndex: 1,
		RepIndex: 4,
		Text:     "第4次深蹲均速0.52m/s，掉速22%已超阈值，请立即提醒放回杠铃",
		Urgent:   true,
	})

	select {
	case saFrame := <-mapStandaloneCh:
		content, _ := saFrame["content"].(string)
		if !strings.Contains(content, "掉速22%") {
			t.Fatalf("expected VL stop content in MAP standalone_event, got %q", content)
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for MAP input.standalone_event")
	}

	// 5. Collect browser downstream frames: standalone_event, think_delta, spoken_delta, tool_trace, turn_done.
	got := make(map[string]map[string]any)
	wantTypes := []string{"standalone_event", "think_delta", "spoken_delta", "tool_trace", "turn_done"}
	for len(got) < len(wantTypes) {
		frame := readBrowserFrame(t, ctx, browserConn)
		typ, _ := frame["type"].(string)
		for _, want := range wantTypes {
			if typ == want {
				got[typ] = frame
			}
		}
	}

	if got["standalone_event"]["kind"] != string(EventVLStopRecommended) {
		t.Fatalf("unexpected browser standalone_event: %#v", got["standalone_event"])
	}
	if !strings.Contains(got["think_delta"]["text"].(string), "掉速超阈值") {
		t.Fatalf("unexpected think_delta: %#v", got["think_delta"])
	}
	if got["spoken_delta"]["audio_base64"] != spokenAudioB64 {
		t.Fatalf("spoken_delta audio mismatch: %#v", got["spoken_delta"])
	}
	if int(got["spoken_delta"]["sample_rate"].(float64)) != 24000 {
		t.Fatalf("spoken_delta sample_rate mismatch: %#v", got["spoken_delta"])
	}

	toolObj, _ := got["tool_trace"]["tool"].(map[string]any)
	if toolObj == nil || toolObj["name"] != "set_config" || toolObj["error"] != nil {
		t.Fatalf("unexpected tool_trace: %#v", got["tool_trace"])
	}

	// Verify real harness.Registry.Invoke updated session.Manager config and returned input.tool_result to MAP.
	select {
	case trFrame := <-mapToolResultCh:
		if trFrame["tool_call_id"] != "tc_set_cfg_1" {
			t.Fatalf("unexpected tool_call_id in input.tool_result: %#v", trFrame)
		}
		if content, _ := trFrame["content"].(string); !strings.Contains(content, "75") {
			t.Fatalf("expected updated load_kg 75 in tool_result content, got %q", content)
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for MAP input.tool_result")
	}
	if gotLoad := env.mgr.Config().LoadKg; gotLoad != 75.0 {
		t.Fatalf("expected session.Manager load_kg=75.0 after realtime tool call, got %.1f", gotLoad)
	}

	// 6. Send stop frame and verify clean shutdown & OnActiveChange(true -> false).
	writeWSJSON(t, ctx, browserConn, map[string]any{"type": "stop"})
	closedFrame := waitForBrowserFrameType(t, ctx, browserConn, "closed")
	if closedFrame["reason"] != "client_stop" {
		t.Fatalf("expected closed reason client_stop, got %#v", closedFrame)
	}

	// Wait briefly for ServeWS defer cleanup to finish.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if !bridge.Status().Active {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if bridge.Status().Active {
		t.Fatal("expected bridge status Active=false after stop")
	}

	activeMu.Lock()
	changes := append([]bool(nil), activeChanges...)
	activeMu.Unlock()
	if len(changes) != 2 || !changes[0] || changes[1] {
		t.Fatalf("expected OnActiveChange sequence [true, false], got %v", changes)
	}
}

func TestRealtimeBridge_MissingAPIKeyRejected(t *testing.T) {
	bridge := NewRealtimeBridge(RealtimeBridgeConfig{
		LLMConfig:   model.DefaultLLMConfig(),
		AgentConfig: model.DefaultAgentConfig(),
		APIKey:      "",
	})
	srv := httptest.NewServer(NewHTTPHandler(nil, bridge, nil, nil, nil))
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	conn, _, err := websocket.Dial(ctx, wsURLFromHTTP(srv.URL, "/v1/agent/realtime"), nil)
	if err != nil {
		t.Fatalf("dial realtime ws: %v", err)
	}
	defer conn.CloseNow()

	errFrame := waitForBrowserFrameType(t, ctx, conn, "error")
	msg, _ := errFrame["message"].(string)
	if !strings.Contains(msg, "MODELBEST_API_KEY") || !strings.Contains(msg, "MiniCPM-o-5.5") {
		t.Fatalf("expected helpful MODELBEST_API_KEY + MiniCPM-o-5.5 error, got %q", msg)
	}
}

func TestAgentHTTPHandler_AllRESTAndSSEEndpoints(t *testing.T) {
	fakeProv := newFakeProvider(func(_ context.Context, _ int, _ llm.ChatRequest) (llm.ChatResponse, error) {
		return llm.ChatResponse{
			Content: "下一组保持 60 kg，注意向心发力速度。",
			Model:   "MiniCPM5-15B-A2.5B",
		}, nil
	})
	env := newAgentTestEnv(t, fakeProv)
	defer env.cleanup()

	agent := NewAgent(AgentDeps{
		Config:         model.DefaultAgentConfig(),
		AudioConfig:    model.DefaultAudioConfig(),
		LLM:            fakeProv,
		Registry:       env.registry,
		SessionManager: env.mgr,
		Keyframes:      env.keyframes,
		Bus:            env.bus,
		Audio:          env.audioDisp,
		Health:         env.healthSvc,
	})
	bridge := NewRealtimeBridge(RealtimeBridgeConfig{
		LLMConfig:   model.DefaultLLMConfig(),
		AgentConfig: model.DefaultAgentConfig(),
		APIKey:      "key-present",
		Agent:       agent,
		Registry:    env.registry,
		Bus:         env.bus,
		Keyframes:   env.keyframes,
		AudioDisp:   env.audioDisp,
	})

	srv := httptest.NewServer(NewHTTPHandler(agent, bridge, env.bus, env.keyframes, env.audioDisp))
	defer srv.Close()

	// Seed a keyframe and an audio clip.
	kf, err := env.keyframes.StoreRGB24(KeyframeRecord{Tag: KeyframeTagLive}, 8, 8, makeTestRGBFrame(8, 8, 10, 180, 90))
	if err != nil {
		t.Fatalf("StoreRGB24 failed: %v", err)
	}
	cue := env.audioDisp.Speak(context.Background(), audio.CueRequest{
		Text:     "速度很快，保持节奏",
		Priority: audio.PriorityNormal,
	})
	if cue.AudioID == "" {
		t.Fatalf("expected AudioID from fake TTS provider, got %+v", cue)
	}

	// 1. POST /v1/agent/chat
	chatBody, _ := json.Marshal(ChatInput{
		Message:          "现在速度怎么样？",
		IncludeLiveFrame: true,
		Speak:            true,
	})
	resp, err := http.Post(srv.URL+"/v1/agent/chat", "application/json", bytes.NewReader(chatBody))
	if err != nil {
		t.Fatalf("POST /v1/agent/chat: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from /v1/agent/chat, got %d", resp.StatusCode)
	}
	var chatRes ChatResult
	if err := json.NewDecoder(resp.Body).Decode(&chatRes); err != nil {
		t.Fatalf("decode ChatResult: %v", err)
	}
	_ = resp.Body.Close()
	if !strings.Contains(chatRes.Reply, "60 kg") || chatRes.AudioID == "" {
		t.Fatalf("unexpected ChatResult: %+v", chatRes)
	}

	// 2. POST /v1/agent/review-set
	reviewBody, _ := json.Marshal(SetReviewInput{
		Config: model.DefaultTrainingSetConfig(),
		Summary: model.SetSummary{
			SetIndex:        1,
			Exercise:        model.ExerciseSquat,
			LoadKg:          60,
			EffectiveReps:   5,
			MeanVelocityMPS: 0.62,
			PeakVelocityMPS: 0.85,
			VelocityLossPct: 12.0,
			VLTargetMet:     true,
		},
	})
	resp, err = http.Post(srv.URL+"/v1/agent/review-set", "application/json", bytes.NewReader(reviewBody))
	if err != nil {
		t.Fatalf("POST /v1/agent/review-set: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from /v1/agent/review-set, got %d", resp.StatusCode)
	}
	var reviewEv CoachEvent
	if err := json.NewDecoder(resp.Body).Decode(&reviewEv); err != nil {
		t.Fatalf("decode CoachEvent: %v", err)
	}
	_ = resp.Body.Close()
	if reviewEv.Kind != EventSetReviewed || reviewEv.Prescription == nil {
		t.Fatalf("unexpected review-set CoachEvent: %+v", reviewEv)
	}

	// 3. GET /v1/agent/keyframes/{id} and latest + 404
	for _, target := range []string{kf.ID, "latest"} {
		resp, err = http.Get(srv.URL + "/v1/agent/keyframes/" + target)
		if err != nil {
			t.Fatalf("GET keyframe %s: %v", target, err)
		}
		if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "image/jpeg" {
			t.Fatalf("unexpected keyframe %s response: status=%d ct=%q", target, resp.StatusCode, resp.Header.Get("Content-Type"))
		}
		gotJPEG, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if !bytes.Equal(gotJPEG, kf.JPEG) {
			t.Fatalf("keyframe %s bytes mismatch", target)
		}
	}
	resp, err = http.Get(srv.URL + "/v1/agent/keyframes/missing-id")
	if err != nil {
		t.Fatalf("GET missing keyframe: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 for missing keyframe, got %d", resp.StatusCode)
	}

	// 4. GET /v1/agent/audio/{id} + 404
	resp, err = http.Get(srv.URL + "/v1/agent/audio/" + cue.AudioID)
	if err != nil {
		t.Fatalf("GET audio clip: %v", err)
	}
	if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "audio/wav" {
		t.Fatalf("unexpected audio response: status=%d ct=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	gotWAV, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err := llm.ValidateWAVHeader(gotWAV); err != nil {
		t.Fatalf("returned audio failed WAV validation: %v", err)
	}
	resp, err = http.Get(srv.URL + "/v1/agent/audio/nonexistent")
	if err != nil {
		t.Fatalf("GET missing audio: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 for missing audio, got %d", resp.StatusCode)
	}

	// 5. GET /v1/agent/realtime/status
	resp, err = http.Get(srv.URL + "/v1/agent/realtime/status")
	if err != nil {
		t.Fatalf("GET realtime status: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from realtime status, got %d", resp.StatusCode)
	}
	var st RealtimeStatus
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatalf("decode RealtimeStatus: %v", err)
	}
	_ = resp.Body.Close()
	if st.Active || !st.HasAPIKey || st.Model != model.DefaultMAPRealtimeModel || st.MaxSessionSec != defaultRealtimeMaxSessionSec {
		t.Fatalf("unexpected RealtimeStatus: %+v", st)
	}

	// 6. GET /v1/agent/events (SSE recent + live stream)
	sseCtx, sseCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer sseCancel()

	req, _ := http.NewRequestWithContext(sseCtx, http.MethodGet, srv.URL+"/v1/agent/events?recent=1", nil)
	sseResp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("GET /v1/agent/events: %v", err)
	}
	defer sseResp.Body.Close()

	if !strings.HasPrefix(sseResp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("expected text/event-stream Content-Type, got %q", sseResp.Header.Get("Content-Type"))
	}
	if sseResp.Header.Get("Cache-Control") != "no-cache" || sseResp.Header.Get("X-Accel-Buffering") != "no" {
		t.Fatalf("unexpected SSE headers: Cache-Control=%q X-Accel-Buffering=%q",
			sseResp.Header.Get("Cache-Control"), sseResp.Header.Get("X-Accel-Buffering"))
	}

	// Publish a live event after connecting and verify both recent and live events arrive.
	livePub := make(chan struct{})
	go func() {
		time.Sleep(50 * time.Millisecond)
		env.bus.Publish(CoachEvent{
			Kind:  EventRestReady,
			Text:  "休息完成，可以开下一组",
			Toast: "REST READY",
		})
		close(livePub)
	}()

	scanner := bufio.NewScanner(sseResp.Body)
	var (
		seenCoachReply bool
		seenRestReady  bool
	)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var ev CoachEvent
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
			t.Fatalf("unmarshal SSE coach event: %v", err)
		}
		if ev.Kind == EventCoachReply {
			seenCoachReply = true
		}
		if ev.Kind == EventRestReady {
			seenRestReady = true
		}
		if seenCoachReply && seenRestReady {
			sseCancel()
			break
		}
	}
	<-livePub

	if !seenCoachReply || !seenRestReady {
		t.Fatalf("expected both recent EventCoachReply (%v) and live EventRestReady (%v) via SSE", seenCoachReply, seenRestReady)
	}
}

func TestRealtimeBridge_PCM16TimeoutPromptCacheAndBridgeClose(t *testing.T) {
	// Verify prompt WAV synthesis is attempted once and cached across connections,
	// audio_pcm16 converts and forwards to MAP, and MaxSessionSec cleanly terminates the session.
	fakeProv := newFakeProvider(nil)
	env := newAgentTestEnv(t, fakeProv)
	defer env.cleanup()

	pcmAppendCh := make(chan map[string]any, 4)

	fakeMAPServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()
		ctx := r.Context()
		if _, _, err := conn.Read(ctx); err != nil {
			return
		}
		writeWSJSON(t, ctx, conn, map[string]any{
			"type":       "session.created",
			"session_id": "map-sess-timeout",
		})
		for {
			_, raw, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg map[string]any
			if json.Unmarshal(raw, &msg) == nil && msg["type"] == "input.append" {
				pcmAppendCh <- msg
			}
		}
	}))
	defer fakeMAPServer.Close()

	llmCfg := model.DefaultLLMConfig()
	llmCfg.RealtimeURL = wsURLFromHTTP(fakeMAPServer.URL, "/v1/realtime")
	llmCfg.RealtimeMode = "audio"

	agentCfg := model.DefaultAgentConfig()
	agentCfg.RealtimeMaxSessionSec = 1

	bridge := NewRealtimeBridge(RealtimeBridgeConfig{
		LLMConfig:   llmCfg,
		AgentConfig: agentCfg,
		APIKey:      "test-map-key",
		LLM:         fakeProv,
		Registry:    env.registry,
		Bus:         env.bus,
	})
	defer func() { _ = bridge.Close() }()

	apiServer := httptest.NewServer(NewHTTPHandler(nil, bridge, env.bus, env.keyframes, env.audioDisp))
	defer apiServer.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	conn, _, err := websocket.Dial(ctx, wsURLFromHTTP(apiServer.URL, "/v1/agent/realtime?mode=audio"), nil)
	if err != nil {
		t.Fatalf("dial browser realtime ws: %v", err)
	}
	defer conn.CloseNow()

	_ = waitForBrowserFrameType(t, ctx, conn, "ready")

	// Send PCM16 audio and verify it reaches MAP as input.append with no video frames in audio mode.
	pcm16 := make([]byte, 32)
	writeWSJSON(t, ctx, conn, map[string]any{
		"type":         "audio_pcm16",
		"audio_base64": base64.StdEncoding.EncodeToString(pcm16),
	})

	select {
	case appFrame := <-pcmAppendCh:
		inputObj, _ := appFrame["input"].(map[string]any)
		if inputObj == nil || inputObj["audio_base64"] == "" {
			t.Fatalf("expected non-empty audio_base64 from audio_pcm16: %#v", appFrame)
		}
		if _, hasFrames := inputObj["video_frames"]; hasFrames {
			t.Fatalf("expected no video_frames in audio mode, got %#v", inputObj["video_frames"])
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for MAP input.append from audio_pcm16")
	}

	// Wait for the 1-second MaxSessionSec hard timeout to close the session cleanly.
	closedFrame := waitForBrowserFrameType(t, ctx, conn, "closed")
	if closedFrame["reason"] != "max_session_timeout" {
		t.Fatalf("expected max_session_timeout, got %#v", closedFrame)
	}

	if fakeProv.SpeechCount() != 1 {
		t.Fatalf("expected VoxCPM2 prompt WAV synthesis to be invoked once, got %d", fakeProv.SpeechCount())
	}
}
