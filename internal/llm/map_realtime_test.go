package llm

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"
)

func TestMAPRealtimeSession_FullDuplexLifecycle(t *testing.T) {
	baseGoroutines := runtime.NumGoroutine()

	type capturedClientFrame struct {
		Raw map[string]any
	}

	var (
		mu             sync.Mutex
		authHeader     string
		queryModel     string
		queryMode      string
		clientFrames   []capturedClientFrame
		initReceived   = make(chan map[string]any, 1)
		append1Done    = make(chan map[string]any, 1)
		append2Done    = make(chan map[string]any, 1)
		standaloneDone = make(chan map[string]any, 1)
		toolResultDone = make(chan map[string]any, 1)
		closeMsgDone   = make(chan map[string]any, 1)
		serverDone     = make(chan struct{})
	)

	// Prepare a fake 24 kHz float32 LE spoken audio chunk (4 samples).
	spokenPCM := make([]byte, 16)
	binary.LittleEndian.PutUint32(spokenPCM[0:4], math.Float32bits(0.25))
	binary.LittleEndian.PutUint32(spokenPCM[4:8], math.Float32bits(-0.25))
	binary.LittleEndian.PutUint32(spokenPCM[8:12], math.Float32bits(0.5))
	binary.LittleEndian.PutUint32(spokenPCM[12:16], math.Float32bits(-0.5))
	spokenAudioB64 := base64.StdEncoding.EncodeToString(spokenPCM)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(serverDone)

		mu.Lock()
		authHeader = r.Header.Get("Authorization")
		queryModel = r.URL.Query().Get("model")
		queryMode = r.URL.Query().Get("mode")
		mu.Unlock()

		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Errorf("websocket.Accept failed: %v", err)
			return
		}
		defer conn.CloseNow()
		conn.SetReadLimit(DefaultMAPRealtimeReadLimit)

		ctx := r.Context()

		// 1. Read session.init immediately after dial.
		_, rawInit, err := conn.Read(ctx)
		if err != nil {
			t.Errorf("read session.init: %v", err)
			return
		}
		var initMap map[string]any
		if err := json.Unmarshal(rawInit, &initMap); err != nil {
			t.Errorf("unmarshal session.init: %v", err)
			return
		}
		initReceived <- initMap

		// 2. Send session.queue_done (must be ignored), then session.created.
		writeServerJSON(t, ctx, conn, map[string]any{
			"type": "session.queue_done",
		})
		writeServerJSON(t, ctx, conn, map[string]any{
			"type":       "session.created",
			"session_id": "sess_live_001",
		})

		// 3. Read upstream frames and drive downstream responses.
		appendCount := 0
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var frame map[string]any
			if err := json.Unmarshal(data, &frame); err != nil {
				t.Errorf("unmarshal client frame: %v", err)
				return
			}
			mu.Lock()
			clientFrames = append(clientFrames, capturedClientFrame{Raw: frame})
			mu.Unlock()

			switch frame["type"] {
			case "input.append":
				appendCount++
				if appendCount == 1 {
					append1Done <- frame
				} else if appendCount == 2 {
					append2Done <- frame
				}
			case "input.standalone_event":
				standaloneDone <- frame

				// Emit think delta, spoken delta (text + 24 kHz audio), fallback deltas,
				// non-terminal spoken.end (ignored), normal tool call, zero-arg recovered tool call,
				// object-error tool call, and warning.
				writeServerJSON(t, ctx, conn, map[string]any{
					"type": "response.think.delta",
					"steps": []map[string]any{
						{"kind": "text", "text": "Checking "},
						{"kind": "meta", "text": "ignored"},
						{"kind": "text", "text": "velocity."},
					},
				})
				writeServerJSON(t, ctx, conn, map[string]any{
					"type": "response.spoken.delta",
					"steps": []map[string]any{
						{"kind": "text", "text": "Fast rep! "},
						{"kind": "text", "text": "Keep driving."},
					},
					"audio_base64": spokenAudioB64,
				})
				writeServerJSON(t, ctx, conn, map[string]any{
					"type":  "response.output_text.delta",
					"delta": "Fallback text.",
				})
				writeServerJSON(t, ctx, conn, map[string]any{
					"type":        "response.audio.delta",
					"delta":       spokenAudioB64,
					"sample_rate": 24000,
				})
				writeServerJSON(t, ctx, conn, map[string]any{
					"type":   "response.spoken.end",
					"reason": "tool_call",
				})
				writeServerJSON(t, ctx, conn, map[string]any{
					"type":         "response.tool_call.done",
					"tool_call_id": "call_001",
					"call": map[string]any{
						"name":      "update_load",
						"arguments": map[string]any{"load_kg": 100},
					},
				})
				writeServerJSON(t, ctx, conn, map[string]any{
					"type":         "response.tool_call.done",
					"tool_call_id": "tc_000001",
					"error":        "<param> missing name attribute",
					"full_text":    `<function name="get_live_status"><param name=""></param></function>`,
				})
				writeServerJSON(t, ctx, conn, map[string]any{
					"type":         "response.tool_call.done",
					"tool_call_id": "tc_000002",
					"error":        map[string]any{"message": "malformed parameters"},
				})
				writeServerJSON(t, ctx, conn, map[string]any{
					"type":  "response.warning",
					"error": map[string]any{"message": "high latency"},
				})
			case "input.tool_result":
				toolResultDone <- frame
				writeServerJSON(t, ctx, conn, map[string]any{
					"type":   "response.spoken.end",
					"reason": "turn_eos",
				})
			case "session.close":
				closeMsgDone <- frame
				return
			}
		}
	}))
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	sess, err := Connect(ctx, RealtimeConnectConfig{
		URL:           srv.URL,
		APIKey:        "sk-map-test-key",
		Model:         "MiniCPM-o-5.5",
		Mode:          "omni",
		SystemPrompt:  "You are a VBT strength coach.",
		GenerateAudio: true,
		Tools: []ToolDefinition{
			{
				Name:           "get_live_status",
				Description:    "Get live barbell velocity status.",
				ParametersJSON: json.RawMessage(`{"type":"object","properties":{}}`),
			},
		},
	})
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	if got := sess.SessionID(); got != "sess_live_001" {
		t.Fatalf("SessionID = %q, want %q", got, "sess_live_001")
	}

	// Verify auth header and query params.
	mu.Lock()
	gotAuth, gotModel, gotMode := authHeader, queryModel, queryMode
	mu.Unlock()
	if gotAuth != "Bearer sk-map-test-key" {
		t.Fatalf("Authorization = %q, want Bearer sk-map-test-key", gotAuth)
	}
	if gotModel != "MiniCPM-o-5.5" {
		t.Fatalf("query model = %q, want MiniCPM-o-5.5", gotModel)
	}
	if gotMode != "omni" {
		t.Fatalf("query mode = %q, want omni", gotMode)
	}

	// Verify exact session.init payload including auto-generated 16 kHz mono 1s WAV.
	initMap := <-initReceived
	if initMap["type"] != "session.init" {
		t.Fatalf("init type = %v, want session.init", initMap["type"])
	}
	payload := initMap["payload"].(map[string]any)
	if payload["fc_duplex"] != true {
		t.Fatalf("fc_duplex = %v, want true", payload["fc_duplex"])
	}
	if payload["protocol_version"] != "5" {
		t.Fatalf("protocol_version = %v, want \"5\"", payload["protocol_version"])
	}
	if payload["generate_audio"] != true {
		t.Fatalf("generate_audio = %v, want true", payload["generate_audio"])
	}
	ttsPrompt := payload["tts_prompt_audio"].(map[string]any)
	if ttsPrompt["source"] != "base64" || ttsPrompt["format"] != "wav" {
		t.Fatalf("unexpected tts_prompt_audio metadata: %+v", ttsPrompt)
	}
	wavBytes, err := base64.StdEncoding.DecodeString(ttsPrompt["data"].(string))
	if err != nil {
		t.Fatalf("decode default tts_prompt_audio wav: %v", err)
	}
	assertValid16kMonoWAV(t, wavBytes, 16000)

	sysObj := payload["system"].(map[string]any)
	segs := sysObj["segments"].([]any)
	if len(segs) != 1 || segs[0].(map[string]any)["kind"] != "text" || segs[0].(map[string]any)["text"] != "You are a VBT strength coach." {
		t.Fatalf("unexpected system.segments: %+v", segs)
	}
	tools := sysObj["tools"].([]any)
	if len(tools) != 1 || tools[0].(map[string]any)["type"] != "function" {
		t.Fatalf("unexpected system.tools: %+v", tools)
	}
	cfgObj := payload["config"].(map[string]any)
	if cfgObj["decoding_policy"] != "constrained_decoding" {
		t.Fatalf("decoding_policy = %v, want constrained_decoding", cfgObj["decoding_policy"])
	}
	autoExec, hasAutoExec := cfgObj["auto_execute_tools"]
	if !hasAutoExec || autoExec != false {
		t.Fatalf("auto_execute_tools = (%v, %v), want (false, true)", autoExec, hasAutoExec)
	}

	// First event on Events() must be RealtimeEventReady.
	evReady := mustRecvEvent(t, sess.Events())
	if evReady.Type != RealtimeEventReady || evReady.SessionID != "sess_live_001" {
		t.Fatalf("unexpected first event: %+v", evReady)
	}

	// Send PCM16 audio + raw JPEG frame and verify float32 LE conversion and "input" wrapper.
	pcm16Samples := []int16{0, 16384, -16384, -32768}
	pcm16 := make([]byte, len(pcm16Samples)*2)
	for i, s := range pcm16Samples {
		binary.LittleEndian.PutUint16(pcm16[i*2:i*2+2], uint16(s))
	}
	fakeJPEG := []byte{0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xFF, 0xD9}

	if err := sess.SendAudioPCM16(ctx, pcm16, [][]byte{fakeJPEG}); err != nil {
		t.Fatalf("SendAudioPCM16 failed: %v", err)
	}
	app1 := <-append1Done
	if _, hasPayload := app1["payload"]; hasPayload {
		t.Fatalf("input.append must use \"input\" wrapper, not \"payload\": %+v", app1)
	}
	inp1 := app1["input"].(map[string]any)
	if inp1["input_id"] != "input_000001" {
		t.Fatalf("input_id = %v, want input_000001", inp1["input_id"])
	}
	if int(inp1["sample_rate"].(float64)) != 16000 {
		t.Fatalf("sample_rate = %v, want 16000", inp1["sample_rate"])
	}
	if int(inp1["max_slice_nums"].(float64)) != 2 {
		t.Fatalf("max_slice_nums = %v, want 2", inp1["max_slice_nums"])
	}
	decodedF32, err := base64.StdEncoding.DecodeString(inp1["audio_base64"].(string))
	if err != nil {
		t.Fatalf("decode audio_base64: %v", err)
	}
	if len(decodedF32) != 16 {
		t.Fatalf("decoded float32 len = %d, want 16", len(decodedF32))
	}
	wantF32 := []float32{0.0, 0.5, -0.5, -1.0}
	for i, want := range wantF32 {
		got := math.Float32frombits(binary.LittleEndian.Uint32(decodedF32[i*4 : i*4+4]))
		if math.Abs(float64(got-want)) > 1e-6 {
			t.Fatalf("sample[%d] = %v, want %v", i, got, want)
		}
	}
	vframes := inp1["video_frames"].([]any)
	if len(vframes) != 1 {
		t.Fatalf("video_frames len = %d, want 1", len(vframes))
	}
	vfStr := vframes[0].(string)
	if strings.HasPrefix(vfStr, "data:") {
		t.Fatalf("video_frames entry must not have data: prefix: %q", vfStr)
	}
	decodedJPEG, err := base64.StdEncoding.DecodeString(vfStr)
	if err != nil || !bytes.Equal(decodedJPEG, fakeJPEG) {
		t.Fatalf("decoded video frame mismatch: err=%v bytes=%x", err, decodedJPEG)
	}

	// Send float32 audio without video frames and verify video_frames/max_slice_nums are omitted.
	if err := sess.SendAudioFloat32(ctx, decodedF32, nil); err != nil {
		t.Fatalf("SendAudioFloat32 failed: %v", err)
	}
	app2 := <-append2Done
	inp2 := app2["input"].(map[string]any)
	if inp2["input_id"] != "input_000002" {
		t.Fatalf("second input_id = %v, want input_000002", inp2["input_id"])
	}
	if _, ok := inp2["video_frames"]; ok {
		t.Fatalf("video_frames must be omitted when empty: %+v", inp2)
	}
	if _, ok := inp2["max_slice_nums"]; ok {
		t.Fatalf("max_slice_nums must be omitted when no video frames: %+v", inp2)
	}

	// Send standalone event.
	if err := sess.SendStandaloneEvent(ctx, "ev_1", "rep_completed: 0.72 m/s"); err != nil {
		t.Fatalf("SendStandaloneEvent failed: %v", err)
	}
	se := <-standaloneDone
	if se["type"] != "input.standalone_event" || se["event_id"] != "ev_1" || se["content"] != "rep_completed: 0.72 m/s" {
		t.Fatalf("unexpected standalone event frame: %+v", se)
	}

	// Verify downstream normalized events in order.
	evThink := mustRecvEvent(t, sess.Events())
	if evThink.Type != RealtimeEventThinkDelta || evThink.Text != "Checking velocity." {
		t.Fatalf("unexpected think event: %+v", evThink)
	}

	evSpoken := mustRecvEvent(t, sess.Events())
	if evSpoken.Type != RealtimeEventSpokenDelta || evSpoken.Text != "Fast rep! Keep driving." || evSpoken.SampleRate != 24000 || !bytes.Equal(evSpoken.AudioBytes, spokenPCM) {
		t.Fatalf("unexpected spoken delta event: %+v", evSpoken)
	}

	evFallbackText := mustRecvEvent(t, sess.Events())
	if evFallbackText.Type != RealtimeEventSpokenDelta || evFallbackText.Text != "Fallback text." {
		t.Fatalf("unexpected fallback output_text.delta event: %+v", evFallbackText)
	}

	evFallbackAudio := mustRecvEvent(t, sess.Events())
	if evFallbackAudio.Type != RealtimeEventSpokenDelta || !bytes.Equal(evFallbackAudio.AudioBytes, spokenPCM) || evFallbackAudio.SampleRate != 24000 {
		t.Fatalf("unexpected fallback audio.delta event: %+v", evFallbackAudio)
	}

	evTool1 := mustRecvEvent(t, sess.Events())
	if evTool1.Type != RealtimeEventToolCall || evTool1.ToolCallID != "call_001" || evTool1.ToolName != "update_load" || evTool1.ToolArgsJSON != `{"load_kg":100}` || evTool1.Error != "" {
		t.Fatalf("unexpected normal tool call event: %+v", evTool1)
	}

	evToolRecovered := mustRecvEvent(t, sess.Events())
	if evToolRecovered.Type != RealtimeEventToolCall || evToolRecovered.ToolCallID != "tc_000001" || evToolRecovered.ToolName != "get_live_status" || evToolRecovered.ToolArgsJSON != "{}" || evToolRecovered.Error != "" {
		t.Fatalf("zero-arg tool call recovery failed: %+v", evToolRecovered)
	}

	evToolErr := mustRecvEvent(t, sess.Events())
	if evToolErr.Type != RealtimeEventToolCall || evToolErr.ToolCallID != "tc_000002" || evToolErr.Error != "malformed parameters" {
		t.Fatalf("object-error tool call parsing failed: %+v", evToolErr)
	}

	evWarn := mustRecvEvent(t, sess.Events())
	if evWarn.Type != RealtimeEventWarning || evWarn.Error != "high latency" {
		t.Fatalf("unexpected warning event: %+v", evWarn)
	}

	// Reply to tool call and verify input.tool_result + turn_eos.
	if err := sess.SendToolResult(ctx, "call_001", `{"ok":true}`); err != nil {
		t.Fatalf("SendToolResult failed: %v", err)
	}
	tr := <-toolResultDone
	if tr["type"] != "input.tool_result" || tr["tool_call_id"] != "call_001" || tr["content"] != `{"ok":true}` {
		t.Fatalf("unexpected input.tool_result frame: %+v", tr)
	}

	evTurnDone := mustRecvEvent(t, sess.Events())
	if evTurnDone.Type != RealtimeEventTurnDone || evTurnDone.Reason != "turn_eos" {
		t.Fatalf("unexpected turn done event: %+v", evTurnDone)
	}

	// Clean idempotent Close.
	if err := sess.Close("user_stop"); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	if err := sess.Close("second_close"); err != nil {
		t.Fatalf("second Close failed: %v", err)
	}

	closeFrame := <-closeMsgDone
	if closeFrame["type"] != "session.close" || closeFrame["reason"] != "user_stop" {
		t.Fatalf("unexpected session.close frame: %+v", closeFrame)
	}

	// Drain remaining events until channel closes and confirm closed event arrived.
	sawClosed := false
	for ev := range sess.Events() {
		if ev.Type == RealtimeEventClosed {
			sawClosed = true
		}
	}
	if !sawClosed {
		t.Fatalf("expected RealtimeEventClosed before Events() channel closed")
	}

	// Writes after Close must fail with ErrRealtimeSessionClosed.
	if err := sess.SendStandaloneEvent(ctx, "ev_after", "nope"); !errors.Is(err, ErrRealtimeSessionClosed) {
		t.Fatalf("write after Close err = %v, want ErrRealtimeSessionClosed", err)
	}

	<-serverDone
	srv.Close()

	// Verify no goroutines leaked from MAPRealtimeSession.
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		if runtime.NumGoroutine() <= baseGoroutines+2 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("potential goroutine leak: before=%d after=%d", baseGoroutines, runtime.NumGoroutine())
}

func TestMAPRealtimeSession_ServerClosedAndConcurrentWrites(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.URL.Query().Get("mode"); got != "audio" {
			t.Errorf("query mode = %q, want audio", got)
		}
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()

		ctx := r.Context()
		if _, _, err := conn.Read(ctx); err != nil {
			return
		}
		writeServerJSON(t, ctx, conn, map[string]any{
			"type": "session.created",
			"session": map[string]any{
				"id": "sess_audio_002",
			},
		})

		// Read 4 concurrent standalone events then send session.closed.
		for i := 0; i < 4; i++ {
			if _, _, err := conn.Read(ctx); err != nil {
				return
			}
		}
		writeServerJSON(t, ctx, conn, map[string]any{
			"type":   "session.closed",
			"reason": "idle_timeout",
		})
	}))
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	client := NewMAPRealtimeClient(nil)
	sess, err := client.Connect(ctx, RealtimeConnectConfig{
		URL:    srv.URL,
		APIKey: "sk-test",
		Mode:   "audio",
	})
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	defer sess.Close("cleanup")

	if sess.SessionID() != "sess_audio_002" {
		t.Fatalf("SessionID = %q, want sess_audio_002", sess.SessionID())
	}

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := sess.SendStandaloneEvent(ctx, "", "ping"); err != nil {
				t.Errorf("concurrent SendStandaloneEvent failed: %v", err)
			}
		}()
	}
	wg.Wait()

	var closedEv RealtimeEvent
	for ev := range sess.Events() {
		if ev.Type == RealtimeEventClosed {
			closedEv = ev
		}
	}
	if closedEv.Type != RealtimeEventClosed || closedEv.Reason != "idle_timeout" {
		t.Fatalf("expected server closed event with reason idle_timeout, got %+v", closedEv)
	}
}

func TestMAPRealtimeConnect_ValidationAndErrors(t *testing.T) {
	ctx := context.Background()
	if _, err := Connect(ctx, RealtimeConnectConfig{URL: "wss://example.com/v1/realtime"}); !errors.Is(err, ErrMissingAPIKey) {
		t.Fatalf("missing API key err = %v, want ErrMissingAPIKey", err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()
		_, _, _ = conn.Read(r.Context())
		writeServerJSON(t, r.Context(), conn, map[string]any{
			"type":  "error",
			"error": map[string]any{"message": "invalid protocol_version"},
		})
	}))
	defer srv.Close()

	_, err := Connect(ctx, RealtimeConnectConfig{
		URL:            srv.URL,
		APIKey:         "sk-test",
		ConnectTimeout: 2 * time.Second,
	})
	if !errors.Is(err, ErrProviderHTTP) || !strings.Contains(err.Error(), "invalid protocol_version") {
		t.Fatalf("handshake error = %v, want ErrProviderHTTP containing invalid protocol_version", err)
	}
}

func TestResampleWAVTo16kMono(t *testing.T) {
	// Generate a 24 kHz mono PCM16 0.5-second 400 Hz sine wave (12,000 samples).
	const (
		inRate    = 24000
		inSamples = 12000
		freqHz    = 400.0
	)
	samples24k := make([]int16, inSamples)
	for i := 0; i < inSamples; i++ {
		v := math.Sin(2 * math.Pi * freqHz * float64(i) / float64(inRate))
		samples24k[i] = int16(math.Round(v * 20000))
	}
	wav24k := encodePCM16MonoWAV(samples24k, inRate)

	outWAV, err := ResampleWAVTo16kMono(wav24k)
	if err != nil {
		t.Fatalf("ResampleWAVTo16kMono(24k) failed: %v", err)
	}

	// Expected output: 16 kHz mono PCM16, 0.5s = 8,000 samples.
	assertValid16kMonoWAV(t, outWAV, 8000)

	// Spot-check midpoint waveform accuracy against analytic 400 Hz sine at 16 kHz.
	for _, idx := range []int{100, 1000, 4000, 7500} {
		got := int16(binary.LittleEndian.Uint16(outWAV[44+idx*2 : 44+idx*2+2]))
		want := int16(math.Round(math.Sin(2*math.Pi*freqHz*float64(idx)/16000.0) * 20000))
		diff := math.Abs(float64(got) - float64(want))
		if diff > 120 {
			t.Fatalf("resampled sample[%d] = %d, want ~%d (diff=%.1f)", idx, got, want, diff)
		}
	}

	// Also verify stereo 44.1 kHz WAV with an intervening JUNK chunk resamples cleanly to 16 kHz mono.
	stereoWAV := buildStereoWAVWithJunk(44100, 4410) // 0.1s
	outStereo, err := ResampleWAVTo16kMono(stereoWAV)
	if err != nil {
		t.Fatalf("ResampleWAVTo16kMono(44.1k stereo) failed: %v", err)
	}
	assertValid16kMonoWAV(t, outStereo, 1600)

	// Invalid WAV input must fail with ErrInvalidAudio.
	if _, err := ResampleWAVTo16kMono([]byte("not-a-wav")); !errors.Is(err, ErrInvalidAudio) {
		t.Fatalf("invalid wav err = %v, want ErrInvalidAudio", err)
	}
}

func writeServerJSON(t *testing.T, ctx context.Context, conn *websocket.Conn, payload any) {
	t.Helper()
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Errorf("marshal server json: %v", err)
		return
	}
	if err := conn.Write(ctx, websocket.MessageText, raw); err != nil {
		t.Errorf("write server json: %v", err)
	}
}

func mustRecvEvent(t *testing.T, ch <-chan RealtimeEvent) RealtimeEvent {
	t.Helper()
	select {
	case ev, ok := <-ch:
		if !ok {
			t.Fatalf("events channel closed unexpectedly")
		}
		return ev
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for realtime event")
		return RealtimeEvent{}
	}
}

func assertValid16kMonoWAV(t *testing.T, wav []byte, wantSamples int) {
	t.Helper()
	if err := ValidateWAVHeader(wav); err != nil {
		t.Fatalf("ValidateWAVHeader failed: %v", err)
	}
	if string(wav[12:16]) != "fmt " {
		t.Fatalf("fmt chunk magic = %q, want \"fmt \"", string(wav[12:16]))
	}
	audioFormat := binary.LittleEndian.Uint16(wav[20:22])
	channels := binary.LittleEndian.Uint16(wav[22:24])
	sampleRate := binary.LittleEndian.Uint32(wav[24:28])
	bitsPerSample := binary.LittleEndian.Uint16(wav[34:36])
	dataLen := binary.LittleEndian.Uint32(wav[40:44])

	if audioFormat != 1 || channels != 1 || sampleRate != 16000 || bitsPerSample != 16 {
		t.Fatalf("unexpected wav format: fmt=%d ch=%d sr=%d bps=%d", audioFormat, channels, sampleRate, bitsPerSample)
	}
	wantDataLen := uint32(wantSamples * 2)
	if dataLen != wantDataLen || len(wav) != 44+int(wantDataLen) {
		t.Fatalf("wav dataLen=%d total=%d, want dataLen=%d total=%d", dataLen, len(wav), wantDataLen, 44+wantDataLen)
	}
}

func buildStereoWAVWithJunk(sampleRate int, frames int) []byte {
	const (
		channels      = 2
		bitsPerSample = 16
	)
	junkBody := []byte("123456")
	dataLen := frames * channels * 2
	totalSize := 4 + (8 + 16) + (8 + len(junkBody)) + (8 + dataLen)
	buf := make([]byte, 0, 8+totalSize)

	appendU16 := func(v uint16) {
		var b [2]byte
		binary.LittleEndian.PutUint16(b[:], v)
		buf = append(buf, b[:]...)
	}
	appendU32 := func(v uint32) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], v)
		buf = append(buf, b[:]...)
	}

	buf = append(buf, "RIFF"...)
	appendU32(uint32(totalSize))
	buf = append(buf, "WAVE"...)

	buf = append(buf, "fmt "...)
	appendU32(16)
	appendU16(1)
	appendU16(channels)
	appendU32(uint32(sampleRate))
	appendU32(uint32(sampleRate * channels * (bitsPerSample / 8)))
	appendU16(channels * (bitsPerSample / 8))
	appendU16(bitsPerSample)

	buf = append(buf, "JUNK"...)
	appendU32(uint32(len(junkBody)))
	buf = append(buf, junkBody...)

	buf = append(buf, "data"...)
	appendU32(uint32(dataLen))
	for i := 0; i < frames; i++ {
		appendU16(uint16(int16(1000)))
		appendU16(uint16(int16(3000)))
	}
	return buf
}
