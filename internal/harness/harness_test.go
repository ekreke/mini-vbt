package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
)

func newTestHarness(t *testing.T) (*Registry, *session.Manager, func()) {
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
	reg, err := NewRegistry(mgr, nil)
	if err != nil {
		_ = store.Close()
		t.Fatalf("NewRegistry failed: %v", err)
	}
	return reg, mgr, func() { _ = store.Close() }
}

func TestHarnessHTTP_AllToolsAndSecurityLimits(t *testing.T) {
	reg, _, cleanup := newTestHarness(t)
	defer cleanup()

	h := NewHTTPHandler(reg)

	// 1. Tool discovery.
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/harness/tools", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /harness/tools status got %d, want 200", rec.Code)
	}
	var listResp struct {
		OK    bool       `json:"ok"`
		Tools []ToolSpec `json:"tools"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listResp); err != nil || !listResp.OK || len(listResp.Tools) != 14 {
		t.Fatalf("unexpected tools list: %+v err=%v", listResp, err)
	}

	// 2. set_config -> start_set -> get_live_status -> stop_set -> get_recovery_advice -> end_session -> export_session_report -> query_history.
	postTool := func(path, payload string) *httptest.ResponseRecorder {
		r := httptest.NewRecorder()
		h.ServeHTTP(r, httptest.NewRequest(http.MethodPost, path, strings.NewReader(payload)))
		return r
	}

	if r := postTool("/harness/tools/set_config", `{"exercise":"custom","custom_exercise_name":"bicep_curl","load_kg":32.5,"velocity_loss_threshold_pct":15}`); r.Code != http.StatusOK {
		t.Fatalf("set_config failed: code=%d body=%s", r.Code, r.Body.String())
	}
	if r := postTool("/harness/tools/start_set", `{"session_id":"sess-harness-1"}`); r.Code != http.StatusOK {
		t.Fatalf("start_set failed: code=%d body=%s", r.Code, r.Body.String())
	}
	if r := postTool("/harness/tools/get_live_status", `{}`); r.Code != http.StatusOK || !strings.Contains(r.Body.String(), "sess-harness-1") {
		t.Fatalf("get_live_status failed: code=%d body=%s", r.Code, r.Body.String())
	}
	if r := postTool("/harness/tools/stop_set", `{"session_id":"sess-harness-1"}`); r.Code != http.StatusOK {
		t.Fatalf("stop_set failed: code=%d body=%s", r.Code, r.Body.String())
	}
	if r := postTool("/harness/tools/get_recovery_advice", `{"current_hr_bpm":112}`); r.Code != http.StatusOK || !strings.Contains(r.Body.String(), `"hr_source":"explicit"`) {
		t.Fatalf("get_recovery_advice failed: code=%d body=%s", r.Code, r.Body.String())
	}
	if r := postTool("/harness/invoke", `{"name":"end_session","arguments":{"session_id":"sess-harness-1"}}`); r.Code != http.StatusOK {
		t.Fatalf("invoke end_session failed: code=%d body=%s", r.Code, r.Body.String())
	}
	if r := postTool("/harness/tools/export_session_report", `{"session_id":"sess-harness-1","include_markdown":true}`); r.Code != http.StatusOK || !strings.Contains(r.Body.String(), "custom:bicep_curl") {
		t.Fatalf("export_session_report failed: code=%d body=%s", r.Code, r.Body.String())
	}
	if r := postTool("/harness/tools/query_history", `{"exercise":"custom","custom_exercise_name":"bicep_curl","limit":5}`); r.Code != http.StatusOK || !strings.Contains(r.Body.String(), `"count":1`) {
		t.Fatalf("query_history failed: code=%d body=%s", r.Code, r.Body.String())
	}

	// 3. Error mapping: unknown tool -> 404, invalid args -> 400, conflict -> 409, oversized body -> 413.
	if r := postTool("/harness/tools/non_existent", `{}`); r.Code != http.StatusNotFound {
		t.Fatalf("unknown tool expected 404, got %d", r.Code)
	}
	if r := postTool("/harness/tools/set_config", `{"unknown_field":1}`); r.Code != http.StatusBadRequest {
		t.Fatalf("unknown field expected 400, got %d", r.Code)
	}
	if r := postTool("/harness/tools/stop_set", `{}`); r.Code != http.StatusConflict {
		t.Fatalf("stop_set when idle expected 409, got %d", r.Code)
	}
	oversized := bytes.Repeat([]byte("a"), MaxToolRequestBytes+1024)
	rBig := httptest.NewRecorder()
	h.ServeHTTP(rBig, httptest.NewRequest(http.MethodPost, "/harness/tools/set_config", bytes.NewReader(oversized)))
	if rBig.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized request expected 413, got %d", rBig.Code)
	}
}

func TestHarnessMCP_JSONRPC2Lifecycle(t *testing.T) {
	reg, _, cleanup := newTestHarness(t)
	defer cleanup()

	mcp := NewMCPHandler(reg, "v0.4.0")

	callMCP := func(payload string) *httptest.ResponseRecorder {
		r := httptest.NewRecorder()
		mcp.ServeHTTP(r, httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(payload)))
		return r
	}

	// initialize
	rInit := callMCP(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}`)
	if rInit.Code != http.StatusOK || !strings.Contains(rInit.Body.String(), `"name":"mini-vbt"`) {
		t.Fatalf("MCP initialize failed: code=%d body=%s", rInit.Code, rInit.Body.String())
	}

	// notifications/initialized
	rNotif := callMCP(`{"jsonrpc":"2.0","method":"notifications/initialized"}`)
	if rNotif.Code != http.StatusAccepted {
		t.Fatalf("MCP notification expected 202, got %d", rNotif.Code)
	}

	// ping
	rPing := callMCP(`{"jsonrpc":"2.0","id":2,"method":"ping"}`)
	if rPing.Code != http.StatusOK || !strings.Contains(rPing.Body.String(), `"result":{}`) {
		t.Fatalf("MCP ping failed: code=%d body=%s", rPing.Code, rPing.Body.String())
	}

	// tools/list
	rList := callMCP(`{"jsonrpc":"2.0","id":3,"method":"tools/list"}`)
	if rList.Code != http.StatusOK || !strings.Contains(rList.Body.String(), `"set_config"`) || !strings.Contains(rList.Body.String(), `"export_session_report"`) {
		t.Fatalf("MCP tools/list failed: code=%d body=%s", rList.Code, rList.Body.String())
	}

	// tools/call success
	rCall := callMCP(`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"set_config","arguments":{"exercise":"deadlift","load_kg":140}}}`)
	if rCall.Code != http.StatusOK || !strings.Contains(rCall.Body.String(), `"deadlift"`) || strings.Contains(rCall.Body.String(), `"isError":true`) {
		t.Fatalf("MCP tools/call set_config failed: code=%d body=%s", rCall.Code, rCall.Body.String())
	}

	// tools/call business error -> isError: true
	rBizErr := callMCP(`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"stop_set","arguments":{}}}`)
	if rBizErr.Code != http.StatusOK || !strings.Contains(rBizErr.Body.String(), `"isError":true`) {
		t.Fatalf("MCP tools/call business error expected isError=true, got: %s", rBizErr.Body.String())
	}

	// tools/call unknown tool -> JSON-RPC error -32602
	rUnknown := callMCP(`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"missing_tool","arguments":{}}}`)
	if rUnknown.Code != http.StatusOK || !strings.Contains(rUnknown.Body.String(), `-32602`) {
		t.Fatalf("MCP unknown tool expected -32602, got: %s", rUnknown.Body.String())
	}

	// Large integer ID (> 2^53) must preserve exact digits without float64 rounding.
	rBigID := callMCP(`{"jsonrpc":"2.0","id":9007199254740993,"method":"ping"}`)
	if rBigID.Code != http.StatusOK || !strings.Contains(rBigID.Body.String(), `"id":9007199254740993`) {
		t.Fatalf("MCP large integer ID lost precision: %s", rBigID.Body.String())
	}

	// Batch array request -> -32600 Invalid Request; null/object ID -> -32600.
	rBatch := callMCP(`[{"jsonrpc":"2.0","id":1,"method":"ping"}]`)
	if rBatch.Code != http.StatusBadRequest || !strings.Contains(rBatch.Body.String(), `-32600`) {
		t.Fatalf("MCP batch array expected 400/-32600, got code=%d body=%s", rBatch.Code, rBatch.Body.String())
	}
	rNullID := callMCP(`{"jsonrpc":"2.0","id":null,"method":"ping"}`)
	if rNullID.Code != http.StatusBadRequest || !strings.Contains(rNullID.Body.String(), `-32600`) {
		t.Fatalf("MCP null id expected 400/-32600, got code=%d body=%s", rNullID.Code, rNullID.Body.String())
	}
}

func TestHarness_StrictValidationAndTrailingGarbageRejected(t *testing.T) {
	reg, _, cleanup := newTestHarness(t)
	defer cleanup()

	h := NewHTTPHandler(reg)
	postTool := func(path, payload string) *httptest.ResponseRecorder {
		r := httptest.NewRecorder()
		h.ServeHTTP(r, httptest.NewRequest(http.MethodPost, path, strings.NewReader(payload)))
		return r
	}

	// Trailing garbage after valid JSON must be rejected.
	if r := postTool("/harness/tools/set_config", `{"load_kg":80} trailing`); r.Code != http.StatusBadRequest {
		t.Fatalf("trailing JSON garbage expected 400, got %d body=%s", r.Code, r.Body.String())
	}
	// Non-custom exercise must clear custom_exercise_name even if both are supplied.
	if r := postTool("/harness/tools/set_config", `{"exercise":"squat","custom_exercise_name":"ignored_name"}`); r.Code != http.StatusOK || strings.Contains(r.Body.String(), "ignored_name") {
		t.Fatalf("expected non-custom exercise to drop custom_exercise_name, got code=%d body=%s", r.Code, r.Body.String())
	}
	// Idle get_live_status with non-empty session_id must fail with 400 (ErrSessionMismatch).
	if r := postTool("/harness/tools/get_live_status", `{"session_id":"missing"}`); r.Code != http.StatusBadRequest {
		t.Fatalf("idle get_live_status with unknown session_id expected 400, got %d body=%s", r.Code, r.Body.String())
	}
	// Invalid config patch on start_set must return 400 Bad Request rather than 500 Internal Server Error.
	if r := postTool("/harness/tools/start_set", `{"config":{"load_kg":-1}}`); r.Code != http.StatusBadRequest {
		t.Fatalf("start_set with negative load_kg expected 400, got %d body=%s", r.Code, r.Body.String())
	}
	// Invalid exercise enum or reversed time window in query_history must fail with 400.
	if r := postTool("/harness/tools/query_history", `{"exercise":"invalid_move"}`); r.Code != http.StatusBadRequest {
		t.Fatalf("invalid query_history exercise expected 400, got %d", r.Code)
	}
	if r := postTool("/harness/tools/query_history", `{"since_unix_sec":200,"until_unix_sec":100}`); r.Code != http.StatusBadRequest {
		t.Fatalf("reversed time window expected 400, got %d", r.Code)
	}
}

func TestO5ToolsExampleJSONMatchesRegistry(t *testing.T) {
	reg, _, cleanup := newTestHarness(t)
	defer cleanup()

	manifestPath := filepath.Join("..", "..", "configs", "o5_tools.example.json")
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatalf("read %s failed: %v", manifestPath, err)
	}
	var manifest struct {
		Service    string `json:"service"`
		Foreground struct {
			Mode string `json:"mode"`
		} `json:"foreground"`
		Tools []struct {
			Name string `json:"name"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(raw, &manifest); err != nil {
		t.Fatalf("parse o5_tools.example.json failed: %v", err)
	}
	if manifest.Service != "mini-vbt" || manifest.Foreground.Mode != "audio" {
		t.Fatalf("unexpected manifest header: %+v", manifest)
	}

	regTools := reg.List()
	if len(manifest.Tools) != len(regTools) {
		t.Fatalf("manifest tools count got %d, want %d", len(manifest.Tools), len(regTools))
	}
	for i := range regTools {
		if manifest.Tools[i].Name != regTools[i].Name {
			t.Fatalf("manifest tool[%d] got %q, want %q", i, manifest.Tools[i].Name, regTools[i].Name)
		}
	}
	if len(reg.LLMToolDefinitions()) != len(regTools) {
		t.Fatalf("LLMToolDefinitions count mismatch")
	}
}

func TestHarnessAndMCPSetTarget(t *testing.T) {
	reg, m, cleanup := newTestHarness(t)
	defer cleanup()
	ctx := context.Background()
	if _, _, _, err := m.StartSet(ctx, "dual", nil); err != nil {
		t.Fatal(err)
	}
	h := NewHTTPHandler(reg)
	call := func(handler http.Handler, path, body string, code int) string {
		t.Helper()
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)))
		if w.Code != code {
			t.Fatalf("status %d: %s", w.Code, w.Body.String())
		}
		return w.Body.String()
	}
	const first = `{"session_id":"dual","expected_set_index":1}`
	call(h, "/harness/tools/stop_set", first, 200)
	if _, _, _, err := m.StartSet(ctx, "dual", nil); err != nil {
		t.Fatal(err)
	}
	call(h, "/harness/tools/stop_set", first, 409)
	call(h, "/harness/tools/end_session", first, 409)
	mcp := NewMCPHandler(reg, "dev")
	result := call(mcp, "/mcp", `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"end_session","arguments":`+first+`}}`, 200)
	if !strings.Contains(result, `"isError":true`) || !m.LiveStatus().SetActive {
		t.Fatal(result)
	}
	call(h, "/harness/tools/end_session", `{"session_id":"dual","expected_set_index":2}`, 200)
}

type fakeTelemetryPublisher struct {
	mu     sync.Mutex
	events []model.LiveTelemetry
}

func (f *fakeTelemetryPublisher) Publish(tel model.LiveTelemetry) {
	f.mu.Lock()
	f.events = append(f.events, tel)
	f.mu.Unlock()
}

func (f *fakeTelemetryPublisher) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.events)
}

func TestHarness_ExtendedAgentToolsUnwiredAndWired(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer func() { _ = store.Close() }()

	clk := clock.NewFakeClock(1_000_000)
	mgr, err := session.NewManager(store, session.WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}
	pub := &fakeTelemetryPublisher{}
	reg, err := NewRegistry(mgr, pub)
	if err != nil {
		t.Fatalf("NewRegistry failed: %v", err)
	}

	h := NewHTTPHandler(reg)
	postTool := func(name, payload string) *httptest.ResponseRecorder {
		t.Helper()
		r := httptest.NewRecorder()
		h.ServeHTTP(r, httptest.NewRequest(http.MethodPost, "/harness/tools/"+name, strings.NewReader(payload)))
		return r
	}

	// 1. Every registered tool schema must declare at least one property for o5_v5 parser compatibility.
	for _, spec := range reg.List() {
		var schema struct {
			Type       string         `json:"type"`
			Properties map[string]any `json:"properties"`
		}
		if err := json.Unmarshal(spec.InputSchema, &schema); err != nil {
			t.Fatalf("tool %q invalid input_schema JSON: %v", spec.Name, err)
		}
		if schema.Type != "object" || len(schema.Properties) == 0 {
			t.Fatalf("tool %q must define non-empty object properties, got %s", spec.Name, string(spec.InputSchema))
		}
	}

	// 2. Unwired graceful responses for all 6 new tools.
	unwiredCases := []struct {
		tool    string
		payload string
		wantMsg string
	}{
		{tool: "capture_snapshot", payload: `{"tag":"live"}`, wantMsg: "camera snapshot is not wired"},
		{tool: "prescribe_next_set", payload: `{"apply":true}`, wantMsg: "not wired"},
		{tool: "analyze_set_form", payload: `{"session_id":"s1","set_index":1}`, wantMsg: "not wired"},
		{tool: "speak_cue", payload: `{"text":"Drive faster!"}`, wantMsg: "not wired"},
		{tool: "get_health_readiness", payload: `{"refresh":true}`, wantMsg: "not wired"},
		{tool: "sync_session_to_google_health", payload: `{"session_id":"s1","retry_all":false}`, wantMsg: "not wired"},
	}
	for _, tc := range unwiredCases {
		rec := postTool(tc.tool, tc.payload)
		if rec.Code != http.StatusOK {
			t.Fatalf("unwired %s expected 200, got %d body=%s", tc.tool, rec.Code, rec.Body.String())
		}
		var resp struct {
			OK     bool `json:"ok"`
			Result struct {
				Available bool   `json:"available"`
				Message   string `json:"message"`
			} `json:"result"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatalf("unwired %s decode failed: %v", tc.tool, err)
		}
		if !resp.OK || resp.Result.Available || !strings.Contains(resp.Result.Message, tc.wantMsg) {
			t.Fatalf("unwired %s unexpected response: %+v", tc.tool, resp)
		}
	}
	if pub.count() != 0 {
		t.Fatalf("unwired prescribe_next_set must not publish telemetry, got %d events", pub.count())
	}

	// 3. Strict unknown-field rejection for all 6 new tools.
	for _, tool := range []string{
		"capture_snapshot",
		"prescribe_next_set",
		"analyze_set_form",
		"speak_cue",
		"get_health_readiness",
		"sync_session_to_google_health",
	} {
		rec := postTool(tool, `{"unknown_field":123}`)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("%s unknown field expected 400, got %d body=%s", tool, rec.Code, rec.Body.String())
		}
	}

	// 4. Invalid arguments validation for speak_cue and analyze_set_form.
	invalidSpeakCases := []string{
		`{}`,
		`{"text":""}`,
		`{"text":"   "}`,
		`{"text":"` + strings.Repeat("a", 241) + `"}`,
		`{"text":"` + strings.Repeat("快", 241) + `"}`,
		`{"text":"Push hard","priority":"critical"}`,
	}
	for _, payload := range invalidSpeakCases {
		rec := postTool("speak_cue", payload)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("invalid speak_cue payload=%q expected 400, got %d body=%s", payload, rec.Code, rec.Body.String())
		}
	}
	if rec := postTool("analyze_set_form", `{"set_index":-1}`); rec.Code != http.StatusBadRequest {
		t.Fatalf("negative set_index expected 400, got %d body=%s", rec.Code, rec.Body.String())
	}

	// 5. Wire all 6 AgentDeps callbacks and verify invocations, args forwarding, and live publish.
	var (
		gotCaptureCalled   bool
		gotPrescribeApply  []bool
		gotAnalyzeSession  string
		gotAnalyzeSetIndex int
		gotSpeakText       string
		gotSpeakPriority   string
		gotHealthRefresh   bool
		gotSyncSession     string
		gotSyncRetryAll    bool
	)
	reg.SetAgentDeps(AgentDeps{
		CaptureSnapshot: func(_ context.Context) (any, error) {
			gotCaptureCalled = true
			return map[string]any{"available": true, "frame_id": "frame-42"}, nil
		},
		PrescribeNextSet: func(_ context.Context, apply bool) (any, error) {
			gotPrescribeApply = append(gotPrescribeApply, apply)
			return map[string]any{"recommended_load_kg": 105.0, "applied": apply}, nil
		},
		AnalyzeSetForm: func(_ context.Context, sessionID string, setIndex int) (any, error) {
			gotAnalyzeSession = sessionID
			gotAnalyzeSetIndex = setIndex
			return map[string]any{"score": 92, "session_id": sessionID, "set_index": setIndex}, nil
		},
		SpeakCue: func(_ context.Context, text string, priority string) (any, error) {
			gotSpeakText = text
			gotSpeakPriority = priority
			return map[string]any{"spoken": true, "text": text, "priority": priority}, nil
		},
		GetHealthReadiness: func(_ context.Context, refresh bool) (any, error) {
			gotHealthRefresh = refresh
			return map[string]any{"readiness_score": 84, "refreshed": refresh}, nil
		},
		SyncSessionToGoogleHealth: func(_ context.Context, sessionID string, retryAll bool) (any, error) {
			gotSyncSession = sessionID
			gotSyncRetryAll = retryAll
			return map[string]any{"synced": true, "session_id": sessionID, "retry_all": retryAll}, nil
		},
	})

	if rec := postTool("capture_snapshot", `{"tag":"live"}`); rec.Code != http.StatusOK || !gotCaptureCalled || !strings.Contains(rec.Body.String(), `"frame-42"`) {
		t.Fatalf("wired capture_snapshot failed: code=%d body=%s", rec.Code, rec.Body.String())
	}

	if rec := postTool("prescribe_next_set", `{"apply":false}`); rec.Code != http.StatusOK || pub.count() != 0 {
		t.Fatalf("wired prescribe_next_set(apply=false) failed: code=%d pub=%d body=%s", rec.Code, pub.count(), rec.Body.String())
	}
	if rec := postTool("prescribe_next_set", `{"apply":true}`); rec.Code != http.StatusOK || pub.count() != 1 {
		t.Fatalf("wired prescribe_next_set(apply=true) failed: code=%d pub=%d body=%s", rec.Code, pub.count(), rec.Body.String())
	}
	if len(gotPrescribeApply) != 2 || gotPrescribeApply[0] || !gotPrescribeApply[1] {
		t.Fatalf("unexpected prescribe apply sequence: %+v", gotPrescribeApply)
	}

	if rec := postTool("analyze_set_form", `{"session_id":" sess-9 ","set_index":3}`); rec.Code != http.StatusOK || gotAnalyzeSession != "sess-9" || gotAnalyzeSetIndex != 3 {
		t.Fatalf("wired analyze_set_form failed: code=%d session=%q idx=%d body=%s", rec.Code, gotAnalyzeSession, gotAnalyzeSetIndex, rec.Body.String())
	}

	// speak_cue default priority ("normal") and explicit "urgent" with boundary 240 runes.
	if rec := postTool("speak_cue", `{"text":"  Keep chest tall  "}`); rec.Code != http.StatusOK || gotSpeakText != "Keep chest tall" || gotSpeakPriority != "normal" {
		t.Fatalf("wired speak_cue default failed: code=%d text=%q prio=%q body=%s", rec.Code, gotSpeakText, gotSpeakPriority, rec.Body.String())
	}
	maxCue := strings.Repeat("稳", 240)
	if rec := postTool("speak_cue", `{"text":"`+maxCue+`","priority":"urgent"}`); rec.Code != http.StatusOK || gotSpeakText != maxCue || gotSpeakPriority != "urgent" {
		t.Fatalf("wired speak_cue urgent 240-rune failed: code=%d prio=%q body=%s", rec.Code, gotSpeakPriority, rec.Body.String())
	}

	if rec := postTool("get_health_readiness", `{"refresh":true}`); rec.Code != http.StatusOK || !gotHealthRefresh || !strings.Contains(rec.Body.String(), `"readiness_score":84`) {
		t.Fatalf("wired get_health_readiness failed: code=%d body=%s", rec.Code, rec.Body.String())
	}

	if rec := postTool("sync_session_to_google_health", `{"session_id":" sess-9 ","retry_all":true}`); rec.Code != http.StatusOK || gotSyncSession != "sess-9" || !gotSyncRetryAll {
		t.Fatalf("wired sync_session_to_google_health failed: code=%d sess=%q retry=%v body=%s", rec.Code, gotSyncSession, gotSyncRetryAll, rec.Body.String())
	}

	// 6. Callback error propagation -> HTTP 500.
	reg.SetAgentDeps(AgentDeps{
		CaptureSnapshot: func(_ context.Context) (any, error) {
			return nil, errors.New("camera offline")
		},
	})
	if rec := postTool("capture_snapshot", `{}`); rec.Code != http.StatusInternalServerError || !strings.Contains(rec.Body.String(), "camera offline") {
		t.Fatalf("callback error expected 500, got %d body=%s", rec.Code, rec.Body.String())
	}
}

func TestHarnessMCP_ExtendedToolsListAndCall(t *testing.T) {
	reg, _, cleanup := newTestHarness(t)
	defer cleanup()

	reg.SetAgentDeps(AgentDeps{
		CaptureSnapshot: func(_ context.Context) (any, error) {
			return map[string]any{"available": true, "bytes": 1024}, nil
		},
		SpeakCue: func(_ context.Context, text string, priority string) (any, error) {
			return map[string]any{"spoken": true, "text": text, "priority": priority}, nil
		},
		GetHealthReadiness: func(_ context.Context, refresh bool) (any, error) {
			return map[string]any{"readiness": 90, "refresh": refresh}, nil
		},
	})

	mcp := NewMCPHandler(reg, "v0.5.0")
	callMCP := func(payload string) *httptest.ResponseRecorder {
		t.Helper()
		r := httptest.NewRecorder()
		mcp.ServeHTTP(r, httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(payload)))
		return r
	}

	// tools/list must return all 14 tools.
	rList := callMCP(`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`)
	if rList.Code != http.StatusOK {
		t.Fatalf("MCP tools/list status got %d, want 200", rList.Code)
	}
	var listResp struct {
		Result struct {
			Tools []struct {
				Name string `json:"name"`
			} `json:"tools"`
		} `json:"result"`
	}
	if err := json.Unmarshal(rList.Body.Bytes(), &listResp); err != nil {
		t.Fatalf("MCP tools/list decode failed: %v", err)
	}
	if len(listResp.Result.Tools) != 14 {
		t.Fatalf("MCP tools/list count got %d, want 14", len(listResp.Result.Tools))
	}

	// tools/call wired capture_snapshot.
	rSnap := callMCP(`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"capture_snapshot","arguments":{"tag":"live"}}}`)
	if rSnap.Code != http.StatusOK || !strings.Contains(rSnap.Body.String(), `"bytes":1024`) || strings.Contains(rSnap.Body.String(), `"isError":true`) {
		t.Fatalf("MCP capture_snapshot failed: code=%d body=%s", rSnap.Code, rSnap.Body.String())
	}

	// tools/call wired speak_cue.
	rCue := callMCP(`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"speak_cue","arguments":{"text":"Explode up!","priority":"urgent"}}}`)
	if rCue.Code != http.StatusOK || !strings.Contains(rCue.Body.String(), `"urgent"`) || strings.Contains(rCue.Body.String(), `"isError":true`) {
		t.Fatalf("MCP speak_cue failed: code=%d body=%s", rCue.Code, rCue.Body.String())
	}

	// tools/call invalid speak_cue -> isError: true.
	rBadCue := callMCP(`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"speak_cue","arguments":{"text":""}}}`)
	if rBadCue.Code != http.StatusOK || !strings.Contains(rBadCue.Body.String(), `"isError":true`) {
		t.Fatalf("MCP invalid speak_cue expected isError=true, got: %s", rBadCue.Body.String())
	}

	// tools/call wired get_health_readiness.
	rHealth := callMCP(`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"get_health_readiness","arguments":{"refresh":true}}}`)
	if rHealth.Code != http.StatusOK || !strings.Contains(rHealth.Body.String(), `"readiness":90`) || strings.Contains(rHealth.Body.String(), `"isError":true`) {
		t.Fatalf("MCP get_health_readiness failed: code=%d body=%s", rHealth.Code, rHealth.Body.String())
	}

	// tools/call unwired sync_session_to_google_health -> graceful available:false without isError.
	rSync := callMCP(`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"sync_session_to_google_health","arguments":{"retry_all":true}}}`)
	if rSync.Code != http.StatusOK || !strings.Contains(rSync.Body.String(), `"available":false`) || strings.Contains(rSync.Body.String(), `"isError":true`) {
		t.Fatalf("MCP unwired sync_session_to_google_health failed: code=%d body=%s", rSync.Code, rSync.Body.String())
	}
}
