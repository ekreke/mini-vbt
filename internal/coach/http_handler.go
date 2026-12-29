package coach

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/ekreke/mini-vbt/internal/audio"
)

const (
	// maxAgentHTTPBodyBytes caps JSON request bodies on /v1/agent/* endpoints at 256 KiB.
	maxAgentHTTPBodyBytes = 256 * 1024
	// defaultSSEKeepaliveInterval defines the SSE comment heartbeat interval.
	defaultSSEKeepaliveInterval = 20 * time.Second
)

// NewHTTPHandler builds an http.Handler serving the Mini-VBT Coach Agent HTTP, SSE,
// keyframe/audio asset, and full-duplex WebSocket endpoints under /v1/agent/*.
func NewHTTPHandler(
	agent *CoachAgent,
	bridge *RealtimeBridge,
	bus *EventBus,
	keyframes *KeyframeStore,
	audioDisp *audio.Dispatcher,
) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/v1/agent/chat", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeAgentJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		if agent == nil {
			writeAgentJSONError(w, http.StatusServiceUnavailable, "coach agent is not configured")
			return
		}
		var in ChatInput
		if err := decodeAgentJSONBody(w, r, &in, true); err != nil {
			writeAgentBodyError(w, err)
			return
		}
		if strings.TrimSpace(in.Message) == "" {
			writeAgentJSONError(w, http.StatusBadRequest, "message must not be empty")
			return
		}
		res, err := agent.Chat(r.Context(), in)
		if err != nil {
			writeAgentJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeAgentJSON(w, http.StatusOK, res)
	})

	mux.HandleFunc("/v1/agent/events", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeAgentJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		if bus == nil {
			writeAgentJSONError(w, http.StatusServiceUnavailable, "coach event bus is not configured")
			return
		}
		flusher, ok := w.(http.Flusher)
		if !ok {
			writeAgentJSONError(w, http.StatusInternalServerError, "streaming unsupported")
			return
		}

		// Subscribe before snapshotting recent events so concurrent publishes are never dropped.
		subCh, unsub := bus.Subscribe()
		defer unsub()

		includeRecent := parseAgentBoolParam(r.URL.Query().Get("recent"), true)
		var recent []CoachEvent
		if includeRecent {
			recent = bus.Recent(0)
		}

		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")
		w.WriteHeader(http.StatusOK)
		flusher.Flush()

		seen := make(map[string]struct{}, len(recent))
		for _, ev := range recent {
			if ev.ID != "" {
				seen[ev.ID] = struct{}{}
			}
			if err := writeSSECoachEvent(w, flusher, ev); err != nil {
				return
			}
		}

		ticker := time.NewTicker(defaultSSEKeepaliveInterval)
		defer ticker.Stop()

		for {
			select {
			case <-r.Context().Done():
				return
			case ev, ok := <-subCh:
				if !ok {
					return
				}
				if ev.ID != "" {
					if _, dup := seen[ev.ID]; dup {
						continue
					}
					seen[ev.ID] = struct{}{}
				}
				if err := writeSSECoachEvent(w, flusher, ev); err != nil {
					return
				}
			case <-ticker.C:
				if _, err := io.WriteString(w, ": keepalive\n\n"); err != nil {
					return
				}
				flusher.Flush()
			}
		}
	})

	mux.HandleFunc("/v1/agent/review-set", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeAgentJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		if agent == nil {
			writeAgentJSONError(w, http.StatusServiceUnavailable, "coach agent is not configured")
			return
		}
		var in SetReviewInput
		if err := decodeAgentJSONBody(w, r, &in, false); err != nil {
			writeAgentBodyError(w, err)
			return
		}
		ev, err := agent.ReviewSet(r.Context(), in)
		if err != nil {
			writeAgentJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeAgentJSON(w, http.StatusOK, ev)
	})

	mux.HandleFunc("/v1/agent/keyframes/", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeAgentJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		id := strings.TrimPrefix(r.URL.Path, "/v1/agent/keyframes/")
		if id == "" || strings.Contains(id, "/") {
			writeAgentJSONError(w, http.StatusNotFound, "keyframe not found")
			return
		}
		if keyframes == nil {
			writeAgentJSONError(w, http.StatusNotFound, "keyframe store is not configured")
			return
		}

		var (
			rec KeyframeRecord
			ok  bool
		)
		if id == "latest" {
			rec, ok = keyframes.Latest()
		} else {
			rec, ok = keyframes.Get(id)
		}
		if !ok || len(rec.JPEG) == 0 {
			writeAgentJSONError(w, http.StatusNotFound, "keyframe not found")
			return
		}

		w.Header().Set("Content-Type", "image/jpeg")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Keyframe-ID", rec.ID)
		w.Header().Set("Content-Length", strconv.Itoa(len(rec.JPEG)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(rec.JPEG)
	})

	mux.HandleFunc("/v1/agent/audio/", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeAgentJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		id := strings.TrimPrefix(r.URL.Path, "/v1/agent/audio/")
		if id == "" || strings.Contains(id, "/") {
			writeAgentJSONError(w, http.StatusNotFound, "audio clip not found")
			return
		}
		if audioDisp == nil {
			writeAgentJSONError(w, http.StatusNotFound, "audio dispatcher is not configured")
			return
		}
		wav, ok := audioDisp.GetWAV(id)
		if !ok || len(wav) == 0 {
			writeAgentJSONError(w, http.StatusNotFound, "audio clip not found")
			return
		}

		w.Header().Set("Content-Type", "audio/wav")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Content-Length", strconv.Itoa(len(wav)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(wav)
	})

	mux.HandleFunc("/v1/agent/realtime/status", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeAgentJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		if bridge == nil {
			writeAgentJSON(w, http.StatusOK, RealtimeStatus{})
			return
		}
		writeAgentJSON(w, http.StatusOK, bridge.Status())
	})

	mux.HandleFunc("/v1/agent/realtime", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeAgentJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		if bridge == nil {
			writeAgentJSONError(w, http.StatusServiceUnavailable, "realtime coach bridge is not configured")
			return
		}
		bridge.ServeWS(w, r)
	})

	return mux
}

func writeSSECoachEvent(w http.ResponseWriter, flusher http.Flusher, ev CoachEvent) error {
	payload, err := json.Marshal(ev)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "event: coach\ndata: %s\n\n", payload); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

func decodeAgentJSONBody(w http.ResponseWriter, r *http.Request, dst any, required bool) error {
	if r.Body == nil {
		if required {
			return errors.New("request body is required")
		}
		return nil
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxAgentHTTPBodyBytes)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return err
	}
	if len(strings.TrimSpace(string(raw))) == 0 {
		if required {
			return errors.New("request body is required")
		}
		return nil
	}
	if err := json.Unmarshal(raw, dst); err != nil {
		return errors.New("invalid JSON request body")
	}
	return nil
}

func writeAgentBodyError(w http.ResponseWriter, err error) {
	var maxErr *http.MaxBytesError
	if errors.As(err, &maxErr) {
		writeAgentJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds 256 KiB limit")
		return
	}
	writeAgentJSONError(w, http.StatusBadRequest, err.Error())
}

func parseAgentBoolParam(raw string, defaultVal bool) bool {
	trimmed := strings.ToLower(strings.TrimSpace(raw))
	if trimmed == "" {
		return defaultVal
	}
	switch trimmed {
	case "1", "true", "yes":
		return true
	case "0", "false", "no":
		return false
	default:
		return defaultVal
	}
}

func writeAgentJSON(w http.ResponseWriter, statusCode int, payload any) {
	encoded, err := json.Marshal(payload)
	if err != nil {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"failed to encode json response"}`))
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(statusCode)
	_, _ = w.Write(encoded)
}

func writeAgentJSONError(w http.ResponseWriter, statusCode int, msg string) {
	writeAgentJSON(w, statusCode, map[string]any{
		"error": msg,
	})
}
