package harness

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"

	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
)

// MaxToolRequestBytes caps inbound HTTP/MCP tool call payloads to protect board RAM.
const MaxToolRequestBytes = 256 * 1024

type httpInvokeRequest struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

type httpToolResponse struct {
	OK     bool   `json:"ok"`
	Tool   string `json:"tool,omitempty"`
	Result any    `json:"result,omitempty"`
	Error  string `json:"error,omitempty"`
}

// NewHTTPHandler returns an http.Handler serving O5 Harness HTTP tool discovery and invocation:
//   - GET  /harness/tools        -> lists all tool names, descriptions, and JSON Schemas
//   - POST /harness/tools/{name} -> invokes tool {name} with request body as JSON arguments
//   - POST /harness/invoke       -> invokes tool specified by {"name":"...","arguments":{...}}
func NewHTTPHandler(reg *Registry) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := strings.TrimSuffix(r.URL.Path, "/")
		switch {
		case path == "/harness/tools":
			if r.Method != http.MethodGet {
				writeJSON(w, http.StatusMethodNotAllowed, httpToolResponse{OK: false, Error: "method not allowed"})
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"ok":    true,
				"tools": reg.List(),
			})

		case strings.HasPrefix(path, "/harness/tools/"):
			if r.Method != http.MethodPost {
				writeJSON(w, http.StatusMethodNotAllowed, httpToolResponse{OK: false, Error: "method not allowed"})
				return
			}
			toolName := strings.TrimPrefix(path, "/harness/tools/")
			if toolName == "" || strings.Contains(toolName, "/") {
				writeJSON(w, http.StatusNotFound, httpToolResponse{OK: false, Error: "tool not found"})
				return
			}
			body, err := readBoundedBody(w, r, MaxToolRequestBytes)
			if err != nil {
				writeBodyReadError(w, err)
				return
			}
			res, err := reg.Invoke(r.Context(), toolName, body)
			if err != nil {
				writeJSON(w, mapToolErrorStatus(err), httpToolResponse{
					OK:    false,
					Tool:  toolName,
					Error: err.Error(),
				})
				return
			}
			writeJSON(w, http.StatusOK, httpToolResponse{
				OK:     true,
				Tool:   toolName,
				Result: res,
			})

		case path == "/harness/invoke":
			if r.Method != http.MethodPost {
				writeJSON(w, http.StatusMethodNotAllowed, httpToolResponse{OK: false, Error: "method not allowed"})
				return
			}
			body, err := readBoundedBody(w, r, MaxToolRequestBytes)
			if err != nil {
				writeBodyReadError(w, err)
				return
			}
			var req httpInvokeRequest
			if err := decodeStrictJSON(body, &req); err != nil || strings.TrimSpace(req.Name) == "" {
				writeJSON(w, http.StatusBadRequest, httpToolResponse{OK: false, Error: "invalid invoke payload: name is required"})
				return
			}
			res, err := reg.Invoke(r.Context(), req.Name, req.Arguments)
			if err != nil {
				writeJSON(w, mapToolErrorStatus(err), httpToolResponse{
					OK:    false,
					Tool:  req.Name,
					Error: err.Error(),
				})
				return
			}
			writeJSON(w, http.StatusOK, httpToolResponse{
				OK:     true,
				Tool:   req.Name,
				Result: res,
			})

		default:
			writeJSON(w, http.StatusNotFound, httpToolResponse{OK: false, Error: "harness endpoint not found"})
		}
	})
}

func readBoundedBody(w http.ResponseWriter, r *http.Request, limit int64) ([]byte, error) {
	if r.Body == nil {
		return nil, nil
	}
	limited := http.MaxBytesReader(w, r.Body, limit)
	return io.ReadAll(limited)
}

func writeBodyReadError(w http.ResponseWriter, err error) {
	var maxErr *http.MaxBytesError
	if errors.As(err, &maxErr) {
		writeJSON(w, http.StatusRequestEntityTooLarge, httpToolResponse{
			OK:    false,
			Error: "request payload exceeds 256 KiB limit",
		})
		return
	}
	writeJSON(w, http.StatusBadRequest, httpToolResponse{
		OK:    false,
		Error: "failed to read request body",
	})
}

func mapToolErrorStatus(err error) int {
	switch {
	case errors.Is(err, ErrUnknownTool), errors.Is(err, storage.ErrNotFound):
		return http.StatusNotFound
	case errors.Is(err, session.ErrInvalidSetTarget),
		errors.Is(err, ErrInvalidArguments),
		errors.Is(err, session.ErrSessionMismatch),
		errors.Is(err, session.ErrInvalidSessionID),
		errors.Is(err, session.ErrInvalidTrainingConfig):
		return http.StatusBadRequest
	case errors.Is(err, session.ErrSetMismatch),
		errors.Is(err, session.ErrNoActiveSession),
		errors.Is(err, session.ErrNoActiveSet),
		errors.Is(err, session.ErrSetAlreadyActive),
		errors.Is(err, session.ErrSessionAlreadyActive),
		errors.Is(err, session.ErrSetStopping),
		errors.Is(err, session.ErrSessionBusy):
		return http.StatusConflict
	default:
		return http.StatusInternalServerError
	}
}

func writeJSON(w http.ResponseWriter, code int, payload any) {
	encoded, err := json.Marshal(payload)
	if err != nil {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"ok":false,"error":"failed to encode json response"}`))
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_, _ = w.Write(encoded)
}
