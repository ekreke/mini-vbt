package harness

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
)

const mcpProtocolVersion = "2025-03-26"

type jsonRPCRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type jsonRPCResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Result  any             `json:"result,omitempty"`
	Error   *jsonRPCError   `json:"error,omitempty"`
}

type jsonRPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type mcpToolDescriptor struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"inputSchema"`
}

type mcpContentItem struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type mcpCallToolResult struct {
	Content           []mcpContentItem `json:"content"`
	StructuredContent any              `json:"structuredContent,omitempty"`
	IsError           bool             `json:"isError,omitempty"`
}

// NewMCPHandler returns a zero-dependency MCP JSON-RPC 2.0 Streamable HTTP handler (POST /mcp)
// supporting initialize, notifications/initialized, ping, tools/list, and tools/call.
func NewMCPHandler(reg *Registry, serverVersion string) http.Handler {
	if strings.TrimSpace(serverVersion) == "" {
		serverVersion = "dev"
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeRPCJSON(w, http.StatusMethodNotAllowed, jsonRPCResponse{
				JSONRPC: "2.0",
				Error:   &jsonRPCError{Code: -32600, Message: "only POST is supported on /mcp"},
			})
			return
		}

		body, err := readBoundedBody(w, r, MaxToolRequestBytes)
		if err != nil {
			var maxErr *http.MaxBytesError
			code := http.StatusBadRequest
			rpcCode := -32700
			msg := "failed to read request body"
			if errors.As(err, &maxErr) {
				code = http.StatusRequestEntityTooLarge
				rpcCode = -32600
				msg = "request payload exceeds 256 KiB limit"
			}
			writeRPCJSON(w, code, jsonRPCResponse{
				JSONRPC: "2.0",
				Error:   &jsonRPCError{Code: rpcCode, Message: msg},
			})
			return
		}

		trimmedBody := bytes.TrimSpace(body)
		if len(trimmedBody) == 0 {
			writeRPCJSON(w, http.StatusBadRequest, jsonRPCResponse{
				JSONRPC: "2.0",
				Error:   &jsonRPCError{Code: -32700, Message: "empty JSON payload"},
			})
			return
		}
		if trimmedBody[0] == '[' {
			writeRPCJSON(w, http.StatusBadRequest, jsonRPCResponse{
				JSONRPC: "2.0",
				Error:   &jsonRPCError{Code: -32600, Message: "JSON-RPC batch requests are not supported"},
			})
			return
		}

		var req jsonRPCRequest
		if err := json.Unmarshal(trimmedBody, &req); err != nil {
			writeRPCJSON(w, http.StatusBadRequest, jsonRPCResponse{
				JSONRPC: "2.0",
				Error:   &jsonRPCError{Code: -32700, Message: "invalid JSON payload"},
			})
			return
		}
		if req.JSONRPC != "2.0" || strings.TrimSpace(req.Method) == "" {
			writeRPCJSON(w, http.StatusBadRequest, jsonRPCResponse{
				JSONRPC: "2.0",
				Error:   &jsonRPCError{Code: -32600, Message: "invalid JSON-RPC 2.0 request"},
			})
			return
		}

		rawID := bytes.TrimSpace(req.ID)
		// Handle JSON-RPC notifications (no id field) without emitting a response body.
		if req.Method == "notifications/initialized" || len(rawID) == 0 {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		if !isValidMCPRequestID(rawID) {
			writeRPCJSON(w, http.StatusBadRequest, jsonRPCResponse{
				JSONRPC: "2.0",
				Error:   &jsonRPCError{Code: -32600, Message: "request id must be a JSON string or number"},
			})
			return
		}

		switch req.Method {
		case "initialize":
			writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
				JSONRPC: "2.0",
				ID:      rawID,
				Result: map[string]any{
					"protocolVersion": mcpProtocolVersion,
					"capabilities": map[string]any{
						"tools": map[string]any{
							"listChanged": false,
						},
					},
					"serverInfo": map[string]any{
						"name":    "mini-vbt",
						"version": serverVersion,
					},
				},
			})

		case "ping":
			writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
				JSONRPC: "2.0",
				ID:      rawID,
				Result:  map[string]any{},
			})

		case "tools/list":
			specs := reg.List()
			mcpTools := make([]mcpToolDescriptor, 0, len(specs))
			for _, sp := range specs {
				mcpTools = append(mcpTools, mcpToolDescriptor{
					Name:        sp.Name,
					Description: sp.Description,
					InputSchema: sp.InputSchema,
				})
			}
			writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
				JSONRPC: "2.0",
				ID:      rawID,
				Result: map[string]any{
					"tools": mcpTools,
				},
			})

		case "tools/call":
			var params struct {
				Name      string          `json:"name"`
				Arguments json.RawMessage `json:"arguments"`
			}
			if err := json.Unmarshal(req.Params, &params); err != nil || strings.TrimSpace(params.Name) == "" {
				writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
					JSONRPC: "2.0",
					ID:      rawID,
					Error:   &jsonRPCError{Code: -32602, Message: "invalid tools/call params: name is required"},
				})
				return
			}
			res, err := reg.Invoke(r.Context(), params.Name, params.Arguments)
			if err != nil {
				if errors.Is(err, ErrUnknownTool) {
					writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
						JSONRPC: "2.0",
						ID:      rawID,
						Error:   &jsonRPCError{Code: -32602, Message: err.Error()},
					})
					return
				}
				writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
					JSONRPC: "2.0",
					ID:      rawID,
					Result: mcpCallToolResult{
						Content: []mcpContentItem{{Type: "text", Text: err.Error()}},
						IsError: true,
					},
				})
				return
			}
			encoded, marshalErr := json.Marshal(res)
			if marshalErr != nil {
				writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
					JSONRPC: "2.0",
					ID:      rawID,
					Error:   &jsonRPCError{Code: -32603, Message: "failed to serialize tool result"},
				})
				return
			}
			writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
				JSONRPC: "2.0",
				ID:      rawID,
				Result: mcpCallToolResult{
					Content:           []mcpContentItem{{Type: "text", Text: string(encoded)}},
					StructuredContent: res,
					IsError:           false,
				},
			})

		default:
			writeRPCJSON(w, http.StatusOK, jsonRPCResponse{
				JSONRPC: "2.0",
				ID:      rawID,
				Error:   &jsonRPCError{Code: -32601, Message: "method not found: " + req.Method},
			})
		}
	})
}

// isValidMCPRequestID verifies that rawID is a JSON string or number (rejecting null, bool, arrays, and objects).
func isValidMCPRequestID(rawID []byte) bool {
	if len(rawID) == 0 {
		return false
	}
	switch rawID[0] {
	case '"':
		var s string
		return json.Unmarshal(rawID, &s) == nil
	case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		var num json.Number
		dec := json.NewDecoder(bytes.NewReader(rawID))
		dec.UseNumber()
		return dec.Decode(&num) == nil
	default:
		return false
	}
}

func writeRPCJSON(w http.ResponseWriter, code int, resp jsonRPCResponse) {
	encoded, err := json.Marshal(resp)
	if err != nil {
		fallback, _ := json.Marshal(jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      resp.ID,
			Error:   &jsonRPCError{Code: -32603, Message: "failed to encode JSON-RPC response"},
		})
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write(fallback)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_, _ = w.Write(encoded)
}
