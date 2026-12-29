package health

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"

	"github.com/ekreke/mini-vbt/internal/model"
)

const maxHealthHTTPBodyBytes = 64 * 1024

// ExportLookupFunc resolves a training SessionReport by sessionID (empty sessionID may resolve the latest session).
type ExportLookupFunc func(ctx context.Context, sessionID string) (*model.SessionReport, error)

// NewHTTPHandler constructs an http.Handler exposing the Google Health OAuth, sync, outbox, and local ingest APIs.
func NewHTTPHandler(svc *Service, exportLookup func(ctx context.Context, sessionID string) (*model.SessionReport, error)) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/v1/health/google/status", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		writeJSON(w, http.StatusOK, svc.Status())
	})

	mux.HandleFunc("/v1/health/google/probe", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		res := svc.Probe(r.Context())
		writeJSON(w, http.StatusOK, res)
	})

	mux.HandleFunc("/v1/health/google/auth", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		authURL, configured, msg, err := svc.BeginAuth(r.Context())
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		if !configured || authURL == "" {
			writeJSON(w, http.StatusOK, map[string]any{
				"configured": configured,
				"message":    msg,
			})
			return
		}
		if isTruthyParam(r.URL.Query().Get("redirect")) {
			http.Redirect(w, r, authURL, http.StatusFound)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"configured": true,
			"auth_url":   authURL,
			"message":    msg,
		})
	})

	mux.HandleFunc("/v1/health/google/callback", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		q := r.URL.Query()
		if oauthErr := strings.TrimSpace(q.Get("error")); oauthErr != "" {
			http.Redirect(w, r, "/?google_health=denied", http.StatusFound)
			return
		}
		state := strings.TrimSpace(q.Get("state"))
		code := strings.TrimSpace(q.Get("code"))
		if err := svc.CompleteAuth(r.Context(), state, code); err != nil {
			if errors.Is(err, ErrInvalidOAuthState) {
				writeJSONError(w, http.StatusBadRequest, "invalid or expired oauth state")
				return
			}
			writeJSONError(w, http.StatusBadGateway, "google health oauth token exchange failed")
			return
		}
		http.Redirect(w, r, "/?google_health=connected", http.StatusFound)
	})

	mux.HandleFunc("/v1/health/google/sync", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		force, err := parseOptionalForce(w, r, false)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		snap := svc.SyncReadiness(r.Context(), force)
		writeJSON(w, http.StatusOK, snap)
	})

	mux.HandleFunc("/v1/health/google/export", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		if exportLookup == nil {
			writeJSONError(w, http.StatusNotImplemented, "session export lookup is not configured")
			return
		}
		var req struct {
			SessionID string `json:"session_id"`
		}
		if err := decodeOptionalJSON(w, r, &req); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		report, err := exportLookup(r.Context(), strings.TrimSpace(req.SessionID))
		if err != nil {
			writeJSONError(w, http.StatusNotFound, err.Error())
			return
		}
		if report == nil {
			writeJSONError(w, http.StatusNotFound, "session report not found")
			return
		}
		res := svc.EnqueueAndTrySyncWorkout(r.Context(), report)
		writeJSON(w, http.StatusOK, res)
	})

	mux.HandleFunc("/v1/health/google/retry-outbox", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		force, err := parseOptionalForce(w, r, true)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		results := svc.RetryOutbox(r.Context(), force)
		writeJSON(w, http.StatusOK, map[string]any{
			"results": results,
			"status":  svc.Status(),
		})
	})

	mux.HandleFunc("/v1/health/google/disconnect", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		if err := svc.Disconnect(r.Context()); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"disconnected": true,
			"status":       svc.Status(),
		})
	})

	mux.HandleFunc("/v1/health/ingest", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req LocalIngestRequest
		if err := decodeRequiredJSON(w, r, &req); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if req.LatestHRBPM < 0 || req.RestingHRBPM < 0 || req.HRVRMSSDMS < 0 || req.SleepDurationMin < 0 {
			writeJSONError(w, http.StatusBadRequest, "physiological metric values must be non-negative")
			return
		}
		if req.LatestHRBPM == 0 && req.RestingHRBPM == 0 && req.HRVRMSSDMS == 0 && req.SleepDurationMin == 0 {
			writeJSONError(w, http.StatusBadRequest, "at least one physiological metric is required")
			return
		}
		snap := svc.IngestLocalSnapshot(r.Context(), req)
		writeJSON(w, http.StatusOK, snap)
	})

	return mux
}

func parseOptionalForce(w http.ResponseWriter, r *http.Request, defaultVal bool) (bool, error) {
	if raw := strings.TrimSpace(r.URL.Query().Get("force")); raw != "" {
		return isTruthyParam(raw), nil
	}
	var body struct {
		Force *bool `json:"force"`
	}
	if err := decodeOptionalJSON(w, r, &body); err != nil {
		return false, err
	}
	if body.Force != nil {
		return *body.Force, nil
	}
	return defaultVal, nil
}

func decodeOptionalJSON(w http.ResponseWriter, r *http.Request, dst any) error {
	if r.Body == nil {
		return nil
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxHealthHTTPBodyBytes)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return err
	}
	if len(strings.TrimSpace(string(raw))) == 0 {
		return nil
	}
	if err := json.Unmarshal(raw, dst); err != nil {
		return errors.New("invalid JSON request body")
	}
	return nil
}

func decodeRequiredJSON(w http.ResponseWriter, r *http.Request, dst any) error {
	if r.Body == nil {
		return errors.New("request body is required")
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxHealthHTTPBodyBytes)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return err
	}
	if len(strings.TrimSpace(string(raw))) == 0 {
		return errors.New("request body is required")
	}
	if err := json.Unmarshal(raw, dst); err != nil {
		return errors.New("invalid JSON request body")
	}
	return nil
}

func isTruthyParam(val string) bool {
	switch strings.ToLower(strings.TrimSpace(val)) {
	case "1", "true", "yes":
		return true
	default:
		return false
	}
}

func writeJSON(w http.ResponseWriter, statusCode int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(statusCode)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeJSONError(w http.ResponseWriter, statusCode int, msg string) {
	writeJSON(w, statusCode, map[string]any{
		"error": msg,
	})
}
