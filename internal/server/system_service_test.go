package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/grpc-ecosystem/grpc-gateway/v2/runtime"

	minivbtv1 "github.com/ekreke/mini-vbt/gen/go/minivbt/v1"
	"github.com/ekreke/mini-vbt/internal/clock"
)

func TestSystemService_Health(t *testing.T) {
	fc := clock.NewFakeClock(123_456_789)
	svc := NewSystemService("v0.1.0", fc)

	resp, err := svc.Health(context.Background(), &minivbtv1.HealthRequest{})
	if err != nil {
		t.Fatalf("Health failed: %v", err)
	}
	if resp.GetStatus() != "ok" {
		t.Fatalf("status got %q, want %q", resp.GetStatus(), "ok")
	}
	if resp.GetVersion() != "v0.1.0" {
		t.Fatalf("version got %q, want %q", resp.GetVersion(), "v0.1.0")
	}
	if resp.GetTimestampNs() != 123_456_789 {
		t.Fatalf("timestamp_ns got %d, want 123456789", resp.GetTimestampNs())
	}
}

func TestSystemService_HealthDefaultsAndGateway(t *testing.T) {
	svc := NewSystemService("", nil)

	mux := runtime.NewServeMux()
	if err := minivbtv1.RegisterSystemServiceHandlerServer(context.Background(), mux, svc); err != nil {
		t.Fatalf("RegisterSystemServiceHandlerServer failed: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v1/health", nil)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("GET /v1/health status got %d, want %d: %s", rec.Code, http.StatusOK, rec.Body.String())
	}

	var payload struct {
		Status      string `json:"status"`
		Version     string `json:"version"`
		TimestampNS string `json:"timestampNs"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode gateway response failed: %v", err)
	}
	if payload.Status != "ok" || payload.Version != DefaultVersion || payload.TimestampNS == "" {
		t.Fatalf("unexpected gateway payload: %+v", payload)
	}
}
