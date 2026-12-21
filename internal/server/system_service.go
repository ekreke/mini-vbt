package server

import (
	"context"

	minivbtv1 "github.com/ekreke/mini-vbt/gen/go/minivbt/v1"
	"github.com/ekreke/mini-vbt/internal/clock"
)

// DefaultVersion is reported by Health when no build version is injected.
const DefaultVersion = "dev"

// SystemService implements minivbtv1.SystemServiceServer.
type SystemService struct {
	minivbtv1.UnimplementedSystemServiceServer
	version string
	clk     clock.Clock
}

// NewSystemService creates a SystemService handler with the given build version and clock.
func NewSystemService(version string, clk clock.Clock) *SystemService {
	if version == "" {
		version = DefaultVersion
	}
	if clk == nil {
		clk = clock.NewMonotonicClock()
	}
	return &SystemService{
		version: version,
		clk:     clk,
	}
}

// Health returns service liveness, build version, and current monotonic timestamp.
func (s *SystemService) Health(_ context.Context, _ *minivbtv1.HealthRequest) (*minivbtv1.HealthResponse, error) {
	return &minivbtv1.HealthResponse{
		Status:      "ok",
		Version:     s.version,
		TimestampNs: s.clk.NowNS(),
	}, nil
}
