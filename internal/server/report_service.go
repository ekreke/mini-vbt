package server

import (
	"context"
	"strings"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	minivbtv1 "github.com/ekreke/mini-vbt/gen/go/minivbt/v1"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/storage"
)

const (
	defaultHistoryQueryLimit = 50
	maxHistoryQueryLimit     = 500
)

// ReportService implements minivbtv1.ReportServiceServer backed by session.Manager.
type ReportService struct {
	minivbtv1.UnimplementedReportServiceServer
	mgr *session.Manager
}

// NewReportService constructs a ReportService handler.
func NewReportService(mgr *session.Manager) *ReportService {
	return &ReportService{mgr: mgr}
}

// ExportSessionReport returns the full structured and optional Markdown report for a session.
// Passing an empty session_id or "current" exports the currently active session.
func (s *ReportService) ExportSessionReport(ctx context.Context, req *minivbtv1.ExportSessionReportRequest) (*minivbtv1.ExportSessionReportResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}
	sessionID := ""
	includeMarkdown := true
	if req != nil {
		sessionID = strings.TrimSpace(req.GetSessionId())
		if sessionID == "current" {
			sessionID = ""
		}
		includeMarkdown = req.GetIncludeMarkdown()
	}

	report, err := s.mgr.ExportSessionReport(ctx, sessionID, includeMarkdown)
	if err != nil {
		return nil, mapSessionError(err)
	}
	return &minivbtv1.ExportSessionReportResponse{
		Report: sessionReportToProto(report),
	}, nil
}

// QueryHistory retrieves historical training set summaries filtered by exercise, custom name, and time bound.
func (s *ReportService) QueryHistory(ctx context.Context, req *minivbtv1.QueryHistoryRequest) (*minivbtv1.QueryHistoryResponse, error) {
	if s.mgr == nil {
		return nil, status.Error(codes.Unavailable, "session manager is not initialized")
	}
	filter := storage.HistoryFilter{
		Limit: defaultHistoryQueryLimit,
	}
	if req != nil {
		ex, err := protoToExerciseTypeStrict(req.GetExercise())
		if err != nil {
			return nil, status.Error(codes.InvalidArgument, err.Error())
		}
		if req.GetSinceUnixSec() < 0 {
			return nil, status.Error(codes.InvalidArgument, "since_unix_sec must be >= 0")
		}
		if req.GetLimit() < 0 {
			return nil, status.Error(codes.InvalidArgument, "limit must be >= 0")
		}
		filter.Exercise = ex
		filter.CustomExerciseName = strings.TrimSpace(req.GetCustomExerciseName())
		filter.SinceUnixSec = req.GetSinceUnixSec()
		if req.GetLimit() > 0 {
			limit := int(req.GetLimit())
			if limit > maxHistoryQueryLimit {
				limit = maxHistoryQueryLimit
			}
			filter.Limit = limit
		}
	}

	sets, err := s.mgr.QueryHistory(ctx, filter)
	if err != nil {
		return nil, mapSessionError(err)
	}
	out := make([]*minivbtv1.SetSummary, len(sets))
	for i, item := range sets {
		out[i] = setSummaryToProto(item)
	}
	return &minivbtv1.QueryHistoryResponse{Sets: out}, nil
}
