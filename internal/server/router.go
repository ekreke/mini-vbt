package server

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"strconv"
	"strings"

	"github.com/grpc-ecosystem/grpc-gateway/v2/runtime"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	minivbtv1 "github.com/ekreke/mini-vbt/gen/go/minivbt/v1"
)

const (
	// DefaultMaxHTTPBodyBytes bounds inbound /v1/* HTTP request bodies to protect the 45 MB board RAM ceiling.
	DefaultMaxHTTPBodyBytes = 256 * 1024
	// DefaultMaxGRPCMsgBytes bounds inbound gRPC request messages to protect board RAM.
	DefaultMaxGRPCMsgBytes = 256 * 1024
)

// RouterConfig collects all gRPC services, optional Agent Harness, Coach, Google Health handlers, and embedded web assets.
type RouterConfig struct {
	Training         *TrainingService
	Report           *ReportService
	System           *SystemService
	HarnessHTTP      http.Handler
	MCP              http.Handler
	AgentHTTP        http.Handler
	HealthHTTP       http.Handler
	WebFS            fs.FS
	MaxHTTPBodyBytes int64
}

// NewGRPCServer constructs a gRPC server with bounded inbound message size and all configured Protobuf services.
func NewGRPCServer(cfg RouterConfig, opts ...grpc.ServerOption) *grpc.Server {
	allOpts := make([]grpc.ServerOption, 0, len(opts)+1)
	allOpts = append(allOpts, grpc.MaxRecvMsgSize(DefaultMaxGRPCMsgBytes))
	allOpts = append(allOpts, opts...)
	srv := grpc.NewServer(allOpts...)
	if cfg.Training != nil {
		minivbtv1.RegisterTrainingServiceServer(srv, cfg.Training)
	}
	if cfg.Report != nil {
		minivbtv1.RegisterReportServiceServer(srv, cfg.Report)
	}
	if cfg.System != nil {
		minivbtv1.RegisterSystemServiceServer(srv, cfg.System)
	}
	return srv
}

type inProcessTelemetryStream struct {
	grpc.ServerStream
	ctx context.Context
	ch  chan *minivbtv1.StreamLiveTelemetryResponse
}

func (s *inProcessTelemetryStream) Context() context.Context {
	return s.ctx
}

func (s *inProcessTelemetryStream) Send(msg *minivbtv1.StreamLiveTelemetryResponse) error {
	select {
	case s.ch <- msg:
		return nil
	case <-s.ctx.Done():
		return s.ctx.Err()
	}
}

// NewHTTPHandler builds the unified HTTP handler mounting:
//   - /v1/*      -> in-process grpc-gateway for TrainingService, ReportService, and SystemService (body-size capped)
//   - /harness/* -> O5 Agent Harness HTTP tool endpoints
//   - /mcp       -> MCP JSON-RPC 2.0 tool server endpoint
//   - /          -> embedded mobile/WebView dashboard static assets
func NewHTTPHandler(ctx context.Context, cfg RouterConfig) (http.Handler, error) {
	maxBody := cfg.MaxHTTPBodyBytes
	if maxBody <= 0 {
		maxBody = DefaultMaxHTTPBodyBytes
	}

	gwMux := runtime.NewServeMux(
		runtime.WithMarshalerOption(runtime.MIMEWildcard, &runtime.JSONPb{
			MarshalOptions: protojson.MarshalOptions{
				EmitUnpopulated: false,
			},
			UnmarshalOptions: protojson.UnmarshalOptions{
				DiscardUnknown: true,
			},
		}),
		runtime.WithErrorHandler(gatewayErrorHandler),
	)

	if cfg.Training != nil {
		if err := minivbtv1.RegisterTrainingServiceHandlerServer(ctx, gwMux, cfg.Training); err != nil {
			return nil, fmt.Errorf("server: register training gateway handler: %w", err)
		}
	}
	if cfg.Report != nil {
		if err := minivbtv1.RegisterReportServiceHandlerServer(ctx, gwMux, cfg.Report); err != nil {
			return nil, fmt.Errorf("server: register report gateway handler: %w", err)
		}
	}
	if cfg.System != nil {
		if err := minivbtv1.RegisterSystemServiceHandlerServer(ctx, gwMux, cfg.System); err != nil {
			return nil, fmt.Errorf("server: register system gateway handler: %w", err)
		}
	}

	rootMux := http.NewServeMux()
	if cfg.Training != nil {
		// grpc-gateway's Register*HandlerServer stub returns 501 for server-streaming RPCs;
		// bridge StreamLiveTelemetry directly through runtime.ForwardResponseStream in-process.
		rootMux.HandleFunc("/v1/training/live:stream", func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet {
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}
			serveInProcessTelemetryStream(gwMux, cfg.Training, w, r)
		})
	}
	if cfg.AgentHTTP != nil {
		rootMux.Handle("/v1/agent/", cfg.AgentHTTP)
	}
	if cfg.HealthHTTP != nil {
		rootMux.Handle("/v1/health/google/", cfg.HealthHTTP)
		rootMux.Handle("/v1/health/ingest", cfg.HealthHTTP)
	}
	rootMux.Handle("/v1/", withMaxBodyBytes(gwMux, maxBody))

	if cfg.HarnessHTTP != nil {
		rootMux.Handle("/harness/", cfg.HarnessHTTP)
		rootMux.Handle("/harness", cfg.HarnessHTTP)
	}
	if cfg.MCP != nil {
		rootMux.Handle("/mcp", cfg.MCP)
	}

	if cfg.WebFS != nil {
		fileServer := http.FileServer(http.FS(cfg.WebFS))
		rootMux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
			if strings.HasPrefix(r.URL.Path, "/v1/") || strings.HasPrefix(r.URL.Path, "/harness") || r.URL.Path == "/mcp" {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Cache-Control", "no-cache")
			fileServer.ServeHTTP(w, r)
		})
	}

	return withCORS(rootMux), nil
}

func gatewayErrorHandler(ctx context.Context, mux *runtime.ServeMux, marshaler runtime.Marshaler, w http.ResponseWriter, r *http.Request, err error) {
	var maxErr *http.MaxBytesError
	if errors.As(err, &maxErr) || strings.Contains(err.Error(), "http: request body too large") {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.WriteHeader(http.StatusRequestEntityTooLarge)
		_, _ = w.Write([]byte(`{"code":8,"message":"request body exceeds maximum allowed size"}`))
		return
	}
	runtime.DefaultHTTPErrorHandler(ctx, mux, marshaler, w, r, err)
}

func withMaxBodyBytes(next http.Handler, limit int64) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Body != nil && limit > 0 {
			r.Body = http.MaxBytesReader(w, r.Body, limit)
		}
		next.ServeHTTP(w, r)
	})
}

func serveInProcessTelemetryStream(gwMux *runtime.ServeMux, svc *TrainingService, w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	sessionID := strings.TrimSpace(q.Get("session_id"))
	if sessionID == "" {
		sessionID = strings.TrimSpace(q.Get("sessionId"))
	}
	maxHz := 0
	rawHz := strings.TrimSpace(q.Get("max_hz"))
	if rawHz == "" {
		rawHz = strings.TrimSpace(q.Get("maxHz"))
	}
	if rawHz != "" {
		parsed, err := strconv.Atoi(rawHz)
		if err != nil || parsed < 0 {
			_, outboundMarshaler := runtime.MarshalerForRequest(gwMux, r)
			gatewayErrorHandler(r.Context(), gwMux, outboundMarshaler, w, r, status.Error(codes.InvalidArgument, "max_hz must be a non-negative integer"))
			return
		}
		if parsed > MaxStreamHz {
			parsed = MaxStreamHz
		}
		maxHz = parsed
	}

	streamCtx, cancel := context.WithCancel(r.Context())
	forwardCtx := runtime.NewServerMetadataContext(streamCtx, runtime.ServerMetadata{})
	stream := &inProcessTelemetryStream{
		ctx: streamCtx,
		ch:  make(chan *minivbtv1.StreamLiveTelemetryResponse, DefaultHubBufferSize),
	}
	errCh := make(chan error, 1)
	done := make(chan struct{})

	go func() {
		defer close(done)
		defer close(errCh)
		defer close(stream.ch)
		errCh <- svc.StreamLiveTelemetry(&minivbtv1.StreamLiveTelemetryRequest{
			SessionId: sessionID,
			MaxHz:     int32(maxHz),
		}, stream)
	}()

	_, outboundMarshaler := runtime.MarshalerForRequest(gwMux, r)
	runtime.ForwardResponseStream(forwardCtx, gwMux, outboundMarshaler, w, r, func() (proto.Message, error) {
		msg, ok := <-stream.ch
		if !ok {
			if err, hasErr := <-errCh; hasErr && err != nil {
				return nil, err
			}
			return nil, io.EOF
		}
		return msg, nil
	})
	cancel()
	<-done
}

// withCORS adds lightweight CORS headers for LAN mobile browsers and Android WebView debugging.
func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, Accept")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}
