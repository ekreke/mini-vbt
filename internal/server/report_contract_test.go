package server

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	v1 "github.com/ekreke/mini-vbt/gen/go/minivbt/v1"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/grpc-ecosystem/grpc-gateway/v2/runtime"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
)

// The old wire sample contains session_id="s", set_index=1, timestamp_ns=7,
// and a comparison with baseline_label="w". Old senders omit all M3 fields.
func TestReportWireCompatibility(t *testing.T) {
	legacy := []byte{0x0a, 1, 's', 0x22, 2, 8, 1, 0x2a, 2, 0x58, 7, 0x32, 3, 0x0a, 1, 'w'}
	var got v1.SessionReport
	if err := proto.Unmarshal(legacy, &got); err != nil {
		t.Fatal(err)
	}
	want := &v1.SessionReport{SessionId: "s", Sets: []*v1.SetSummary{{SetIndex: 1}}, RomRecords: []*v1.ROMMeasurement{{TimestampNs: 7}}, Comparison: &v1.PeriodComparison{BaselineLabel: "w"}}
	if !proto.Equal(&got, want) {
		t.Fatalf("legacy report: %v", &got)
	}
	// Fixed wire suffixes independently pin the added field numbers and types.
	cases := []struct {
		old, added []byte
		msg        proto.Message
	}{
		{[]byte{8, 1}, []byte{0x62, 1, 'x'}, &v1.SetSummary{SetIndex: 1, CustomExerciseName: "x"}},
		{[]byte{0x10, 3}, []byte{0x22, 1, 'x'}, &v1.QueryHistoryRequest{Limit: 3, CustomExerciseName: "x"}},
		{[]byte{0x58, 7}, []byte{0x60, 4}, &v1.ROMMeasurement{TimestampNs: 7, ValidMask: model.ROMValidLeftKnee}},
		{[]byte{0x0a, 1, 's'}, []byte{0x4a, 1, 'e'}, &v1.SessionReport{SessionId: "s", ComparisonError: "e"}},
		{[]byte{0x0a, 1, 'w'}, []byte{0x29, 0, 0, 0, 0, 0, 0, 0x4e, 0x40, 0x30, 1, 0x38, 1}, &v1.PeriodComparison{BaselineLabel: "w", EffectiveVolumeDeltaKg: 60, HasVolumeDeltaPct: true, HasMeanVelocityDelta: true}},
	}
	for _, tc := range cases {
		wire, err := proto.MarshalOptions{Deterministic: true}.Marshal(tc.msg)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(wire, append(tc.old, tc.added...)) {
			t.Errorf("%T wire: %x", tc.msg, wire)
		}
	}
}

func TestReportJSONAvailability(t *testing.T) {
	for _, report := range []*v1.SessionReport{
		{Comparison: &v1.PeriodComparison{EffectiveVolumeDeltaKg: 60, HasMeanVelocityDelta: true}, RomRecords: []*v1.ROMMeasurement{{ValidMask: model.ROMValidSymmetry}, {}}},
		{Comparison: &v1.PeriodComparison{HasVolumeDeltaPct: true}},
		{ComparisonError: "history_unavailable"},
	} {
		raw, err := protojson.Marshal(report)
		if err != nil {
			t.Fatal(err)
		}
		var decoded v1.SessionReport
		if err := protojson.Unmarshal(raw, &decoded); err != nil {
			t.Fatal(err)
		}
		if !proto.Equal(report, &decoded) {
			t.Errorf("lost availability flags: %s", raw)
		}
	}
}

type historyEcho struct {
	v1.UnimplementedReportServiceServer
}

func (historyEcho) QueryHistory(_ context.Context, q *v1.QueryHistoryRequest) (*v1.QueryHistoryResponse, error) {
	return &v1.QueryHistoryResponse{Sets: []*v1.SetSummary{{SetIndex: 1, CustomExerciseName: q.CustomExerciseName}}}, nil
}

func TestHistoryGatewayCustomName(t *testing.T) {
	mux := runtime.NewServeMux()
	if err := v1.RegisterReportServiceHandlerServer(context.Background(), mux, historyEcho{}); err != nil {
		t.Fatal(err)
	}
	for url, name := range map[string]string{"/v1/history": "", "/v1/history?customExerciseName=Barbell+Row": "Barbell Row"} {
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, url, nil))
		var resp v1.QueryHistoryResponse
		if err := protojson.Unmarshal(rec.Body.Bytes(), &resp); err != nil || rec.Code != 200 || len(resp.Sets) != 1 || resp.Sets[0].CustomExerciseName != name {
			t.Errorf("%s: %d %s (%v)", url, rec.Code, rec.Body, err)
		}
	}
}
