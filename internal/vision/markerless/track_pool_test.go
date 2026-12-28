package markerless

import (
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

func makeTrackPoolTestCandidate(cx, cy, r, axisRatio, edgeScore float64) RawCandidate {
	rx := r * axisRatio
	return RawCandidate{
		CX:            cx,
		CY:            cy,
		MajorRadiusPx: r,
		AxisRatio:     axisRatio,
		EdgeScore:     edgeScore,
		HubScore:      0.5,
		HubVisibility: 0.6,
		Box: model.DetectionBox{
			ClassID:    0,
			Label:      "barbell_plate",
			X1:         cx - rx,
			Y1:         cy - r,
			X2:         cx + rx,
			Y2:         cy + r,
			Confidence: edgeScore,
		},
	}
}

func TestTrackPool_MultiTargetMaintenanceAndReset(t *testing.T) {
	cfg := DefaultConfig()
	cfg.MaxCandidates = 16
	pool := NewTrackPool(cfg)

	const dtNS = int64(33 * time.Millisecond)
	type targetSpec struct {
		x0, y0, vx, vy, r float64
		trackID           uint64
	}
	targets := []targetSpec{
		{x0: 120, y0: 260, vx: 60, vy: -90, r: 42},
		{x0: 500, y0: 260, vx: -45, vy: -75, r: 40},
		{x0: 220, y0: 140, vx: 0, vy: 30, r: 28},
		{x0: 420, y0: 360, vx: 30, vy: 0, r: 52},
	}

	cands := make([]RawCandidate, len(targets))
	const totalFrames = 45
	for f := 0; f < totalFrames; f++ {
		ts := int64(f) * dtNS
		tSec := float64(ts) / 1e9
		for i, sp := range targets {
			// Rotate candidate submission order every frame to verify order-invariant association.
			slot := (i + f) % len(targets)
			cands[slot] = makeTrackPoolTestCandidate(sp.x0+sp.vx*tSec, sp.y0+sp.vy*tSec, sp.r, 0.85, 0.78)
		}
		pool.AssociateAndUpdate(cands, ts, f)

		if pool.Len() != len(targets) || pool.ActiveCount() != len(targets) {
			t.Fatalf("frame %d: expected %d active tracks, got Len=%d ActiveCount=%d", f, len(targets), pool.Len(), pool.ActiveCount())
		}

		if f == 0 {
			seenIDs := make(map[uint64]bool)
			for i := range targets {
				var best *CandidateTrack
				bestDist := math.Inf(1)
				for _, tr := range pool.Tracks() {
					d := math.Hypot(tr.LastRaw.CX-targets[i].x0, tr.LastRaw.CY-targets[i].y0)
					if d < bestDist {
						bestDist = d
						best = tr
					}
				}
				if best == nil || best.ID == 0 || bestDist > 1e-6 {
					t.Fatalf("frame 0: failed to bind target %d (bestDist=%v)", i, bestDist)
				}
				if seenIDs[best.ID] {
					t.Fatalf("frame 0: duplicate track ID %d", best.ID)
				}
				seenIDs[best.ID] = true
				targets[i].trackID = best.ID
			}
		} else {
			for i, sp := range targets {
				tr, ok := pool.Get(sp.trackID)
				if !ok {
					t.Fatalf("frame %d: lost track ID %d for target %d", f, sp.trackID, i)
				}
				wantX := sp.x0 + sp.vx*tSec
				wantY := sp.y0 + sp.vy*tSec
				if math.Hypot(tr.LastRaw.CX-wantX, tr.LastRaw.CY-wantY) > 1e-3 {
					t.Fatalf("frame %d: track %d drifted: got (%.2f,%.2f), want (%.2f,%.2f)",
						f, tr.ID, tr.LastRaw.CX, tr.LastRaw.CY, wantX, wantY)
				}
			}
		}
	}

	var obsBuf []TrackObservation
	var boxBuf []model.DetectionBox
	var maxIDBeforeReset uint64
	for i, sp := range targets {
		tr, ok := pool.Get(sp.trackID)
		if !ok {
			t.Fatalf("missing track %d at end", sp.trackID)
		}
		if tr.ID > maxIDBeforeReset {
			maxIDBeforeReset = tr.ID
		}
		if tr.MeasuredCount != totalFrames || tr.TotalFrames != totalFrames || tr.ConsecutiveMisses != 0 {
			t.Fatalf("target %d counters mismatch: measured=%d total=%d misses=%d",
				i, tr.MeasuredCount, tr.TotalFrames, tr.ConsecutiveMisses)
		}
		obsBuf = tr.ObservationsSince(0, obsBuf)
		if len(obsBuf) != totalFrames {
			t.Fatalf("target %d: got %d observations, want %d", i, len(obsBuf), totalFrames)
		}
		for k := 1; k < len(obsBuf); k++ {
			if obsBuf[k].TimestampNS <= obsBuf[k-1].TimestampNS {
				t.Fatalf("target %d: observations not strictly ascending at %d (%d <= %d)",
					i, k, obsBuf[k].TimestampNS, obsBuf[k-1].TimestampNS)
			}
		}
		boxBuf = tr.MeasuredBoxesSince(0, boxBuf)
		if len(boxBuf) != totalFrames {
			t.Fatalf("target %d: got %d measured boxes, want %d", i, len(boxBuf), totalFrames)
		}
		latest, ok := tr.LatestObservation()
		if !ok || latest.SourceFrameIndex != totalFrames-1 || !latest.Measured {
			t.Fatalf("target %d: unexpected latest observation: %+v ok=%v", i, latest, ok)
		}
		if !tr.HasCompleteHistorySince(0) {
			t.Fatalf("target %d: expected complete history since 0", i)
		}
	}

	// Verify Reset clears tracks while keeping track IDs globally monotonic.
	pool.SetProtectedID(targets[0].trackID)
	pool.Reset()
	if pool.Len() != 0 || pool.ActiveCount() != 0 || pool.ProtectedID() != 0 {
		t.Fatalf("expected empty pool after Reset, got Len=%d Active=%d Protected=%d",
			pool.Len(), pool.ActiveCount(), pool.ProtectedID())
	}

	pool.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(300, 200, 40, 1.0, 0.80)}, int64(totalFrames)*dtNS, totalFrames)
	if pool.Len() != 1 {
		t.Fatalf("expected 1 track after re-insertion, got %d", pool.Len())
	}
	if pool.Tracks()[0].ID <= maxIDBeforeReset {
		t.Fatalf("track ID reused after Reset: got %d, previous max was %d", pool.Tracks()[0].ID, maxIDBeforeReset)
	}
}

func TestTrackPool_CrossingTargetsNoIDSwap(t *testing.T) {
	const dtNS = int64(33 * time.Millisecond)

	t.Run("close crossing with opposite velocities", func(t *testing.T) {
		pool := NewTrackPool(DefaultConfig())
		var idA, idB uint64

		// Target A moves right (+360 px/s), Target B moves left (-360 px/s), passing within 6 px vertically.
		for f := 0; f < 30; f++ {
			ts := int64(f) * dtNS
			tSec := float64(ts) / 1e9
			ax := 180.0 + 360.0*tSec
			ay := 240.0
			bx := 460.0 - 360.0*tSec
			by := 246.0

			cA := makeTrackPoolTestCandidate(ax, ay, 36, 0.90, 0.82)
			cB := makeTrackPoolTestCandidate(bx, by, 36, 0.90, 0.80)
			// Flip candidate slice order on odd frames to make sure matching relies on kinematics, not order.
			var frameCands []RawCandidate
			if f%2 == 0 {
				frameCands = []RawCandidate{cA, cB}
			} else {
				frameCands = []RawCandidate{cB, cA}
			}
			pool.AssociateAndUpdate(frameCands, ts, f)

			if f == 0 {
				for _, tr := range pool.Tracks() {
					if math.Abs(tr.LastRaw.CX-ax) < 1.0 {
						idA = tr.ID
					} else if math.Abs(tr.LastRaw.CX-bx) < 1.0 {
						idB = tr.ID
					}
				}
				if idA == 0 || idB == 0 || idA == idB {
					t.Fatalf("failed to initialize distinct track IDs: idA=%d idB=%d", idA, idB)
				}
				continue
			}

			trA, okA := pool.Get(idA)
			trB, okB := pool.Get(idB)
			if !okA || !okB {
				t.Fatalf("frame %d: missing crossing tracks okA=%v okB=%v", f, okA, okB)
			}
			if math.Hypot(trA.LastRaw.CX-ax, trA.LastRaw.CY-ay) > 2.0 {
				t.Fatalf("frame %d: track A swapped/drifted: got (%.1f,%.1f), want (%.1f,%.1f)",
					f, trA.LastRaw.CX, trA.LastRaw.CY, ax, ay)
			}
			if math.Hypot(trB.LastRaw.CX-bx, trB.LastRaw.CY-by) > 2.0 {
				t.Fatalf("frame %d: track B swapped/drifted: got (%.1f,%.1f), want (%.1f,%.1f)",
					f, trB.LastRaw.CX, trB.LastRaw.CY, bx, by)
			}
		}
	})

	t.Run("crossing with single-frame merged occlusion at intersection", func(t *testing.T) {
		pool := NewTrackPool(DefaultConfig())
		var idA, idB uint64

		// At f=10 (t=0.33s), A and B intersect around x=320; emit only one merged detection on f=10.
		for f := 0; f < 22; f++ {
			ts := int64(f) * dtNS
			ax := 200.0 + float64(f)*12.0
			ay := 240.0
			bx := 440.0 - float64(f)*12.0
			by := 242.0

			var frameCands []RawCandidate
			if f == 10 {
				frameCands = []RawCandidate{makeTrackPoolTestCandidate(320.0, 241.0, 36, 0.90, 0.84)}
			} else {
				frameCands = []RawCandidate{
					makeTrackPoolTestCandidate(bx, by, 36, 0.90, 0.80),
					makeTrackPoolTestCandidate(ax, ay, 36, 0.90, 0.82),
				}
			}
			pool.AssociateAndUpdate(frameCands, ts, f)

			if f == 0 {
				for _, tr := range pool.Tracks() {
					if math.Abs(tr.LastRaw.CX-ax) < 1.0 {
						idA = tr.ID
					} else if math.Abs(tr.LastRaw.CX-bx) < 1.0 {
						idB = tr.ID
					}
				}
			}
		}

		trA, okA := pool.Get(idA)
		trB, okB := pool.Get(idB)
		if !okA || !okB {
			t.Fatalf("tracks did not survive merged crossing: okA=%v okB=%v", okA, okB)
		}
		finalAX := 200.0 + 21.0*12.0
		finalBX := 440.0 - 21.0*12.0
		if math.Abs(trA.LastRaw.CX-finalAX) > 2.0 || math.Abs(trB.LastRaw.CX-finalBX) > 2.0 {
			t.Fatalf("IDs swapped across merged crossing: A=%.1f (want %.1f), B=%.1f (want %.1f)",
				trA.LastRaw.CX, finalAX, trB.LastRaw.CX, finalBX)
		}
	})

	t.Run("gating rejects scale jump and distant teleport", func(t *testing.T) {
		pool := NewTrackPool(DefaultConfig())
		pool.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(300, 240, 30, 1.0, 0.80)}, 0, 0)
		origID := pool.Tracks()[0].ID

		// Candidate at same center but 2x radius (ln(2)=0.693 > 0.45) plus a distant candidate 220px away.
		pool.AssociateAndUpdate([]RawCandidate{
			makeTrackPoolTestCandidate(300, 240, 62, 1.0, 0.85),
			makeTrackPoolTestCandidate(520, 240, 30, 1.0, 0.85),
		}, dtNS, 1)

		tr, ok := pool.Get(origID)
		if !ok {
			t.Fatal("original track should remain in pool as missed")
		}
		if tr.ConsecutiveMisses != 1 {
			t.Fatalf("expected original track to reject gated outliers (misses=1), got misses=%d (lastRaw=%+v)",
				tr.ConsecutiveMisses, tr.LastRaw)
		}
		if pool.Len() != 3 {
			t.Fatalf("expected gated outliers to spawn new tracks (total 3), got %d", pool.Len())
		}
	})
}

func TestTrackPool_MissRecordingRecoveryAndExpiration(t *testing.T) {
	cfg := DefaultConfig()
	cfg.LostTimeoutNS = int64(200 * time.Millisecond)
	pool := NewTrackPool(cfg)

	const dtNS = int64(33 * time.Millisecond)

	// Establish track moving downward at +300 px/s (+9.9 px/frame).
	for f := 0; f < 5; f++ {
		ts := int64(f) * dtNS
		y := 150.0 + 300.0*(float64(ts)/1e9)
		pool.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(320, y, 40, 0.90, 0.82)}, ts, f)
	}
	if pool.Len() != 1 {
		t.Fatalf("expected 1 track, got %d", pool.Len())
	}
	id := pool.Tracks()[0].ID

	// Verify Predict idempotency and runaway clamping on huge future timestamp.
	tr, _ := pool.Get(id)
	pool.Predict(int64(5) * dtNS)
	predOnceY := tr.PredCY
	pool.Predict(int64(5) * dtNS)
	if math.Abs(tr.PredCY-predOnceY) > 1e-9 {
		t.Fatalf("Predict is not idempotent: %.4f vs %.4f", predOnceY, tr.PredCY)
	}
	pool.Predict(int64(5)*dtNS + int64(10*time.Second))
	if math.Abs(tr.PredCY-tr.LastRaw.CY) > 160.0 {
		t.Fatalf("Predict runaway not clamped: lastY=%.1f predY=%.1f", tr.LastRaw.CY, tr.PredCY)
	}

	// Miss 3 frames (99ms <= 200ms LostTimeoutNS).
	for f := 5; f < 8; f++ {
		ts := int64(f) * dtNS
		pool.AssociateAndUpdate(nil, ts, f)
		if pool.Len() != 1 || pool.ActiveCount() != 0 {
			t.Fatalf("frame %d during occlusion: got Len=%d ActiveCount=%d, want 1/0", f, pool.Len(), pool.ActiveCount())
		}
		tr, ok := pool.Get(id)
		if !ok || tr.ConsecutiveMisses != f-4 {
			t.Fatalf("frame %d: expected track alive with misses=%d, got ok=%v misses=%d", f, f-4, ok, tr.ConsecutiveMisses)
		}
		latest, ok := tr.LatestObservation()
		if !ok || latest.Measured {
			t.Fatalf("frame %d: expected Measured=false observation, got %+v", f, latest)
		}
	}

	// Recover on frame 8 near the extrapolated trajectory.
	recTS := int64(8) * dtNS
	recY := 150.0 + 300.0*(float64(recTS)/1e9)
	pool.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(320, recY, 40, 0.90, 0.84)}, recTS, 8)
	tr, ok := pool.Get(id)
	if !ok {
		t.Fatal("track failed to recover with same ID after brief occlusion")
	}
	if tr.ConsecutiveMisses != 0 || tr.MeasuredCount != 6 || tr.TotalFrames != 9 || pool.ActiveCount() != 1 {
		t.Fatalf("post-recovery mismatch: misses=%d measured=%d total=%d active=%d",
			tr.ConsecutiveMisses, tr.MeasuredCount, tr.TotalFrames, pool.ActiveCount())
	}

	// Verify ObservationsSince returns all 9 frames (6 measured + 3 missed), while MeasuredBoxesSince returns only 6.
	obs := tr.ObservationsSince(0, nil)
	boxes := tr.MeasuredBoxesSince(0, nil)
	if len(obs) != 9 || len(boxes) != 6 {
		t.Fatalf("expected 9 total obs and 6 measured boxes, got %d and %d", len(obs), len(boxes))
	}

	// Now miss past LostTimeoutNS (200ms -> 7 frames = 231ms) and verify unprotected track is pruned.
	for f := 9; f < 17; f++ {
		pool.AssociateAndUpdate(nil, int64(f)*dtNS, f)
	}
	if _, ok := pool.Get(id); ok || pool.Len() != 0 {
		t.Fatalf("expected expired unprotected track to be pruned, got Len=%d", pool.Len())
	}
}

func TestTrackPool_RingBufferCapacityDurationAndCompleteHistory(t *testing.T) {
	t.Run("fixed capacity ring eviction and dst reuse", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.MaxHistoryFrames = 8
		cfg.HistoryDurationNS = int64(10 * time.Second)
		pool := NewTrackPool(cfg)

		const dtNS = int64(33 * time.Millisecond)
		for f := 0; f < 12; f++ {
			ts := int64(f) * dtNS
			pool.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(300, 240, 40, 1.0, 0.80)}, ts, f)

			tr := pool.Tracks()[0]
			if f < 8 {
				if tr.EvictedOrigin {
					t.Fatalf("frame %d: unexpected EvictedOrigin before capacity reached", f)
				}
				if !tr.HasCompleteHistorySince(0) {
					t.Fatalf("frame %d: expected HasCompleteHistorySince(0) == true", f)
				}
			}
		}

		tr := pool.Tracks()[0]
		if !tr.EvictedOrigin {
			t.Fatal("expected EvictedOrigin == true after exceeding MaxHistoryFrames")
		}
		if tr.HistoryLen() != 8 {
			t.Fatalf("expected HistoryLen == 8, got %d", tr.HistoryLen())
		}
		// Retained frames are f=4..11.
		if tr.HasCompleteHistorySince(0) {
			t.Fatal("expected HasCompleteHistorySince(0) == false after frames 0..3 evicted")
		}
		if tr.HasCompleteHistorySince(3 * dtNS) {
			t.Fatal("expected HasCompleteHistorySince(3*dt) == false")
		}
		if !tr.HasCompleteHistorySince(4 * dtNS) {
			t.Fatal("expected HasCompleteHistorySince(4*dt) == true at exact oldest timestamp")
		}
		if !tr.HasCompleteHistorySince(6 * dtNS) {
			t.Fatal("expected HasCompleteHistorySince(6*dt) == true after oldest timestamp")
		}

		dst := make([]TrackObservation, 0, 16)
		dst = tr.ObservationsSince(0, dst)
		if len(dst) != 8 {
			t.Fatalf("expected 8 observations, got %d", len(dst))
		}
		for i, obs := range dst {
			wantFrame := 4 + i
			if obs.SourceFrameIndex != wantFrame || obs.TimestampNS != int64(wantFrame)*dtNS {
				t.Fatalf("obs[%d] mismatch: got frame=%d ts=%d, want frame=%d ts=%d",
					i, obs.SourceFrameIndex, obs.TimestampNS, wantFrame, int64(wantFrame)*dtNS)
			}
		}

		// Verify slice filter and zero-allocation reuse of dst.
		sub := tr.ObservationsSince(8*dtNS, dst)
		if len(sub) != 4 || sub[0].SourceFrameIndex != 8 {
			t.Fatalf("filtered ObservationsSince mismatch: len=%d first=%d", len(sub), sub[0].SourceFrameIndex)
		}
		allocs := testing.AllocsPerRun(100, func() {
			dst = tr.ObservationsSince(0, dst)
		})
		if allocs != 0 {
			t.Fatalf("expected 0 allocs/run when reusing dst, got %.2f", allocs)
		}
	})

	t.Run("HistoryDurationNS logical eviction", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.MaxHistoryFrames = 100
		cfg.HistoryDurationNS = int64(200 * time.Millisecond)
		pool := NewTrackPool(cfg)

		const stepNS = int64(50 * time.Millisecond)
		// Push at 0, 50, 100, 150, 200ms -> span is exactly 200ms, no eviction yet.
		for f := 0; f <= 4; f++ {
			pool.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(250, 220, 38, 0.90, 0.78)}, int64(f)*stepNS, f)
		}
		tr := pool.Tracks()[0]
		if tr.EvictedOrigin || tr.HistoryLen() != 5 {
			t.Fatalf("at 200ms boundary expected no eviction (len=5), got EvictedOrigin=%v len=%d", tr.EvictedOrigin, tr.HistoryLen())
		}

		// Push at 250ms and 300ms -> cutoff becomes 100ms, evicting 0ms and 50ms.
		pool.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(250, 220, 38, 0.90, 0.78)}, 5*stepNS, 5)
		pool.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(250, 220, 38, 0.90, 0.78)}, 6*stepNS, 6)

		if !tr.EvictedOrigin {
			t.Fatal("expected EvictedOrigin == true after exceeding HistoryDurationNS")
		}
		if tr.HistoryLen() != 5 {
			t.Fatalf("expected 5 retained observations [100ms..300ms], got %d", tr.HistoryLen())
		}
		if tr.HasCompleteHistorySince(50 * int64(time.Millisecond)) {
			t.Fatal("expected HasCompleteHistorySince(50ms) == false after 50ms evicted")
		}
		if !tr.HasCompleteHistorySince(100 * int64(time.Millisecond)) {
			t.Fatal("expected HasCompleteHistorySince(100ms) == true at retained oldest timestamp")
		}

		obs := tr.ObservationsSince(0, nil)
		if len(obs) != 5 || obs[0].TimestampNS != 2*stepNS || obs[4].TimestampNS != 6*stepNS {
			t.Fatalf("unexpected retained timestamp range: len=%d first=%d last=%d",
				len(obs), obs[0].TimestampNS, obs[len(obs)-1].TimestampNS)
		}
	})
}

func TestTrackPool_ProtectedIDNotEvictedWhenPoolFull(t *testing.T) {
	cfg := DefaultConfig()
	cfg.MaxCandidates = 4
	cfg.LostTimeoutNS = int64(150 * time.Millisecond)
	pool := NewTrackPool(cfg)

	const dtNS = int64(33 * time.Millisecond)

	// Seed 4 tracks; track 0 has the weakest edge score and will be protected.
	initial := []RawCandidate{
		makeTrackPoolTestCandidate(100, 120, 36, 0.90, 0.30),
		makeTrackPoolTestCandidate(250, 120, 36, 0.90, 0.35),
		makeTrackPoolTestCandidate(400, 120, 36, 0.90, 0.75),
		makeTrackPoolTestCandidate(550, 120, 36, 0.90, 0.80),
	}
	pool.AssociateAndUpdate(initial, 0, 0)
	if pool.Len() != 4 {
		t.Fatalf("expected full pool of 4, got %d", pool.Len())
	}

	var protectedID, weakID uint64
	for _, tr := range pool.Tracks() {
		switch {
		case math.Abs(tr.LastRaw.CX-100) < 1:
			protectedID = tr.ID
			tr.ScoreEMA = 0.05
		case math.Abs(tr.LastRaw.CX-250) < 1:
			weakID = tr.ID
			tr.ScoreEMA = 0.20
		default:
			tr.ScoreEMA = 0.85
		}
	}
	pool.SetProtectedID(protectedID)

	// First, verify a marginally stronger candidate does not thrash/evict even the weak unprotected track.
	pool.AssociateAndUpdate([]RawCandidate{
		makeTrackPoolTestCandidate(400, 120, 36, 0.90, 0.75),
		makeTrackPoolTestCandidate(550, 120, 36, 0.90, 0.80),
		makeTrackPoolTestCandidate(250, 120, 36, 0.90, 0.35),
		makeTrackPoolTestCandidate(100, 120, 36, 0.90, 0.30),
		makeTrackPoolTestCandidate(320, 360, 36, 0.90, 0.25),
	}, dtNS, 1)
	if _, ok := pool.Get(weakID); !ok {
		t.Fatal("weak track should not be evicted by an inferior candidate")
	}

	// Now bombard with high-scoring new candidates while the protected track is missing past LostTimeoutNS.
	for f := 2; f < 14; f++ {
		ts := int64(f) * dtNS
		cands := []RawCandidate{
			makeTrackPoolTestCandidate(400, 120, 36, 0.90, 0.78),
			makeTrackPoolTestCandidate(550, 120, 36, 0.90, 0.82),
			makeTrackPoolTestCandidate(250, 120, 36, 0.90, 0.35),
			makeTrackPoolTestCandidate(180+float64(f)*5, 360, 42, 0.95, 0.96),
			makeTrackPoolTestCandidate(460-float64(f)*5, 360, 42, 0.95, 0.95),
		}
		pool.AssociateAndUpdate(cands, ts, f)

		if pool.Len() > cfg.MaxCandidates {
			t.Fatalf("frame %d: pool exceeded MaxCandidates: %d > %d", f, pool.Len(), cfg.MaxCandidates)
		}
		if _, ok := pool.Get(protectedID); !ok {
			t.Fatalf("frame %d: protected track ID %d was evicted or pruned", f, protectedID)
		}
	}

	// Verify weak unprotected track was replaced by one of the strong new candidates with a fresh ID.
	if _, ok := pool.Get(weakID); ok {
		t.Fatalf("expected weak unprotected track %d to be replaced by strong new candidate", weakID)
	}

	// Edge case: MaxCandidates == 1 with the lone track protected must never evict it.
	cfg1 := DefaultConfig()
	cfg1.MaxCandidates = 1
	pool1 := NewTrackPool(cfg1)
	pool1.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(100, 100, 30, 1.0, 0.30)}, 0, 0)
	onlyID := pool1.Tracks()[0].ID
	pool1.SetProtectedID(onlyID)
	pool1.AssociateAndUpdate([]RawCandidate{makeTrackPoolTestCandidate(400, 300, 44, 1.0, 0.99)}, dtNS, 1)
	if pool1.Len() != 1 || pool1.Tracks()[0].ID != onlyID {
		t.Fatalf("single-slot protected track was evicted: len=%d id=%d want=%d",
			pool1.Len(), pool1.Tracks()[0].ID, onlyID)
	}
}

type trackPoolSimScenario struct {
	frames    [][]RawCandidate
	platePos  [][2][2]float64 // [frame][plateIdx][x,y]
	plateVis  [][2]bool
	dtNS      int64
	numFrames int
}

func buildTrackPoolDistractorScenario(numFrames int) trackPoolSimScenario {
	const dtNS = int64(33 * time.Millisecond)
	sc := trackPoolSimScenario{
		frames:    make([][]RawCandidate, numFrames),
		platePos:  make([][2][2]float64, numFrames),
		plateVis:  make([][2]bool, numFrames),
		dtNS:      dtNS,
		numFrames: numFrames,
	}

	// 18 static/slow high-contrast background distractors (racks, mirrors, stacked plates).
	type distractor struct {
		x, y, r, score float64
	}
	bg := make([]distractor, 18)
	for i := range bg {
		col := i % 6
		row := i / 6
		bg[i] = distractor{
			x:     60.0 + float64(col)*104.0,
			y:     70.0 + float64(row)*165.0,
			r:     22.0 + float64((i*7)%32),
			score: 0.72 + 0.012*float64(i%12), // Several background distractors outscore the real plates in EdgeScore!
		}
	}

	for f := 0; f < numFrames; f++ {
		tSec := float64(int64(f)*dtNS) / 1e9
		// Two barbell plates oscillating vertically like a squat/bench rep.
		liftY := 260.0 - 95.0*math.Sin(2.0*math.Pi*0.45*tSec)
		p0x, p0y := 225.0+4.0*math.Sin(tSec*1.7), liftY
		p1x, p1y := 415.0+4.0*math.Sin(tSec*1.7), liftY+2.0
		sc.platePos[f][0] = [2]float64{p0x, p0y}
		sc.platePos[f][1] = [2]float64{p1x, p1y}

		cands := make([]RawCandidate, 0, 26)
		// Add background distractors first (worst-case ordering before real plates).
		for i, d := range bg {
			jx := 0.8 * math.Sin(float64(f+i)*0.7)
			jy := 0.8 * math.Cos(float64(f+i)*0.5)
			cands = append(cands, makeTrackPoolTestCandidate(d.x+jx, d.y+jy, d.r, 0.85, d.score))
		}
		// Add 4 transient flicker distractors that shift position every 5 frames.
		burst := f / 5
		for k := 0; k < 4; k++ {
			fx := 90.0 + float64(((burst*37 + k*113) % 460))
			fy := 90.0 + float64(((burst*53 + k*89) % 300))
			cands = append(cands, makeTrackPoolTestCandidate(fx, fy, 26.0+float64(k*4), 0.80, 0.68+0.03*float64(k)))
		}

		// Brief 2-frame occlusion on plate 0 around frames 55-56.
		vis0 := f != 55 && f != 56
		vis1 := f != 102
		sc.plateVis[f][0] = vis0
		sc.plateVis[f][1] = vis1
		if vis0 {
			cands = append(cands, makeTrackPoolTestCandidate(p0x, p0y, 42.0, 0.85, 0.64))
		}
		if vis1 {
			cands = append(cands, makeTrackPoolTestCandidate(p1x, p1y, 42.0, 0.85, 0.63))
		}
		sc.frames[f] = cands
	}
	return sc
}

func TestTrackPool_MaxCandidatesComparison(t *testing.T) {
	sc := buildTrackPoolDistractorScenario(150)
	capacities := []int{8, 16, 24, 32}

	var recallByCap = make(map[int]float64, len(capacities))

	t.Log("MaxCandidates comparison under multi-distractor scenario (2 moving barbell plates + 18 static + 4 flicker distractors, 150 frames):")
	for _, maxCand := range capacities {
		cfg := DefaultConfig()
		cfg.MaxCandidates = maxCand
		pool := NewTrackPool(cfg)

		var visibleTotal int
		var recalledTotal int
		var idSwitches int
		var prevID [2]uint64

		start := time.Now()
		for f := 0; f < sc.numFrames; f++ {
			ts := int64(f) * sc.dtNS
			pool.AssociateAndUpdate(sc.frames[f], ts, f)

			for pIdx := 0; pIdx < 2; pIdx++ {
				if !sc.plateVis[f][pIdx] {
					continue
				}
				visibleTotal++
				px, py := sc.platePos[f][pIdx][0], sc.platePos[f][pIdx][1]
				var matched *CandidateTrack
				for _, tr := range pool.Tracks() {
					if tr.ConsecutiveMisses == 0 && math.Hypot(tr.LastRaw.CX-px, tr.LastRaw.CY-py) < 4.0 {
						matched = tr
						break
					}
				}
				if matched != nil {
					recalledTotal++
					if prevID[pIdx] != 0 && matched.ID != prevID[pIdx] {
						idSwitches++
					}
					prevID[pIdx] = matched.ID
				}
			}
		}
		elapsed := time.Since(start)
		avgPerFrameNS := float64(elapsed.Nanoseconds()) / float64(sc.numFrames)
		recall := float64(recalledTotal) / float64(visibleTotal)
		recallByCap[maxCand] = recall

		// Measure steady-state per-frame heap allocations after warmup.
		warmPool := NewTrackPool(cfg)
		for f := 0; f < 10; f++ {
			warmPool.AssociateAndUpdate(sc.frames[f], int64(f)*sc.dtNS, f)
		}
		frameCounter := 10
		allocs := testing.AllocsPerRun(50, func() {
			idx := frameCounter % sc.numFrames
			warmPool.AssociateAndUpdate(sc.frames[idx], int64(frameCounter)*sc.dtNS, frameCounter)
			frameCounter++
		})

		t.Logf("  MaxCandidates=%2d | recall=%6.2f%% (%d/%d) | id_switches=%d | avg_frame=%.1f us (%.0f ns) | steady_allocs=%.1f allocs/frame | pool_len=%d",
			maxCand, recall*100.0, recalledTotal, visibleTotal, idSwitches, avgPerFrameNS/1000.0, avgPerFrameNS, allocs, pool.Len())

		if allocs != 0 {
			t.Errorf("MaxCandidates=%d: expected 0 steady-state allocs/frame, got %.2f", maxCand, allocs)
		}
	}

	if recallByCap[24] < 0.95 {
		t.Fatalf("expected MaxCandidates=24 recall >= 95%%, got %.2f%%", recallByCap[24]*100.0)
	}
	if recallByCap[32] < 0.95 {
		t.Fatalf("expected MaxCandidates=32 recall >= 95%%, got %.2f%%", recallByCap[32]*100.0)
	}
	if recallByCap[24] < recallByCap[8] {
		t.Fatalf("expected MaxCandidates=24 recall (%.2f%%) >= MaxCandidates=8 recall (%.2f%%)",
			recallByCap[24]*100.0, recallByCap[8]*100.0)
	}
}

func BenchmarkTrackPool_Update(b *testing.B) {
	sc := buildTrackPoolDistractorScenario(150)
	for _, maxCand := range []int{8, 16, 24, 32} {
		b.Run(fmt.Sprintf("MaxCandidates=%d", maxCand), func(b *testing.B) {
			cfg := DefaultConfig()
			cfg.MaxCandidates = maxCand
			pool := NewTrackPool(cfg)

			// Warm up pool and scratch buffers before timing.
			for f := 0; f < 10; f++ {
				pool.AssociateAndUpdate(sc.frames[f], int64(f)*sc.dtNS, f)
			}

			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				frameNum := 10 + i
				pool.AssociateAndUpdate(sc.frames[frameNum%sc.numFrames], int64(frameNum)*sc.dtNS, frameNum)
			}
		})
	}
}

// TestTrackPoolMovingCandidateEvictsStaleStationaryTrack verifies that when the pool is full of
// long-lived stationary background tracks (MeasuredCount > 12, low motion, near-zero velocity),
// a newly appearing moving candidate evicts a stale stationary track while preserving both
// protectedID and active moving tracks, without breaking steady-state zero-allocation behavior.
func TestTrackPoolMovingCandidateEvictsStaleStationaryTrack(t *testing.T) {
	cfg := DefaultConfig()
	cfg.MaxCandidates = 6
	pool := NewTrackPool(cfg)

	const dtNS = int64(33 * time.Millisecond)

	// Layout of initial 6 tracks filling MaxCandidates:
	// - slot 0: protected stationary track (lowest ScoreEMA to verify protection overrides quality)
	// - slot 1: active moving track (vertical speed 120 px/s, strong MotionScore)
	// - slots 2..5: 4 long-lived stationary background tracks (spare plates / rack circles)
	stationaryPos := [][2]float64{
		{200, 120},
		{320, 120},
		{440, 120},
		{560, 120},
	}

	var protectedID, movingID uint64
	stationaryIDs := make(map[uint64]bool, len(stationaryPos))

	const warmupFrames = 30
	movingYAt := func(ts int64) float64 {
		tSec := float64(ts) / 1e9
		return 280.0 - 65.0*math.Sin(2.0*math.Pi*0.40*tSec)
	}
	for f := 0; f < warmupFrames; f++ {
		ts := int64(f) * dtNS
		movingY := movingYAt(ts)

		cands := make([]RawCandidate, 0, cfg.MaxCandidates)
		cands = append(cands, makeTrackPoolTestCandidate(80, 120, 36, 0.90, 0.35))
		cands = append(cands, makeTrackPoolTestCandidate(120, movingY, 38, 0.90, 0.62))
		for _, pos := range stationaryPos {
			cands = append(cands, makeTrackPoolTestCandidate(pos[0], pos[1], 36, 0.92, 0.72))
		}
		pool.AssociateAndUpdate(cands, ts, f)

		if f == 0 {
			for _, tr := range pool.Tracks() {
				switch {
				case math.Abs(tr.LastRaw.CX-80) < 1:
					protectedID = tr.ID
				case math.Abs(tr.LastRaw.CX-120) < 1:
					movingID = tr.ID
				default:
					stationaryIDs[tr.ID] = true
				}
			}
			if protectedID == 0 || movingID == 0 || len(stationaryIDs) != len(stationaryPos) {
				t.Fatalf("failed to identify initial tracks: protected=%d moving=%d stationary=%d",
					protectedID, movingID, len(stationaryIDs))
			}
			pool.SetProtectedID(protectedID)
		}

		// Populate typical scorer outputs: protected is weak, moving has strong motion,
		// and stationary background tracks have high static appearance but near-zero motion.
		for _, tr := range pool.Tracks() {
			switch tr.ID {
			case protectedID:
				tr.ScoreEMA = 0.20
				tr.MotionScore = 0.0
			case movingID:
				tr.ScoreEMA = 0.65
				tr.MotionScore = 0.60
			default:
				tr.ScoreEMA = 0.70
				tr.MotionScore = 0.02
			}
		}
	}

	if pool.Len() != cfg.MaxCandidates {
		t.Fatalf("expected full pool of %d tracks, got %d", cfg.MaxCandidates, pool.Len())
	}

	var maxOldID uint64
	for _, tr := range pool.Tracks() {
		if tr.ID > maxOldID {
			maxOldID = tr.ID
		}
		if stationaryIDs[tr.ID] {
			if tr.MeasuredCount <= 12 || math.Hypot(tr.VelX, tr.VelY) >= 12.0 {
				t.Fatalf("stationary track %d not in stale regime: measured=%d speed=%.2f",
					tr.ID, tr.MeasuredCount, math.Hypot(tr.VelX, tr.VelY))
			}
		}
	}

	// First confirm a weak stationary candidate does NOT needlessly churn the full pool.
	tsCheck := int64(warmupFrames) * dtNS
	movingYCheck := movingYAt(tsCheck)
	weakStatic := makeTrackPoolTestCandidate(320, 380, 36, 0.90, 0.40)
	weakStatic.ForegroundMotion = 0
	candsWeak := []RawCandidate{
		makeTrackPoolTestCandidate(80, 120, 36, 0.90, 0.35),
		makeTrackPoolTestCandidate(120, movingYCheck, 38, 0.90, 0.62),
		makeTrackPoolTestCandidate(stationaryPos[0][0], stationaryPos[0][1], 36, 0.92, 0.72),
		makeTrackPoolTestCandidate(stationaryPos[1][0], stationaryPos[1][1], 36, 0.92, 0.72),
		makeTrackPoolTestCandidate(stationaryPos[2][0], stationaryPos[2][1], 36, 0.92, 0.72),
		makeTrackPoolTestCandidate(stationaryPos[3][0], stationaryPos[3][1], 36, 0.92, 0.72),
		weakStatic,
	}
	pool.AssociateAndUpdate(candsWeak, tsCheck, warmupFrames)
	for id := range stationaryIDs {
		if _, ok := pool.Get(id); !ok {
			t.Fatalf("weak stationary candidate should not evict existing stationary track %d", id)
		}
	}

	// Now inject a newly appearing moving candidate with ForegroundMotion > 0 and solid edge score.
	tsEvict := int64(warmupFrames+1) * dtNS
	movingYEvict := movingYAt(tsEvict)
	newMoving := makeTrackPoolTestCandidate(320, 380, 40, 0.90, 0.65)
	newMoving.ForegroundMotion = 0.85

	candsEvict := []RawCandidate{
		makeTrackPoolTestCandidate(80, 120, 36, 0.90, 0.35),
		makeTrackPoolTestCandidate(120, movingYEvict, 38, 0.90, 0.62),
		makeTrackPoolTestCandidate(stationaryPos[0][0], stationaryPos[0][1], 36, 0.92, 0.72),
		makeTrackPoolTestCandidate(stationaryPos[1][0], stationaryPos[1][1], 36, 0.92, 0.72),
		makeTrackPoolTestCandidate(stationaryPos[2][0], stationaryPos[2][1], 36, 0.92, 0.72),
		makeTrackPoolTestCandidate(stationaryPos[3][0], stationaryPos[3][1], 36, 0.92, 0.72),
		newMoving,
	}
	pool.AssociateAndUpdate(candsEvict, tsEvict, warmupFrames+1)

	if pool.Len() != cfg.MaxCandidates {
		t.Fatalf("expected pool size to remain %d after eviction, got %d", cfg.MaxCandidates, pool.Len())
	}
	if _, ok := pool.Get(protectedID); !ok {
		t.Fatalf("protected track %d was evicted", protectedID)
	}
	if _, ok := pool.Get(movingID); !ok {
		t.Fatalf("active moving track %d was evicted", movingID)
	}

	evictedStationary := 0
	for id := range stationaryIDs {
		if _, ok := pool.Get(id); !ok {
			evictedStationary++
		}
	}
	if evictedStationary != 1 {
		t.Fatalf("expected exactly 1 stale stationary track evicted, got %d", evictedStationary)
	}

	var admitted *CandidateTrack
	for _, tr := range pool.Tracks() {
		if tr.ID > maxOldID && math.Hypot(tr.LastRaw.CX-320, tr.LastRaw.CY-380) < 1.0 {
			admitted = tr
			break
		}
	}
	if admitted == nil || admitted.ConsecutiveMisses != 0 {
		t.Fatalf("expected newly appearing moving candidate to be admitted at (320,380), got %+v", admitted)
	}

	// Verify steady-state AssociateAndUpdate remains zero-allocation when full with moving candidates.
	frameIdx := warmupFrames + 2
	allocs := testing.AllocsPerRun(50, func() {
		ts := int64(frameIdx) * dtNS
		candsEvict[1].CY = movingYAt(ts)
		candsEvict[6].CY = 380.0 - 40.0*math.Sin(float64(frameIdx)*0.2)
		pool.AssociateAndUpdate(candsEvict, ts, frameIdx)
		frameIdx++
	})
	if allocs != 0 {
		t.Fatalf("expected 0 steady-state allocs/frame during full-pool moving updates, got %.2f", allocs)
	}
}
