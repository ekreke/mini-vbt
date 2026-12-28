package session

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/kinematics"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/storage"
	"github.com/ekreke/mini-vbt/internal/vision"
)

func TestManager_ProcessFrameStepAndLastCommittedRepEndNS(t *testing.T) {
	ctx := context.Background()
	store, err := storage.NewSQLiteStore(ctx, ":memory:")
	if err != nil {
		t.Fatalf("NewSQLiteStore failed: %v", err)
	}
	defer store.Close()

	clk := clock.NewFakeClock(1_000_000_000)
	mgr, err := NewManager(store, WithClock(clk))
	if err != nil {
		t.Fatalf("NewManager failed: %v", err)
	}

	// Idle state: current epoch accepted, stale epoch rejected, callback not invoked.
	idleEpoch := mgr.FrameEpoch()
	if endNS, ok := mgr.LastCommittedRepEndNS(idleEpoch); !ok || endNS != 0 {
		t.Fatalf("idle LastCommittedRepEndNS got (%d, %v), want (0, true)", endNS, ok)
	}
	if endNS, ok := mgr.LastCommittedRepEndNS(idleEpoch + 99); ok || endNS != 0 {
		t.Fatalf("stale LastCommittedRepEndNS got (%d, %v), want (0, false)", endNS, ok)
	}

	calledIdle := false
	if accepted := mgr.ProcessFrameStep(idleEpoch, 58.5, func(_ *kinematics.VBTEngine) (vision.TrackSample, *model.RepMetrics, kinematics.VBTState) {
		calledIdle = true
		return vision.TrackSample{}, nil, kinematics.VBTState{}
	}); !accepted {
		t.Fatalf("expected ProcessFrameStep to accept current idle epoch")
	}
	if calledIdle {
		t.Fatalf("expected step callback not to run when no set is active")
	}
	if gotFPS := mgr.LiveStatus().CameraFPS; math.Abs(gotFPS-58.5) > 1e-6 {
		t.Fatalf("expected idle CameraFPS=58.5, got %v", gotFPS)
	}

	// Start an active squat set and drive one full repetition via ProcessFrameStep.
	if _, _, _, err := mgr.StartSet(ctx, "sess-step-test", nil); err != nil {
		t.Fatalf("StartSet failed: %v", err)
	}
	activeEpoch := mgr.FrameEpoch()

	// Stale idle epoch must now be rejected without invoking step.
	if _, ok := mgr.LastCommittedRepEndNS(idleEpoch); ok {
		t.Fatalf("expected old idle epoch to be rejected once set is active")
	}
	staleCalled := false
	if mgr.ProcessFrameStep(idleEpoch, 60.0, func(_ *kinematics.VBTEngine) (vision.TrackSample, *model.RepMetrics, kinematics.VBTState) {
		staleCalled = true
		return vision.TrackSample{}, nil, kinematics.VBTState{}
	}) {
		t.Fatalf("expected ProcessFrameStep to reject stale epoch")
	}
	if staleCalled {
		t.Fatalf("stale epoch must not invoke step callback")
	}

	// Simulate a complete squat rep (0.3s rest, 1.0s eccentric, 0.8s concentric, 0.6s lockout) at 30 FPS.
	const (
		fps     = 30.0
		dtNS    = int64(time.Second) / 30
		ampM    = 0.50
		restS   = 0.30
		eccS    = 1.00
		conS    = 0.80
		lockS   = 0.60
		totalS  = restS + eccS + conS + lockS
		trackID = 7
	)
	totalFrames := int(math.Ceil(totalS * fps))
	var committedRep *model.RepMetrics
	prevZ := 0.0
	for i := 0; i < totalFrames; i++ {
		tSec := float64(i) / fps
		tsNS := int64(10_000_000_000) + int64(i)*dtNS
		var z float64
		switch {
		case tSec < restS:
			z = 0
		case tSec < restS+eccS:
			p := (tSec - restS) / eccS
			z = -ampM * 0.5 * (1.0 - math.Cos(math.Pi*p))
		case tSec < restS+eccS+conS:
			p := (tSec - restS - eccS) / conS
			z = -ampM * 0.5 * (1.0 + math.Cos(math.Pi*p))
		default:
			z = 0
		}
		velZ := 0.0
		if i > 0 {
			velZ = (z - prevZ) * fps
		}
		prevZ = z
		sample := vision.TrackSample{
			TimestampNS: tsNS,
			TrackID:     trackID,
			Valid:       true,
			Locked:      true,
			PositionM:   model.Vec3{Z: z},
			VelocityMPS: model.Vec3{Z: velZ},
		}

		ok := mgr.ProcessFrameStep(activeEpoch, fps, func(engine *kinematics.VBTEngine) (vision.TrackSample, *model.RepMetrics, kinematics.VBTState) {
			rep, st := engine.Update(sample)
			if rep != nil {
				committedRep = rep
			}
			return sample, rep, st
		})
		if !ok {
			t.Fatalf("ProcessFrameStep rejected active epoch at frame %d", i)
		}
	}

	if committedRep == nil {
		t.Fatalf("expected ProcessFrameStep to commit a repetition")
	}

	live := mgr.LiveStatus()
	if !live.SetActive || live.CompletedReps != 1 || live.LatestMeanVelocityMPS <= 0 {
		t.Fatalf("unexpected live telemetry after ProcessFrameStep commit: %+v", live)
	}
	endNS, ok := mgr.LastCommittedRepEndNS(activeEpoch)
	if !ok || endNS != committedRep.CompletedAtNS || endNS <= 0 {
		t.Fatalf("LastCommittedRepEndNS got (%d, %v), want (%d, true)", endNS, ok, committedRep.CompletedAtNS)
	}

	summary, err := mgr.StopSet(ctx)
	if err != nil {
		t.Fatalf("StopSet failed: %v", err)
	}
	if summary.EffectiveReps != 1 || len(summary.Reps) != 1 {
		t.Fatalf("expected 1 persisted rep in SetSummary, got %+v", summary)
	}
}
