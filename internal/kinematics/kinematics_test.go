package kinematics

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/hal"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

// analyticPeakPowerW computes the exact peak dynamic power over a raised-cosine concentric lift:
// z(t) = 0.5*A*(1 - cos(pi*t/T)), t in [0, T].
func analyticPeakPowerW(loadKg, ampM, durSec float64) float64 {
	best := 0.0
	const steps = 10000
	for i := 0; i <= steps; i++ {
		t := durSec * float64(i) / steps
		w := math.Pi / durSec
		v := 0.5 * ampM * w * math.Sin(w*t)
		a := 0.5 * ampM * w * w * math.Cos(w*t)
		p := loadKg * math.Max(0, model.GravityMPS2+a) * math.Max(0, v)
		if p > best {
			best = p
		}
	}
	return best
}

func TestL1_VBTEngine_SyntheticSquatSetMultiFPSWithTiltCorrection(t *testing.T) {
	for _, fps := range []float64{30.0, 60.0, 120.0} {
		t.Run(fmt.Sprintf("%.0ffps", fps), func(t *testing.T) {
			setCfg := model.DefaultTrainingSetConfig()
			setCfg.Exercise = model.ExerciseSquat
			setCfg.LoadKg = 100.0
			setCfg.VelocityLossThresholdPct = 20.0

			scale, err := vision.NewManualScaleCalibration(200.0, 0)
			if err != nil {
				t.Fatalf("manual scale failed: %v", err)
			}

			// Simulate camera tilted upward 12 deg and rolled -7 deg.
			pitchRad := 12.0 * math.Pi / 180.0
			rollRad := -7.0 * math.Pi / 180.0
			gUnit := model.GravityUnitFromTilt(pitchRad, rollRad)
			tilt, err := model.EstimateTiltFromGravity([]model.IMUSample{
				{
					TimestampNS: 1,
					AccelMPS2: model.Vec3{
						X: gUnit.X * model.GravityMPS2,
						Y: gUnit.Y * model.GravityMPS2,
						Z: gUnit.Z * model.GravityMPS2,
					},
				},
			}, 1)
			if err != nil {
				t.Fatalf("EstimateTiltFromGravity failed: %v", err)
			}

			tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
			engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

			// 3 synthetic squat reps with progressive fatigue (VL%: 0%, 11.1%, 23.8% -> stop recommended on rep 3).
			type repSpec struct {
				ampM      float64
				eccDurSec float64
				conDurSec float64
				holdSec   float64
			}
			specs := []repSpec{
				{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.80, holdSec: 0.45},
				{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.90, holdSec: 0.45},
				{ampM: 0.65, eccDurSec: 1.20, conDurSec: 1.05, holdSec: 0.45},
			}

			dtNS := int64(math.Round(float64(time.Second) / fps))
			originX, originY := 320.0, 180.0
			var ts int64

			emitAtZ := func(zM float64) (*model.RepMetrics, VBTState) {
				dxPx := zM * math.Cos(pitchRad) * math.Sin(rollRad) * scale.PixelsPerMeter
				dyPxDown := -zM * math.Cos(pitchRad) * math.Cos(rollRad) * scale.PixelsPerMeter
				cx := originX + dxPx
				cy := originY + dyPxDown
				box := model.DetectionBox{
					Label:      "barbell_plate",
					X1:         cx - 45,
					Y1:         cy - 45,
					X2:         cx + 45,
					Y2:         cy + 45,
					Confidence: 0.95,
				}
				sample := tracker.Update([]model.DetectionBox{box}, ts)
				ts += dtNS
				return engine.Update(sample)
			}

			var completed []model.RepMetrics
			var lastState VBTState
			// Sample piecewise-continuous analytic z(t) on the uniform camera frame grid so
			// non-integer frame durations (e.g. 1.05s @ 30 FPS = 31.5 frames) genuinely exercise sub-frame interpolation.
			sampleZAt := func(sec float64) float64 {
				tCur := 0.40 // initial rest at top (z = 0)
				if sec <= tCur {
					return 0
				}
				for _, sp := range specs {
					if sec <= tCur+sp.eccDurSec {
						u := (sec - tCur) / sp.eccDurSec
						return -0.5 * sp.ampM * (1.0 - math.Cos(math.Pi*u))
					}
					tCur += sp.eccDurSec
					if sec <= tCur+sp.conDurSec {
						u := (sec - tCur) / sp.conDurSec
						return -sp.ampM + 0.5*sp.ampM*(1.0-math.Cos(math.Pi*u))
					}
					tCur += sp.conDurSec
					if sec <= tCur+sp.holdSec {
						return 0
					}
					tCur += sp.holdSec
				}
				return 0
			}

			totalSec := 0.40
			for _, sp := range specs {
				totalSec += sp.eccDurSec + sp.conDurSec + sp.holdSec
			}
			totalFrames := int(math.Ceil(totalSec*fps)) + int(fps*0.2)
			for i := 0; i < totalFrames; i++ {
				sec := float64(ts) / float64(time.Second)
				if rep, st := emitAtZ(sampleZAt(sec)); rep != nil {
					completed = append(completed, *rep)
					lastState = st
				} else {
					lastState = st
				}
			}

			if len(completed) != len(specs) {
				t.Fatalf("fps=%.0f: completed reps got %d, want %d", fps, len(completed), len(specs))
			}

			bestWantMV := specs[0].ampM / specs[0].conDurSec
			for i, sp := range specs {
				got := completed[i]
				wantROM := sp.ampM
				wantMV := sp.ampM / sp.conDurSec
				wantPV := 0.5 * sp.ampM * math.Pi / sp.conDurSec
				wantMeanPower := setCfg.LoadKg * model.GravityMPS2 * wantMV
				wantPeakPower := analyticPeakPowerW(setCfg.LoadKg, sp.ampM, sp.conDurSec)
				wantVL := (bestWantMV - wantMV) / bestWantMV * 100.0

				t.Logf("fps=%.0f rep=%d rom=%.4f(want %.4f) conDur=%.4fs(want %.4fs) mv=%.4f(want %.4f) pv=%.4f(want %.4f) meanP=%.1f(want %.1f) peakP=%.1f(want %.1f) vl=%.2f(want %.2f)",
					fps, i+1, got.ROMMeters, wantROM, float64(got.ConcentricDurationNS)/1e9, sp.conDurSec,
					got.MeanVelocityMPS, wantMV, got.PeakVelocityMPS, wantPV,
					got.MeanPowerW, wantMeanPower, got.PeakPowerW, wantPeakPower,
					got.VelocityLossPct, wantVL)
				assertRelErrBelow(t, "rep_rom", i+1, got.ROMMeters, wantROM, 0.01)
				assertRelErrBelow(t, "rep_mv", i+1, got.MeanVelocityMPS, wantMV, 0.01)
				assertRelErrBelow(t, "rep_pv", i+1, got.PeakVelocityMPS, wantPV, 0.01)
				assertRelErrBelow(t, "rep_mean_power", i+1, got.MeanPowerW, wantMeanPower, 0.01)
				assertRelErrBelow(t, "rep_peak_power", i+1, got.PeakPowerW, wantPeakPower, 0.01)
				if math.Abs(got.VelocityLossPct-wantVL) > 1.0 {
					t.Fatalf("rep %d VL%% got %.3f, want %.3f", i+1, got.VelocityLossPct, wantVL)
				}
				if len(got.BarPath) == 0 || len(got.BarPath) > DefaultVBTEngineConfig().MaxBarPathPoints {
					t.Fatalf("rep %d unexpected bar path length %d", i+1, len(got.BarPath))
				}
			}

			if !lastState.StopRecommended {
				t.Fatalf("expected StopRecommended=true after rep 3 VL%% (%.2f%% >= 20%%)", completed[2].VelocityLossPct)
			}
		})
	}
}

func TestL1_VBTEngine_DeadliftConcentricFirstAndNoiseRejection(t *testing.T) {
	setCfg := model.DefaultTrainingSetConfig()
	setCfg.Exercise = model.ExerciseDeadlift
	setCfg.LoadKg = 140.0

	engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

	const fps = 120.0
	dtNS := int64(math.Round(float64(time.Second) / fps))
	var ts int64

	feedAnalytic := func(z, vz, az float64) *model.RepMetrics {
		sample := vision.TrackSample{
			TimestampNS:      ts,
			Valid:            true,
			Locked:           true,
			PositionM:        model.Vec3{Z: z},
			VelocityMPS:      model.Vec3{Z: vz},
			AccelerationMPS2: model.Vec3{Z: az},
		}
		ts += dtNS
		rep, _ := engine.Update(sample)
		return rep
	}

	// Rest on floor.
	for i := 0; i < 20; i++ {
		if rep := feedAnalytic(0, 0, 0); rep != nil {
			t.Fatalf("unexpected rep during rest")
		}
	}

	// Small 5cm bar wobble must be ignored (< MinROMMeters 0.15m).
	for i := 1; i <= 40; i++ {
		u := float64(i) / 40.0
		w := math.Pi / (40.0 / fps)
		z := 0.5 * 0.05 * (1.0 - math.Cos(math.Pi*u))
		vz := 0.5 * 0.05 * w * math.Sin(math.Pi*u)
		az := 0.5 * 0.05 * w * w * math.Cos(math.Pi*u)
		if rep := feedAnalytic(z, vz, az); rep != nil {
			t.Fatalf("expected small wobble to be rejected, got %+v", rep)
		}
	}
	for i := 0; i < 80; i++ {
		if rep := feedAnalytic(0, 0, 0); rep != nil {
			t.Fatalf("expected small wobble dwell to be rejected, got %+v", rep)
		}
	}

	// True deadlift pull: concentric-first from z=0 to z=0.55m in 0.70s.
	ampM := 0.55
	durSec := 0.70
	steps := int(math.Round(durSec * fps))
	w := math.Pi / durSec
	var gotRep *model.RepMetrics
	for i := 1; i <= steps; i++ {
		sec := float64(i) / fps
		z := 0.5 * ampM * (1.0 - math.Cos(w*sec))
		vz := 0.5 * ampM * w * math.Sin(w*sec)
		az := 0.5 * ampM * w * w * math.Cos(w*sec)
		if rep := feedAnalytic(z, vz, az); rep != nil {
			gotRep = rep
		}
	}
	// Hold at lockout > ConcentricFirstConfirmNS (600ms) to confirm completion.
	for i := 0; i < int(fps*0.75) && gotRep == nil; i++ {
		gotRep = feedAnalytic(ampM, 0, 0)
	}

	if gotRep == nil {
		t.Fatalf("expected deadlift concentric-first rep to complete")
	}
	wantMV := ampM / durSec
	wantPV := 0.5 * ampM * w
	assertRelErrBelow(t, "deadlift_rom", 1, gotRep.ROMMeters, ampM, 0.01)
	assertRelErrBelow(t, "deadlift_mv", 1, gotRep.MeanVelocityMPS, wantMV, 0.01)
	assertRelErrBelow(t, "deadlift_pv", 1, gotRep.PeakVelocityMPS, wantPV, 0.01)
	if gotRep.EccentricDurationNS != 0 {
		t.Fatalf("expected 0 eccentric duration for concentric-first deadlift, got %d", gotRep.EccentricDurationNS)
	}
}

func TestL1_VBTEngine_StickingPointTolerance(t *testing.T) {
	t.Run("brief_sticking_pause_at_0.03mps", func(t *testing.T) {
		setCfg := model.DefaultTrainingSetConfig()
		setCfg.Exercise = model.ExerciseSquat
		setCfg.LoadKg = 120.0
		engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

		const fps = 60.0
		dtNS := int64(math.Round(float64(time.Second) / fps))
		var ts int64
		z := 0.0
		var reps []model.RepMetrics

		step := func(velZ float64, durSec float64) {
			n := int(math.Round(durSec * fps))
			for i := 0; i < n; i++ {
				z += velZ / fps
				rep, _ := engine.Update(vision.TrackSample{
					TimestampNS: ts,
					Valid:       true,
					Locked:      true,
					PositionM:   model.Vec3{Z: z},
					VelocityMPS: model.Vec3{Z: velZ},
				})
				ts += dtNS
				if rep != nil {
					reps = append(reps, *rep)
				}
			}
		}

		step(0, 0.2)
		step(-0.50, 1.0) // Descend 0.50m
		step(0.40, 0.50) // Ascend 0.20m
		step(0.03, 0.15) // Brief sticking point below StopVelocityMPS (0.04 m/s)
		step(0.60, 0.50) // Break through and finish remaining 0.30m (total ~0.504m)
		step(0, 0.50)    // Lockout hold

		if len(reps) != 1 {
			t.Fatalf("expected 1 complete rep across brief sticking point, got %d (%+v)", len(reps), reps)
		}
		if math.Abs(reps[0].ROMMeters-0.504) > 0.02 {
			t.Fatalf("expected full ROM ~0.504m, got %.3fm", reps[0].ROMMeters)
		}
	})

	t.Run("heavy_multi_second_sticking_point_grind", func(t *testing.T) {
		setCfg := model.DefaultTrainingSetConfig()
		setCfg.Exercise = model.ExerciseSquat
		setCfg.LoadKg = 160.0
		engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

		const fps = 60.0
		dtNS := int64(math.Round(float64(time.Second) / fps))
		var ts int64
		z := 0.0
		var reps []model.RepMetrics

		step := func(velZ float64, durSec float64) {
			n := int(math.Round(durSec * fps))
			for i := 0; i < n; i++ {
				z += velZ / fps
				rep, _ := engine.Update(vision.TrackSample{
					TimestampNS: ts,
					Valid:       true,
					Locked:      true,
					PositionM:   model.Vec3{Z: z},
					VelocityMPS: model.Vec3{Z: velZ},
				})
				ts += dtNS
				if rep != nil {
					reps = append(reps, *rep)
				}
			}
		}

		step(0, 0.2)
		step(-0.65, 1.0) // Descend 0.65m
		step(0.50, 0.50) // Ascend 0.25m into sticking zone (<80% of 0.65m)
		step(0.02, 2.50) // 2.5-second maximal sticking-point grind (+0.05m)
		step(0.70, 0.50) // Breakthrough +0.35m to lockout (total ~0.65m)
		step(0, 0.50)    // Lockout hold

		if len(reps) != 1 {
			t.Fatalf("expected 1 complete rep across 2.5s sticking grind, got %d (%+v)", len(reps), reps)
		}
		if math.Abs(reps[0].ROMMeters-0.65) > 0.03 {
			t.Fatalf("expected full ROM ~0.65m, got %.3fm", reps[0].ROMMeters)
		}
		if reps[0].ConcentricDurationNS < int64(3*time.Second) {
			t.Fatalf("expected concentric duration >= 3.0s including grind, got %v", time.Duration(reps[0].ConcentricDurationNS))
		}
	})
}

func TestL1_VBTEngine_StateConsistencyAndZeroTimestamp(t *testing.T) {
	setCfg := model.DefaultTrainingSetConfig()
	setCfg.Exercise = model.ExerciseSquat
	engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

	const dtNS = int64(time.Second / 60)
	// Start eccentric directly at timestamp 0ns to verify zero-timestamp eccentric duration tracking.
	z := 0.0
	var completed *model.RepMetrics
	for i := 0; i < 180; i++ {
		ts := int64(i) * dtNS
		var vel float64
		switch {
		case i < 60:
			vel = -0.50
		case i < 120:
			vel = 0.50
		default:
			vel = 0.0
		}
		if i > 0 {
			z += vel / 60.0
		}

		rep, updState := engine.Update(vision.TrackSample{
			TimestampNS: ts,
			Valid:       true,
			Locked:      true,
			PositionM:   model.Vec3{Z: z},
			VelocityMPS: model.Vec3{Z: vel},
		})
		gotState := engine.State()
		if gotState != updState {
			t.Fatalf("frame %d: State() %+v != Update() state %+v", i, gotState, updState)
		}
		if math.Abs(gotState.InstantVelocityMPS-vel) > 1e-9 {
			t.Fatalf("frame %d: State().InstantVelocityMPS got %.4f, want %.4f", i, gotState.InstantVelocityMPS, vel)
		}
		if rep != nil {
			completed = rep
		}
	}

	if completed == nil {
		t.Fatalf("expected rep completion")
	}
	if completed.EccentricDurationNS <= 0 {
		t.Fatalf("expected EccentricDurationNS > 0 even when eccentric started at 0ns, got %d", completed.EccentricDurationNS)
	}
}

func TestL1_VBTEngine_LongIdleBoundedMemory(t *testing.T) {
	setCfg := model.DefaultTrainingSetConfig()
	setCfg.Exercise = model.ExerciseSquat
	cfg := DefaultVBTEngineConfig()
	engine := NewVBTEngine(setCfg, cfg)

	const fps = 120.0
	dtNS := int64(math.Round(float64(time.Second) / fps))
	var ts int64

	// Brief downward jitter enters eccentric (< MinROMMeters*0.5), then bar sits completely still for 30s.
	for i := 0; i < 5; i++ {
		engine.Update(vision.TrackSample{
			TimestampNS: ts,
			Valid:       true,
			Locked:      true,
			PositionM:   model.Vec3{Z: -0.005 * float64(i)},
			VelocityMPS: model.Vec3{Z: -0.15},
		})
		ts += dtNS
	}

	for i := 0; i < int(fps*30); i++ {
		_, st := engine.Update(vision.TrackSample{
			TimestampNS: ts,
			Valid:       true,
			Locked:      true,
			PositionM:   model.Vec3{Z: -0.02},
			VelocityMPS: model.Vec3{Z: 0},
		})
		ts += dtNS
		if len(engine.eccSamples) > cfg.MaxActiveSamples || len(engine.repPath) > cfg.MaxActiveSamples {
			t.Fatalf("active buffers exceeded MaxActiveSamples (%d): ecc=%d path=%d",
				cfg.MaxActiveSamples, len(engine.eccSamples), len(engine.repPath))
		}
		if i > int(fps*4) && st.Phase != model.PhaseIdle {
			t.Fatalf("expected stale eccentric to reset to idle after 3s, still in %q at frame %d", st.Phase, i)
		}
	}
}

func TestL1_VBTEngine_FailedPartialSquatRejectedAcrossAllExitPaths(t *testing.T) {
	// Helper drives a failed squat: descend 0.60m, ascend only 0.20m (~33% < 80% LockoutReturnRatio).
	runPartialAscent := func(engine *VBTEngine, fps float64) (z float64, ts int64, reps []model.RepMetrics) {
		dtNS := int64(math.Round(float64(time.Second) / fps))
		step := func(velZ, durSec float64) {
			n := int(math.Round(durSec * fps))
			for i := 0; i < n; i++ {
				z += velZ / fps
				rep, _ := engine.Update(vision.TrackSample{
					TimestampNS: ts,
					Valid:       true,
					Locked:      true,
					PositionM:   model.Vec3{Z: z},
					VelocityMPS: model.Vec3{Z: velZ},
				})
				ts += dtNS
				if rep != nil {
					reps = append(reps, *rep)
				}
			}
		}
		step(0, 0.2)
		step(-0.60, 1.0) // Descend 0.60m
		step(0.40, 0.5)  // Ascend 0.20m (33% of descent)
		return z, ts, reps
	}

	const fps = 60.0
	dtNS := int64(math.Round(float64(time.Second) / fps))

	t.Run("flush_stop_set", func(t *testing.T) {
		setCfg := model.DefaultTrainingSetConfig()
		setCfg.Exercise = model.ExerciseSquat
		engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

		z, ts, reps := runPartialAscent(engine, fps)
		// Pause briefly to enter low-speed watch, then call Flush() as on StopSet.
		for i := 0; i < 15; i++ {
			rep, _ := engine.Update(vision.TrackSample{
				TimestampNS: ts,
				Valid:       true,
				Locked:      true,
				PositionM:   model.Vec3{Z: z},
				VelocityMPS: model.Vec3{Z: 0},
			})
			ts += dtNS
			if rep != nil {
				reps = append(reps, *rep)
			}
		}
		if rep := engine.Flush(); rep != nil {
			reps = append(reps, *rep)
		}
		if len(reps) != 0 || len(engine.Reps()) != 0 || engine.State().BestMeanVelocityMPS != 0 {
			t.Fatalf("expected 0 reps on flushed failed squat, got reps=%+v state=%+v", engine.Reps(), engine.State())
		}
	})

	t.Run("reversal_drop_back_down", func(t *testing.T) {
		setCfg := model.DefaultTrainingSetConfig()
		setCfg.Exercise = model.ExerciseSquat
		engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

		z, ts, reps := runPartialAscent(engine, fps)
		// Drop back down 0.20m onto safety pins, verifying the reversal frame resets to idle
		// rather than chaining immediately, and no rep is ever emitted.
		sawIdleOnAbort := false
		for i := 0; i < 30; i++ {
			z -= 0.40 / fps
			rep, st := engine.Update(vision.TrackSample{
				TimestampNS: ts,
				Valid:       true,
				Locked:      true,
				PositionM:   model.Vec3{Z: z},
				VelocityMPS: model.Vec3{Z: -0.40},
			})
			ts += dtNS
			if rep != nil {
				reps = append(reps, *rep)
			}
			if st.Phase == model.PhaseIdle {
				sawIdleOnAbort = true
			}
		}
		if len(reps) != 0 || len(engine.Reps()) != 0 {
			t.Fatalf("expected 0 reps when failed squat drops back down, got %+v", engine.Reps())
		}
		if !sawIdleOnAbort {
			t.Fatalf("expected failed reversal to reset through idle rather than chaining immediately")
		}
	})

	t.Run("sticking_timeout_4s", func(t *testing.T) {
		setCfg := model.DefaultTrainingSetConfig()
		setCfg.Exercise = model.ExerciseSquat
		engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

		z, ts, reps := runPartialAscent(engine, fps)
		// Stall at 33% height for 4.3s (> StickingPointTimeoutNS = 4.0s).
		for i := 0; i < int(fps*4.3); i++ {
			rep, _ := engine.Update(vision.TrackSample{
				TimestampNS: ts,
				Valid:       true,
				Locked:      true,
				PositionM:   model.Vec3{Z: z},
				VelocityMPS: model.Vec3{Z: 0.01},
			})
			ts += dtNS
			if rep != nil {
				reps = append(reps, *rep)
			}
		}
		if len(reps) != 0 || len(engine.Reps()) != 0 {
			t.Fatalf("expected 0 reps after 4s sticking timeout at 33%% height, got %+v", engine.Reps())
		}
		if engine.State().Phase != model.PhaseIdle {
			t.Fatalf("expected idle phase after failed sticking timeout, got %q", engine.State().Phase)
		}
	})
}

func TestL1_VBTEngine_AbortsInFlightPhaseOnTrackerReset(t *testing.T) {
	cal200, _ := vision.NewManualScaleCalibration(200.0, 0)
	cal160, _ := vision.NewManualScaleCalibration(160.0, 0)
	setCfg := model.DefaultTrainingSetConfig()
	setCfg.Exercise = model.ExerciseSquat

	makeBox := func(cy float64) []model.DetectionBox {
		return []model.DetectionBox{{
			Label:      "barbell_plate",
			X1:         280,
			Y1:         cy - 45,
			X2:         360,
			Y2:         cy + 45,
			Confidence: 0.95,
		}}
	}

	t.Run("recalibration_mid_rep", func(t *testing.T) {
		tracker := vision.NewVBTTracker(cal200, model.CameraTiltCalibration{}, vision.DefaultTrackerConfig())
		engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
		const fps = 30.0
		dtNS := int64(math.Round(float64(time.Second) / fps))
		var ts int64

		// Descend 0.50m (100 px downward from y=200 to y=300) into eccentric phase.
		for i := 0; i <= 30; i++ {
			cy := 200.0 + 100.0*float64(i)/30.0
			s := tracker.Update(makeBox(cy), ts)
			engine.Update(s)
			ts += dtNS
		}
		if engine.State().Phase != model.PhaseEccentric {
			t.Fatalf("expected eccentric phase before recalibration, got %q", engine.State().Phase)
		}

		// Recalibrate mid-rep while barbell is stationary at y=300.
		tracker.UpdateCalibration(cal160, model.CameraTiltCalibration{})
		s := tracker.Update(makeBox(300.0), ts)
		rep, st := engine.Update(s)
		if rep != nil {
			t.Fatalf("expected no rep emitted across recalibration, got %+v", rep)
		}
		if st.Phase != model.PhaseIdle || st.InstantVelocityMPS != 0 {
			t.Fatalf("expected engine to abort to idle with 0 velocity after recalibration, got %+v", st)
		}
	})

	t.Run("timeout_reappearance_mid_rep", func(t *testing.T) {
		cfg := vision.DefaultTrackerConfig()
		cfg.MaxMissingDurationNS = int64(250 * time.Millisecond)
		tracker := vision.NewVBTTracker(cal200, model.CameraTiltCalibration{}, cfg)
		engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
		const fps = 30.0
		dtNS := int64(math.Round(float64(time.Second) / fps))
		var ts int64

		// Descend into eccentric phase.
		for i := 0; i <= 30; i++ {
			cy := 200.0 + 100.0*float64(i)/30.0
			s := tracker.Update(makeBox(cy), ts)
			engine.Update(s)
			ts += dtNS
		}
		if engine.State().Phase != model.PhaseEccentric {
			t.Fatalf("expected eccentric phase before stall, got %q", engine.State().Phase)
		}

		// Simulate 240ms missing frame (retained) followed by target reappearing at 280ms (> 250ms timeout).
		lastValidTS := ts - dtNS
		s240 := tracker.Update(nil, lastValidTS+int64(240*time.Millisecond))
		engine.Update(s240)

		s280 := tracker.Update(makeBox(260.0), lastValidTS+int64(280*time.Millisecond))
		rep, st := engine.Update(s280)
		if rep != nil {
			t.Fatalf("expected no rep across timeout stall, got %+v", rep)
		}
		if st.Phase != model.PhaseIdle || st.InstantVelocityMPS != 0 {
			t.Fatalf("expected engine to abort to idle after tracker timeout reset, got %+v", st)
		}
	})
}

type romFixtureFile struct {
	PixelsPerMeter float64          `json:"pixels_per_meter"`
	Cases          []romFixtureCase `json:"cases"`
}

type romFixtureCase struct {
	Name      string             `json:"name"`
	Topology  model.PoseTopology `json:"topology"`
	Keypoints []model.Keypoint   `json:"keypoints"`
	Want      struct {
		LeftHipDeg       float64 `json:"left_hip_deg"`
		RightHipDeg      float64 `json:"right_hip_deg"`
		LeftKneeDeg      float64 `json:"left_knee_deg"`
		RightKneeDeg     float64 `json:"right_knee_deg"`
		LeftAnkleDeg     float64 `json:"left_ankle_deg"`
		RightAnkleDeg    float64 `json:"right_ankle_deg"`
		LeftShoulderDeg  float64 `json:"left_shoulder_deg"`
		RightShoulderDeg float64 `json:"right_shoulder_deg"`
		SquatDepthM      float64 `json:"squat_depth_m"`
		SymmetryScore    float64 `json:"symmetry_score"`
		SymmetryValid    bool    `json:"symmetry_valid"`
		AnkleValid       bool    `json:"ankle_valid"`
	} `json:"want"`
}

func TestL1_ROMEngine_SyntheticHalpe26Fixtures(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "fixtures", "synthetic_rom_halpe26.json"))
	if err != nil {
		t.Fatalf("read fixture failed: %v", err)
	}
	var fx romFixtureFile
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("parse fixture failed: %v", err)
	}

	scale, err := vision.NewManualScaleCalibration(fx.PixelsPerMeter, 0)
	if err != nil {
		t.Fatalf("manual scale failed: %v", err)
	}
	parser := vision.NewPoseParser(vision.DefaultPoseParserConfig())
	engine := NewROMEngine(DefaultROMEngineConfig())

	for _, tc := range fx.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			parsed, err := parser.Parse(&model.PoseResult{
				TimestampNS: 1000,
				Topology:    tc.Topology,
				Score:       0.95,
				Keypoints:   tc.Keypoints,
			})
			if err != nil {
				t.Fatalf("Parse failed: %v", err)
			}

			got := engine.Evaluate(parsed, scale, model.CameraTiltCalibration{})
			m := got.Measurement

			assertAbsErrBelow(t, "left_hip_deg", m.LeftHipDeg, tc.Want.LeftHipDeg, 0.05)
			assertAbsErrBelow(t, "left_knee_deg", m.LeftKneeDeg, tc.Want.LeftKneeDeg, 0.05)
			assertAbsErrBelow(t, "left_shoulder_deg", m.LeftShoulderDeg, tc.Want.LeftShoulderDeg, 0.05)
			assertAbsErrBelow(t, "left_ankle_deg", m.LeftAnkleDeg, tc.Want.LeftAnkleDeg, 0.05)
			if got.Valid.LeftAnkle != tc.Want.AnkleValid {
				t.Fatalf("left ankle valid got %v, want %v", got.Valid.LeftAnkle, tc.Want.AnkleValid)
			}
			if got.Valid.RightHip {
				assertAbsErrBelow(t, "right_hip_deg", m.RightHipDeg, tc.Want.RightHipDeg, 0.05)
			}
			if got.Valid.RightKnee {
				assertAbsErrBelow(t, "right_knee_deg", m.RightKneeDeg, tc.Want.RightKneeDeg, 0.05)
			}
			if !got.Valid.SquatDepth {
				t.Fatalf("expected valid squat depth")
			}
			assertAbsErrBelow(t, "squat_depth_m", m.SquatDepthM, tc.Want.SquatDepthM, 1e-4)
			if got.Valid.Symmetry != tc.Want.SymmetryValid {
				t.Fatalf("symmetry valid got %v, want %v", got.Valid.Symmetry, tc.Want.SymmetryValid)
			}
			assertAbsErrBelow(t, "symmetry_score", m.SymmetryScore, tc.Want.SymmetryScore, 0.1)
		})
	}
}

type annotationRecord struct {
	FrameIndex int                  `json:"frame_index"`
	Detections []model.DetectionBox `json:"detections"`
	Pose       *model.PoseResult    `json:"pose"`
}

func TestL2_SquatSampleReplayRegression(t *testing.T) {
	replayDir := filepath.Join("..", "..", "testdata", "replays", "squat_sample")
	annPath := filepath.Join("..", "..", "testdata", "fixtures", "squat_sample_annotations.jsonl")

	if _, err := os.Stat(filepath.Join(replayDir, "frames.rgb24")); errors.Is(err, os.ErrNotExist) {
		t.Skip("offline replay frames.rgb24 not present; run `make replay-data` to enable L2 regression")
	}
	if _, err := os.Stat(annPath); errors.Is(err, os.ErrNotExist) {
		t.Skip("squat_sample_annotations.jsonl not present; run `uv run scripts/prepare_annotations.py`")
	}

	// Load frame-aligned annotations.
	f, err := os.Open(annPath)
	if err != nil {
		t.Fatalf("open annotations failed: %v", err)
	}
	defer f.Close()

	var anns []annotationRecord
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		var rec annotationRecord
		if err := json.Unmarshal(sc.Bytes(), &rec); err != nil {
			t.Fatalf("parse annotation line %d: %v", len(anns), err)
		}
		anns = append(anns, rec)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan annotations failed: %v", err)
	}

	cam := hal.NewReplayCamera(replayDir, hal.WithReplayPace(hal.PaceAsFastAsPossible))
	ctx := context.Background()
	if err := cam.Open(ctx); err != nil {
		t.Fatalf("ReplayCamera.Open failed: %v", err)
	}
	defer cam.Close()

	if len(anns) != cam.FrameCount() {
		t.Fatalf("annotation count %d != replay frame count %d", len(anns), cam.FrameCount())
	}

	// Phase 1: calibrate pixel-to-meter scale from the first 25 valid plate detections.
	calibrator := vision.NewScaleCalibrator(
		model.DefaultPlateDiameterM,
		vision.WithCalibratorTargetSamples(25),
		vision.WithCalibratorTargetLabels("barbell_plate"),
	)
	for i := 0; i < len(anns) && !calibrator.Ready(); i++ {
		calibrator.AddDetections(anns[i].Detections, int64(i)*33_333_333)
	}
	scale, err := calibrator.Finalize(0)
	if err != nil {
		t.Fatalf("plate calibration on squat_sample failed: %v", err)
	}
	if scale.PixelsPerMeter < 50 || scale.PixelsPerMeter > 600 {
		t.Fatalf("implausible calibrated PixelsPerMeter=%.2f for 640x480 squat video", scale.PixelsPerMeter)
	}

	// Phase 2: stream all replay frames through vision + kinematics pipelines.
	setCfg := model.DefaultTrainingSetConfig()
	setCfg.Exercise = model.ExerciseSquat
	setCfg.LoadKg = 60.0

	tracker := vision.NewVBTTracker(scale, model.CameraTiltCalibration{}, vision.DefaultTrackerConfig())
	vbtEngine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	poseParser := vision.NewPoseParser(vision.DefaultPoseParserConfig())
	romEngine := NewROMEngine(DefaultROMEngineConfig())

	var frame model.Frame
	var firstBufPtr *byte
	framesRead := 0
	validROMFrames := 0
	validAnkleFrames := 0
	minKneeDeg := 180.0
	minSquatDepthM := 10.0

	for {
		err := cam.ReadFrame(ctx, &frame)
		if errors.Is(err, hal.ErrEOF) {
			break
		}
		if err != nil {
			t.Fatalf("ReadFrame failed at frame %d: %v", framesRead, err)
		}
		if framesRead == 0 && len(frame.Data) > 0 {
			firstBufPtr = &frame.Data[0]
		} else if len(frame.Data) > 0 && &frame.Data[0] != firstBufPtr {
			t.Fatalf("frame %d reallocated buffer; expected zero-copy buffer reuse", framesRead)
		}

		ann := anns[framesRead]
		sample := tracker.Update(ann.Detections, frame.TimestampNS)
		vbtEngine.Update(sample)

		if ann.Pose != nil {
			ann.Pose.TimestampNS = frame.TimestampNS
			parsed, parseErr := poseParser.Parse(ann.Pose)
			if parseErr != nil {
				t.Fatalf("frame %d Parse pose failed: %v", framesRead, parseErr)
			}
			romRes := romEngine.Evaluate(parsed, scale, model.CameraTiltCalibration{})
			if romRes.Valid.LeftKnee || romRes.Valid.RightKnee {
				validROMFrames++
				if romRes.Valid.LeftKnee && romRes.Measurement.LeftKneeDeg < minKneeDeg {
					minKneeDeg = romRes.Measurement.LeftKneeDeg
				}
				if romRes.Valid.RightKnee && romRes.Measurement.RightKneeDeg < minKneeDeg {
					minKneeDeg = romRes.Measurement.RightKneeDeg
				}
			}
			if romRes.Valid.LeftAnkle || romRes.Valid.RightAnkle {
				validAnkleFrames++
			}
			if romRes.Valid.SquatDepth && romRes.Measurement.SquatDepthM < minSquatDepthM {
				minSquatDepthM = romRes.Measurement.SquatDepthM
			}
		}

		framesRead++
	}
	vbtEngine.Flush()

	if framesRead != cam.FrameCount() {
		t.Fatalf("read %d frames, want %d", framesRead, cam.FrameCount())
	}

	reps := vbtEngine.Reps()
	t.Logf("L2 squat_sample summary: frames=%d ppm=%.2f reps=%d validROM=%d validAnkle=%d minKnee=%.1fdeg minDepth=%.3fm",
		framesRead, scale.PixelsPerMeter, len(reps), validROMFrames, validAnkleFrames, minKneeDeg, minSquatDepthM)
	for _, r := range reps {
		t.Logf("  Rep %d: ROM=%.3fm MV=%.3fm/s PV=%.3fm/s MeanP=%.1fW PeakP=%.1fW VL=%.1f%%",
			r.RepIndex, r.ROMMeters, r.MeanVelocityMPS, r.PeakVelocityMPS, r.MeanPowerW, r.PeakPowerW, r.VelocityLossPct)
		if math.IsNaN(r.MeanVelocityMPS) || math.IsInf(r.MeanVelocityMPS, 0) || r.MeanVelocityMPS <= 0 || r.MeanVelocityMPS > 3.0 {
			t.Fatalf("rep %d implausible MV=%.4f", r.RepIndex, r.MeanVelocityMPS)
		}
		if r.PeakVelocityMPS < r.MeanVelocityMPS {
			t.Fatalf("rep %d PV (%.3f) < MV (%.3f)", r.RepIndex, r.PeakVelocityMPS, r.MeanVelocityMPS)
		}
	}

	// test_squat.mov contains exactly 4 verified squat repetitions (bottoms at frames 277, 358, 440, 521).
	if len(reps) != 4 {
		t.Fatalf("expected exactly 4 squat repetitions in squat_sample, got %d", len(reps))
	}
	if validROMFrames < framesRead/2 {
		t.Fatalf("expected valid ROM measurements in at least half the frames, got %d/%d", validROMFrames, framesRead)
	}
	if validAnkleFrames < framesRead/2 {
		t.Fatalf("expected valid Halpe-26 ankle angles in at least half the frames, got %d/%d", validAnkleFrames, framesRead)
	}
}

func assertRelErrBelow(t *testing.T, metric string, repIdx int, got, want, maxRelErr float64) {
	t.Helper()
	if want == 0 {
		if math.Abs(got) > maxRelErr {
			t.Fatalf("rep %d %s: got %.6f, want 0", repIdx, metric, got)
		}
		return
	}
	relErr := math.Abs(got-want) / math.Abs(want)
	if relErr >= maxRelErr {
		t.Fatalf("rep %d %s: got %.6f, want %.6f (relErr=%.4f >= %.4f)", repIdx, metric, got, want, relErr, maxRelErr)
	}
}

func assertAbsErrBelow(t *testing.T, metric string, got, want, maxAbsErr float64) {
	t.Helper()
	if math.Abs(got-want) > maxAbsErr {
		t.Fatalf("%s: got %.4f, want %.4f (diff=%.4f > %.4f)", metric, got, want, math.Abs(got-want), maxAbsErr)
	}
}
