package markerless

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/kinematics"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

// synthSquatY returns a smooth vertical barbell Y coordinate (pixels, increasing downward)
// for a sequence of repetitions with an initial idle lead-in and inter-rep pauses.
func synthSquatY(tSec, idleSec, repPeriodSec, topY, ampPx float64, totalReps int, bottomPauseSec float64) float64 {
	if tSec <= idleSec {
		return topY
	}
	u := tSec - idleSec
	repIdx := int(math.Floor(u / repPeriodSec))
	if repIdx >= totalReps {
		return topY
	}
	local := u - float64(repIdx)*repPeriodSec
	descDur := 0.90
	ascDur := 0.85
	if local < descDur {
		p := local / descDur
		return topY + ampPx*0.5*(1.0-math.Cos(math.Pi*p))
	}
	if local < descDur+bottomPauseSec {
		return topY + ampPx
	}
	ascLocal := local - (descDur + bottomPauseSec)
	if ascLocal < ascDur {
		p := ascLocal / ascDur
		return topY + ampPx*0.5*(1.0+math.Cos(math.Pi*p))
	}
	return topY
}

// renderSynthGymFrame draws a textured gym background with optional camera shift,
// optional static distractors (fan + window grid), and one or more barbell plates.
func renderSynthGymFrame(
	buf []byte,
	w, h int,
	seq uint64,
	tsNS int64,
	camShiftX, camShiftY int,
	drawFan bool,
	drawWindow bool,
	plates []struct {
		cx, cy, r, ratio float64
	},
) *model.Frame {
	f := &model.Frame{
		SourceIndex:    int(seq - 1),
		HasSourceIndex: true,
		Seq:            seq,
		TimestampNS:    tsNS,
		Width:          w,
		Height:         h,
		Format:         model.PixelFormatRGB24,
		Stride:         w * 3,
		Data:           buf,
	}

	// Fill textured light-gray gym wall background (provides border texture for GlobalMotionEstimator).
	for y := 0; y < h; y++ {
		wy := y - camShiftY
		row := y * f.Stride
		for x := 0; x < w; x++ {
			wx := x - camShiftX
			// Subtle deterministic wall checkerboard texture near edges.
			tex := 0
			if ((wx/24)+(wy/24))%2 == 0 {
				tex = 14
			}
			if (wx%48 == 0) || (wy%48 == 0) {
				tex -= 18
			}
			v := uint8(clampFloat(float64(188+tex), 60, 235))
			off := row + x*3
			buf[off] = v
			buf[off+1] = v
			buf[off+2] = v
		}
	}

	if drawWindow {
		drawWindowGridRGB24(f, 430+camShiftX, 40+camShiftY, 610+camShiftX, 200+camShiftY, 45, 5)
	}
	if drawFan {
		// High-contrast stationary background circular fan at (470, 290).
		drawPlateRGB24(f, float64(470+camShiftX), float64(290+camShiftY), 38, 0.96)
	}
	for _, p := range plates {
		drawPlateRGB24(f, p.cx+float64(camShiftX), p.cy+float64(camShiftY), p.r, p.ratio)
	}
	return f
}

type scriptedPersonProvider struct {
	fn func(frame *model.Frame) []PersonCandidate
}

func (p *scriptedPersonProvider) DetectPeople(frame *model.Frame) ([]PersonCandidate, error) {
	if p == nil || p.fn == nil {
		return nil, nil
	}
	return p.fn(frame), nil
}

func makePersonAt(id int, cx, topY, torsoH, shoulderW, barY float64, lifting bool) PersonCandidate {
	halfW := shoulderW * 0.95
	boxH := torsoH * 2.9
	wristY := barY
	if !lifting {
		// Relaxed arms down by hips.
		wristY = topY + torsoH*1.45
	}
	return PersonCandidate{
		ID:    id,
		Score: 0.95,
		Box: model.DetectionBox{
			ClassID:    0,
			Label:      "person",
			X1:         cx - halfW,
			Y1:         topY - torsoH*0.45,
			X2:         cx + halfW,
			Y2:         topY - torsoH*0.45 + boxH,
			Confidence: 0.95,
		},
		LeftShoulder:  model.Keypoint{ID: vision.KPLeftShoulder, X: cx - shoulderW*0.5, Y: topY, Confidence: 0.92},
		RightShoulder: model.Keypoint{ID: vision.KPRightShoulder, X: cx + shoulderW*0.5, Y: topY, Confidence: 0.92},
		LeftWrist:     model.Keypoint{ID: vision.KPLeftWrist, X: cx - shoulderW*0.75, Y: wristY, Confidence: 0.90},
		RightWrist:    model.Keypoint{ID: vision.KPRightWrist, X: cx + shoulderW*0.75, Y: wristY, Confidence: 0.90},
	}
}

func TestCoordinatorMislockRecoveryAndRetroactiveFirstRep(t *testing.T) {
	const (
		w, h      = 640, 480
		fps       = 30.0
		dtNS      = int64(time.Second / fps)
		idleSec   = 0.80
		repPeriod = 2.60
		totalReps = 3
		plateX    = 210.0
		topY      = 155.0
		ampPx     = 115.0
		plateR    = 40.0
		plateRat  = 0.72
	)

	cfg := DefaultConfig()
	coord, err := NewCoordinator(cfg, w, h, nil)
	if err != nil {
		t.Fatalf("NewCoordinator: %v", err)
	}

	var scale vision.ScaleCalibration
	tilt := model.CameraTiltCalibration{}
	tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
	engine := kinematics.NewVBTEngine(model.DefaultTrainingSetConfig(), kinematics.DefaultVBTEngineConfig())

	buf := make([]byte, w*h*3)
	totalFrames := int(math.Round((idleSec + float64(totalReps)*repPeriod + 0.8) * fps))

	var fanTrackID uint64
	var correctedAtSec float64 = -1
	retroCommits := 0

	for i := 0; i < totalFrames; i++ {
		tsNS := int64(i) * dtNS
		tSec := float64(i) / fps
		py := synthSquatY(tSec, idleSec, repPeriod, topY, ampPx, totalReps, 0.0)

		frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, true, true, []struct {
			cx, cy, r, ratio float64
		}{
			{cx: plateX, cy: py, r: plateR, ratio: plateRat},
		})

		dec, err := coord.ProcessFrame(frame, engine.LastCommittedAtNS())
		if err != nil {
			t.Fatalf("ProcessFrame(%d): %v", i, err)
		}

		// Force mislock onto the static background fan at frame 2 (before squat starts).
		if i == 2 {
			fanTrackID = coord.InjectLock(RawCandidate{
				CX:            470,
				CY:            290,
				MajorRadiusPx: 38,
				AxisRatio:     0.96,
				EdgeScore:     0.88,
			}, tsNS, i)
			if fanTrackID == 0 {
				t.Fatal("InjectLock returned 0")
			}
			continue
		}

		if dec.Action == ActionRetroactiveCommit {
			retroCommits++
		}
		if correctedAtSec < 0 && i > 2 && dec.State == StateLocked && dec.RealtimeBox != nil && uint64(dec.ActiveTrackID) != fanTrackID {
			center := dec.RealtimeBox.Center()
			if math.Hypot(center.X-plateX, center.Y-py) < 12.0 {
				correctedAtSec = tSec
			}
		}

		_, _ = RunPipelineStep(tracker, engine, &scale, tilt, dec, tsNS)
	}
	engine.Flush()

	if correctedAtSec < 0 {
		t.Fatalf("never corrected away from injected fan lock (fanID=%d)", fanTrackID)
	}
	recoveryLatency := correctedAtSec - idleSec
	t.Logf("mislock corrected at t=%.3fs (motion onset=%.2fs, recovery=%.3fs), retroCommits=%d, autoScale=%.1f px/m, reps=%d",
		correctedAtSec, idleSec, recoveryLatency, retroCommits, scale.PixelsPerMeter, len(engine.Reps()))

	if recoveryLatency > GateMaxMislockRecoverySec {
		t.Fatalf("mislock recovery %.3fs exceeded limit %.2fs", recoveryLatency, GateMaxMislockRecoverySec)
	}
	if retroCommits == 0 {
		t.Fatal("expected retroactive commit when correcting initial mislock")
	}
	if !scale.Valid || math.Abs(scale.PixelsPerMeter-(2*plateR/model.DefaultPlateDiameterM)) > 20.0 {
		t.Fatalf("unexpected auto-scale %+v (expected ~%.1f px/m)", scale, 2*plateR/model.DefaultPlateDiameterM)
	}
	if got := len(engine.Reps()); got != totalReps {
		t.Fatalf("detected %d reps, want %d (reps=%+v)", got, totalReps, engine.Reps())
	}
}

func TestCoordinatorFirstRepMissingOriginAbortsPartialAndCountsNext(t *testing.T) {
	const (
		w, h      = 640, 480
		fps       = 30.0
		dtNS      = int64(time.Second / fps)
		idleSec   = 0.50
		repPeriod = 2.60
		totalReps = 2
		plateX    = 220.0
		topY      = 155.0
		ampPx     = 115.0
		plateR    = 40.0
	)

	// Configure a tiny history ring (10 frames = 0.33s) so by the time lock confirms
	// on rep 1, the track's ring buffer has evicted the rep origin.
	cfg := DefaultConfig()
	cfg.MaxHistoryFrames = 10
	cfg.HistoryDurationNS = int64(350 * time.Millisecond)

	coord, err := NewCoordinator(cfg, w, h, nil)
	if err != nil {
		t.Fatalf("NewCoordinator: %v", err)
	}

	var scale vision.ScaleCalibration
	tilt := model.CameraTiltCalibration{}
	tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
	engine := kinematics.NewVBTEngine(model.DefaultTrainingSetConfig(), kinematics.DefaultVBTEngineConfig())

	buf := make([]byte, w*h*3)
	totalFrames := int(math.Round((idleSec + float64(totalReps)*repPeriod + 0.8) * fps))
	aborted := false

	for i := 0; i < totalFrames; i++ {
		tsNS := int64(i) * dtNS
		tSec := float64(i) / fps
		py := synthSquatY(tSec, idleSec, repPeriod, topY, ampPx, totalReps, 0.0)

		frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, true, false, []struct {
			cx, cy, r, ratio float64
		}{
			{cx: plateX, cy: py, r: plateR, ratio: 0.78},
		})

		dec, err := coord.ProcessFrame(frame, engine.LastCommittedAtNS())
		if err != nil {
			t.Fatalf("ProcessFrame(%d): %v", i, err)
		}
		if dec.Action == ActionAbortCurrentRep {
			aborted = true
			t.Logf("  f=%d t=%.2fs ABORT active=%d scale=%.1f", i, tSec, dec.ActiveTrackID, scale.PixelsPerMeter)
		}
		rep, st := RunPipelineStep(tracker, engine, &scale, tilt, dec, tsNS)
		if i%15 == 0 || rep != nil {
			t.Logf("  f=%d t=%.2fs state=%s act=%s velValid=%v active=%d phase=%s reps=%d z=%.2f v=%.2f",
				i, tSec, dec.State, dec.Action, dec.VelocityValid, dec.ActiveTrackID, st.Phase, st.CompletedReps, st.BarbellPosition.Z, st.InstantVelocityMPS)
		}
	}
	engine.Flush()

	if !aborted {
		t.Fatal("expected ActionAbortCurrentRep when first-rep origin was evicted from tiny ring buffer")
	}
	// Rep 1 must be cleanly aborted (not fabricated), and Rep 2 must be counted cleanly.
	if got := len(engine.Reps()); got != 1 {
		t.Fatalf("expected exactly 1 clean rep after aborting origin-missing rep 1, got %d (%+v)", got, engine.Reps())
	}
}

func TestCoordinatorMidSetCorrectionCompleteVsMissingOriginAndDoubleSwitch(t *testing.T) {
	const (
		w, h      = 640, 480
		fps       = 30.0
		dtNS      = int64(time.Second / fps)
		idleSec   = 0.60
		repPeriod = 2.60
		totalReps = 4
		plateX    = 220.0
		topY      = 155.0
		ampPx     = 115.0
		plateR    = 40.0
	)

	t.Run("mid_rep3_complete_history_recovers_all_4_reps", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		var scale vision.ScaleCalibration
		tilt := model.CameraTiltCalibration{}
		tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
		engine := kinematics.NewVBTEngine(model.DefaultTrainingSetConfig(), kinematics.DefaultVBTEngineConfig())

		buf := make([]byte, w*h*3)
		totalFrames := int(math.Round((idleSec + float64(totalReps)*repPeriod + 0.8) * fps))

		// Inject a mislock onto the static fan early in Rep 3's descent (rep 3 starts at idle + 2*repPeriod).
		injectFrame := int(math.Round((idleSec + 2.0*repPeriod + 0.15) * fps))
		retroAfterInject := false
		maxPeakVel := 0.0

		for i := 0; i < totalFrames; i++ {
			tsNS := int64(i) * dtNS
			tSec := float64(i) / fps
			py := synthSquatY(tSec, idleSec, repPeriod, topY, ampPx, totalReps, 0.0)
			frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, true, false, []struct {
				cx, cy, r, ratio float64
			}{
				{cx: plateX, cy: py, r: plateR, ratio: 0.78},
			})

			if i == injectFrame {
				coord.InjectLock(RawCandidate{
					CX: 470, CY: 290, MajorRadiusPx: 38, AxisRatio: 0.96, EdgeScore: 0.88,
				}, tsNS, i)
			}

			dec, err := coord.ProcessFrame(frame, engine.LastCommittedAtNS())
			if err != nil {
				t.Fatalf("ProcessFrame(%d): %v", i, err)
			}
			if i > injectFrame && dec.Action == ActionRetroactiveCommit {
				retroAfterInject = true
			}
			rep, _ := RunPipelineStep(tracker, engine, &scale, tilt, dec, tsNS)
			if rep != nil && rep.PeakVelocityMPS > maxPeakVel {
				maxPeakVel = rep.PeakVelocityMPS
			}
		}
		engine.Flush()

		if !retroAfterInject {
			t.Fatal("expected retroactive commit to recover rep 3 after mid-set mislock")
		}
		if got := len(engine.Reps()); got != totalReps {
			t.Fatalf("detected %d reps, want %d (reps=%+v)", got, totalReps, engine.Reps())
		}
		if maxPeakVel > 2.5 {
			t.Fatalf("detected velocity spike %.2f m/s after mid-set correction", maxPeakVel)
		}
	})

	t.Run("mid_rep3_missing_origin_preserves_1_2_drops_3_counts_4", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		var scale vision.ScaleCalibration
		tilt := model.CameraTiltCalibration{}
		tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
		engine := kinematics.NewVBTEngine(model.DefaultTrainingSetConfig(), kinematics.DefaultVBTEngineConfig())

		buf := make([]byte, w*h*3)
		totalFrames := int(math.Round((idleSec + float64(totalReps)*repPeriod + 0.8) * fps))

		// Hide the real plate during the start of Rep 3 and inject mislock onto fan, then
		// let the real plate reappear mid-descent (so challenger has no Rep 3 origin!).
		rep3StartFrame := int(math.Round((idleSec + 2.0*repPeriod - 0.15) * fps))
		reappearFrame := int(math.Round((idleSec + 2.0*repPeriod + 0.45) * fps))
		abortedMidSet := false

		for i := 0; i < totalFrames; i++ {
			tsNS := int64(i) * dtNS
			tSec := float64(i) / fps
			py := synthSquatY(tSec, idleSec, repPeriod, topY, ampPx, totalReps, 0.0)

			var plates []struct{ cx, cy, r, ratio float64 }
			if i < rep3StartFrame || i >= reappearFrame {
				// Shift real plate to a fresh x after reappearance so it forms a brand new track lacking origin.
				px := plateX
				if i >= reappearFrame {
					px = plateX + 110
				}
				plates = append(plates, struct{ cx, cy, r, ratio float64 }{cx: px, cy: py, r: plateR, ratio: 0.78})
			}

			frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, true, false, plates)
			if i == rep3StartFrame+2 {
				coord.InjectLock(RawCandidate{
					CX: 470, CY: 290, MajorRadiusPx: 38, AxisRatio: 0.96, EdgeScore: 0.88,
				}, tsNS, i)
			}

			dec, err := coord.ProcessFrame(frame, engine.LastCommittedAtNS())
			if err != nil {
				t.Fatalf("ProcessFrame(%d): %v", i, err)
			}
			if i >= reappearFrame && dec.Action == ActionAbortCurrentRep {
				abortedMidSet = true
			}
			_, _ = RunPipelineStep(tracker, engine, &scale, tilt, dec, tsNS)
		}
		engine.Flush()

		if !abortedMidSet {
			t.Fatal("expected ActionAbortCurrentRep when challenger appeared mid-rep without origin")
		}
		// Reps 1 & 2 preserved, Rep 3 cleanly dropped, Rep 4 counted => 3 reps total.
		if got := len(engine.Reps()); got != 3 {
			t.Fatalf("expected 3 reps (1,2 preserved; 3 dropped; 4 counted), got %d (%+v)", got, engine.Reps())
		}
	})

	t.Run("two_consecutive_corrections_no_duplicates_no_velocity_spikes", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		var scale vision.ScaleCalibration
		tilt := model.CameraTiltCalibration{}
		tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
		engine := kinematics.NewVBTEngine(model.DefaultTrainingSetConfig(), kinematics.DefaultVBTEngineConfig())

		buf := make([]byte, w*h*3)
		totalFrames := int(math.Round((idleSec + float64(totalReps)*repPeriod + 0.8) * fps))
		inject1 := int((idleSec + 1.0*repPeriod + 0.10) * fps)
		inject2 := int((idleSec + 2.0*repPeriod + 0.10) * fps)

		for i := 0; i < totalFrames; i++ {
			tsNS := int64(i) * dtNS
			tSec := float64(i) / fps
			py := synthSquatY(tSec, idleSec, repPeriod, topY, ampPx, totalReps, 0.0)
			frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, true, false, []struct {
				cx, cy, r, ratio float64
			}{
				{cx: plateX, cy: py, r: plateR, ratio: 0.78},
			})

			if i == inject1 || i == inject2 {
				coord.InjectLock(RawCandidate{
					CX: 470, CY: 290, MajorRadiusPx: 38, AxisRatio: 0.96, EdgeScore: 0.88,
				}, tsNS, i)
			}

			dec, err := coord.ProcessFrame(frame, engine.LastCommittedAtNS())
			if err != nil {
				t.Fatalf("ProcessFrame(%d): %v", i, err)
			}
			_, _ = RunPipelineStep(tracker, engine, &scale, tilt, dec, tsNS)
		}
		engine.Flush()

		reps := engine.Reps()
		if len(reps) != totalReps {
			t.Fatalf("expected %d reps across two consecutive corrections, got %d (%+v)", totalReps, len(reps), reps)
		}
		for idx, r := range reps {
			if idx > 0 && r.CompletedAtNS <= reps[idx-1].CompletedAtNS {
				t.Fatalf("duplicate or non-monotonic rep timestamp at idx=%d", idx)
			}
			if r.PeakVelocityMPS > 2.5 || r.MeanVelocityMPS <= 0.15 {
				t.Fatalf("abnormal rep[%d] velocities: MV=%.3f PV=%.3f", idx, r.MeanVelocityMPS, r.PeakVelocityMPS)
			}
		}
	})
}

func TestCoordinatorMultiPersonSelectionCrossingDepartureAndReset(t *testing.T) {
	const (
		w, h      = 640, 480
		fps       = 30.0
		dtNS      = int64(time.Second / fps)
		idleSec   = 0.60
		repPeriod = 2.40
	)

	cfg := DefaultConfig()
	cfg.EnableMultiPerson = true
	cfg.EnableShoulderAssist = true
	cfg.CenterSelectWindowNS = int64(300 * time.Millisecond)
	cfg.LifterAbsentTimeoutNS = int64(450 * time.Millisecond)

	// Scenario timeline:
	// [0.0s .. 3.4s]: Primary lifter centered at x=315 (plate at x=250, r=36); larger/closer bystander at x=530 (plate at x=470, r=52).
	// [3.4s .. 4.6s]: Bystander walks across x=320 (non-overlapping top/side) while primary lifter continues Rep 2 -> NEVER switches lifter!
	// [5.5s .. 6.6s]: Primary lifter departs completely while bystander stays lifting -> transitions to StateLost, VelocityValid=false, pauses counting without switching!
	// Then Reset() for Set 2: bystander moves to center x=320 and becomes the new selected lifter!
	var setPhase int
	var curTSNS int64
	provider := &scriptedPersonProvider{
		fn: func(frame *model.Frame) []PersonCandidate {
			tSec := float64(curTSNS) / 1e9
			if setPhase == 1 {
				// Set 1
				p1Y := synthSquatY(tSec, idleSec, repPeriod, 165, 100, 3, 0)
				p2Y := synthSquatY(tSec, 0.30, 1.90, 175, 115, 5, 0)

				// Primary lifter departs at t >= 5.5s.
				var out []PersonCandidate
				if tSec < 5.5 {
					out = append(out, makePersonAt(101, 315, p1Y-10, 90, 72, p1Y, true))
				}

				// Bystander stays far right normally, drifts near x=395 (close to center without torso overlap) around 3.4-4.6s.
				bX := 530.0
				if tSec >= 3.4 && tSec <= 4.6 {
					bX = 435.0
				}
				out = append(out, makePersonAt(202, bX, p2Y-12, 118, 95, p2Y, true))
				return out
			}
			// Set 2: previous bystander (ID 202) now centered at x=320.
			p2Y := synthSquatY(tSec, 0.50, 2.30, 170, 105, 1, 0)
			return []PersonCandidate{
				makePersonAt(202, 320, p2Y-10, 100, 82, p2Y, true),
			}
		},
	}

	coord, err := NewCoordinator(cfg, w, h, provider)
	if err != nil {
		t.Fatalf("NewCoordinator: %v", err)
	}

	var scale vision.ScaleCalibration
	tilt := model.CameraTiltCalibration{}
	tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
	engine := kinematics.NewVBTEngine(model.DefaultTrainingSetConfig(), kinematics.DefaultVBTEngineConfig())

	buf := make([]byte, w*h*3)

	// --- Run Set 1 ---
	setPhase = 1
	lockedPrimary := false
	departedSeen := false
	repsAtDeparture := 0
	for i := 0; i < int(6.8*fps); i++ {
		curTSNS = int64(i) * dtNS
		tSec := float64(i) / fps
		p1Y := synthSquatY(tSec, idleSec, repPeriod, 165, 100, 3, 0)
		p2Y := synthSquatY(tSec, 0.30, 1.90, 175, 115, 5, 0)

		var plates []struct{ cx, cy, r, ratio float64 }
		if tSec < 5.5 {
			plates = append(plates, struct{ cx, cy, r, ratio float64 }{cx: 245, cy: p1Y, r: 36, ratio: 0.78})
		}
		bPlateX := 475.0
		if tSec >= 3.4 && tSec <= 4.6 {
			bPlateX = 495.0
		}
		plates = append(plates, struct{ cx, cy, r, ratio float64 }{cx: bPlateX, cy: p2Y, r: 52, ratio: 0.85})

		frame := renderSynthGymFrame(buf, w, h, uint64(i+1), curTSNS, 0, 0, false, false, plates)
		dec, err := coord.ProcessFrame(frame, engine.LastCommittedAtNS())
		if err != nil {
			t.Fatalf("Set1 ProcessFrame(%d): %v", i, err)
		}

		if dec.State == StateLocked && dec.RealtimeBox != nil {
			cx := dec.RealtimeBox.Center().X
			if tSec < 5.5 {
				// Must track centered primary lifter's plate (x≈245), NEVER the larger bystander plate (x≈475)!
				if math.Abs(cx-245) > 25 {
					t.Fatalf("t=%.2fs locked wrong plate at cx=%.1f (expected centered lifter plate near 245)", tSec, cx)
				}
				lockedPrimary = true
			}
		}
		if tSec >= 6.1 {
			if dec.State != StateLost || dec.VelocityValid {
				t.Fatalf("t=%.2fs after lifter departure expected StateLost & VelocityValid=false, got state=%s velValid=%v", tSec, dec.State, dec.VelocityValid)
			}
			if !departedSeen {
				departedSeen = true
				repsAtDeparture = len(engine.Reps())
			}
		}
		_, _ = RunPipelineStep(tracker, engine, &scale, tilt, dec, curTSNS)
	}

	if !lockedPrimary {
		t.Fatal("never locked centered primary lifter in Set 1")
	}
	if !departedSeen {
		t.Fatal("expected lifter departure StateLost after t=6.1s")
	}
	if len(engine.Reps()) != repsAtDeparture {
		t.Fatalf("rep count increased after lifter departure (%d -> %d)", repsAtDeparture, len(engine.Reps()))
	}

	// --- Reset for Set 2: previous bystander moves to center and is cleanly selected ---
	setPhase = 2
	coord.Reset("sess-2", 2, 2)
	scale = vision.ScaleCalibration{}
	tracker.Reset()
	engine.Reset(model.DefaultTrainingSetConfig())

	lockedSet2 := false
	for i := 0; i < int(3.4*fps); i++ {
		curTSNS = int64(i) * dtNS
		tSec := float64(i) / fps
		p2Y := synthSquatY(tSec, 0.50, 2.30, 170, 105, 1, 0)
		frame := renderSynthGymFrame(buf, w, h, uint64(i+1), curTSNS, 0, 0, false, false, []struct {
			cx, cy, r, ratio float64
		}{
			{cx: 255, cy: p2Y, r: 42, ratio: 0.80},
		})
		dec, err := coord.ProcessFrame(frame, engine.LastCommittedAtNS())
		if err != nil {
			t.Fatalf("Set2 ProcessFrame(%d): %v", i, err)
		}
		if dec.State == StateLocked && dec.SelectedLifter != nil && dec.SelectedLifter.ID == 202 {
			lockedSet2 = true
		}
		_, _ = RunPipelineStep(tracker, engine, &scale, tilt, dec, curTSNS)
	}
	engine.Flush()

	if !lockedSet2 {
		t.Fatal("expected Set 2 after Reset to cleanly select newly centered lifter 202")
	}
	if got := len(engine.Reps()); got != 1 {
		t.Fatalf("expected 1 rep in Set 2 after Reset, got %d", got)
	}
}

func TestCoordinatorEdgeCasesBlackoutShakePauseIdleAndAsyncReset(t *testing.T) {
	const (
		w, h = 640, 480
		fps  = 30.0
		dtNS = int64(time.Second / fps)
	)

	t.Run("blackout_0.25s_recovers_within_0.5s", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatal(err)
		}
		buf := make([]byte, w*h*3)

		blackoutStart := int(math.Round(2.0 * fps))
		blackoutEnd := int(math.Round(2.25 * fps)) // 0.25s blackout
		var recoveredAt int = -1

		for i := 0; i < int(3.5*fps); i++ {
			tsNS := int64(i) * dtNS
			tSec := float64(i) / fps
			py := synthSquatY(tSec, 0.40, 2.60, 155, 115, 2, 0.0)

			var frame *model.Frame
			if i >= blackoutStart && i < blackoutEnd {
				clear(buf)
				frame = &model.Frame{
					SourceIndex: i, HasSourceIndex: true, Seq: uint64(i + 1), TimestampNS: tsNS,
					Width: w, Height: h, Format: model.PixelFormatRGB24, Stride: w * 3, Data: buf,
				}
			} else {
				frame = renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, true, false, []struct {
					cx, cy, r, ratio float64
				}{
					{cx: 220, cy: py, r: 40, ratio: 0.78},
				})
			}

			dec, err := coord.ProcessFrame(frame, 0)
			if err != nil {
				t.Fatalf("frame %d: %v", i, err)
			}
			if i >= blackoutStart-2 && i <= blackoutEnd+5 {
				var trStr string
				for _, s := range coord.TracksSnapshot(nil) {
					if s.ID == uint64(dec.ActiveTrackID) {
						trStr = fmt.Sprintf("tr=(%.1f,%.1f,r=%.1f,miss=%d)", s.CX, s.CY, s.MajorRadiusPx, s.ConsecutiveMisses)
					}
				}
				t.Logf("  blackout f=%d t=%.2fs py=%.1f state=%s act=%s velValid=%v id=%d %s", i, tSec, py, dec.State, dec.Action, dec.VelocityValid, dec.ActiveTrackID, trStr)
			}
			if i >= blackoutStart && i < blackoutEnd && dec.VelocityValid {
				t.Fatalf("frame %d during blackout must have VelocityValid=false", i)
			}
			if i >= blackoutEnd && recoveredAt < 0 && dec.State == StateLocked && dec.VelocityValid && dec.RealtimeBox != nil {
				if math.Hypot(dec.RealtimeBox.Center().X-220, dec.RealtimeBox.Center().Y-py) < 12.0 {
					recoveredAt = i
				}
			}
		}

		if recoveredAt < 0 {
			t.Fatal("failed to recover after 0.25s blackout")
		}
		recSec := float64(recoveredAt-blackoutEnd) / fps
		t.Logf("blackout recovery latency: %.3fs (%d frames)", recSec, recoveredAt-blackoutEnd)
		if recSec > GateMaxOcclusionRecoverySec {
			t.Fatalf("blackout recovery %.3fs > %.2fs", recSec, GateMaxOcclusionRecoverySec)
		}
	})

	t.Run("camera_shake_and_bottom_pause_preserve_lock", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatal(err)
		}
		buf := make([]byte, w*h*3)

		// 1.2s bottom pause during squat + sinusoidal ±3px camera shake.
		lockedBeforePause := false
		lostDuringPause := false
		for i := 0; i < int(4.2*fps); i++ {
			tsNS := int64(i) * dtNS
			tSec := float64(i) / fps
			py := synthSquatY(tSec, 0.40, 3.60, 155, 115, 1, 1.20)
			camX := int(math.Round(3.0 * math.Sin(2.0*math.Pi*1.5*tSec)))
			camY := int(math.Round(3.0 * math.Cos(2.0*math.Pi*1.2*tSec)))

			frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, camX, camY, true, false, []struct {
				cx, cy, r, ratio float64
			}{
				{cx: 220, cy: py, r: 40, ratio: 0.78},
			})

			dec, err := coord.ProcessFrame(frame, 0)
			if err != nil {
				t.Fatalf("frame %d: %v", i, err)
			}
			if tSec < 1.3 && dec.State == StateLocked {
				lockedBeforePause = true
			}
			if tSec >= 1.3 && tSec <= 2.5 && lockedBeforePause && dec.State != StateLocked {
				lostDuringPause = true
			}
		}
		if !lockedBeforePause {
			t.Fatal("failed to lock under mild camera shake")
		}
		if lostDuringPause {
			t.Fatal("lost lock during 1.2s bottom pause")
		}
	})

	t.Run("no_lifter_static_scene_produces_zero_false_reps", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatal(err)
		}
		var scale vision.ScaleCalibration
		tilt := model.CameraTiltCalibration{}
		tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
		engine := kinematics.NewVBTEngine(model.DefaultTrainingSetConfig(), kinematics.DefaultVBTEngineConfig())

		buf := make([]byte, w*h*3)
		for i := 0; i < int(3.0*fps); i++ {
			tsNS := int64(i) * dtNS
			frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, true, true, nil)
			dec, err := coord.ProcessFrame(frame, engine.LastCommittedAtNS())
			if err != nil {
				t.Fatalf("frame %d: %v", i, err)
			}
			if dec.State == StateLocked {
				t.Fatalf("frame %d prematurely locked static background distractor", i)
			}
			_, _ = RunPipelineStep(tracker, engine, &scale, tilt, dec, tsNS)
		}
		engine.Flush()
		if len(engine.Reps()) != 0 {
			t.Fatalf("expected 0 false reps in static scene, got %d", len(engine.Reps()))
		}
	})

	t.Run("reset_isolates_caches_and_async_worker_is_race_free", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := coord.SetAsyncGlobalSearch(true); err != nil {
			t.Fatalf("SetAsyncGlobalSearch: %v", err)
		}
		defer coord.Close()

		buf := make([]byte, w*h*3)
		for i := 0; i < 45; i++ {
			tsNS := int64(i) * dtNS
			py := synthSquatY(float64(i)/fps, 0.2, 2.2, 155, 115, 1, 0)
			frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, true, false, []struct {
				cx, cy, r, ratio float64
			}{
				{cx: 220, cy: py, r: 40, ratio: 0.78},
			})
			if _, err := coord.ProcessFrame(frame, 0); err != nil {
				t.Fatalf("frame %d: %v", i, err)
			}
		}

		// Reset must immediately bump generation, clear TrackPool, and drop stale async results.
		genBefore := coord.LastDiagnostics().Generation
		coord.Reset("set-2", 2, 99)
		diagAfter := coord.LastDiagnostics()
		if diagAfter.Generation <= genBefore {
			t.Fatalf("expected generation increment on Reset (%d -> %d)", genBefore, diagAfter.Generation)
		}
		snap := coord.TracksSnapshot(nil)
		if len(snap) != 0 {
			t.Fatalf("expected empty TrackPool snapshot right after Reset, got %d tracks", len(snap))
		}
		if diagAfter.State != StateSearching {
			t.Fatalf("expected StateSearching after Reset, got %s", diagAfter.State)
		}
	})
}

func TestRealDevAndRegressionClipsEndToEnd(t *testing.T) {
	dumpDir := os.Getenv("VBT_EVAL_DUMP_DIR")
	if dumpDir != "" {
		if err := os.MkdirAll(dumpDir, 0o755); err != nil {
			t.Fatalf("create VBT_EVAL_DUMP_DIR %q: %v", dumpDir, err)
		}
	}
	for _, c := range []ClipEntry{
		{ID: "gym", Split: SplitDev, ExpectedReps: 5, FrameCount: 766, FPS: 30, RepWindows: [][2]int{{129, 210}, {239, 318}, {349, 440}, {489, 580}, {670, 765}}},
		{ID: "blind", Split: SplitDev, ExpectedReps: 5, FrameCount: 1319, FPS: 60, RepWindows: [][2]int{{194, 310}, {439, 565}, {679, 810}, {932, 1065}, {1210, 1318}}},
		{ID: "reg", Split: SplitRegression, ExpectedReps: 4, FrameCount: 672, FPS: 30, RepWindows: [][2]int{{265, 326}, {345, 401}, {426, 484}, {510, 569}}},
	} {
		t.Run(c.ID, func(t *testing.T) {
			base := filepath.Join("..", "..", "..", ".maixpy", "ab", c.ID)
			c.VideoPath = base + ".rgb"
			c.PTSPath = base + ".pts"
			c.Width = 640
			c.Height = 480
			if c.Split == SplitDev {
				c.ReferenceGTPath = base + ".ref"
			}
			if _, err := os.Stat(c.VideoPath); os.IsNotExist(err) {
				if os.Getenv("VBT_REQUIRE_REPLAYS") == "1" {
					t.Fatalf("required replay clip missing: %v", err)
				}
				t.Skip(err)
			}
			csvDir := dumpDir
			if csvDir == "" {
				csvDir = t.TempDir()
			}
			out, err := os.Create(filepath.Join(csvDir, c.ID+".csv"))
			if err != nil {
				t.Fatal(err)
			}
			defer out.Close()
			m, err := ReplayClip(c, out, nil)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf(
				"%s: visibleHits=%.2f%% (%d/%d) postLockDiag=%.2f%% (%d/%d) lock=%.3fs meanErr=%.2fpx p95Err=%.2fpx scale=%.1fpx/m reps=%d/%d (miss=%d dup=%d false=%d switches=%d)",
				c.ID,
				100*m.VisibleHitRate, m.MeasuredConfirmedHits, m.ReadableVisibleFrames,
				100*m.PostLockHitRate, m.PostLockMeasuredHits, m.PostLockReadableFrames,
				m.FirstMotionLockSec, m.MeanErrorPx, m.P95ErrorPx, m.AutoScalePixelsPerMeter,
				m.DetectedReps, c.ExpectedReps, m.MissedReps, m.DuplicateReps, m.FalseReps, m.ConcentricFalseSwitches,
			)
			// Marked regression clip `reg` lacks independent plate-center reference and is asserted
			// strictly on 4/4 rep counting and auto-calibration, never as markerless localization proof.
			if m.DetectedReps != c.ExpectedReps || m.FalseReps+m.MissedReps+m.DuplicateReps+m.ConcentricFalseSwitches != 0 || !m.AutoScalePassed {
				t.Fatalf("failed rep/calibration benchmark: %+v", m)
			}
			if c.Split == SplitDev {
				if m.VisibleHitRate < GateMinVisibleHitRate || !m.FirstMotionLockTested || m.FirstMotionLockSec > GateMaxFirstMotionLockSec {
					t.Fatalf("failed markerless localization/lock benchmark: %+v", m)
				}
			}
		})
	}
}

// drawCustomPlateRGB24 draws a circular/elliptical plate with configurable body and hub RGB colors
// for testing backlit low-contrast plates and mismatched-color occlusion rejection.
func drawCustomPlateRGB24(f *model.Frame, cx, cy, r, axisRatio float64, bodyR, bodyG, bodyB, hubR, hubG, hubB uint8) {
	rx := r * axisRatio
	ry := r
	hubRx := rx * 0.22
	hubRy := ry * 0.22
	xMin := maxInt(int(math.Floor(cx-rx-2)), 0)
	xMax := minInt(int(math.Ceil(cx+rx+2)), f.Width-1)
	yMin := maxInt(int(math.Floor(cy-ry-2)), 0)
	yMax := minInt(int(math.Ceil(cy+ry+2)), f.Height-1)

	for y := yMin; y <= yMax; y++ {
		dy := float64(y) - cy
		row := y * f.Stride
		for x := xMin; x <= xMax; x++ {
			dx := float64(x) - cx
			normOuter := (dx*dx)/(rx*rx) + (dy*dy)/(ry*ry)
			if normOuter <= 1.0 {
				off := row + x*3
				normHub := (dx*dx)/(hubRx*hubRx) + (dy*dy)/(hubRy*hubRy)
				if normHub <= 1.0 {
					f.Data[off] = hubR
					f.Data[off+1] = hubG
					f.Data[off+2] = hubB
				} else {
					f.Data[off] = bodyR
					f.Data[off+1] = bodyG
					f.Data[off+2] = bodyB
				}
			}
		}
	}
}

// TestCoordinatorBacklitHighStructureCrediblePlate verifies:
// (1) Fix 2: a backlit/low-contrast near-circular plate whose edge score dips into [0.32, 0.38)
// still qualifies as a credible moving plate and confirms lock when StructureScore >= 0.62 and
// genuine vertical motion is present, while elongated or small low-edge candidates remain rejected;
// (2) Fix 3a: probeTopClippedLifterPlate detects a barbell plate partially clipped by the top
// ActiveROI border above a locked lifter's torso column and rejects non-clipped or flat backgrounds;
// (3) Fix 3b: mid-occlusion recovery guards reject mismatched-color/scale occluder circles in the
// locked channel and cleanly re-acquire the true locked plate once occlusion clears.
func TestCoordinatorBacklitHighStructureCrediblePlate(t *testing.T) {
	const (
		w, h = 640, 480
		fps  = 30.0
		dtNS = int64(time.Second / fps)
	)

	t.Run("backlit_low_edge_high_structure_qualifies_and_confirms", func(t *testing.T) {
		buildCandidate := func(cx, cy, r, axisRatio, edgeScore, sectorVal, hubScore float64) RawCandidate {
			var sectors [sectorCount]float64
			for i := range sectors {
				sectors[i] = sectorVal
			}
			rx := r * axisRatio
			return RawCandidate{
				CX:            cx,
				CY:            cy,
				MajorRadiusPx: r,
				AxisRatio:     axisRatio,
				EdgeScore:     edgeScore,
				HubScore:      hubScore,
				HubVisibility: 0.85,
				SectorSupport: sectors,
				Box: model.DetectionBox{
					Label:      "barbell_plate",
					X1:         cx - rx,
					Y1:         cy - r,
					X2:         cx + rx,
					Y2:         cy + r,
					Confidence: edgeScore,
				},
			}
		}

		runCase := func(r, axisRatio, edgeScore, sectorVal, hubScore float64) (anySuff bool, locked bool) {
			cfg := DefaultConfig()
			coord, err := NewCoordinator(cfg, w, h, nil)
			if err != nil {
				t.Fatalf("NewCoordinator: %v", err)
			}
			roi := ActiveROI{X0: 0, Y0: 0, X1: w, Y1: h, CenterX: 320, CenterY: 240, Valid: true}
			gray := make([]uint8, w*h)
			for i := range gray {
				gray[i] = 180
			}

			// Feed a smooth vertical descent (6 px/frame over 18 frames = 102 px travel) so
			// MotionScorer reports genuine high-continuity vertical motion while EdgeScore stays
			// strictly inside the backlit [0.32, 0.38) band.
			for f := 0; f < 22; f++ {
				ts := int64(f) * dtNS
				cy := 140.0 + float64(f)*5.5
				cand := buildCandidate(300, cy, r, axisRatio, edgeScore, sectorVal, hubScore)
				coord.pool.AssociateAndUpdate([]RawCandidate{cand}, ts, f)

				anySuff = coord.scoreAllTracks(gray, w, h, roi, LifterDecision{State: LifterStateSearching}, ts)
				bestIdx, secondIdx := coord.findTopEligibleTracks(0)
				dec := coord.decideUnconfirmed(ts, 0, bestIdx, secondIdx, anySuff, LifterDecision{State: LifterStateSearching}, nil)
				if dec.State == StateLocked {
					locked = true
					break
				}
			}
			return anySuff, locked
		}

		// Positive case: backlit circular plate with EdgeScore=0.35 (< 0.38 normal threshold),
		// radius=36 (>= 30), axisRatio=0.90 (>= 0.78), high 12-sector support (StructureScore >= 0.62).
		anySuff, locked := runCase(36.0, 0.90, 0.35, 0.88, 0.85)
		if !anySuff {
			t.Fatal("expected backlit high-structure circular plate (EdgeScore=0.35) to qualify as crediblePlate")
		}
		if !locked {
			t.Fatal("expected backlit high-structure circular plate (EdgeScore=0.35) to confirm lock")
		}

		// Negative counterexample 1: elongated silhouette (axisRatio=0.62 < 0.78) at EdgeScore=0.35 must not confirm.
		if _, lockedElongated := runCase(36.0, 0.62, 0.35, 0.88, 0.85); lockedElongated {
			t.Fatal("elongated low-edge candidate (axisRatio=0.62) must not confirm via backlit high-structure path")
		}

		// Negative counterexample 2: small radius (r=24 < 30) at EdgeScore=0.35 must not confirm.
		if _, lockedSmall := runCase(24.0, 0.90, 0.35, 0.88, 0.85); lockedSmall {
			t.Fatal("small low-edge candidate (r=24) must not confirm via backlit high-structure path")
		}

		// Negative counterexample 3: low structure support (sectorVal=0.20 -> StructureScore < 0.62) must not confirm.
		if _, lockedLowStruct := runCase(36.0, 0.90, 0.35, 0.20, 0.20); lockedLowStruct {
			t.Fatal("low-structure low-edge candidate must not confirm via backlit high-structure path")
		}
	})

	t.Run("top_clipped_lifter_plate_probe", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}

		buf := make([]byte, w*h*3)
		// Render a plate centered at (320, 22) with r=38 so its top arc (y = -16..0) is clipped
		// above roi.Y0=0 while its lower/side rim and bright center hub remain visible.
		frame := renderSynthGymFrame(buf, w, h, 1, dtNS, 0, 0, false, false, nil)
		drawPlateRGB24(frame, 320, 22, 38, 0.94)

		roi, err := coord.extractor.PrepareFrame(frame)
		if err != nil {
			t.Fatalf("PrepareFrame: %v", err)
		}
		lifterTrack := LifterTrack{
			TrackID: 1,
			TorsoCX: 320,
			TorsoCY: 110,
			Box:     model.DetectionBox{Label: "person", X1: 270, Y1: 2, X2: 370, Y2: 280, Confidence: 0.95},
		}
		lifterDec := LifterDecision{
			State:          LifterStateLocked,
			LockedLifterID: 1,
			LockedTrack:    &lifterTrack,
			lockedAnchor: plateAnchor{
				torsoCX:             320,
				torsoCY:             110,
				barY:                30,
				barBandY:            70,
				reachX:              140,
				expectedPlateDiamPx: 76,
				valid:               true,
			},
		}

		cand, ok := coord.probeTopClippedLifterPlate(frame, roi, lifterDec)
		if !ok {
			t.Fatal("expected probeTopClippedLifterPlate to detect partially top-clipped plate")
		}
		if math.Hypot(cand.CX-320, cand.CY-22) > 5.0 || math.Abs(cand.MajorRadiusPx-38) > 5.0 {
			t.Fatalf("top-clipped plate localization off: got (%.1f, %.1f, r=%.1f), want ~(320, 22, r=38)",
				cand.CX, cand.CY, cand.MajorRadiusPx)
		}
		if cand.EdgeScore < 0.33 || cand.ForegroundMotion <= 0 {
			t.Fatalf("unexpected top-clipped candidate scores: edge=%.3f fgMotion=%.2f", cand.EdgeScore, cand.ForegroundMotion)
		}

		// Negative check: plate fully inside the ROI (not top-clipped) must not trigger top-clip probe.
		frameInterior := renderSynthGymFrame(buf, w, h, 2, 2*dtNS, 0, 0, false, false, nil)
		drawPlateRGB24(frameInterior, 320, 140, 38, 0.94)
		roiInt, err := coord.extractor.PrepareFrame(frameInterior)
		if err != nil {
			t.Fatalf("PrepareFrame interior: %v", err)
		}
		if candInt, okInt := coord.probeTopClippedLifterPlate(frameInterior, roiInt, lifterDec); okInt {
			t.Fatalf("expected non-clipped interior scene to return false from top-clip probe, got %+v", candInt)
		}
	})

	t.Run("mid_occlusion_mismatched_occluder_rejected_then_recovers", func(t *testing.T) {
		cfg := DefaultConfig()
		coord, err := NewCoordinator(cfg, w, h, nil)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}

		buf := make([]byte, w*h*3)
		const (
			plateX      = 220.0
			topY        = 155.0
			ampPx       = 115.0
			plateR      = 40.0
			plateRat    = 0.85
			occStart    = 45
			blankFrames = 6 // >= 5 consecutive misses so lockedWasOccluded activates
			bogusFrames = 5 // mid-occlusion mismatched-color circle in locked channel
			occEnd      = occStart + blankFrames + bogusFrames
		)

		lockedBeforeOcc := false
		sawOccludedState := false
		falseLockOnOccluder := false
		recoveredAt := -1

		for i := 0; i < 100; i++ {
			tsNS := int64(i) * dtNS
			tSec := float64(i) / fps
			py := synthSquatY(tSec, 0.30, 2.60, topY, ampPx, 2, 0.0)

			frame := renderSynthGymFrame(buf, w, h, uint64(i+1), tsNS, 0, 0, false, false, nil)
			switch {
			case i >= occStart && i < occStart+blankFrames:
				// Complete occlusion (passerby blocks plate in channel for 6 frames -> StateLost/occluded).
			case i >= occStart+blankFrames && i < occEnd:
				// While occluded, place a mismatched bright-green uniform occluder circle at the same
				// scale and position to verify the appearance recovery guard rejects bogus re-association.
				drawCustomPlateRGB24(frame, plateX, py, plateR, plateRat, 60, 210, 80, 60, 210, 80)
			default:
				// Real barbell plate with distinct dark crimson body and bright metallic hub.
				drawCustomPlateRGB24(frame, plateX, py, plateR, plateRat, 110, 24, 24, 195, 195, 200)
			}

			dec, err := coord.ProcessFrame(frame, 0)
			if err != nil {
				t.Fatalf("ProcessFrame(%d): %v", i, err)
			}
			if i < occStart && dec.State == StateLocked && dec.VelocityValid {
				lockedBeforeOcc = true
			}
			if i >= occStart && i < occStart+blankFrames && !dec.VelocityValid {
				sawOccludedState = true
			}
			if i >= occStart+blankFrames && i < occEnd && dec.State == StateLocked && dec.VelocityValid {
				falseLockOnOccluder = true
			}
			if i >= occEnd && recoveredAt < 0 && dec.State == StateLocked && dec.VelocityValid && dec.RealtimeBox != nil {
				c := dec.RealtimeBox.Center()
				if math.Hypot(c.X-plateX, c.Y-py) < 12.0 {
					recoveredAt = i
				}
			}
		}

		if !lockedBeforeOcc {
			t.Fatal("failed to lock onto synthetic colored barbell plate before occlusion")
		}
		if !sawOccludedState {
			t.Fatal("expected occluded/invalid velocity state during blank occlusion frames")
		}
		if falseLockOnOccluder {
			t.Fatal("occlusion recovery guard falsely accepted mismatched-color occluder circle")
		}
		if recoveredAt < 0 {
			t.Fatal("failed to re-acquire real barbell plate after occlusion cleared")
		}
		recSec := float64(recoveredAt-occEnd) / fps
		if recSec > GateMaxOcclusionRecoverySec {
			t.Fatalf("post-occlusion recovery %.3fs exceeded limit %.2fs", recSec, GateMaxOcclusionRecoverySec)
		}
	})
}
