package markerless

import (
	"math"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

// makeLifter builds a synthetic PersonCandidate in a barbell-holding squat/rack posture
// parameterized by torso center (cx, cy), scale (1.0 = mid-distance, >1.0 = closer to camera),
// and optional bar vertical offset relative to shoulders.
func makeLifter(id int, cx, cy, scale float64) PersonCandidate {
	boxW := 90.0 * scale
	boxH := 270.0 * scale
	torsoH := 78.0 * scale
	shoulderW := 52.0 * scale

	shoulderY := cy - 0.5*torsoH
	hipY := cy + 0.5*torsoH
	wristY := shoulderY - 8.0*scale
	boxY1 := shoulderY - 52.0*scale

	ls := model.Keypoint{ID: vision.KPLeftShoulder, X: cx - 0.5*shoulderW, Y: shoulderY, Confidence: 0.95}
	rs := model.Keypoint{ID: vision.KPRightShoulder, X: cx + 0.5*shoulderW, Y: shoulderY, Confidence: 0.95}
	lw := model.Keypoint{ID: vision.KPLeftWrist, X: cx - 0.78*shoulderW, Y: wristY, Confidence: 0.92}
	rw := model.Keypoint{ID: vision.KPRightWrist, X: cx + 0.78*shoulderW, Y: wristY, Confidence: 0.92}
	lh := model.Keypoint{ID: vision.KPLeftHip, X: cx - 0.42*shoulderW, Y: hipY, Confidence: 0.92}
	rh := model.Keypoint{ID: vision.KPRightHip, X: cx + 0.42*shoulderW, Y: hipY, Confidence: 0.92}

	return PersonCandidate{
		ID: id,
		Box: model.DetectionBox{
			X1:         cx - 0.5*boxW,
			Y1:         boxY1,
			X2:         cx + 0.5*boxW,
			Y2:         boxY1 + boxH,
			Confidence: 0.95,
		},
		Score:         0.95,
		LeftShoulder:  ls,
		RightShoulder: rs,
		LeftWrist:     lw,
		RightWrist:    rw,
		Pose: &model.PoseResult{
			Topology:  model.PoseTopologyCOCO17,
			Keypoints: []model.Keypoint{ls, rs, lw, rw, lh, rh},
			Score:     0.95,
		},
	}
}

// makeStandingBystander builds a non-lifting bystander with relaxed arms hanging down at the sides.
func makeStandingBystander(id int, cx, cy, scale float64) PersonCandidate {
	p := makeLifter(id, cx, cy, scale)
	torsoH := 78.0 * scale
	shoulderW := 52.0 * scale
	shoulderY := cy - 0.5*torsoH
	relaxedWristY := shoulderY + 1.15*torsoH

	p.LeftWrist = model.Keypoint{ID: vision.KPLeftWrist, X: cx - 0.55*shoulderW, Y: relaxedWristY, Confidence: 0.90}
	p.RightWrist = model.Keypoint{ID: vision.KPRightWrist, X: cx + 0.55*shoulderW, Y: relaxedWristY + 10*scale, Confidence: 0.90}
	if p.Pose != nil {
		for i := range p.Pose.Keypoints {
			if p.Pose.Keypoints[i].ID == vision.KPLeftWrist {
				p.Pose.Keypoints[i] = p.LeftWrist
			}
			if p.Pose.Keypoints[i].ID == vision.KPRightWrist {
				p.Pose.Keypoints[i] = p.RightWrist
			}
		}
	}
	return p
}

func makePlate(cx, cy, radiusPx float64) RawCandidate {
	return RawCandidate{
		CX:            cx,
		CY:            cy,
		MajorRadiusPx: radiusPx,
		AxisRatio:     0.85,
		EdgeScore:     0.85,
		HubScore:      0.80,
		HubVisibility: 0.85,
		Box: model.DetectionBox{
			X1:         cx - radiusPx,
			Y1:         cy - radiusPx,
			X2:         cx + radiusPx,
			Y2:         cy + radiusPx,
			Confidence: 0.85,
		},
	}
}

func fullFrameROI() ActiveROI {
	return ActiveROI{
		X0:      0,
		Y0:      0,
		X1:      640,
		Y1:      480,
		CenterX: 320,
		CenterY: 240,
		Valid:   true,
	}
}

// TestLifterSelectorTwoLiftersPrimaryCenteredRejectsBystanderPlate verifies Scenario 1:
// two people lift simultaneously; the primary lifter stands at the active ROI center while
// a closer bystander has a larger barbell plate extending toward the frame center.
// The selector must lock onto the centered primary lifter and accept only the primary's
// near-side plate while rejecting the bystander's larger plate.
func TestLifterSelectorTwoLiftersPrimaryCenteredRejectsBystanderPlate(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(400 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	const frameStepNS = int64(50 * time.Millisecond)
	var dec LifterDecision

	// Primary lifter at active ROI center (320, 240), scale 1.0 (barY ~196, plate R=28).
	// Closer bystander at (495, 250), scale 1.65 (barY ~176, larger plate R=56 reaching x=360 near center).
	for i := 0; i <= 10; i++ {
		ts := int64(i) * frameStepNS
		squatOffset := 12.0 * math.Sin(float64(i)*0.45)

		primary := makeLifter(101, 320, 240+squatOffset, 1.0)
		bystander := makeLifter(202, 495, 250-squatOffset*0.5, 1.65)

		primaryPlate := makePlate(245, 196+squatOffset, 28)
		bystanderNearCenterPlate := makePlate(360, 174-squatOffset*0.5, 56)
		bystanderFarPlate := makePlate(610, 174-squatOffset*0.5, 56)

		dec = sel.Update(
			[]PersonCandidate{primary, bystander},
			[]RawCandidate{primaryPlate, bystanderNearCenterPlate, bystanderFarPlate},
			roi,
			ts,
		)

		if ts < cfg.CenterSelectWindowNS {
			if dec.State != LifterStateSearching {
				t.Fatalf("frame %d (ts=%dms): expected searching before hold window, got %s", i, ts/1e6, dec.State)
			}
			if dec.LockedLifterID != 0 {
				t.Fatalf("frame %d: expected LockedLifterID=0 while searching, got %d", i, dec.LockedLifterID)
			}
		}
	}

	if dec.State != LifterStateLocked {
		t.Fatalf("expected LifterStateLocked after hold window, got %s", dec.State)
	}
	if dec.LockedLifterID == 0 || dec.LockedTrack == nil {
		t.Fatalf("expected non-zero LockedLifterID and non-nil LockedTrack, got id=%d track=%v", dec.LockedLifterID, dec.LockedTrack)
	}
	if math.Abs(dec.LockedTrack.TorsoCX-320) > 10 {
		t.Fatalf("expected locked lifter near x=320, got TorsoCX=%.1f (sourceID=%d)", dec.LockedTrack.TorsoCX, dec.LockedTrack.SourcePersonID)
	}
	if !dec.NearPlateROI.Valid {
		t.Fatalf("expected valid NearPlateROI when locked")
	}

	// Verify plate association: primary's own near-side plate is accepted; bystander's larger
	// center-extending plate and far plate are strictly rejected.
	squatOffset := 12.0 * math.Sin(10.0*0.45)
	primaryPlate := makePlate(245, 196+squatOffset, 28)
	bystanderNearCenterPlate := makePlate(360, 174-squatOffset*0.5, 56)
	bystanderFarPlate := makePlate(610, 174-squatOffset*0.5, 56)

	scorePrimary, okPrimary := dec.PlateAssociationScore(primaryPlate)
	if !okPrimary || scorePrimary < 0.55 {
		t.Fatalf("expected primary plate allowed with high score, got ok=%v score=%.3f", okPrimary, scorePrimary)
	}
	scorePrimarySel, okPrimarySel := sel.AssociatePlate(primaryPlate)
	if !okPrimarySel || math.Abs(scorePrimarySel-scorePrimary) > 1e-9 {
		t.Fatalf("AssociatePlate mismatch: got (%v, %.3f) want (%v, %.3f)", okPrimarySel, scorePrimarySel, okPrimary, scorePrimary)
	}

	scoreBystanderCenter, okBystanderCenter := dec.PlateAssociationScore(bystanderNearCenterPlate)
	if okBystanderCenter || scoreBystanderCenter != 0 {
		t.Fatalf("expected bystander's larger center-extending plate rejected, got ok=%v score=%.3f", okBystanderCenter, scoreBystanderCenter)
	}

	scoreBystanderFar, okBystanderFar := dec.PlateAssociationScore(bystanderFarPlate)
	if okBystanderFar || scoreBystanderFar != 0 {
		t.Fatalf("expected bystander's far plate rejected, got ok=%v score=%.3f", okBystanderFar, scoreBystanderFar)
	}

	// Even when the closer bystander's oversized plate sits at nearly the same Y as the primary's bar
	// and extends toward the center, perspective scale and bystander affinity must still reject it.
	bystanderSameYPlate := makePlate(380, 196+squatOffset, 58)
	if score, ok := dec.PlateAssociationScore(bystanderSameYPlate); ok || score != 0 {
		t.Fatalf("expected oversized bystander plate at same bar Y rejected, got ok=%v score=%.3f", ok, score)
	}
}

// TestLifterSelectorAmbiguousCenterOrOcclusion verifies Scenario 2:
// when two lifters have nearly equal distance to the active ROI center (< CenterAmbiguityMargin)
// or their torso boxes severely overlap (occlusion / unclear identity), the selector returns
// LifterStateAmbiguous and holds commitment without locking.
func TestLifterSelectorAmbiguousCenterOrOcclusion(t *testing.T) {
	t.Run("similar_center_distance_holds_ambiguous", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.CenterSelectWindowNS = int64(300 * time.Millisecond)
		cfg.CenterAmbiguityMargin = 0.08
		sel := NewLifterSelector(cfg)
		roi := fullFrameROI()

		// Lifter A at x=250 (70px from center), Lifter B at x=395 (75px from center).
		// Normalized distance difference is 5 / 400 = 0.0125 < 0.08 -> must stay ambiguous.
		for i := 0; i < 12; i++ {
			ts := int64(i) * int64(50*time.Millisecond)
			lifterA := makeLifter(1, 250, 240, 1.0)
			lifterB := makeLifter(2, 395, 240, 1.0)
			plateA := makePlate(190, 196, 28)
			plateB := makePlate(455, 196, 28)

			dec := sel.Update([]PersonCandidate{lifterA, lifterB}, []RawCandidate{plateA, plateB}, roi, ts)
			if dec.State != LifterStateAmbiguous {
				t.Fatalf("frame %d: expected LifterStateAmbiguous for symmetric center lifters, got %s", i, dec.State)
			}
			if dec.LockedLifterID != 0 {
				t.Fatalf("frame %d: expected LockedLifterID=0 while ambiguous, got %d", i, dec.LockedLifterID)
			}
		}

		// Once Lifter B steps away to x=520, Lifter A becomes clearly centered and locks after window.
		var dec LifterDecision
		for i := 12; i <= 22; i++ {
			ts := int64(i) * int64(50*time.Millisecond)
			lifterA := makeLifter(1, 315, 240, 1.0)
			lifterB := makeLifter(2, 520, 240, 1.0)
			plateA := makePlate(255, 196, 28)
			plateB := makePlate(575, 196, 28)
			dec = sel.Update([]PersonCandidate{lifterA, lifterB}, []RawCandidate{plateA, plateB}, roi, ts)
		}
		if dec.State != LifterStateLocked || dec.LockedTrack == nil || math.Abs(dec.LockedTrack.TorsoCX-315) > 10 {
			t.Fatalf("expected lock onto unambiguous lifter A after separation, got state=%s track=%+v", dec.State, dec.LockedTrack)
		}
	})

	t.Run("severe_torso_overlap_holds_ambiguous", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.CenterSelectWindowNS = int64(200 * time.Millisecond)
		sel := NewLifterSelector(cfg)
		roi := fullFrameROI()

		// Two people severely overlapping right at center (x=318 and x=330).
		for i := 0; i < 10; i++ {
			ts := int64(i) * int64(50*time.Millisecond)
			p1 := makeLifter(1, 318, 240, 1.0)
			p2 := makeStandingBystander(2, 330, 242, 1.15)
			plate1 := makePlate(250, 196, 28)

			dec := sel.Update([]PersonCandidate{p1, p2}, []RawCandidate{plate1}, roi, ts)
			if dec.State != LifterStateAmbiguous {
				t.Fatalf("frame %d: expected LifterStateAmbiguous during torso overlap, got %s", i, dec.State)
			}
			if dec.LockedLifterID != 0 {
				t.Fatalf("frame %d: expected LockedLifterID=0 during pre-lock occlusion, got %d", i, dec.LockedLifterID)
			}
		}
	})
}

// TestLifterSelectorLockedNeverSwitchesWhenBystanderCrossesCenter verifies Scenario 3:
// once locked onto the primary lifter, a bystander walking through the active ROI center
// (even closer to center or carrying a larger foreground barbell) must never trigger a switch;
// brief occlusion reports LifterStateAmbiguous and restores the original LockedLifterID once clear.
func TestLifterSelectorLockedNeverSwitchesWhenBystanderCrossesCenter(t *testing.T) {
	t.Run("bystander_crosses_center_without_occlusion_stays_locked", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.CenterSelectWindowNS = int64(300 * time.Millisecond)
		sel := NewLifterSelector(cfg)
		roi := fullFrameROI()

		const stepNS = int64(50 * time.Millisecond)
		var lockedID int

		// Phase 1: Lock onto primary lifter positioned slightly left of center at x=245.
		for i := 0; i <= 8; i++ {
			ts := int64(i) * stepNS
			primary := makeLifter(10, 245, 240, 1.0)
			plate := makePlate(180, 196, 28)
			dec := sel.Update([]PersonCandidate{primary}, []RawCandidate{plate}, roi, ts)
			if dec.State == LifterStateLocked {
				lockedID = dec.LockedLifterID
			}
		}
		if lockedID == 0 {
			t.Fatalf("expected primary lifter to lock before bystander arrives")
		}

		// Phase 2: Closer/larger bystander enters and stands/lifts right at exact ROI center x=340 -> 325 -> 360
		// without overlapping primary's torso at x=245.
		bystanderXs := []float64{460, 410, 360, 345, 345, 345, 390, 440}
		for k, bx := range bystanderXs {
			ts := int64(9+k) * stepNS
			primary := makeLifter(10, 245, 240, 1.0)
			bystander := makeLifter(20, bx, 245, 1.55)
			primaryPlate := makePlate(180, 196, 28)
			bystanderPlate := makePlate(bx+95, 180, 52)

			dec := sel.Update(
				[]PersonCandidate{primary, bystander},
				[]RawCandidate{primaryPlate, bystanderPlate},
				roi,
				ts,
			)
			if dec.State != LifterStateLocked {
				t.Fatalf("step %d (bx=%.0f): expected continuous LifterStateLocked, got %s", k, bx, dec.State)
			}
			if dec.LockedLifterID != lockedID {
				t.Fatalf("step %d (bx=%.0f): switched lifter from %d to %d", k, bx, lockedID, dec.LockedLifterID)
			}
			if dec.LockedTrack == nil || math.Abs(dec.LockedTrack.TorsoCX-245) > 10 {
				t.Fatalf("step %d: locked track drifted off primary lifter: %+v", k, dec.LockedTrack)
			}
			if _, ok := dec.PlateAssociationScore(primaryPlate); !ok {
				t.Fatalf("step %d: expected primary plate to remain accepted", k)
			}
			if _, ok := dec.PlateAssociationScore(bystanderPlate); ok {
				t.Fatalf("step %d: expected bystander plate to remain rejected", k)
			}
		}
	})

	t.Run("brief_occlusion_returns_ambiguous_then_recovers_same_lifter", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.CenterSelectWindowNS = int64(250 * time.Millisecond)
		cfg.LifterAbsentTimeoutNS = int64(800 * time.Millisecond)
		sel := NewLifterSelector(cfg)
		roi := fullFrameROI()

		const stepNS = int64(50 * time.Millisecond)
		var lockedID int

		// Lock primary lifter at x=320.
		for i := 0; i <= 7; i++ {
			ts := int64(i) * stepNS
			primary := makeLifter(10, 320, 240, 1.0)
			plate := makePlate(250, 196, 28)
			dec := sel.Update([]PersonCandidate{primary}, []RawCandidate{plate}, roi, ts)
			if dec.State == LifterStateLocked {
				lockedID = dec.LockedLifterID
			}
		}
		if lockedID == 0 {
			t.Fatalf("expected primary lifter to lock")
		}

		// Bystander walks right in front of primary lifter at x=315..328 for 200ms (4 frames),
		// causing severe overlap / temporary occlusion.
		for k := 0; k < 4; k++ {
			ts := int64(8+k) * stepNS
			primary := makeLifter(10, 320, 240, 1.0)
			walker := makeStandingBystander(99, 312+float64(k)*6, 245, 1.45)
			plate := makePlate(250, 196, 28)

			dec := sel.Update([]PersonCandidate{primary, walker}, []RawCandidate{plate}, roi, ts)
			if dec.State != LifterStateAmbiguous {
				t.Fatalf("occlusion frame %d: expected LifterStateAmbiguous, got %s", k, dec.State)
			}
			if dec.LockedLifterID != lockedID {
				t.Fatalf("occlusion frame %d: LockedLifterID changed from %d to %d", k, lockedID, dec.LockedLifterID)
			}
			if _, ok := dec.PlateAssociationScore(plate); ok {
				t.Fatalf("occlusion frame %d: plate association must pause during ambiguity", k)
			}
		}

		// Bystander moves away to x=510; primary lifter immediately recovers original LockedLifterID.
		tsRecover := int64(12) * stepNS
		primary := makeLifter(10, 320, 240, 1.0)
		walker := makeStandingBystander(99, 510, 245, 1.45)
		plate := makePlate(250, 196, 28)
		dec := sel.Update([]PersonCandidate{primary, walker}, []RawCandidate{plate}, roi, tsRecover)
		if dec.State != LifterStateLocked {
			t.Fatalf("recovery frame: expected LifterStateLocked, got %s", dec.State)
		}
		if dec.LockedLifterID != lockedID {
			t.Fatalf("recovery frame: expected original LockedLifterID=%d, got %d", lockedID, dec.LockedLifterID)
		}
		if _, ok := dec.PlateAssociationScore(plate); !ok {
			t.Fatalf("recovery frame: expected primary plate accepted again")
		}
	})
}

// TestLifterSelectorDepartedPausesWithoutSwitchingToBystander verifies Scenario 4:
// when the locked lifter leaves the frame for longer than LifterAbsentTimeoutNS,
// the selector enters LifterStateDeparted to pause rep counting and never auto-switches
// to a bystander even if the bystander moves to the frame center and lifts.
func TestLifterSelectorDepartedPausesWithoutSwitchingToBystander(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(300 * time.Millisecond)
	cfg.LifterAbsentTimeoutNS = int64(800 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	const stepNS = int64(100 * time.Millisecond)
	var lockedID int

	// Lock onto primary lifter at x=320 while bystander lifts at x=500.
	for i := 0; i <= 4; i++ {
		ts := int64(i) * stepNS
		primary := makeLifter(1, 320, 240, 1.0)
		bystander := makeLifter(2, 500, 240, 1.0)
		plateA := makePlate(250, 196, 28)
		plateB := makePlate(565, 196, 28)
		dec := sel.Update([]PersonCandidate{primary, bystander}, []RawCandidate{plateA, plateB}, roi, ts)
		if dec.State == LifterStateLocked {
			lockedID = dec.LockedLifterID
		}
	}
	if lockedID == 0 {
		t.Fatalf("expected primary lifter to lock")
	}

	// Primary lifter leaves at t=500ms; bystander walks right into center (x=320) and lifts.
	// Note: last seen timestamp of primary is t=400ms.
	for i := 5; i <= 16; i++ {
		ts := int64(i) * stepNS
		absentNS := ts - int64(4)*stepNS

		// Bystander moves smoothly from x=500 to x=320 and lifts there.
		bx := math.Max(320, 500-float64(i-5)*35)
		bystander := makeLifter(2, bx, 240, 1.0)
		bystanderPlate := makePlate(bx-65, 196, 28)

		dec := sel.Update([]PersonCandidate{bystander}, []RawCandidate{bystanderPlate}, roi, ts)

		if absentNS < cfg.LifterAbsentTimeoutNS {
			if dec.State != LifterStateAmbiguous {
				t.Fatalf("t=%dms (absent=%dms): expected LifterStateAmbiguous before timeout, got %s", ts/1e6, absentNS/1e6, dec.State)
			}
		} else {
			if dec.State != LifterStateDeparted {
				t.Fatalf("t=%dms (absent=%dms): expected LifterStateDeparted after timeout, got %s", ts/1e6, absentNS/1e6, dec.State)
			}
			if dec.LockedTrack != nil {
				t.Fatalf("t=%dms: expected nil LockedTrack when departed", ts/1e6)
			}
		}

		// Must NEVER auto-switch LockedLifterID to bystander or accept bystander's plate.
		if dec.LockedLifterID != lockedID {
			t.Fatalf("t=%dms: LockedLifterID switched from %d to %d", ts/1e6, lockedID, dec.LockedLifterID)
		}
		if _, ok := dec.PlateAssociationScore(bystanderPlate); ok {
			t.Fatalf("t=%dms: bystander plate must not be associated after primary departs", ts/1e6)
		}
	}

	// Repeat with stateless detections (ID == 0 for every PersonCandidate) to verify
	// purely geometric + scale tracking never lets the bystander steal the departed track.
	selStateless := NewLifterSelector(cfg)
	var statelessLockedID int
	for i := 0; i <= 4; i++ {
		ts := int64(i) * stepNS
		dec := selStateless.Update(
			[]PersonCandidate{makeLifter(0, 320, 240, 1.0), makeLifter(0, 500, 240, 1.0)},
			[]RawCandidate{makePlate(250, 196, 28), makePlate(565, 196, 28)},
			roi,
			ts,
		)
		if dec.State == LifterStateLocked {
			statelessLockedID = dec.LockedLifterID
		}
	}
	if statelessLockedID == 0 {
		t.Fatalf("stateless detector failed to lock primary lifter")
	}
	var lastDec LifterDecision
	for i := 5; i <= 14; i++ {
		ts := int64(i) * stepNS
		bx := math.Max(320, 500-float64(i-5)*35)
		lastDec = selStateless.Update(
			[]PersonCandidate{makeLifter(0, bx, 240, 1.0)},
			[]RawCandidate{makePlate(bx-65, 196, 28)},
			roi,
			ts,
		)
	}
	if lastDec.State != LifterStateDeparted || lastDec.LockedLifterID != statelessLockedID {
		t.Fatalf("stateless departed check failed: got state=%s lockedID=%d want departed/%d",
			lastDec.State, lastDec.LockedLifterID, statelessLockedID)
	}
}

// TestLifterSelectorResetForNewSetReselectsCenteredLifter verifies Scenario 5:
// calling ResetForNewSet clears the departed/locked lifter state so the next set
// cleanly selects and locks onto the new centered lifter.
func TestLifterSelectorResetForNewSetReselectsCenteredLifter(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(300 * time.Millisecond)
	cfg.LifterAbsentTimeoutNS = int64(600 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	const stepNS = int64(100 * time.Millisecond)

	// Set 1: Lock Lifter 1 and let Lifter 1 depart.
	var set1LockedID int
	for i := 0; i <= 4; i++ {
		ts := int64(i) * stepNS
		dec := sel.Update(
			[]PersonCandidate{makeLifter(1, 320, 240, 1.0)},
			[]RawCandidate{makePlate(250, 196, 28)},
			roi,
			ts,
		)
		if dec.State == LifterStateLocked {
			set1LockedID = dec.LockedLifterID
		}
	}
	if set1LockedID == 0 {
		t.Fatalf("set 1 failed to lock lifter 1")
	}

	// Empty frame past absent timeout -> LifterStateDeparted.
	dec := sel.Update(nil, nil, roi, int64(12)*stepNS)
	if dec.State != LifterStateDeparted {
		t.Fatalf("expected LifterStateDeparted at end of set 1, got %s", dec.State)
	}

	// Start Set 2: ResetForNewSet must allow selecting Lifter 2 at center.
	sel.ResetForNewSet()

	var set2Dec LifterDecision
	for i := 0; i <= 4; i++ {
		ts := int64(20+i) * stepNS
		lifter2 := makeLifter(2, 325, 242, 1.15)
		plate2 := makePlate(250, 192, 32)
		set2Dec = sel.Update([]PersonCandidate{lifter2}, []RawCandidate{plate2}, roi, ts)
		if i == 0 && set2Dec.State != LifterStateSearching {
			t.Fatalf("set 2 first frame: expected LifterStateSearching after ResetForNewSet, got %s", set2Dec.State)
		}
	}

	if set2Dec.State != LifterStateLocked {
		t.Fatalf("set 2: expected LifterStateLocked on new lifter, got %s", set2Dec.State)
	}
	if set2Dec.LockedLifterID == 0 || set2Dec.LockedLifterID == set1LockedID {
		t.Fatalf("set 2: expected new TrackID distinct from set 1 (%d), got %d", set1LockedID, set2Dec.LockedLifterID)
	}
	if set2Dec.LockedTrack == nil || set2Dec.LockedTrack.SourcePersonID != 2 {
		t.Fatalf("set 2: expected LockedTrack for source lifter 2, got %+v", set2Dec.LockedTrack)
	}
	if score, ok := set2Dec.PlateAssociationScore(makePlate(250, 192, 32)); !ok || score < 0.55 {
		t.Fatalf("set 2: expected new lifter plate accepted, got ok=%v score=%.3f", ok, score)
	}
}

// TestLifterSelectorLetterboxedActiveROICenterBias verifies Scenario 6:
// in a letterboxed 640x480 replay with asymmetric black borders, lifter selection
// uses the de-letterboxed ActiveROI center rather than the raw 640x480 center (320, 240).
func TestLifterSelectorLetterboxedActiveROICenterBias(t *testing.T) {
	t.Run("left_black_bar_shifts_active_center_right", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.CenterSelectWindowNS = int64(300 * time.Millisecond)
		sel := NewLifterSelector(cfg)

		// Left pillarbox [0, 160) is black; active video is [160, 640) x [0, 480) with CenterX=400.
		roi := ActiveROI{
			X0:      160,
			Y0:      0,
			X1:      640,
			Y1:      480,
			CenterX: 400,
			CenterY: 240,
			Valid:   true,
		}

		// Lifter A sits at raw 640x480 center (x=320), which is 80px off ActiveROI center.
		// Lifter B sits at x=404, only 4px from ActiveROI center (400).
		var dec LifterDecision
		for i := 0; i <= 5; i++ {
			ts := int64(i) * int64(100*time.Millisecond)
			lifterAtRawCenter := makeLifter(1, 320, 240, 0.95)
			lifterAtActiveCenter := makeLifter(2, 404, 240, 0.95)
			plateA := makePlate(260, 198, 26)
			plateB := makePlate(465, 198, 26)

			dec = sel.Update(
				[]PersonCandidate{lifterAtRawCenter, lifterAtActiveCenter},
				[]RawCandidate{plateA, plateB},
				roi,
				ts,
			)
		}

		if dec.State != LifterStateLocked || dec.LockedTrack == nil {
			t.Fatalf("expected locked lifter in letterboxed ROI, got state=%s track=%v", dec.State, dec.LockedTrack)
		}
		if dec.LockedTrack.SourcePersonID != 2 || math.Abs(dec.LockedTrack.TorsoCX-404) > 10 {
			t.Fatalf("expected lifter at ActiveROI center (x=404, id=2), got sourceID=%d TorsoCX=%.1f",
				dec.LockedTrack.SourcePersonID, dec.LockedTrack.TorsoCX)
		}
		if dec.LockedTrack.CenterDistNorm >= 0.05 {
			t.Fatalf("expected small CenterDistNorm near ActiveROI center, got %.4f", dec.LockedTrack.CenterDistNorm)
		}
	})

	t.Run("top_black_bar_shifts_active_center_down", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.CenterSelectWindowNS = int64(200 * time.Millisecond)
		sel := NewLifterSelector(cfg)

		// Top letterbox [0, 120) is black; active video is [0, 640) x [120, 480) with CenterY=300.
		roi := ActiveROI{
			X0:      0,
			Y0:      120,
			X1:      640,
			Y1:      480,
			CenterX: 320,
			CenterY: 300,
			Valid:   true,
		}

		// Lifter A sits at (220, 240) — closer to raw (320, 240) vertically.
		// Lifter B sits at (320, 305) — right at de-letterboxed ActiveROI center (320, 300).
		var dec LifterDecision
		for i := 0; i <= 4; i++ {
			ts := int64(i) * int64(100*time.Millisecond)
			lifterA := makeLifter(1, 220, 240, 0.9)
			lifterB := makeLifter(2, 320, 305, 0.9)
			plateA := makePlate(165, 200, 25)
			plateB := makePlate(380, 265, 25)

			dec = sel.Update(
				[]PersonCandidate{lifterA, lifterB},
				[]RawCandidate{plateA, plateB},
				roi,
				ts,
			)
		}

		if dec.State != LifterStateLocked || dec.LockedTrack == nil || dec.LockedTrack.SourcePersonID != 2 {
			t.Fatalf("expected lifter at top-letterboxed ActiveROI center (id=2), got state=%s track=%+v", dec.State, dec.LockedTrack)
		}
	})
}

// TestLifterSelectorExcludesPasserbyAndChattingBystander verifies that non-lifting
// people (standing/chatting or walking across center without a barbell) are ignored
// during set-start selection in favor of an actual lifter.
func TestLifterSelectorExcludesPasserbyAndChattingBystander(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(300 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	var dec LifterDecision
	for i := 0; i <= 8; i++ {
		ts := int64(i) * int64(50*time.Millisecond)
		// Standing chatting person right at ROI center (x=320) with no barbell.
		chatter := makeStandingBystander(1, 320, 240, 1.0)
		// Walking passerby moving fast horizontally across background.
		walker := makeStandingBystander(2, 120+float64(i)*14, 245, 0.95)
		// Actual lifter slightly off-center at x=455 holding a barbell with a plate.
		lifter := makeLifter(3, 455, 240, 1.0)
		plate := makePlate(520, 196, 28)

		dec = sel.Update(
			[]PersonCandidate{chatter, walker, lifter},
			[]RawCandidate{plate},
			roi,
			ts,
		)
	}

	if dec.State != LifterStateLocked || dec.LockedTrack == nil {
		t.Fatalf("expected active lifter to lock despite non-lifting bystanders at center, got state=%s", dec.State)
	}
	if dec.LockedTrack.SourcePersonID != 3 {
		t.Fatalf("expected actual lifter (id=3) to be selected, got sourceID=%d (TorsoCX=%.1f)",
			dec.LockedTrack.SourcePersonID, dec.LockedTrack.TorsoCX)
	}
}

// TestLifterSelectorSteadyStateZeroAlloc verifies that steady-state per-frame Update
// and PlateAssociationScore reuse pre-allocated buffers without heap allocations.
func TestLifterSelectorSteadyStateZeroAlloc(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(100 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	people := []PersonCandidate{
		makeLifter(1, 320, 240, 1.0),
		makeLifter(2, 500, 245, 1.4),
	}
	plates := []RawCandidate{
		makePlate(250, 196, 28),
		makePlate(395, 180, 48),
	}

	// Warm up until locked.
	var ts int64
	for i := 0; i < 6; i++ {
		ts += int64(50 * time.Millisecond)
		sel.Update(people, plates, roi, ts)
	}

	allocs := testing.AllocsPerRun(50, func() {
		ts += int64(33 * time.Millisecond)
		dec := sel.Update(people, plates, roi, ts)
		_, _ = dec.PlateAssociationScore(plates[0])
		_, _ = dec.PlateAssociationScore(plates[1])
	})
	if allocs != 0 {
		t.Fatalf("expected 0 heap allocs/op in steady-state Update + PlateAssociationScore, got %.2f", allocs)
	}
}

// TestLifterSelectorSideSquatWristOcclusionAndBriefPoseFlicker verifies that:
// (1) side-profile squat wrist keypoints dropping toward the hip do not reject a plate at shoulder height;
// (2) isolated 1-2 frame (<80ms) pose-detector dropouts without bystander overlap stay locked;
// (3) low-confidence (<0.45) phantom detections cannot spawn competing tracks next to a locked lifter.
func TestLifterSelectorSideSquatWristOcclusionAndBriefPoseFlicker(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(200 * time.Millisecond)
	cfg.LifterAbsentTimeoutNS = int64(800 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	const stepNS = int64(25 * time.Millisecond) // 40 FPS
	var ts int64
	var lockedID int
	plate := makePlate(270, 232, 37)

	// Lock onto primary lifter at x=300.
	for i := 0; i <= 10; i++ {
		ts = int64(i) * stepNS
		primary := makeLifter(1, 300, 270, 1.0)
		dec := sel.Update([]PersonCandidate{primary}, []RawCandidate{plate}, roi, ts)
		if dec.State == LifterStateLocked {
			lockedID = dec.LockedLifterID
		}
	}
	if lockedID == 0 {
		t.Fatalf("expected primary lifter to lock")
	}

	// (1) Deep squat where occluded wrists drop to hip level (y=308) while shoulders sit at y=243 and plate at y=232.
	ts += stepNS
	squatLifter := PersonCandidate{
		ID:            1,
		Box:           model.DetectionBox{Label: "person", X1: 252, Y1: 196, X2: 342, Y2: 386, Confidence: 0.85},
		LeftShoulder:  model.Keypoint{ID: 5, X: 318, Y: 246, Confidence: 0.85},
		RightShoulder: model.Keypoint{ID: 6, X: 295, Y: 240, Confidence: 0.85},
		LeftWrist:     model.Keypoint{ID: 9, X: 318, Y: 308, Confidence: 0.85},
		RightWrist:    model.Keypoint{ID: 10, X: 307, Y: 291, Confidence: 0.85},
		Pose: &model.PoseResult{
			Topology: model.PoseTopologyCOCO17,
			Keypoints: []model.Keypoint{
				{ID: 5, X: 318, Y: 246, Confidence: 0.85},
				{ID: 6, X: 295, Y: 240, Confidence: 0.85},
				{ID: 9, X: 318, Y: 308, Confidence: 0.85},
				{ID: 10, X: 307, Y: 291, Confidence: 0.85},
				{ID: 11, X: 284, Y: 302, Confidence: 0.85},
				{ID: 12, X: 273, Y: 302, Confidence: 0.85},
			},
		},
	}
	dec := sel.Update([]PersonCandidate{squatLifter}, []RawCandidate{plate}, roi, ts)
	if dec.State != LifterStateLocked {
		t.Fatalf("expected LifterStateLocked during crouched squat, got %s", dec.State)
	}
	if _, ok := dec.PlateAssociationScore(plate); !ok {
		t.Fatalf("expected shoulder-height plate to remain allowed despite hip-level occluded wrists")
	}

	// (2) Low-confidence (<0.45) overlapping ghost box next to locked lifter must not trigger LifterStateAmbiguous.
	ts += stepNS
	ghost := PersonCandidate{
		ID:  99,
		Box: model.DetectionBox{Label: "person", X1: 280, Y1: 205, X2: 390, Y2: 380, Confidence: 0.30},
	}
	dec = sel.Update([]PersonCandidate{squatLifter, ghost}, []RawCandidate{plate}, roi, ts)
	if dec.State != LifterStateLocked {
		t.Fatalf("low-confidence ghost box must not force LifterStateAmbiguous, got %s", dec.State)
	}

	// (3) Isolated 1-2 frame (<80ms) pose detector dropout without bystander overlap preserves lock;
	// sustained absence (>=80ms) still enters LifterStateAmbiguous.
	ts += stepNS
	dec = sel.Update(nil, []RawCandidate{plate}, roi, ts)
	if dec.State != LifterStateLocked || dec.LockedLifterID != lockedID {
		t.Fatalf("single 25ms pose flicker should hold LifterStateLocked, got state=%s id=%d", dec.State, dec.LockedLifterID)
	}
	ts += 4 * stepNS // 125ms total absent
	dec = sel.Update(nil, []RawCandidate{plate}, roi, ts)
	if dec.State != LifterStateAmbiguous {
		t.Fatalf("sustained 125ms absence must enter LifterStateAmbiguous, got %s", dec.State)
	}
}

// TestLifterSelectorSupineBenchAndBackgroundJudge verifies that:
// (1) a horizontal/supine bench-press lifter (boxW >= 0.85*boxH and horizontal shoulder-hip axis)
// produces a valid upward barY anchor above the chest/shoulders without torso scale collapse;
// (2) a smaller distant stationary spectator/judge whose bounding box overlaps the supine lifter's
// wide bench box while torsos remain separated is not falsely treated as severe occlusion or promoted
// to IsLifting;
// (3) genuine torso-on-torso overlap over the supine lifter still triggers LifterStateAmbiguous.
func TestLifterSelectorSupineBenchAndBackgroundJudge(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(250 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	makeSupineBenchLifter := func(id int, wristY float64) PersonCandidate {
		// Wide horizontal box: width=280, height=150 (boxW/boxH = 1.87 >= 0.85), area=42000.
		ls := model.Keypoint{ID: vision.KPLeftShoulder, X: 250, Y: 290, Confidence: 0.94}
		rs := model.Keypoint{ID: vision.KPRightShoulder, X: 262, Y: 294, Confidence: 0.94}
		lh := model.Keypoint{ID: vision.KPLeftHip, X: 358, Y: 302, Confidence: 0.92}
		rh := model.Keypoint{ID: vision.KPRightHip, X: 366, Y: 306, Confidence: 0.92}
		lw := model.Keypoint{ID: vision.KPLeftWrist, X: 252, Y: wristY, Confidence: 0.92}
		rw := model.Keypoint{ID: vision.KPRightWrist, X: 266, Y: wristY + 2, Confidence: 0.92}
		return PersonCandidate{
			ID:            id,
			Score:         0.95,
			Box:           model.DetectionBox{Label: "person", X1: 180, Y1: 240, X2: 460, Y2: 390, Confidence: 0.95},
			LeftShoulder:  ls,
			RightShoulder: rs,
			LeftWrist:     lw,
			RightWrist:    rw,
			Pose: &model.PoseResult{
				Topology:  model.PoseTopologyCOCO17,
				Keypoints: []model.Keypoint{ls, rs, lw, rw, lh, rh},
				Score:     0.95,
			},
		}
	}

	// Distant seated background judge positioned behind the bench legs:
	// box [380..455, 245..375] (area=9750, 100% inside bench lifter's full box)
	// while judge torso center (418, 295) stays well clear of lifter torso center (309, 298).
	judgeLS := model.Keypoint{ID: vision.KPLeftShoulder, X: 404, Y: 274, Confidence: 0.90}
	judgeRS := model.Keypoint{ID: vision.KPRightShoulder, X: 432, Y: 274, Confidence: 0.90}
	judgeLH := model.Keypoint{ID: vision.KPLeftHip, X: 406, Y: 318, Confidence: 0.88}
	judgeRH := model.Keypoint{ID: vision.KPRightHip, X: 430, Y: 318, Confidence: 0.88}
	judgeLW := model.Keypoint{ID: vision.KPLeftWrist, X: 402, Y: 326, Confidence: 0.86}
	judgeRW := model.Keypoint{ID: vision.KPRightWrist, X: 434, Y: 332, Confidence: 0.86}
	judge := PersonCandidate{
		ID:            202,
		Score:         0.90,
		Box:           model.DetectionBox{Label: "person", X1: 380, Y1: 245, X2: 455, Y2: 375, Confidence: 0.90},
		LeftShoulder:  judgeLS,
		RightShoulder: judgeRS,
		LeftWrist:     judgeLW,
		RightWrist:    judgeRW,
		Pose: &model.PoseResult{
			Topology:  model.PoseTopologyCOCO17,
			Keypoints: []model.Keypoint{judgeLS, judgeRS, judgeLW, judgeRW, judgeLH, judgeRH},
			Score:     0.90,
		},
	}

	const stepNS = int64(50 * time.Millisecond)
	var dec LifterDecision
	for i := 0; i <= 8; i++ {
		ts := int64(i) * stepNS
		wristY := 230.0 + 30.0*math.Sin(float64(i)*0.45)
		bencher := makeSupineBenchLifter(101, wristY)
		plate := makePlate(260, wristY-12.0, 42)
		dec = sel.Update([]PersonCandidate{bencher, judge}, []RawCandidate{plate}, roi, ts)
	}

	if dec.State != LifterStateLocked {
		t.Fatalf("expected supine bench lifter to lock without false occlusion from background judge, got %s", dec.State)
	}
	if dec.LockedTrack == nil || dec.LockedTrack.SourcePersonID != 101 {
		t.Fatalf("expected locked track to be supine bench lifter (id=101), got %+v", dec.LockedTrack)
	}

	const shoulderMidY = 292.0
	const benchBoxW = 280.0
	if dec.LockedTrack.TorsoHeight < 0.26*benchBoxW {
		t.Fatalf("supine torso height collapsed: got %.1f, want >= %.1f", dec.LockedTrack.TorsoHeight, 0.26*benchBoxW)
	}
	if dec.lockedAnchor.barY >= shoulderMidY {
		t.Fatalf("expected upward barY anchor above chest/shoulders (%.1f), got %.1f", shoulderMidY, dec.lockedAnchor.barY)
	}

	// Verify both pressed-high and chest-level bench plates are accepted by PlateAssociationScore.
	for _, plateY := range []float64{175, 220, 265} {
		score, ok := dec.PlateAssociationScore(makePlate(260, plateY, 42))
		if !ok || score <= 0.35 {
			t.Fatalf("expected bench plate at y=%.0f accepted, got ok=%v score=%.3f", plateY, ok, score)
		}
	}

	// Verify the distant seated background judge was not falsely promoted to IsLifting.
	for i := range sel.tracks {
		if sel.tracks[i].SourcePersonID == 202 && sel.tracks[i].IsLifting {
			t.Fatalf("stationary background judge must not be promoted to IsLifting (evidence=%.3f)", sel.tracks[i].LiftingEvidence)
		}
	}

	// Sanity check: genuine torso-on-torso overlap directly over the bencher's chest still flags ambiguity.
	tsOverlap := int64(9) * stepNS
	spotterOverChest := makeStandingBystander(303, 308, 295, 1.0)
	decOverlap := sel.Update(
		[]PersonCandidate{makeSupineBenchLifter(101, 240), spotterOverChest},
		[]RawCandidate{makePlate(260, 228, 42)},
		roi,
		tsOverlap,
	)
	if decOverlap.State != LifterStateAmbiguous {
		t.Fatalf("expected LifterStateAmbiguous when spotter torso genuinely overlaps supine lifter torso, got %s", decOverlap.State)
	}
}

// TestLifterSelectorHasOtherPersonNearLockedAndBacklightResume verifies that:
// (1) HasOtherPersonNearLocked ignores low-confidence (<0.45) ghosts and same-column squatting
// lifter boxes, while detecting genuine intruding bystanders;
// (2) TryResumeFromBacklightDropout resumes only the original locked lifter when it reappears
// cleanly at its torso column/scale, and never switches to or resumes on a bystander.
func TestLifterSelectorHasOtherPersonNearLockedAndBacklightResume(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(200 * time.Millisecond)
	cfg.LifterAbsentTimeoutNS = int64(500 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	const stepNS = int64(50 * time.Millisecond)
	var ts int64
	var origLockedID int

	// Phase 1: Lock onto primary lifter standing at (320, 240, scale=1.0).
	for i := 0; i <= 6; i++ {
		ts = int64(i) * stepNS
		dec := sel.Update(
			[]PersonCandidate{makeLifter(10, 320, 240, 1.0)},
			[]RawCandidate{makePlate(250, 196, 28)},
			roi,
			ts,
		)
		if dec.State == LifterStateLocked {
			origLockedID = dec.LockedLifterID
		}
	}
	if origLockedID == 0 {
		t.Fatalf("failed to lock primary lifter")
	}

	// (1a) Low-confidence (<0.45) ghost right next to locked lifter must be ignored.
	ghost := makeStandingBystander(91, 355, 245, 1.0)
	ghost.Box.Confidence = 0.35
	if sel.HasOtherPersonNearLocked([]PersonCandidate{ghost}) {
		t.Fatalf("HasOtherPersonNearLocked must ignore low-confidence (<0.45) ghost detections")
	}

	// (1b) Same-column squatting lifter box (same X column, dropped Y and shorter crouched height)
	// must be treated as the locked lifter itself, not an intruding bystander.
	crouchedSameCol := PersonCandidate{
		ID:            10,
		Score:         0.88,
		Box:           model.DetectionBox{Label: "person", X1: 278, Y1: 235, X2: 362, Y2: 410, Confidence: 0.88},
		LeftShoulder:  model.Keypoint{ID: vision.KPLeftShoulder, X: 296, Y: 280, Confidence: 0.88},
		RightShoulder: model.Keypoint{ID: vision.KPRightShoulder, X: 344, Y: 280, Confidence: 0.88},
		LeftWrist:     model.Keypoint{ID: vision.KPLeftWrist, X: 284, Y: 272, Confidence: 0.85},
		RightWrist:    model.Keypoint{ID: vision.KPRightWrist, X: 356, Y: 272, Confidence: 0.85},
		Pose: &model.PoseResult{
			Topology: model.PoseTopologyCOCO17,
			Keypoints: []model.Keypoint{
				{ID: vision.KPLeftShoulder, X: 296, Y: 280, Confidence: 0.88},
				{ID: vision.KPRightShoulder, X: 344, Y: 280, Confidence: 0.88},
				{ID: vision.KPLeftHip, X: 300, Y: 342, Confidence: 0.85},
				{ID: vision.KPRightHip, X: 340, Y: 342, Confidence: 0.85},
			},
		},
	}
	if sel.HasOtherPersonNearLocked([]PersonCandidate{crouchedSameCol}) {
		t.Fatalf("HasOtherPersonNearLocked must ignore same-column squatting lifter box")
	}

	// (1c) Distant unrelated bystander far from locked lifter returns false.
	distantBystander := makeStandingBystander(92, 560, 245, 1.0)
	if sel.HasOtherPersonNearLocked([]PersonCandidate{distantBystander}) {
		t.Fatalf("HasOtherPersonNearLocked must ignore distant bystander at x=560")
	}

	// (1d) Genuine intruding bystander entering the locked lifter's region returns true.
	intruder := makeStandingBystander(93, 390, 245, 1.15)
	if !sel.HasOtherPersonNearLocked([]PersonCandidate{intruder}) {
		t.Fatalf("HasOtherPersonNearLocked must detect genuine intruding bystander near locked torso")
	}

	// Phase 2: Simulate prolonged backlit pose-detector dropout past LifterAbsentTimeoutNS -> Departed.
	ts += cfg.LifterAbsentTimeoutNS + stepNS
	decDep := sel.Update(nil, []RawCandidate{makePlate(250, 230, 28)}, roi, ts)
	if decDep.State != LifterStateDeparted || decDep.LockedLifterID != origLockedID {
		t.Fatalf("expected LifterStateDeparted with id=%d, got state=%s id=%d",
			origLockedID, decDep.State, decDep.LockedLifterID)
	}

	// (2a) Bystander at shifted column or mismatched foreground scale must NOT trigger resume.
	ts += stepNS
	if sel.TryResumeFromBacklightDropout([]PersonCandidate{makeLifter(94, 430, 240, 1.0)}, roi, ts) {
		t.Fatalf("TryResumeFromBacklightDropout must not resume on horizontally shifted bystander")
	}
	if sel.TryResumeFromBacklightDropout([]PersonCandidate{makeLifter(95, 320, 240, 1.85)}, roi, ts) {
		t.Fatalf("TryResumeFromBacklightDropout must not resume on mismatched-scale foreground bystander")
	}

	// (2b) Low-confidence detection at original column must NOT trigger resume.
	lowConfOrig := makeLifter(10, 320, 250, 1.0)
	lowConfOrig.Box.Confidence = 0.35
	if sel.TryResumeFromBacklightDropout([]PersonCandidate{lowConfOrig}, roi, ts) {
		t.Fatalf("TryResumeFromBacklightDropout must reject low-confidence (<0.45) detection")
	}

	// (2c) Original lifter present together with an intruding bystander must NOT resume.
	if sel.TryResumeFromBacklightDropout([]PersonCandidate{makeLifter(10, 320, 255, 1.0), intruder}, roi, ts) {
		t.Fatalf("TryResumeFromBacklightDropout must refuse to resume while bystander intrudes near locked lifter")
	}
	if !sel.departed || sel.lockedLifterID != origLockedID {
		t.Fatalf("failed resume attempts must preserve departed=true and origLockedID=%d, got departed=%v id=%d",
			origLockedID, sel.departed, sel.lockedLifterID)
	}

	// (2d) Clean reappearance of original locked lifter (with only a distant bystander far away)
	// must resume with the exact same LockedLifterID.
	ts += stepNS
	reappearingOrig := makeLifter(10, 324, 260, 0.98)
	if !sel.TryResumeFromBacklightDropout([]PersonCandidate{reappearingOrig, distantBystander}, roi, ts) {
		t.Fatalf("expected TryResumeFromBacklightDropout to resume cleanly on original locked lifter")
	}
	if sel.departed || sel.state != LifterStateLocked || sel.lockedLifterID != origLockedID {
		t.Fatalf("unexpected selector state after resume: departed=%v state=%s id=%d (want id=%d)",
			sel.departed, sel.state, sel.lockedLifterID, origLockedID)
	}

	// Subsequent normal Update must remain locked on origLockedID.
	ts += stepNS
	decAfter := sel.Update([]PersonCandidate{reappearingOrig, distantBystander}, []RawCandidate{makePlate(254, 216, 28)}, roi, ts)
	if decAfter.State != LifterStateLocked || decAfter.LockedLifterID != origLockedID {
		t.Fatalf("expected continued LifterStateLocked on id=%d after resume, got state=%s id=%d",
			origLockedID, decAfter.State, decAfter.LockedLifterID)
	}
}

// TestLifterSelectorPlateAssociationHighBarHeadroomAndNonLiftingBystander verifies that:
// (1) a plate directly above the locked lifter's torso column (dxLocked <= 0.45) receives extended
// upward vertical headroom (up to 1.75 * barBandY) while off-column or downward offsets still obey
// the stricter 1.25 * barBandY bound;
// (2) a distant non-lifting foreground passerby cannot steal a plate sitting directly on the locked
// lifter's torso column even when its larger foreground box inflates reachX and barBandY.
func TestLifterSelectorPlateAssociationHighBarHeadroomAndNonLiftingBystander(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CenterSelectWindowNS = int64(200 * time.Millisecond)
	sel := NewLifterSelector(cfg)
	roi := fullFrameROI()

	const stepNS = int64(50 * time.Millisecond)
	var dec LifterDecision
	for i := 0; i <= 6; i++ {
		ts := int64(i) * stepNS
		primary := makeLifter(1, 300, 240, 1.0)
		plate := makePlate(295, 194, 30)
		dec = sel.Update([]PersonCandidate{primary}, []RawCandidate{plate}, roi, ts)
	}
	if dec.State != LifterStateLocked || !dec.lockedAnchor.valid {
		t.Fatalf("expected locked lifter, got state=%s", dec.State)
	}

	barY := dec.lockedAnchor.barY
	barBandY := dec.lockedAnchor.barBandY
	torsoCX := dec.lockedAnchor.torsoCX

	// (1) Upward headroom directly on torso column: dyLocked = 1.50 (between 1.25 and 1.75).
	highAboveTorso := makePlate(torsoCX+4, barY-1.50*barBandY, 30)
	if score, ok := dec.PlateAssociationScore(highAboveTorso); !ok || score <= 0 {
		t.Fatalf("expected high-bar/overhead plate directly above torso column (dy=1.50) allowed, got ok=%v score=%.3f", ok, score)
	}

	// Same upward dy=1.50 but far off torso column (dxLocked > 0.45) must be rejected.
	highOffColumn := makePlate(torsoCX+140, barY-1.50*barBandY, 30)
	if score, ok := dec.PlateAssociationScore(highOffColumn); ok || score != 0 {
		t.Fatalf("expected off-column high plate (dy=1.50) rejected, got ok=%v score=%.3f", ok, score)
	}

	// Symmetric downward offset (dy=1.50 below barY) on torso column must still be rejected.
	lowBelowTorso := makePlate(torsoCX+4, barY+1.50*barBandY, 30)
	if score, ok := dec.PlateAssociationScore(lowBelowTorso); ok || score != 0 {
		t.Fatalf("expected plate 1.50*barBandY below barY rejected, got ok=%v score=%.3f", ok, score)
	}

	// (2) Distant non-lifting foreground passerby must not steal a plate on the locked lifter's torso column.
	// Place a large non-lifting foreground bystander (scale=1.9) to the right at x=470 so its wide
	// foreground box inflates reachX and barBandY, while the locked lifter's plate sits directly on
	// the locked lifter's torso column (x=305) slightly high (dyLocked ~ 0.95).
	passerby := makeStandingBystander(2, 470, 240, 1.9)
	plateOnLockedCol := makePlate(305, barY-0.95*barBandY, 32)
	decWithPasserby := sel.Update(
		[]PersonCandidate{makeLifter(1, 300, 240, 1.0), passerby},
		[]RawCandidate{plateOnLockedCol},
		roi,
		int64(7)*stepNS,
	)
	if decWithPasserby.State != LifterStateLocked {
		t.Fatalf("expected lifter to stay locked with distant foreground passerby, got %s", decWithPasserby.State)
	}
	if decWithPasserby.bystanderCount != 1 || decWithPasserby.bystanders[0].isLifting {
		t.Fatalf("expected 1 non-lifting bystander anchor, got count=%d isLifting=%v",
			decWithPasserby.bystanderCount, decWithPasserby.bystanders[0].isLifting)
	}

	// Sanity check that the synthetic plate has smaller raw anchor cost to the oversized passerby
	// so the test genuinely exercises the non-lifting passerby ownership guard.
	_, dxL, _, costL := plateAnchorMetrics(plateOnLockedCol, decWithPasserby.lockedAnchor)
	_, _, _, costOther := plateAnchorMetrics(plateOnLockedCol, decWithPasserby.bystanders[0])
	if dxL > 0.35 {
		t.Fatalf("test setup error: expected plate on locked torso column (dxLocked <= 0.35), got %.3f", dxL)
	}
	if score, ok := decWithPasserby.PlateAssociationScore(plateOnLockedCol); !ok || score <= 0 {
		t.Fatalf("non-lifting foreground passerby must not steal plate on locked torso column (costL=%.3f costOther=%.3f), got ok=%v score=%.3f",
			costL, costOther, ok, score)
	}

	// Explicit high-contrast guard check: even when a non-lifting bystander's anchor has strictly
	// lower raw cost (costOther < 0.65 * costLocked), the plate on the locked torso column stays allowed,
	// whereas an actively lifting bystander with the exact same anchor rejects it.
	decGuard := decWithPasserby
	decGuard.bystanders[0] = plateAnchor{
		trackID:             99,
		torsoCX:             460,
		torsoCY:             250,
		barY:                plateOnLockedCol.CY,
		barBandY:            180,
		reachX:              300,
		gripMinX:            360,
		gripMaxX:            560,
		expectedPlateDiamPx: 64,
		isLifting:           false,
		valid:               true,
	}
	if _, ok := decGuard.PlateAssociationScore(plateOnLockedCol); !ok {
		t.Fatalf("expected plate directly on locked torso column protected from distant non-lifting bystander")
	}
	decGuard.bystanders[0].isLifting = true
	if _, ok := decGuard.PlateAssociationScore(plateOnLockedCol); ok {
		t.Fatalf("expected actively lifting bystander with stronger anchor ownership to reject candidate")
	}
}
