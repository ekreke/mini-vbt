package kinematics

import (
	"math"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

type syntheticSquatSpec struct {
	ampM      float64
	eccDurSec float64
	conDurSec float64
	holdSec   float64
}

type syntheticSquatBounds struct {
	startIdx  int
	midEccIdx int
	bottomIdx int
	topIdx    int
	endIdx    int
}

// buildSyntheticSquatSamples generates analytical world-frame TrackSamples for a sequence
// of squats sampled at fps, returning both the full stream and per-rep index boundaries.
func buildSyntheticSquatSamples(
	trackID uint64,
	fps float64,
	initialRestSec float64,
	specs []syntheticSquatSpec,
	zOffsetM float64,
) ([]vision.TrackSample, []syntheticSquatBounds) {
	dtNS := int64(math.Round(float64(time.Second) / fps))
	samples := make([]vision.TrackSample, 0, 512)
	bounds := make([]syntheticSquatBounds, len(specs))

	// Start at 1s so all timestamps and completion timestamps are strictly positive.
	ts := int64(time.Second)
	appendSample := func(z, vz, az float64) int {
		idx := len(samples)
		samples = append(samples, vision.TrackSample{
			TimestampNS:      ts,
			TrackID:          trackID,
			Valid:            true,
			Locked:           true,
			PositionM:        model.Vec3{Z: z + zOffsetM},
			VelocityMPS:      model.Vec3{Z: vz},
			AccelerationMPS2: model.Vec3{Z: az},
			Confidence:       0.95,
		})
		ts += dtNS
		return idx
	}

	// Initial stationary rest at top.
	restFrames := int(math.Round(initialRestSec * fps))
	for i := 0; i < restFrames; i++ {
		appendSample(0, 0, 0)
	}

	for r, sp := range specs {
		// Include one stationary frame immediately before descent as the exact rep-start anchor.
		startIdx := len(samples) - 1
		if startIdx < 0 {
			startIdx = 0
		}

		eccFrames := int(math.Round(sp.eccDurSec * fps))
		wEcc := math.Pi / sp.eccDurSec
		midEccIdx := 0
		for i := 1; i <= eccFrames; i++ {
			tSec := float64(i) / fps
			if tSec > sp.eccDurSec {
				tSec = sp.eccDurSec
			}
			z := -0.5 * sp.ampM * (1.0 - math.Cos(wEcc*tSec))
			vz := -0.5 * sp.ampM * wEcc * math.Sin(wEcc*tSec)
			az := -0.5 * sp.ampM * wEcc * wEcc * math.Cos(wEcc*tSec)
			idx := appendSample(z, vz, az)
			if i == eccFrames/2 {
				midEccIdx = idx
			}
		}
		bottomIdx := len(samples) - 1

		conFrames := int(math.Round(sp.conDurSec * fps))
		wCon := math.Pi / sp.conDurSec
		for i := 1; i <= conFrames; i++ {
			tSec := float64(i) / fps
			if tSec > sp.conDurSec {
				tSec = sp.conDurSec
			}
			z := -sp.ampM + 0.5*sp.ampM*(1.0-math.Cos(wCon*tSec))
			vz := 0.5 * sp.ampM * wCon * math.Sin(wCon*tSec)
			az := 0.5 * sp.ampM * wCon * wCon * math.Cos(wCon*tSec)
			appendSample(z, vz, az)
		}
		topIdx := len(samples) - 1

		holdFrames := int(math.Round(sp.holdSec * fps))
		for i := 0; i < holdFrames; i++ {
			appendSample(0, 0, 0)
		}
		endIdx := len(samples) - 1

		bounds[r] = syntheticSquatBounds{
			startIdx:  startIdx,
			midEccIdx: midEccIdx,
			bottomIdx: bottomIdx,
			topIdx:    topIdx,
			endIdx:    endIdx,
		}
	}

	return samples, bounds
}

func cloneSamplesWithTrackID(src []vision.TrackSample, trackID uint64) []vision.TrackSample {
	out := make([]vision.TrackSample, len(src))
	copy(out, src)
	for i := range out {
		out[i].TrackID = trackID
	}
	return out
}

func newTestSquatSetConfig() model.TrainingSetConfig {
	cfg := model.DefaultTrainingSetConfig()
	cfg.Exercise = model.ExerciseSquat
	cfg.LoadKg = 100.0
	cfg.VelocityLossThresholdPct = 20.0
	return cfg
}

func TestVBTEngine_FirstRepRetroactiveConsistency(t *testing.T) {
	const fps = 60.0
	specs := []syntheticSquatSpec{
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.80, holdSec: 0.50},
	}
	samples, bounds := buildSyntheticSquatSamples(1, fps, 0.25, specs, 0.0)
	b := bounds[0]
	setCfg := newTestSquatSetConfig()

	// (a) Baseline: target confirmed from the very start.
	engBaseline := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	var repBaseline *model.RepMetrics
	for _, s := range samples {
		if rep, _ := engBaseline.Update(s); rep != nil {
			repBaseline = rep
		}
	}
	if repBaseline == nil || len(engBaseline.Reps()) != 1 {
		t.Fatalf("(a) baseline expected 1 rep, got rep=%v count=%d", repBaseline, len(engBaseline.Reps()))
	}

	// (b) Confirmed mid-descent: retroactively replay cached prefix, then stream remaining frames live.
	engMidEcc := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	engMidEcc.SetCommitHold(true)
	if !engMidEcc.CommitHeld() {
		t.Fatalf("(b) expected CommitHeld()=true")
	}
	replayRep, replayState := engMidEcc.ReplayActiveRep(samples[:b.midEccIdx+1])
	if replayRep != nil {
		t.Fatalf("(b) expected no rep completed mid-descent, got %+v", replayRep)
	}
	if replayState.Phase != model.PhaseEccentric {
		t.Fatalf("(b) expected PhaseEccentric after mid-descent replay, got %q", replayState.Phase)
	}
	if replayState.TimestampNS != samples[b.midEccIdx].TimestampNS {
		t.Fatalf("(b) expected replay state timestamp %d, got %d", samples[b.midEccIdx].TimestampNS, replayState.TimestampNS)
	}
	var repMidEcc *model.RepMetrics
	for _, s := range samples[b.midEccIdx+1:] {
		if rep, _ := engMidEcc.Update(s); rep != nil {
			repMidEcc = rep
		}
	}
	if repMidEcc == nil || len(engMidEcc.Reps()) != 1 {
		t.Fatalf("(b) expected 1 rep after live continuation, got rep=%v count=%d", repMidEcc, len(engMidEcc.Reps()))
	}

	// (c) Confirmed after standing up: retroactively replay complete cached trajectory in one call.
	engPostLockout := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	engPostLockout.SetCommitHold(true)
	repPostLockout, postState := engPostLockout.ReplayActiveRep(samples)
	if repPostLockout == nil || len(engPostLockout.Reps()) != 1 {
		t.Fatalf("(c) expected 1 rep on post-standup replay, got rep=%v count=%d", repPostLockout, len(engPostLockout.Reps()))
	}
	if postState.CompletedReps != 1 || postState.TimestampNS != samples[len(samples)-1].TimestampNS {
		t.Fatalf("(c) unexpected final replay state: %+v", postState)
	}

	// Also verify commit-hold staging followed by ReleaseCommitHold matches baseline exactly.
	engHoldRelease := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	engHoldRelease.SetCommitHold(true)
	for _, s := range samples {
		rep, st := engHoldRelease.Update(s)
		if rep != nil {
			t.Fatalf("commit-hold must suppress Update rep emission, got %+v", rep)
		}
		if st.CompletedReps != 0 || st.BestMeanVelocityMPS != 0 || st.LatestMeanVelocityMPS != 0 {
			t.Fatalf("commit-hold must not expose unconfirmed rep in state: %+v", st)
		}
	}
	if engHoldRelease.LastCommittedAtNS() != 0 {
		t.Fatalf("expected LastCommittedAtNS=0 while held, got %d", engHoldRelease.LastCommittedAtNS())
	}
	// Turning hold off via SetCommitHold(false) must not auto-commit the pending rep.
	engHoldRelease.SetCommitHold(false)
	if len(engHoldRelease.Reps()) != 0 {
		t.Fatalf("SetCommitHold(false) must not auto-commit pending rep")
	}
	repReleased, relState := engHoldRelease.ReleaseCommitHold()
	if repReleased == nil || relState.CompletedReps != 1 {
		t.Fatalf("ReleaseCommitHold expected 1 committed rep, got rep=%v state=%+v", repReleased, relState)
	}

	// Assert exact numerical consistency (< 1e-9) across all paths.
	cases := []struct {
		name string
		got  *model.RepMetrics
	}{
		{"mid_eccentric_replay", repMidEcc},
		{"post_standup_replay", repPostLockout},
		{"hold_and_release", repReleased},
	}
	for _, tc := range cases {
		if math.Abs(tc.got.MeanVelocityMPS-repBaseline.MeanVelocityMPS) >= 1e-9 {
			t.Fatalf("%s MV mismatch: got %.12f want %.12f", tc.name, tc.got.MeanVelocityMPS, repBaseline.MeanVelocityMPS)
		}
		if math.Abs(tc.got.PeakVelocityMPS-repBaseline.PeakVelocityMPS) >= 1e-9 {
			t.Fatalf("%s PV mismatch: got %.12f want %.12f", tc.name, tc.got.PeakVelocityMPS, repBaseline.PeakVelocityMPS)
		}
		if math.Abs(tc.got.ROMMeters-repBaseline.ROMMeters) >= 1e-9 {
			t.Fatalf("%s ROM mismatch: got %.12f want %.12f", tc.name, tc.got.ROMMeters, repBaseline.ROMMeters)
		}
		if tc.got.CompletedAtNS != repBaseline.CompletedAtNS {
			t.Fatalf("%s CompletedAtNS mismatch: got %d want %d", tc.name, tc.got.CompletedAtNS, repBaseline.CompletedAtNS)
		}
	}

	// (d) Missing movement start (cache only retains concentric ascending half): must discard without false count.
	concentricOnly := samples[b.bottomIdx:]
	engMissingStartReplay := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	if rep, st := engMissingStartReplay.ReplayActiveRep(concentricOnly); rep != nil || st.CompletedReps != 0 || len(engMissingStartReplay.Reps()) != 0 {
		t.Fatalf("(d) replay with ascending-only slice must produce 0 reps, got rep=%+v state=%+v", rep, st)
	}

	engMissingStartDiscard := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	engMissingStartDiscard.DiscardActiveRep()
	for _, s := range concentricOnly {
		if rep, st := engMissingStartDiscard.Update(s); rep != nil || st.CompletedReps != 0 {
			t.Fatalf("(d) discard + ascending-only slice must produce 0 reps, got rep=%+v state=%+v", rep, st)
		}
	}
}

func TestVBTEngine_MidSetCorrectionRep3Complete(t *testing.T) {
	const fps = 60.0
	specs := []syntheticSquatSpec{
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.80, holdSec: 0.50},
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.90, holdSec: 0.50},
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 1.05, holdSec: 0.50},
	}
	trueSamples, bounds := buildSyntheticSquatSamples(1, fps, 0.25, specs, 0.0)
	setCfg := newTestSquatSetConfig()

	// Control engine tracks the true target cleanly from frame 0.
	control := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	for _, s := range trueSamples {
		control.Update(s)
	}
	controlReps := control.Reps()
	if len(controlReps) != 3 {
		t.Fatalf("control expected 3 reps, got %d", len(controlReps))
	}

	// Guarded engine tracks reps 1-2 cleanly, mis-tracks during rep 3 descent,
	// holds commit, then switches to the correct target and replays rep 3.
	guarded := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	b3 := bounds[2]

	// Feed cleanly through end of rep 2 and the start of rep 3 descent.
	for i := 0; i < b3.midEccIdx; i++ {
		guarded.Update(trueSamples[i])
	}
	if len(guarded.Reps()) != 2 {
		t.Fatalf("expected 2 committed reps before rep 3 mis-track, got %d", len(guarded.Reps()))
	}
	rep2CommittedAt := guarded.LastCommittedAtNS()
	if rep2CommittedAt != controlReps[1].CompletedAtNS {
		t.Fatalf("rep 2 LastCommittedAtNS got %d, want %d", rep2CommittedAt, controlReps[1].CompletedAtNS)
	}

	// Mis-track onto a distractor target (TrackID=2) during rep 3 descent and freeze commits.
	guarded.SetCommitHold(true)
	for i := b3.midEccIdx; i <= b3.bottomIdx; i++ {
		wrong := trueSamples[i]
		wrong.TrackID = 2
		wrong.PositionM.Z += 0.40
		wrong.VelocityMPS.Z = -0.35
		if rep, st := guarded.Update(wrong); rep != nil || st.CompletedReps != 2 {
			t.Fatalf("expected held state during mis-track, got rep=%+v state=%+v", rep, st)
		}
	}

	// Switch to corrected target (TrackID=3) whose ring buffer covers rep 2's tail + complete rep 3.
	// Including rep 2's frames also verifies duplicate protection prevents rep 2 from being re-committed.
	correctedReplayBuf := cloneSamplesWithTrackID(trueSamples[bounds[1].startIdx:b3.endIdx+1], 3)
	rep3, finalState := guarded.ReplayActiveRep(correctedReplayBuf)
	if rep3 == nil {
		t.Fatalf("expected rep 3 to commit during ReplayActiveRep")
	}
	if finalState.CompletedReps != 3 {
		t.Fatalf("expected final CompletedReps=3, got %d", finalState.CompletedReps)
	}
	if finalState.TimestampNS != correctedReplayBuf[len(correctedReplayBuf)-1].TimestampNS {
		t.Fatalf("expected finalState.TimestampNS=%d, got %d",
			correctedReplayBuf[len(correctedReplayBuf)-1].TimestampNS, finalState.TimestampNS)
	}

	gotReps := guarded.Reps()
	if len(gotReps) != 3 {
		t.Fatalf("expected exactly 3 reps (no duplicate rep 1/2), got %d", len(gotReps))
	}
	if gotReps[2].RepIndex != 3 {
		t.Fatalf("expected rep 3 RepIndex=3, got %d", gotReps[2].RepIndex)
	}
	if math.Abs(gotReps[2].MeanVelocityMPS-controlReps[2].MeanVelocityMPS) >= 1e-9 {
		t.Fatalf("rep 3 MV mismatch: got %.12f want %.12f", gotReps[2].MeanVelocityMPS, controlReps[2].MeanVelocityMPS)
	}
	if math.Abs(gotReps[2].PeakVelocityMPS-controlReps[2].PeakVelocityMPS) >= 1e-9 {
		t.Fatalf("rep 3 PV mismatch: got %.12f want %.12f", gotReps[2].PeakVelocityMPS, controlReps[2].PeakVelocityMPS)
	}
	if math.Abs(gotReps[2].VelocityLossPct-controlReps[2].VelocityLossPct) >= 1e-9 {
		t.Fatalf("rep 3 VL%% mismatch: got %.12f want %.12f", gotReps[2].VelocityLossPct, controlReps[2].VelocityLossPct)
	}
	if !finalState.StopRecommended {
		t.Fatalf("expected StopRecommended=true on rep 3 VL%% %.2f%%", gotReps[2].VelocityLossPct)
	}
}

func TestVBTEngine_MidSetCorrectionRep3MissingStartAndRecoverRep4(t *testing.T) {
	const fps = 60.0
	specs := []syntheticSquatSpec{
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.80, holdSec: 0.50},
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.88, holdSec: 0.50},
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.96, holdSec: 0.50},
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 1.04, holdSec: 0.50},
	}
	trueSamples, bounds := buildSyntheticSquatSamples(1, fps, 0.25, specs, 0.0)
	setCfg := newTestSquatSetConfig()

	// Control engine tracks all 4 reps cleanly.
	control := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	for _, s := range trueSamples {
		control.Update(s)
	}
	controlReps := control.Reps()
	if len(controlReps) != 4 {
		t.Fatalf("control expected 4 reps, got %d", len(controlReps))
	}

	guarded := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	b3 := bounds[2]
	b4 := bounds[3]

	// Complete reps 1 and 2, then enter rep 3 descent and mis-track.
	for i := 0; i < b3.midEccIdx; i++ {
		guarded.Update(trueSamples[i])
	}
	if len(guarded.Reps()) != 2 {
		t.Fatalf("expected 2 reps before rep 3 discard, got %d", len(guarded.Reps()))
	}
	rep2MV := guarded.State().LatestMeanVelocityMPS
	bestBefore := guarded.State().BestMeanVelocityMPS
	lastCommitBefore := guarded.LastCommittedAtNS()

	// New target does not have rep 3's start cached -> discard active rep and arm fresh-start gate.
	guarded.DiscardActiveRep()
	if guarded.State().Phase != model.PhaseIdle || guarded.State().InstantVelocityMPS != 0 {
		t.Fatalf("DiscardActiveRep must reset to idle with zero velocity, got %+v", guarded.State())
	}
	if len(guarded.Reps()) != 2 || guarded.LastCommittedAtNS() != lastCommitBefore {
		t.Fatalf("DiscardActiveRep must preserve committed reps and lastCommittedEndNS")
	}

	// Feed remaining half of rep 3 on new TrackID=5: must stay idle, count 0 new reps, and emit no rep 3 velocity.
	newTargetSamples := cloneSamplesWithTrackID(trueSamples, 5)
	for i := b3.midEccIdx; i <= b3.endIdx; i++ {
		rep, st := guarded.Update(newTargetSamples[i])
		if rep != nil {
			t.Fatalf("rep 3 remnant at frame %d must not commit a rep, got %+v", i, rep)
		}
		if st.Phase != model.PhaseIdle {
			t.Fatalf("rep 3 remnant at frame %d must stay PhaseIdle, got %q", i, st.Phase)
		}
		if st.CompletedReps != 2 {
			t.Fatalf("rep 3 remnant at frame %d must keep CompletedReps=2, got %d", i, st.CompletedReps)
		}
		if st.LatestMeanVelocityMPS != rep2MV {
			t.Fatalf("rep 3 remnant must not alter LatestMeanVelocityMPS: got %.6f want %.6f", st.LatestMeanVelocityMPS, rep2MV)
		}
	}

	// Feed complete rep 4: must recover cleanly and produce accurate rep 4 kinematics.
	var recoveredRep4 *model.RepMetrics
	for i := b3.endIdx + 1; i <= b4.endIdx; i++ {
		if rep, _ := guarded.Update(newTargetSamples[i]); rep != nil {
			recoveredRep4 = rep
		}
	}
	if recoveredRep4 == nil {
		t.Fatalf("expected rep 4 to complete normally after rep 3 discard")
	}

	gotReps := guarded.Reps()
	if len(gotReps) != 3 {
		t.Fatalf("expected total 3 reps (rep 1, rep 2, rep 4), got %d", len(gotReps))
	}
	if gotReps[0].MeanVelocityMPS != controlReps[0].MeanVelocityMPS ||
		gotReps[1].MeanVelocityMPS != controlReps[1].MeanVelocityMPS {
		t.Fatalf("reps 1-2 must remain intact")
	}
	if guarded.State().BestMeanVelocityMPS != bestBefore {
		t.Fatalf("best mean velocity changed unexpectedly: got %.6f want %.6f", guarded.State().BestMeanVelocityMPS, bestBefore)
	}
	if recoveredRep4.RepIndex != 3 {
		t.Fatalf("expected recovered rep 4 to receive sequential RepIndex=3, got %d", recoveredRep4.RepIndex)
	}
	if math.Abs(recoveredRep4.MeanVelocityMPS-controlReps[3].MeanVelocityMPS) >= 1e-9 {
		t.Fatalf("rep 4 MV mismatch: got %.12f want %.12f", recoveredRep4.MeanVelocityMPS, controlReps[3].MeanVelocityMPS)
	}
	if math.Abs(recoveredRep4.PeakVelocityMPS-controlReps[3].PeakVelocityMPS) >= 1e-9 {
		t.Fatalf("rep 4 PV mismatch: got %.12f want %.12f", recoveredRep4.PeakVelocityMPS, controlReps[3].PeakVelocityMPS)
	}
}

func TestVBTEngine_DoubleCorrectionNoDuplicateOrSpike(t *testing.T) {
	const fps = 60.0
	specs := []syntheticSquatSpec{
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.80, holdSec: 0.50},
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.90, holdSec: 0.50},
	}
	trueSamples, bounds := buildSyntheticSquatSamples(1, fps, 0.25, specs, 0.0)
	// Build a distractor target with a large vertical offset and faster fake motion to expose any velocity splice.
	distractorSpecs := []syntheticSquatSpec{
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.80, holdSec: 0.50},
		{ampM: 0.55, eccDurSec: 0.90, conDurSec: 0.45, holdSec: 0.50},
	}
	distractorSamples, distractorBounds := buildSyntheticSquatSamples(20, fps, 0.25, distractorSpecs, 1.50)
	setCfg := newTestSquatSetConfig()

	control := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	for _, s := range trueSamples {
		control.Update(s)
	}
	controlReps := control.Reps()
	if len(controlReps) != 2 {
		t.Fatalf("control expected 2 reps, got %d", len(controlReps))
	}

	guarded := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	b2 := bounds[1]

	// Complete rep 1 cleanly on TrackID=1, then begin rep 2 descent.
	for i := 0; i < b2.midEccIdx; i++ {
		guarded.Update(trueSamples[i])
	}
	if len(guarded.Reps()) != 1 {
		t.Fatalf("expected 1 committed rep before double correction, got %d", len(guarded.Reps()))
	}

	// Correction 1: freeze commits and switch to a first wrong candidate (TrackID=20),
	// which even finishes a held fake rep into pendingRep.
	guarded.SetCommitHold(true)
	wrongRep2 := distractorSamples[distractorBounds[1].startIdx : distractorBounds[1].endIdx+1]
	for _, s := range wrongRep2 {
		if rep, st := guarded.Update(s); rep != nil || st.CompletedReps != 1 {
			t.Fatalf("held distractor rep must not commit early: rep=%+v state=%+v", rep, st)
		}
	}

	// Correction 2: switch to the true target (TrackID=30) and replay rep 2 cleanly.
	trueRep2 := cloneSamplesWithTrackID(trueSamples[b2.startIdx:b2.endIdx+1], 30)
	rep2, st2 := guarded.ReplayActiveRep(trueRep2)
	if rep2 == nil || st2.CompletedReps != 2 {
		t.Fatalf("expected true rep 2 to commit on second correction, got rep=%+v state=%+v", rep2, st2)
	}

	// Verify no cross-target velocity spike leaked into MV, PV, or live InstantVelocityMPS.
	if math.Abs(rep2.MeanVelocityMPS-controlReps[1].MeanVelocityMPS) >= 1e-9 {
		t.Fatalf("rep 2 MV spike/mismatch: got %.12f want %.12f", rep2.MeanVelocityMPS, controlReps[1].MeanVelocityMPS)
	}
	if math.Abs(rep2.PeakVelocityMPS-controlReps[1].PeakVelocityMPS) >= 1e-9 {
		t.Fatalf("rep 2 PV spike/mismatch: got %.12f want %.12f", rep2.PeakVelocityMPS, controlReps[1].PeakVelocityMPS)
	}
	if math.Abs(st2.InstantVelocityMPS) > 0.05 {
		t.Fatalf("expected calm lockout InstantVelocityMPS at end of replay, got %.4f", st2.InstantVelocityMPS)
	}

	// Replaying the exact same rep 2 buffer again must be idempotently ignored by lastCommittedEndNS.
	dupRep, dupState := guarded.ReplayActiveRep(trueRep2)
	if dupRep != nil || dupState.CompletedReps != 2 || len(guarded.Reps()) != 2 {
		t.Fatalf("duplicate replay must be ignored, got rep=%+v state=%+v reps=%d", dupRep, dupState, len(guarded.Reps()))
	}

	// Calling ReleaseCommitHold after replay must also be a no-op.
	relRep, relState := guarded.ReleaseCommitHold()
	if relRep != nil || relState.CompletedReps != 2 {
		t.Fatalf("ReleaseCommitHold must be idempotent after replay, got rep=%+v state=%+v", relRep, relState)
	}
}

func TestVBTEngine_ReplayRejectsCrossTargetSplice(t *testing.T) {
	const fps = 60.0
	specs := []syntheticSquatSpec{
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.80, holdSec: 0.50},
		{ampM: 0.65, eccDurSec: 1.20, conDurSec: 0.90, holdSec: 0.50},
	}
	samples, bounds := buildSyntheticSquatSamples(1, fps, 0.25, specs, 0.0)
	setCfg := newTestSquatSetConfig()

	engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	b2 := bounds[1]

	// Commit rep 1 cleanly and enter rep 2 descent.
	for i := 0; i <= b2.midEccIdx; i++ {
		engine.Update(samples[i])
	}
	if len(engine.Reps()) != 1 || engine.State().Phase != model.PhaseEccentric {
		t.Fatalf("expected 1 rep and PhaseEccentric before malformed replay, got reps=%d phase=%q",
			len(engine.Reps()), engine.State().Phase)
	}
	rep1Before := engine.Reps()[0]
	lastCommitBefore := engine.LastCommittedAtNS()

	// Empty replay must return current state without discarding the active rep.
	if rep, st := engine.ReplayActiveRep(nil); rep != nil || st.Phase != model.PhaseEccentric {
		t.Fatalf("empty replay must be a no-op, got rep=%+v state=%+v", rep, st)
	}

	// Case 1: mixed TrackIDs in replay buffer -> reject splice and discard active rep.
	mixed := cloneSamplesWithTrackID(samples[b2.startIdx:b2.endIdx+1], 10)
	for i := len(mixed) / 2; i < len(mixed); i++ {
		mixed[i].TrackID = 20
	}
	engine.SetCommitHold(true)
	rep, st := engine.ReplayActiveRep(mixed)
	if rep != nil {
		t.Fatalf("mixed TrackID replay must return nil rep, got %+v", rep)
	}
	if st.Phase != model.PhaseIdle || st.CompletedReps != 1 || engine.CommitHeld() {
		t.Fatalf("mixed TrackID replay must discard active rep and preserve rep 1, got state=%+v hold=%v", st, engine.CommitHeld())
	}
	if engine.LastCommittedAtNS() != lastCommitBefore || engine.Reps()[0].MeanVelocityMPS != rep1Before.MeanVelocityMPS {
		t.Fatalf("rep 1 state mutated after rejected replay")
	}

	// Because DiscardActiveRep armed fresh-start gating, feeding the remaining active descent/ascent
	// of rep 2 immediately must NOT create a spurious rep.
	remTrack := cloneSamplesWithTrackID(samples[b2.midEccIdx:b2.endIdx+1], 20)
	for _, s := range remTrack {
		if r, sOut := engine.Update(s); r != nil || sOut.CompletedReps != 1 {
			t.Fatalf("remnant after rejected splice must not produce a rep, got rep=%+v state=%+v", r, sOut)
		}
	}

	// Case 2: TrackID == 0 on a valid sample -> rejected.
	zeroID := cloneSamplesWithTrackID(samples[b2.startIdx:b2.endIdx+1], 0)
	if r, sOut := engine.ReplayActiveRep(zeroID); r != nil || sOut.CompletedReps != 1 {
		t.Fatalf("zero TrackID replay must be rejected, got rep=%+v state=%+v", r, sOut)
	}

	// Case 3: non-strictly-increasing timestamps -> rejected.
	nonMono := cloneSamplesWithTrackID(samples[b2.startIdx:b2.endIdx+1], 30)
	nonMono[5].TimestampNS = nonMono[4].TimestampNS
	if r, sOut := engine.Update(nonMono[0]); r != nil || sOut.CompletedReps != 1 {
		t.Fatalf("non-monotonic setup failed: rep=%+v state=%+v", r, sOut)
	}
	if r, sOut := engine.ReplayActiveRep(nonMono); r != nil || sOut.CompletedReps != 1 {
		t.Fatalf("non-monotonic timestamp replay must be rejected, got rep=%+v state=%+v", r, sOut)
	}
}

// TestVBTEnginePausedSquatBottomMicroBouncePreservesRep verifies that a tiny (<45% MinROM)
// bottom micro-bounce during a paused squat resumes PhaseEccentric instead of wiping the
// eccentric descent to idle, while a genuine failed half-rep still aborts cleanly with 0 reps.
func TestVBTEnginePausedSquatBottomMicroBouncePreservesRep(t *testing.T) {
	setCfg := model.DefaultTrainingSetConfig()
	engine := NewVBTEngine(setCfg, DefaultVBTEngineConfig())

	const dtNS = int64(25 * time.Millisecond)
	ts := int64(time.Second)
	z := 1.00
	feed := func(targetZ float64, steps int) {
		startZ := z
		for i := 1; i <= steps; i++ {
			ts += dtNS
			nextZ := startZ + (targetZ-startZ)*float64(i)/float64(steps)
			vz := (nextZ - z) / (float64(dtNS) / 1e9)
			z = nextZ
			engine.Update(vision.TrackSample{
				TimestampNS: ts,
				Valid:       true,
				Locked:      true,
				TrackID:     7,
				PositionM:   model.Vec3{Z: z},
				VelocityMPS: model.Vec3{Z: vz},
				Confidence:  0.95,
			})
		}
	}

	// Stationary top -> 0.60m eccentric descent -> 2.5cm bottom micro-bounce up & back down -> full 0.60m ascent -> top hold.
	feed(1.00, 12)
	feed(0.40, 32)
	feed(0.425, 6) // tiny upward shift (2.5cm)
	feed(0.395, 6) // re-settle downward at paused bottom
	feed(1.00, 30) // full concentric drive
	feed(1.00, 16) // lockout hold
	engine.Flush()

	if got := len(engine.Reps()); got != 1 {
		t.Fatalf("expected paused squat with bottom micro-bounce to count 1 rep, got %d", got)
	}

	// Failed half-rep (rises 0.11m >= 45% MinROM then drops back down without lockout) must still count 0.
	engFail := NewVBTEngine(setCfg, DefaultVBTEngineConfig())
	ts = int64(time.Second)
	z = 1.00
	feedFail := func(targetZ float64, steps int) {
		startZ := z
		for i := 1; i <= steps; i++ {
			ts += dtNS
			nextZ := startZ + (targetZ-startZ)*float64(i)/float64(steps)
			vz := (nextZ - z) / (float64(dtNS) / 1e9)
			z = nextZ
			engFail.Update(vision.TrackSample{
				TimestampNS: ts,
				Valid:       true,
				Locked:      true,
				TrackID:     8,
				PositionM:   model.Vec3{Z: z},
				VelocityMPS: model.Vec3{Z: vz},
				Confidence:  0.95,
			})
		}
	}
	feedFail(1.00, 12)
	feedFail(0.40, 32)
	feedFail(0.51, 10) // partial failed lift (11cm)
	feedFail(0.40, 10) // collapses back onto safeties
	feedFail(0.40, 16)
	engFail.Flush()
	if got := len(engFail.Reps()); got != 0 {
		t.Fatalf("expected failed half-rep to count 0 reps, got %d", got)
	}
}
