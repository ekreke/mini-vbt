package vision

import (
	"math"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

func TestScaleCalibrator_MedianAndOutlierRejection(t *testing.T) {
	cal := NewScaleCalibrator(model.DefaultPlateDiameterM, WithCalibratorTargetSamples(5))

	// True plate height is 90 px -> 90 / 0.450 = 200 px/m.
	heights := []float64{89.5, 90.0, 90.5, 90.0, 90.2, 240.0, 25.0}
	for i, h := range heights {
		box := model.DetectionBox{
			Label:      "barbell_plate",
			X1:         100,
			Y1:         100,
			X2:         100 + h*0.8, // Simulates yaw-foreshortened ellipse width
			Y2:         100 + h,
			Confidence: 0.9,
		}
		cal.AddDetection(box, int64(i+1)*int64(time.Millisecond))
	}

	if !cal.Ready() {
		t.Fatalf("expected calibrator to be ready")
	}

	res, err := cal.Finalize(1_000_000)
	if err != nil {
		t.Fatalf("Finalize failed: %v", err)
	}
	if !res.Valid || res.Manual {
		t.Fatalf("expected valid auto calibration, got %+v", res)
	}
	wantPPM := 90.0 / 0.450
	if math.Abs(res.PixelsPerMeter-wantPPM)/wantPPM > 0.005 {
		t.Fatalf("PixelsPerMeter got %.3f, want ~%.3f", res.PixelsPerMeter, wantPPM)
	}
}

func TestScaleCalibration_ManualAndTiltProjection(t *testing.T) {
	cal, err := NewManualScaleCalibration(200.0, 500)
	if err != nil {
		t.Fatalf("NewManualScaleCalibration failed: %v", err)
	}
	if !cal.Manual || !cal.Valid {
		t.Fatalf("expected valid manual calibration: %+v", cal)
	}

	pitchRad := 12.0 * math.Pi / 180.0
	rollRad := -7.0 * math.Pi / 180.0
	gUnit := model.GravityUnitFromTilt(pitchRad, rollRad)
	tilt, err := model.EstimateTiltFromGravity([]model.IMUSample{
		{
			TimestampNS: 100,
			AccelMPS2: model.Vec3{
				X: gUnit.X * model.GravityMPS2,
				Y: gUnit.Y * model.GravityMPS2,
				Z: gUnit.Z * model.GravityMPS2,
			},
		},
	}, 100)
	if err != nil {
		t.Fatalf("EstimateTiltFromGravity failed: %v", err)
	}

	// Simulate pure +Z upward lift of 0.75 m projected onto tilted image plane (image +Y down).
	trueDZ := 0.75
	dxPx := trueDZ * math.Cos(pitchRad) * math.Sin(rollRad) * cal.PixelsPerMeter
	dyPxDown := -trueDZ * math.Cos(pitchRad) * math.Cos(rollRad) * cal.PixelsPerMeter

	_, gotDZ := cal.ImageDeltaToWorldMeters(dxPx, dyPxDown, tilt)
	if math.Abs(gotDZ-trueDZ)/trueDZ > 1e-6 {
		t.Fatalf("projected dz got %.6f, want %.6f", gotDZ, trueDZ)
	}
}

func TestVBTTracker_SinusoidalAccuracyAndGating(t *testing.T) {
	cal, err := NewManualScaleCalibration(200.0, 0)
	if err != nil {
		t.Fatalf("manual calibration failed: %v", err)
	}

	for _, fps := range []float64{30.0, 120.0} {
		t.Run("fps_"+string(rune('0'+int(fps/30))), func(t *testing.T) {
			tracker := NewVBTTracker(cal, model.CameraTiltCalibration{}, DefaultTrackerConfig())

			// Sinusoidal vertical motion: z(t) = A * (1 - cos(2*pi*f*t)) / 2
			// Peak velocity = pi * A * f. With A = 0.60 m, f = 0.5 Hz -> PV = 0.942478 m/s.
			ampM := 0.60
			freqHz := 0.5
			wantPV := math.Pi * ampM * freqHz
			dtNS := int64(math.Round(float64(time.Second) / fps))
			totalFrames := int(fps * 4.0) // 2 full cycles

			maxVel := 0.0
			for i := 0; i < totalFrames; i++ {
				ts := int64(i) * dtNS
				sec := float64(ts) / float64(time.Second)
				zM := 0.5 * ampM * (1.0 - math.Cos(2.0*math.Pi*freqHz*sec))
				yPx := 360.0 - zM*cal.PixelsPerMeter

				// Include a distractor box far away with higher confidence to verify nearest-neighbor gating.
				boxes := []model.DetectionBox{
					{
						Label:      "barbell_plate",
						X1:         280,
						Y1:         yPx - 45,
						X2:         360,
						Y2:         yPx + 45,
						Confidence: 0.85,
					},
				}
				if i > 0 {
					boxes = append(boxes, model.DetectionBox{
						Label:      "barbell_plate",
						X1:         480,
						Y1:         50,
						X2:         560,
						Y2:         140,
						Confidence: 0.99,
					})
				}

				sample := tracker.Update(boxes, ts)
				if !sample.Valid {
					t.Fatalf("frame %d: expected valid sample", i)
				}
				if i > int(fps*0.5) && sample.VelocityMPS.Z > maxVel {
					maxVel = sample.VelocityMPS.Z
				}
			}

			relErr := math.Abs(maxVel-wantPV) / wantPV
			if relErr >= 0.01 {
				t.Fatalf("fps=%.0f: peak velocity got %.5f m/s, want %.5f m/s (relErr=%.4f >= 1%%)", fps, maxVel, wantPV, relErr)
			}
		})
	}
}

func TestVBTTracker_MissingFrameToleranceAndTimeoutReset(t *testing.T) {
	cal, _ := NewManualScaleCalibration(200.0, 0)
	cfg := DefaultTrackerConfig()
	cfg.MaxMissingDurationNS = int64(100 * time.Millisecond)
	tracker := NewVBTTracker(cal, model.CameraTiltCalibration{}, cfg)

	box := model.DetectionBox{X1: 200, Y1: 200, X2: 290, Y2: 290, Confidence: 0.9}
	s0 := tracker.Update([]model.DetectionBox{box}, 100_000_000)
	if !s0.Valid || !s0.Locked {
		t.Fatalf("expected initial lock, got %+v", s0)
	}

	// Short occlusion (50ms <= 100ms) keeps lock.
	s1 := tracker.Update(nil, 150_000_000)
	if s1.Valid || !s1.Locked {
		t.Fatalf("expected short missing frame to keep lock, got %+v", s1)
	}

	// Timeout (>100ms) resets lock.
	s2 := tracker.Update(nil, 250_000_000)
	if s2.Valid || s2.Locked {
		t.Fatalf("expected timeout to reset lock, got %+v", s2)
	}
}

func TestVBTTracker_DynamicGatingAcrossOcclusion(t *testing.T) {
	cal, err := NewManualScaleCalibration(200.0, 0)
	if err != nil {
		t.Fatalf("manual scale failed: %v", err)
	}
	tracker := NewVBTTracker(cal, model.CameraTiltCalibration{}, DefaultTrackerConfig())

	// Simulate fast upward concentric lift at 30 FPS (2.0 m/s = 400 px/s).
	const dtNS = int64(time.Second / 30)
	yStart := 420.0
	velPxPS := -400.0 // upward in image coordinates (-Y)

	makeBox := func(cx, cy, conf float64) model.DetectionBox {
		return model.DetectionBox{
			Label:      "barbell_plate",
			X1:         cx - 45,
			Y1:         cy - 45,
			X2:         cx + 45,
			Y2:         cy + 45,
			Confidence: conf,
		}
	}

	// Build velocity lock over 5 frames.
	for i := 0; i < 5; i++ {
		ts := int64(i) * dtNS
		cy := yStart + velPxPS*float64(ts)/float64(time.Second)
		s := tracker.Update([]model.DetectionBox{makeBox(300, cy, 0.92)}, ts)
		if !s.Valid || !s.Locked {
			t.Fatalf("frame %d expected valid lock, got %+v", i, s)
		}
	}

	// Simulate 6 consecutive missed frames (233ms gap, barbell moves ~0.467m > 0.35m static gate).
	for i := 5; i <= 10; i++ {
		ts := int64(i) * dtNS
		s := tracker.Update(nil, ts)
		if s.Valid || !s.Locked {
			t.Fatalf("occluded frame %d expected lock retained, got %+v", i, s)
		}
	}

	// Frame 11: true plate reappears ~0.467m above last seen position alongside a distant 1.1m distractor.
	ts11 := int64(11) * dtNS
	cy11 := yStart + velPxPS*float64(ts11)/float64(time.Second)
	boxes11 := []model.DetectionBox{
		makeBox(520, cy11, 0.99), // 1.1m away horizontally -> must be rejected
		makeBox(300, cy11, 0.88), // true reappearing plate -> must re-associate
	}
	s11 := tracker.Update(boxes11, ts11)
	if !s11.Valid || !s11.Locked {
		t.Fatalf("expected re-association across 6-frame occlusion, got %+v", s11)
	}
	if math.Abs(s11.RawPixelCenter.X-300.0) > 1e-6 {
		t.Fatalf("locked onto distractor instead of true plate: center=%+v", s11.RawPixelCenter)
	}
}

func TestVBTTracker_UpdateCalibrationResetsStateNoFalseVelocity(t *testing.T) {
	cal200, err := NewManualScaleCalibration(200.0, 0)
	if err != nil {
		t.Fatalf("manual scale 200 failed: %v", err)
	}
	cal160, err := NewManualScaleCalibration(160.0, 1_000_000)
	if err != nil {
		t.Fatalf("manual scale 160 failed: %v", err)
	}

	tracker := NewVBTTracker(cal200, model.CameraTiltCalibration{}, DefaultTrackerConfig())
	dtNS := int64(time.Second / 30)

	// Lock at y=360, then move to y=260 (non-zero offset from origin) and hold stationary.
	boxStart := model.DetectionBox{Label: "barbell_plate", X1: 280, Y1: 315, X2: 360, Y2: 405, Confidence: 0.95}
	boxStill := model.DetectionBox{Label: "barbell_plate", X1: 280, Y1: 215, X2: 360, Y2: 305, Confidence: 0.95}

	s0 := tracker.Update([]model.DetectionBox{boxStart}, 0)
	if !s0.Valid || s0.TrackID == 0 {
		t.Fatalf("expected initial lock with non-zero TrackID, got %+v", s0)
	}
	firstTrackID := s0.TrackID

	var ts int64 = dtNS
	for i := 0; i < 15; i++ {
		tracker.Update([]model.DetectionBox{boxStill}, ts)
		ts += dtNS
	}

	// Dynamically change calibration from 200 px/m to 160 px/m while barbell remains completely still.
	tracker.UpdateCalibration(cal160, model.CameraTiltCalibration{})
	if tracker.Locked() {
		t.Fatalf("expected UpdateCalibration with changed scale to reset lock")
	}

	// Next frame of the stationary barbell must start a fresh track with strictly zero velocity and acceleration.
	sAfter := tracker.Update([]model.DetectionBox{boxStill}, ts)
	if !sAfter.Valid || !sAfter.Locked || sAfter.TrackID <= firstTrackID {
		t.Fatalf("expected fresh lock with incremented TrackID > %d, got %+v", firstTrackID, sAfter)
	}
	if sAfter.VelocityMPS.Z != 0 || sAfter.AccelerationMPS2.Z != 0 {
		t.Fatalf("expected zero velocity/acceleration after recalibration, got vel=%+v acc=%+v",
			sAfter.VelocityMPS, sAfter.AccelerationMPS2)
	}

	// Subsequent stationary frame must also remain at zero velocity/acceleration.
	sNext := tracker.Update([]model.DetectionBox{boxStill}, ts+dtNS)
	if math.Abs(sNext.VelocityMPS.Z) > 1e-9 || math.Abs(sNext.AccelerationMPS2.Z) > 1e-9 {
		t.Fatalf("expected stationary barbell after recalibration to have zero motion, got vel=%+v acc=%+v",
			sNext.VelocityMPS, sNext.AccelerationMPS2)
	}
}

func TestVBTTracker_TimeoutBeforeCandidateAssociation(t *testing.T) {
	cal, err := NewManualScaleCalibration(200.0, 0)
	if err != nil {
		t.Fatalf("manual scale failed: %v", err)
	}
	cfg := DefaultTrackerConfig()
	cfg.MaxMissingDurationNS = int64(250 * time.Millisecond)
	tracker := NewVBTTracker(cal, model.CameraTiltCalibration{}, cfg)

	box0 := model.DetectionBox{Label: "barbell_plate", X1: 280, Y1: 300, X2: 360, Y2: 390, Confidence: 0.95}
	boxReappear := model.DetectionBox{Label: "barbell_plate", X1: 280, Y1: 260, X2: 360, Y2: 350, Confidence: 0.95}

	// t = 0ms: normal detection -> locked with TrackID 1.
	s0 := tracker.Update([]model.DetectionBox{box0}, 0)
	if !s0.Valid || !s0.Locked || s0.TrackID != 1 {
		t.Fatalf("t=0ms expected TrackID=1 lock, got %+v", s0)
	}

	// t = 240ms: missing detection (<= 250ms timeout) -> lock retained.
	s240 := tracker.Update(nil, int64(240*time.Millisecond))
	if s240.Valid || !s240.Locked || s240.TrackID != 1 {
		t.Fatalf("t=240ms expected retained lock TrackID=1, got %+v", s240)
	}

	// t = 280ms: target reappears (> 250ms since lastSeenNS=0ms) -> must reset before matching,
	// producing a fresh TrackID=2 with zeroed position/velocity rather than reusing stale state.
	s280 := tracker.Update([]model.DetectionBox{boxReappear}, int64(280*time.Millisecond))
	if !s280.Valid || !s280.Locked || s280.TrackID != 2 {
		t.Fatalf("t=280ms expected fresh TrackID=2 after timeout, got %+v", s280)
	}
	if s280.PositionM.Z != 0 || s280.VelocityMPS.Z != 0 || s280.AccelerationMPS2.Z != 0 {
		t.Fatalf("t=280ms expected fresh zeroed kinematics after timeout reset, got pos=%+v vel=%+v acc=%+v",
			s280.PositionM, s280.VelocityMPS, s280.AccelerationMPS2)
	}
}

func TestPoseParser_LowConfidenceOutOfRangeDoesNotBreakNormalization(t *testing.T) {
	parser := NewPoseParser(PoseParserConfig{
		MinConfidence: 0.4,
		FrameWidth:    640,
		FrameHeight:   480,
	})

	// Valid hip is normalized (0.5, 0.5) while occluded nose is (-1, -1) with confidence 0.
	res := &model.PoseResult{
		TimestampNS: 1000,
		Topology:    model.PoseTopologyHalpe26,
		Keypoints: []model.Keypoint{
			{ID: KPNose, X: -1, Y: -1, Confidence: 0.0},
			{ID: KPLeftHip, X: 0.5, Y: 0.5, Confidence: 1.0},
			{ID: KPLeftAnkle, X: 0.5, Y: 0.9, Confidence: 0.9},
			{ID: KPLeftBigToe, X: 0.6, Y: 0.9, Confidence: 0.8},
		},
	}

	parsed, err := parser.Parse(res)
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	hip, ok := parsed.Joint(KPLeftHip)
	if !ok {
		t.Fatalf("expected valid left hip")
	}
	if math.Abs(hip.X-320.0) > 1e-6 || math.Abs(hip.Y-240.0) > 1e-6 {
		t.Fatalf("expected hip rescaled to (320, 240), got (%.2f, %.2f)", hip.X, hip.Y)
	}

	// Explicit CoordSpacePixels must preserve small pixel values without rescaling.
	pxParser := NewPoseParser(PoseParserConfig{
		MinConfidence: 0.4,
		CoordSpace:    CoordSpacePixels,
		FrameWidth:    640,
		FrameHeight:   480,
	})
	pxParsed, err := pxParser.Parse(&model.PoseResult{
		TimestampNS: 2000,
		Keypoints:   []model.Keypoint{{ID: KPLeftHip, X: 0.5, Y: 0.5, Confidence: 1.0}},
	})
	if err != nil {
		t.Fatalf("Parse pixels failed: %v", err)
	}
	pxHip, _ := pxParsed.Joint(KPLeftHip)
	if math.Abs(pxHip.X-0.5) > 1e-6 || math.Abs(pxHip.Y-0.5) > 1e-6 {
		t.Fatalf("expected explicit pixel space to skip scaling, got (%.2f, %.2f)", pxHip.X, pxHip.Y)
	}
}

func TestPoseParser_Halpe26AndCOCO17AndNormalized(t *testing.T) {
	parser := NewPoseParser(PoseParserConfig{
		MinConfidence: 0.4,
		FrameWidth:    640,
		FrameHeight:   480,
	})

	// Normalized Halpe-26 keypoints (out of order, with one low-confidence point).
	res := &model.PoseResult{
		TimestampNS: 1000,
		Score:       0.92,
		Keypoints: []model.Keypoint{
			{ID: KPLeftBigToe, X: 0.5, Y: 0.9, Confidence: 0.8},
			{ID: KPLeftAnkle, X: 0.45, Y: 0.85, Confidence: 0.9},
			{ID: KPLeftKnee, X: 0.45, Y: 0.65, Confidence: 0.2}, // below threshold
			{ID: KPLeftHip, X: 0.45, Y: 0.45, Confidence: 0.95},
		},
	}

	parsed, err := parser.Parse(res)
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if parsed.Topology != model.PoseTopologyHalpe26 {
		t.Fatalf("expected auto-inferred halpe26 topology, got %q", parsed.Topology)
	}
	if !parsed.HasFootKeypoints() {
		t.Fatalf("expected HasFootKeypoints to be true")
	}
	toe, ok := parsed.Joint(KPLeftBigToe)
	if !ok || math.Abs(toe.X-320.0) > 1e-6 || math.Abs(toe.Y-432.0) > 1e-6 {
		t.Fatalf("unexpected rescaled big toe: (%+v, %v)", toe, ok)
	}
	if _, ok := parsed.Joint(KPLeftKnee); ok {
		t.Fatalf("expected low-confidence knee to be filtered out")
	}

	// COCO17 compatibility check.
	cocoRes := &model.PoseResult{
		TimestampNS: 2000,
		Keypoints: []model.Keypoint{
			{ID: KPLeftHip, X: 300, Y: 200, Confidence: 0.9},
			{ID: KPLeftKnee, X: 300, Y: 300, Confidence: 0.9},
			{ID: KPLeftAnkle, X: 300, Y: 400, Confidence: 0.9},
		},
	}
	cocoParsed, err := parser.Parse(cocoRes)
	if err != nil {
		t.Fatalf("Parse COCO17 failed: %v", err)
	}
	if cocoParsed.Topology != model.PoseTopologyCOCO17 || cocoParsed.HasFootKeypoints() {
		t.Fatalf("unexpected COCO17 parsed pose: topology=%q foot=%v", cocoParsed.Topology, cocoParsed.HasFootKeypoints())
	}
}

func BenchmarkVBTTracker_Update(b *testing.B) {
	cal, _ := NewManualScaleCalibration(200.0, 0)
	tracker := NewVBTTracker(cal, model.CameraTiltCalibration{}, DefaultTrackerConfig())
	boxes := []model.DetectionBox{
		{Label: "barbell_plate", X1: 280, Y1: 200, X2: 360, Y2: 290, Confidence: 0.95},
	}
	dtNS := int64(time.Second / 120)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tracker.Update(boxes, int64(i+1)*dtNS)
	}
}
