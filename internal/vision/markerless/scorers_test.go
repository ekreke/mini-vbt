package markerless

import (
	"math"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

// drawBarbellPlateScene renders a synthetic grayscale barbell plate with optional hub and horizontal sleeve/bar.
func drawBarbellPlateScene(w, h int, cx, cy, r, axisRatio float64, drawHub, drawSleeve bool) []uint8 {
	img := make([]uint8, w*h)
	for i := range img {
		img[i] = 145 // Mid-bright gym background
	}

	rx := r * axisRatio
	ry := r
	for y := 0; y < h; y++ {
		dy := (float64(y) - cy) / ry
		for x := 0; x < w; x++ {
			dx := (float64(x) - cx) / rx
			distSq := dx*dx + dy*dy
			if distSq <= 1.0 {
				img[y*w+x] = 35 // Dark rubber plate body
			}
			if drawHub && distSq <= 0.07 {
				img[y*w+x] = 195 // Metallic center hub
			}
		}
	}

	if drawSleeve {
		// Horizontal chrome barbell shaft/sleeve passing through hub and extending on both sides.
		barHalfH := int(math.Max(2.0, 0.07*r))
		xStart := maxInt(0, int(math.Round(cx-rx-0.90*r)))
		xEnd := minInt(w-1, int(math.Round(cx+rx+0.90*r)))
		yStart := maxInt(0, int(math.Round(cy))-barHalfH)
		yEnd := minInt(h-1, int(math.Round(cy))+barHalfH)
		for y := yStart; y <= yEnd; y++ {
			row := y * w
			for x := xStart; x <= xEnd; x++ {
				img[row+x] = 225
			}
		}
	}
	return img
}

// drawTexturedScene generates a deterministic 2D textured grayscale image with optional letterbox borders
// and a movable foreground rectangle in the center.
func drawTexturedScene(w, h int, roi ActiveROI, bgShiftX, bgShiftY int, fgCenterX, fgCenterY int) []uint8 {
	img := make([]uint8, w*h)
	for y := roi.Y0; y < roi.Y1; y++ {
		by := y - bgShiftY
		row := y * w
		for x := roi.X0; x < roi.X1; x++ {
			bx := x - bgShiftX
			// Rich multi-frequency 2D texture across the background so border blocks have strong gradients.
			v1 := math.Sin(float64(bx)*0.19) * math.Cos(float64(by)*0.17)
			v2 := math.Sin(float64(bx+by)*0.11) * 0.5
			checker := 0.0
			if ((bx>>3)+(by>>3))&1 == 0 {
				checker = 26.0
			}
			val := 120.0 + 48.0*v1 + 28.0*v2 + checker
			if val < 10 {
				val = 10
			} else if val > 245 {
				val = 245
			}
			img[row+x] = uint8(math.Round(val))
		}
	}

	// Draw a large, high-contrast foreground object in the center region.
	fgHalfW, fgHalfH := 42, 42
	for y := maxInt(roi.Y0, fgCenterY-fgHalfH); y < minInt(roi.Y1, fgCenterY+fgHalfH); y++ {
		row := y * w
		for x := maxInt(roi.X0, fgCenterX-fgHalfW); x < minInt(roi.X1, fgCenterX+fgHalfW); x++ {
			if ((x-fgCenterX)+(y-fgCenterY))%6 == 0 {
				img[row+x] = 240
			} else {
				img[row+x] = 20
			}
		}
	}
	return img
}

func makeScorerTrackObs(tsNS int64, cx, cy, r float64, measured bool) TrackObservation {
	return TrackObservation{
		TimestampNS:   tsNS,
		Measured:      measured,
		MajorRadiusPx: r,
		AxisRatio:     0.85,
		Box: model.DetectionBox{
			X1: cx - r*0.85,
			Y1: cy - r,
			X2: cx + r*0.85,
			Y2: cy + r,
		},
	}
}

func TestStructureScorerDiscriminationAndRankImpact(t *testing.T) {
	cfg := DefaultConfig()
	scorer := NewStructureScorer(cfg)

	const w, h = 320, 240
	roi := ActiveROI{X0: 0, Y0: 0, X1: w, Y1: h, CenterX: 160, CenterY: 120, Valid: true}

	// 1. Real oblique barbell plate with visible hub and horizontal sleeve.
	plateImg := drawBarbellPlateScene(w, h, 160, 120, 42, 0.78, true, true)
	realPlate := RawCandidate{
		CX:            160,
		CY:            120,
		MajorRadiusPx: 42,
		AxisRatio:     0.78,
		EdgeScore:     0.64,
		SectorSupport: [12]float64{0.85, 0.82, 0.88, 0.84, 0.80, 0.86, 0.85, 0.83, 0.87, 0.84, 0.81, 0.86},
		HubScore:      0.82,
		HubVisibility: 0.90,
	}

	// 2. Side-on barbell plate where the hub is completely invisible (HubVisibility < HubMinVisibility).
	sideNoHubImg := drawBarbellPlateScene(w, h, 160, 120, 42, 0.96, false, false)
	sideNoHub := RawCandidate{
		CX:            160,
		CY:            120,
		MajorRadiusPx: 42,
		AxisRatio:     0.96,
		EdgeScore:     0.62,
		SectorSupport: [12]float64{0.84, 0.81, 0.86, 0.85, 0.80, 0.83, 0.84, 0.82, 0.85, 0.83, 0.80, 0.84},
		HubScore:      0.0,
		HubVisibility: 0.0,
	}

	// 3. Partially occluded barbell plate (3 contiguous bottom sectors occluded, 9 contiguous active).
	partialPlate := RawCandidate{
		CX:            160,
		CY:            120,
		MajorRadiusPx: 42,
		AxisRatio:     0.82,
		EdgeScore:     0.58,
		SectorSupport: [12]float64{0.80, 0.04, 0.05, 0.06, 0.78, 0.82, 0.84, 0.81, 0.83, 0.85, 0.80, 0.79},
		HubScore:      0.72,
		HubVisibility: 0.80,
	}

	// 4. Window pane rectangular / cross contour: only 4 isolated sectors strong, high raw EdgeScore.
	uniformImg := make([]uint8, w*h)
	for i := range uniformImg {
		uniformImg[i] = 130
	}
	windowCross := RawCandidate{
		CX:            160,
		CY:            120,
		MajorRadiusPx: 42,
		AxisRatio:     0.90,
		EdgeScore:     0.74, // Artificially high raw edge contrast from straight window bars
		SectorSupport: [12]float64{0.92, 0.04, 0.03, 0.90, 0.05, 0.03, 0.91, 0.04, 0.03, 0.89, 0.04, 0.05},
		HubScore:      0.10,
		HubVisibility: 0.85,
	}

	// 5. Fan with 6 alternating spokes/blades and a central motor hub, high raw EdgeScore.
	fanSpokes := RawCandidate{
		CX:            160,
		CY:            120,
		MajorRadiusPx: 42,
		AxisRatio:     0.95,
		EdgeScore:     0.70,
		SectorSupport: [12]float64{0.82, 0.06, 0.80, 0.05, 0.81, 0.07, 0.83, 0.06, 0.79, 0.05, 0.82, 0.06},
		HubScore:      0.65,
		HubVisibility: 0.90,
	}

	bReal := scorer.Score(plateImg, w, h, roi, realPlate)
	bSide := scorer.Score(sideNoHubImg, w, h, roi, sideNoHub)
	bPartial := scorer.Score(plateImg, w, h, roi, partialPlate)
	bWindow := scorer.Score(uniformImg, w, h, roi, windowCross)
	bFan := scorer.Score(uniformImg, w, h, roi, fanSpokes)

	if bReal.SleeveAxisScore < 0.65 {
		t.Fatalf("expected strong SleeveAxisScore for barbell plate with horizontal bar, got %.3f", bReal.SleeveAxisScore)
	}
	if bReal.Total < 0.85 {
		t.Fatalf("expected high Total for real barbell plate, got %.3f (breakdown=%+v)", bReal.Total, bReal)
	}

	// Verify adaptive hub down-weighting on hub-invisible side-on plate.
	if math.Abs(bSide.HubWeightUsed-minHubWeight) > 1e-6 {
		t.Fatalf("expected HubWeightUsed=%.3f when HubVisibility=0, got %.3f", minHubWeight, bSide.HubWeightUsed)
	}
	if bSide.Total < 0.80 {
		t.Fatalf("expected side-on plate with invisible hub to remain high-scoring (>=0.80), got %.3f (breakdown=%+v)", bSide.Total, bSide)
	}

	// Verify smooth linear interpolation of HubWeightUsed at half of HubMinVisibility.
	halfVisCand := sideNoHub
	halfVisCand.HubVisibility = cfg.HubMinVisibility * 0.5
	bHalfVis := scorer.Score(sideNoHubImg, w, h, roi, halfVisCand)
	expectedHalfWeight := 0.5 * (minHubWeight + defaultHubWeight)
	if math.Abs(bHalfVis.HubWeightUsed-expectedHalfWeight) > 1e-6 {
		t.Fatalf("expected linear HubWeightUsed=%.4f at half HubMinVisibility, got %.4f", expectedHalfWeight, bHalfVis.HubWeightUsed)
	}

	// Verify partially occluded plate stays well above window pane and fan spokes.
	if bPartial.Total < 0.65 {
		t.Fatalf("expected partially occluded plate Total >= 0.65, got %.3f (breakdown=%+v)", bPartial.Total, bPartial)
	}
	if bWindow.Total > 0.35 {
		t.Fatalf("expected window cross contour Total <= 0.35, got %.3f (breakdown=%+v)", bWindow.Total, bWindow)
	}
	if bFan.Total > 0.42 {
		t.Fatalf("expected fan spokes Total <= 0.42, got %.3f (breakdown=%+v)", bFan.Total, bFan)
	}
	if !(bReal.Total > bPartial.Total && bPartial.Total > bFan.Total && bPartial.Total > bWindow.Total) {
		t.Fatalf("unexpected score ordering: real=%.3f partial=%.3f fan=%.3f window=%.3f",
			bReal.Total, bPartial.Total, bFan.Total, bWindow.Total)
	}

	// Verify RankImpactFromEdge records the promotion of genuine plates over higher-edge clutter.
	cands := []RawCandidate{windowCross, fanSpokes, realPlate, sideNoHub, partialPlate}
	breakdowns := []StructureBreakdown{bWindow, bFan, bReal, bSide, bPartial}
	changes := RankImpactFromEdge(cands, breakdowns, 0.55)
	if len(changes) != len(cands) {
		t.Fatalf("expected %d rank changes, got %d", len(cands), len(changes))
	}

	// Before structure scoring: windowCross (idx 0) was Rank 0, fanSpokes (idx 1) was Rank 1, realPlate (idx 2) was Rank 2.
	if changes[0].BeforeRank != 0 || changes[0].RankDelta >= 0 {
		t.Fatalf("expected windowCross to be demoted from rank 0, got %+v", changes[0])
	}
	if changes[1].BeforeRank != 1 || changes[1].RankDelta >= 0 {
		t.Fatalf("expected fanSpokes to be demoted from rank 1, got %+v", changes[1])
	}
	if changes[2].AfterRank != 0 || changes[2].RankDelta <= 0 {
		t.Fatalf("expected realPlate to be promoted to rank 0, got %+v", changes[2])
	}
	if changes[3].AfterRank > 1 || changes[3].RankDelta <= 0 {
		t.Fatalf("expected sideNoHub plate to be promoted into top 2, got %+v", changes[3])
	}
}

func TestStructureScorerPerspectiveAndZeroAlloc(t *testing.T) {
	cfg := DefaultConfig()
	scorer := NewStructureScorer(cfg)
	const w, h = 320, 240
	roi := ActiveROI{X0: 0, Y0: 0, X1: w, Y1: h, CenterX: 160, CenterY: 120, Valid: true}
	img := drawBarbellPlateScene(w, h, 160, 120, 40, 0.85, true, true)

	good := RawCandidate{
		CX: 160, CY: 120, MajorRadiusPx: 40, AxisRatio: 0.85,
		SectorSupport: [12]float64{0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8},
		HubScore:      0.8, HubVisibility: 0.9,
	}
	extremeAxis := good
	extremeAxis.AxisRatio = 0.22 // Far below plausible [0.45, 1.0]

	borderClipped := good
	borderClipped.CX = 8 // Severely clipped at left border

	bGood := scorer.Score(img, w, h, roi, good)
	bExtreme := scorer.Score(img, w, h, roi, extremeAxis)
	bClipped := scorer.Score(img, w, h, roi, borderClipped)

	if bGood.PerspectiveScore < 0.95 {
		t.Fatalf("expected good perspective score >= 0.95, got %.3f", bGood.PerspectiveScore)
	}
	if bExtreme.PerspectiveScore > 0.30 {
		t.Fatalf("expected extreme axis ratio to have low perspective score (<=0.30), got %.3f", bExtreme.PerspectiveScore)
	}
	if bClipped.PerspectiveScore >= bGood.PerspectiveScore-0.10 {
		t.Fatalf("expected border-clipped candidate perspective (%.3f) significantly below centered (%.3f)",
			bClipped.PerspectiveScore, bGood.PerspectiveScore)
	}

	allocs := testing.AllocsPerRun(50, func() {
		_ = scorer.Score(img, w, h, roi, good)
	})
	if allocs > 0 {
		t.Fatalf("expected 0 heap allocs per StructureScorer.Score call, got %.1f", allocs)
	}
}

func TestGlobalMotionEstimatorBackgroundShiftWithForegroundDistractor(t *testing.T) {
	const w, h = 320, 240
	// Include letterbox margins to verify ActiveROI border placement.
	roi := ActiveROI{X0: 20, Y0: 16, X1: 300, Y1: 224, CenterX: 160, CenterY: 120, Valid: true}

	frame0 := drawTexturedScene(w, h, roi, 0, 0, 160, 120)
	// Global camera shift (+3px, -2px) while center foreground object moves (-12px, +10px) opposite.
	frame1 := drawTexturedScene(w, h, roi, 3, -2, 160-12, 120+10)
	// Second step: shift another (-4px, +5px) while foreground moves opposite (+12px, -12px).
	frame2 := drawTexturedScene(w, h, roi, 3-4, -2+5, 160, 120-2)

	est := NewGlobalMotionEstimator()

	if dx, dy, valid := est.Estimate(frame0, w, h, roi); valid || dx != 0 || dy != 0 {
		t.Fatalf("first frame should return (0,0,false), got (%.2f, %.2f, %v)", dx, dy, valid)
	}

	dx1, dy1, valid1 := est.Estimate(frame1, w, h, roi)
	if !valid1 {
		t.Fatalf("expected valid global motion on frame1")
	}
	if math.Abs(dx1-3.0) > 1.0 || math.Abs(dy1-(-2.0)) > 1.0 {
		t.Fatalf("expected global shift ~(3, -2) within 1px, got (%.2f, %.2f)", dx1, dy1)
	}

	dx2, dy2, valid2 := est.Estimate(frame2, w, h, roi)
	if !valid2 {
		t.Fatalf("expected valid global motion on frame2")
	}
	if math.Abs(dx2-(-4.0)) > 1.0 || math.Abs(dy2-5.0) > 1.0 {
		t.Fatalf("expected global shift ~(-4, 5) within 1px, got (%.2f, %.2f)", dx2, dy2)
	}

	// Verify Reset clears previous frame state cleanly.
	est.Reset()
	if _, _, valid := est.Estimate(frame0, w, h, roi); valid {
		t.Fatalf("expected valid=false immediately after Reset")
	}
	if dx, dy, valid := est.Estimate(frame1, w, h, roi); !valid || math.Abs(dx-3.0) > 1.0 || math.Abs(dy-(-2.0)) > 1.0 {
		t.Fatalf("expected accurate recovery after Reset, got (%.2f, %.2f, %v)", dx, dy, valid)
	}

	// Verify steady-state zero heap allocations per frame.
	allocs := testing.AllocsPerRun(20, func() {
		_, _, _ = est.Estimate(frame1, w, h, roi)
	})
	if allocs > 0 {
		t.Fatalf("expected 0 heap allocs per GlobalMotionEstimator.Estimate call after warmup, got %.1f", allocs)
	}
}

func TestMotionScorerScenarios(t *testing.T) {
	cfg := DefaultConfig()
	cfg.EnableShoulderAssist = false
	scorer := NewMotionScorer(cfg)

	const (
		numFrames = 66 // ~2.2 seconds at 30 FPS
		dtNS      = int64(33333333)
		plateR    = 36.0
	)

	var (
		squatObs      []TrackObservation
		bgCamObs      []TrackObservation
		stationaryObs []TrackObservation
		jitterFanObs  []TrackObservation
		horizObs      []TrackObservation
	)

	camX, camY := 0.0, 0.0
	for i := 0; i < numFrames; i++ {
		ts := int64(i) * dtNS
		// Mild continuous camera drift/shake across the clip.
		dxCam := 0.0
		dyCam := 0.0
		if i > 0 {
			dxCam = 1.2 * math.Sin(float64(i)*0.25)
			dyCam = 0.9 * math.Cos(float64(i)*0.20)
		}
		scorer.UpdateGlobalMotion(dxCam, dyCam, ts)
		camX += dxCam
		camY += dyCam

		// 1. Barbell doing a smooth vertical squat (120px down, then 120px up) plus camera motion.
		phase := float64(i) / float64(numFrames-1) // 0..1
		squatWorldY := 140.0 + 120.0*math.Sin(math.Pi*phase)
		squatWorldX := 300.0 + 6.0*math.Sin(math.Pi*phase)
		squatObs = append(squatObs, makeScorerTrackObs(ts, squatWorldX+camX, squatWorldY+camY, plateR, true))

		// 2. Static background object moving purely with camera drift in image space.
		bgCamObs = append(bgCamObs, makeScorerTrackObs(ts, 120.0+camX, 110.0+camY, plateR, true))

		// 3. Stationary spare plate on rack (compensating camera jitter to exact static world point).
		stationaryObs = append(stationaryObs, makeScorerTrackObs(ts, 500.0+camX, 320.0+camY, plateR, true))

		// 4. High-frequency oscillating / spinning fan distractor (rapid reversals + circular swirl).
		fanWorldX := 220.0 + 18.0*math.Cos(float64(i)*1.35)
		fanWorldY := 180.0 + 18.0*math.Sin(float64(i)*1.35)
		jitterFanObs = append(jitterFanObs, makeScorerTrackObs(ts, fanWorldX+camX, fanWorldY+camY, plateR, true))

		// 5. Smooth horizontal distractor (person walking across background).
		horizWorldX := 100.0 + 160.0*phase
		horizWorldY := 200.0 + 3.0*math.Sin(math.Pi*phase)
		horizObs = append(horizObs, makeScorerTrackObs(ts, horizWorldX+camX, horizWorldY+camY, plateR, true))
	}

	nowNS := int64(numFrames-1) * dtNS
	bSquat := scorer.ScoreTrack(squatObs, 0, nowNS)
	bBgCam := scorer.ScoreTrack(bgCamObs, 0, nowNS)
	bStatic := scorer.ScoreTrack(stationaryObs, 0, nowNS)
	bFan := scorer.ScoreTrack(jitterFanObs, 0, nowNS)
	bHoriz := scorer.ScoreTrack(horizObs, 0, nowNS)

	if !bSquat.SufficientEvidence || bSquat.Total < 0.70 {
		t.Fatalf("expected high score for vertical barbell squat, got %+v", bSquat)
	}
	if bSquat.VerticalRatio < 0.90 || bSquat.ContinuityScore < 0.70 || bSquat.OscillationPenalty > 0.20 {
		t.Fatalf("expected clean vertical continuous squat metrics, got %+v", bSquat)
	}
	if bSquat.ShoulderCorr != 0 {
		t.Fatalf("expected ShoulderCorr strictly 0 when EnableShoulderAssist=false, got %.4f", bSquat.ShoulderCorr)
	}

	if bBgCam.SufficientEvidence || bBgCam.Total > 0.12 {
		t.Fatalf("expected background object following camera drift to be rejected after compensation, got %+v", bBgCam)
	}
	if bStatic.SufficientEvidence || bStatic.Total > 0.12 {
		t.Fatalf("expected stationary spare plate to have low score and SufficientEvidence=false, got %+v", bStatic)
	}
	if bFan.OscillationPenalty < 0.55 || bFan.Total > 0.25 {
		t.Fatalf("expected high-frequency fan/jitter to be heavily penalized, got %+v", bFan)
	}
	if bHoriz.VerticalRatio > 0.05 || bHoriz.Total > 0.20 {
		t.Fatalf("expected horizontal distractor to score low, got %+v", bHoriz)
	}

	// Verify zero heap allocations on ScoreTrack.
	allocs := testing.AllocsPerRun(50, func() {
		_ = scorer.ScoreTrack(squatObs, 0, nowNS)
	})
	if allocs > 0 {
		t.Fatalf("expected 0 heap allocs per MotionScorer.ScoreTrack call, got %.1f", allocs)
	}
}

func TestMotionScorerCameraTranslationCompensation(t *testing.T) {
	cfg := DefaultConfig()
	scorer := NewMotionScorer(cfg)

	const dtNS = int64(33333333)
	var bgObs []TrackObservation
	camX, camY := 0.0, 0.0
	for i := 0; i < 40; i++ {
		ts := int64(i) * dtNS
		if i > 0 {
			// Large monotonic camera pan (+3px, -2px) per frame => total (~117px, -78px) in image coords.
			scorer.UpdateGlobalMotion(3.0, -2.0, ts)
			camX += 3.0
			camY -= 2.0
		}
		bgObs = append(bgObs, makeScorerTrackObs(ts, 100.0+camX, 250.0+camY, 36.0, true))
	}

	b := scorer.ScoreTrack(bgObs, 0, int64(39)*dtNS)
	if b.NetDispPx > 0.5 || b.SufficientEvidence || b.Total > 0.05 {
		t.Fatalf("expected large camera pan to cancel completely for static background object, got %+v", b)
	}
}

func TestMotionScorerPauseProtection(t *testing.T) {
	cfg := DefaultConfig()
	scorer := NewMotionScorer(cfg)

	const (
		dtNS   = int64(100 * time.Millisecond) // 10 Hz for compact timestamps
		plateR = 36.0
	)

	// Build 1.2s of vertical movement followed by 3.3s of stationary pause.
	var obs []TrackObservation
	for i := 0; i < 46; i++ {
		ts := int64(i) * dtNS
		var y float64
		if i <= 12 {
			y = 120.0 + float64(i)*10.0 // Moves 120px down during t=0.0..1.2s
		} else {
			y = 240.0 // Stationary pause at bottom/lockout starting after t=1.2s
		}
		obs = append(obs, makeScorerTrackObs(ts, 200.0, y, plateR, true))
	}

	// At t=3.6s (2.4s into pause, < 2.5s): raw motion has almost left the 2.5s window,
	// so pause protection must preserve the majority of prevScore=0.82.
	nearExpiryPauseTS := int64(36) * dtNS
	bNearExpiry := scorer.ScoreTrack(obs[:37], 0.82, nearExpiryPauseTS)
	if !bNearExpiry.PausePreserved {
		t.Fatalf("expected PausePreserved=true during 2.4s pause, got %+v", bNearExpiry)
	}
	if bNearExpiry.Total < 0.60 {
		t.Fatalf("expected majority of prevScore=0.82 preserved (>=0.60), got %.3f", bNearExpiry.Total)
	}

	// Also test truncated observation slice containing 1.1s of stationary frames with prevScore=0.80.
	shortPauseTS := int64(24) * dtNS
	bShortTrunc := scorer.ScoreTrack(obs[13:25], 0.80, shortPauseTS)
	if !bShortTrunc.PausePreserved || bShortTrunc.Total < 0.65 {
		t.Fatalf("expected PausePreserved=true on 1.1s stationary slice with strong prevScore, got %+v", bShortTrunc)
	}

	// At t=4.2s (3.0s into pause, >= 2.5s): pause protection expires and score drops.
	longPauseTS := int64(42) * dtNS
	bLong := scorer.ScoreTrack(obs[:43], 0.82, longPauseTS)
	if bLong.PausePreserved {
		t.Fatalf("expected PausePreserved=false after 3.0s stationary pause, got %+v", bLong)
	}
	if bLong.Total > 0.15 {
		t.Fatalf("expected expired pause score <= 0.15, got %.3f", bLong.Total)
	}

	// With weak prevScore (< 0.45), pause protection must not trigger.
	bLowPrev := scorer.ScoreTrack(obs[13:25], 0.30, shortPauseTS)
	if bLowPrev.PausePreserved {
		t.Fatalf("expected PausePreserved=false when prevScore < 0.45, got %+v", bLowPrev)
	}
}

func TestMotionScorerShoulderAssistToggleAndRateLimit(t *testing.T) {
	cfgOff := DefaultConfig()
	cfgOff.EnableShoulderAssist = false

	cfgOn := DefaultConfig()
	cfgOn.EnableShoulderAssist = true
	cfgOn.ShoulderAssistMaxHz = 6.0

	scorerOff := NewMotionScorer(cfgOff)
	scorerOn := NewMotionScorer(cfgOn)

	const (
		numFrames = 60 // 2.0s at 30 FPS
		dtNS      = int64(33333333)
		plateR    = 36.0
		lifterID  = 7
	)

	var barbellObs []TrackObservation
	var antiPhaseObs []TrackObservation

	for i := 0; i < numFrames; i++ {
		ts := int64(i) * dtNS
		phase := float64(i) / float64(numFrames-1)
		// Squat trajectory: barbell and lifter shoulders move vertically in sync.
		barY := 140.0 + 100.0*math.Sin(math.Pi*phase)
		shY := 175.0 + 92.0*math.Sin(math.Pi*phase)

		barbellObs = append(barbellObs, makeScorerTrackObs(ts, 260.0, barY, plateR, true))
		// Unrelated object moving vertically in opposite phase.
		antiY := 240.0 - 100.0*math.Sin(math.Pi*phase)
		antiPhaseObs = append(antiPhaseObs, makeScorerTrackObs(ts, 420.0, antiY, plateR, true))

		people := []PersonCandidate{
			{
				ID:            lifterID,
				Score:         0.95,
				LeftShoulder:  model.Keypoint{ID: 5, X: 295, Y: shY, Confidence: 0.92},
				RightShoulder: model.Keypoint{ID: 6, X: 335, Y: shY + 2, Confidence: 0.90},
			},
			{
				ID:            99, // Bystander moving differently; must be ignored
				Score:         0.90,
				LeftShoulder:  model.Keypoint{ID: 5, X: 50, Y: 200.0, Confidence: 0.90},
				RightShoulder: model.Keypoint{ID: 6, X: 90, Y: 200.0, Confidence: 0.90},
			},
		}

		scorerOff.UpdateShoulderMotion(people, lifterID, ts)
		scorerOn.UpdateShoulderMotion(people, lifterID, ts)
	}

	// Verify 6 Hz rate limiting kept shoulder samples strictly bounded over 2.0s (<= 13 samples, not 59).
	if scorerOn.shoulderCount < 8 || scorerOn.shoulderCount > 13 {
		t.Fatalf("expected 6Hz rate-limited shoulder velocity count in [8, 13] over 2.0s, got %d", scorerOn.shoulderCount)
	}
	if scorerOff.shoulderCount != 0 {
		t.Fatalf("expected 0 shoulder samples stored when EnableShoulderAssist=false, got %d", scorerOff.shoulderCount)
	}

	nowNS := int64(numFrames-1) * dtNS
	bOff := scorerOff.ScoreTrack(barbellObs, 0, nowNS)
	bOn := scorerOn.ScoreTrack(barbellObs, 0, nowNS)
	bAnti := scorerOn.ScoreTrack(antiPhaseObs, 0, nowNS)

	if bOff.ShoulderCorr != 0 {
		t.Fatalf("expected ShoulderCorr=0 when disabled, got %.4f", bOff.ShoulderCorr)
	}
	if bOn.ShoulderCorr < 0.85 {
		t.Fatalf("expected strong positive ShoulderCorr (>=0.85) for synchronized barbell, got %.4f", bOn.ShoulderCorr)
	}
	gain := bOn.Total - bOff.Total
	if gain <= 0.05 || gain > shoulderBonusCap+1e-6 {
		t.Fatalf("expected bounded positive shoulder assist gain in (0.05, %.2f], got %.4f (off=%.4f on=%.4f)",
			shoulderBonusCap, gain, bOff.Total, bOn.Total)
	}
	if bAnti.ShoulderCorr > -0.80 {
		t.Fatalf("expected negative ShoulderCorr for anti-phase distractor, got %.4f", bAnti.ShoulderCorr)
	}
	if bAnti.Total > bOff.Total+1e-6 {
		t.Fatalf("anti-phase distractor must not receive positive shoulder boost (anti=%.4f off=%.4f)", bAnti.Total, bOff.Total)
	}
}
