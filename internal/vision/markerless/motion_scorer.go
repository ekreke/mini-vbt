package markerless

import (
	"math"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// GlobalMotionEstimator block-matching parameters.
	gmeBlockSize          = 16
	gmeSearchRadius       = 6
	gmeMaxRefBlocks       = 24
	gmeMinValidBlocks     = 3
	gmeMinBlockRange      = 12
	gmeMaxMeanSADResidual = 22.0

	// MotionScorer temporal window and threshold parameters.
	motionWindowNS       = int64(2500 * time.Millisecond)
	pausePrevScoreMin    = 0.45
	minDispDiameterRatio = 0.18
	minDispFloorPx       = 6.0
	maxMotionStackPoints = 128
	shoulderHistCap      = 64
	shoulderMinConf      = 0.25
	shoulderBonusCap     = 0.12
	pureVisionScoreCap   = 0.88
)

type refBlock struct {
	x int
	y int
}

// GlobalMotionEstimator estimates frame-to-frame camera global translation (dx, dy)
// using sparse 16x16 border reference blocks and 2-step coarse-to-fine integer SAD matching.
type GlobalMotionEstimator struct {
	width    int
	height   int
	prevGray []uint8
	hasPrev  bool

	roiCached ActiveROI
	blocks    [gmeMaxRefBlocks]refBlock
	numBlocks int

	// Preallocated scratch buffers for median computation (zero per-frame heap allocation).
	dxBuf [gmeMaxRefBlocks]float64
	dyBuf [gmeMaxRefBlocks]float64
}

// NewGlobalMotionEstimator constructs a GlobalMotionEstimator with reusable buffers.
func NewGlobalMotionEstimator() *GlobalMotionEstimator {
	return &GlobalMotionEstimator{}
}

// Reset clears previous frame state while preserving allocated grayscale capacity.
func (g *GlobalMotionEstimator) Reset() {
	g.hasPrev = false
	g.numBlocks = 0
	g.roiCached = ActiveROI{}
}

// Estimate computes the background translation (dx, dy) from the previous frame to gray
// such that a static background pixel at (x, y) in the previous frame appears at (x+dx, y+dy)
// in the current frame.
func (g *GlobalMotionEstimator) Estimate(gray []uint8, width, height int, roi ActiveROI) (dx, dy float64, valid bool) {
	if width < gmeBlockSize+2*gmeSearchRadius+2 || height < gmeBlockSize+2*gmeSearchRadius+2 || len(gray) < width*height {
		return 0, 0, false
	}

	size := width * height
	dimChanged := g.width != width || g.height != height
	if dimChanged {
		g.width = width
		g.height = height
		if cap(g.prevGray) < size {
			g.prevGray = make([]uint8, size)
		} else {
			g.prevGray = g.prevGray[:size]
		}
		g.hasPrev = false
		g.numBlocks = 0
	}

	effROI := roi
	if !effROI.Valid {
		effROI = ActiveROI{
			X0:      0,
			Y0:      0,
			X1:      width,
			Y1:      height,
			CenterX: float64(width) * 0.5,
			CenterY: float64(height) * 0.5,
			Valid:   true,
		}
	}

	if g.numBlocks == 0 || g.roiCached != effROI {
		g.buildRefBlocks(width, height, effROI)
		g.roiCached = effROI
	}

	if !g.hasPrev {
		copy(g.prevGray, gray[:size])
		g.hasPrev = true
		return 0, 0, false
	}

	prev := g.prevGray
	curr := gray[:size]
	validCount := 0

	for bi := 0; bi < g.numBlocks; bi++ {
		bx := g.blocks[bi].x
		by := g.blocks[bi].y

		// Skip untextured flat blocks whose SAD is ambiguous across all shifts.
		if !blockHasTexture(prev, width, bx, by) {
			continue
		}

		// Step 1 (coarse): 2px stride search over [-6, +6] using 2x2 low-pass cell sums
		// to prevent aliasing on fine textures while keeping search cost minimal.
		bestCoarseDX, bestCoarseDY := 0, 0
		bestCoarseSAD := math.MaxInt
		for sy := -gmeSearchRadius; sy <= gmeSearchRadius; sy += 2 {
			for sx := -gmeSearchRadius; sx <= gmeSearchRadius; sx += 2 {
				sad := blockSADCoarse2x2(prev, curr, width, bx, by, sx, sy)
				if sad < bestCoarseSAD || (sad == bestCoarseSAD && sx*sx+sy*sy < bestCoarseDX*bestCoarseDX+bestCoarseDY*bestCoarseDY) {
					bestCoarseSAD = sad
					bestCoarseDX = sx
					bestCoarseDY = sy
				}
			}
		}

		// Step 2 (fine): exact 1px full 16x16 integer SAD in [-1, +1] around coarse best.
		bestDX, bestDY := bestCoarseDX, bestCoarseDY
		bestSAD := math.MaxInt
		for fy := -1; fy <= 1; fy++ {
			sy := bestCoarseDY + fy
			if sy < -gmeSearchRadius || sy > gmeSearchRadius {
				continue
			}
			for fx := -1; fx <= 1; fx++ {
				sx := bestCoarseDX + fx
				if sx < -gmeSearchRadius || sx > gmeSearchRadius {
					continue
				}
				sad := blockSADFull(prev, curr, width, bx, by, sx, sy)
				if sad < bestSAD || (sad == bestSAD && sx*sx+sy*sy < bestDX*bestDX+bestDY*bestDY) {
					bestSAD = sad
					bestDX = sx
					bestDY = sy
				}
			}
		}

		meanResidual := float64(bestSAD) / float64(gmeBlockSize*gmeBlockSize)
		if meanResidual > gmeMaxMeanSADResidual {
			continue
		}

		g.dxBuf[validCount] = float64(bestDX)
		g.dyBuf[validCount] = float64(bestDY)
		validCount++
	}

	copy(g.prevGray, curr)

	if validCount < gmeMinValidBlocks {
		return 0, 0, false
	}

	dx = medianFloatSlice(g.dxBuf[:validCount])
	dy = medianFloatSlice(g.dyBuf[:validCount])
	return dx, dy, true
}

// buildRefBlocks distributes 20 fixed 16x16 reference blocks uniformly along the 4 edges
// of the active ROI, avoiding the foreground motion area in the frame center.
func (g *GlobalMotionEstimator) buildRefBlocks(width, height int, roi ActiveROI) {
	g.numBlocks = 0
	margin := gmeSearchRadius + 2
	minX := maxInt(roi.X0+margin, gmeSearchRadius)
	maxX := minInt(roi.X1-margin-gmeBlockSize, width-gmeSearchRadius-gmeBlockSize)
	minY := maxInt(roi.Y0+margin, gmeSearchRadius)
	maxY := minInt(roi.Y1-margin-gmeBlockSize, height-gmeSearchRadius-gmeBlockSize)
	if minX > maxX || minY > maxY {
		return
	}

	addBlock := func(x, y int) {
		if g.numBlocks >= gmeMaxRefBlocks {
			return
		}
		g.blocks[g.numBlocks] = refBlock{x: x, y: y}
		g.numBlocks++
	}

	const horizCount = 6
	for i := 0; i < horizCount; i++ {
		t := float64(i) / float64(horizCount-1)
		x := minX + int(math.Round(t*float64(maxX-minX)))
		addBlock(x, minY)
		addBlock(x, maxY)
	}

	const vertInnerCount = 4
	for i := 1; i <= vertInnerCount; i++ {
		t := float64(i) / float64(vertInnerCount+1)
		y := minY + int(math.Round(t*float64(maxY-minY)))
		addBlock(minX, y)
		addBlock(maxX, y)
	}
}

func blockHasTexture(img []uint8, width, bx, by int) bool {
	var minV uint8 = 255
	var maxV uint8 = 0
	gradSum := 0
	for ry := 0; ry < gmeBlockSize; ry += 2 {
		row := (by+ry)*width + bx
		rowNext := (by+ry+1)*width + bx
		for rx := 0; rx < gmeBlockSize; rx += 2 {
			v := img[row+rx]
			if v < minV {
				minV = v
			}
			if v > maxV {
				maxV = v
			}
			gradSum += absInt(int(img[row+rx+1])-int(v)) + absInt(int(img[rowNext+rx])-int(v))
		}
	}
	return int(maxV)-int(minV) >= gmeMinBlockRange && gradSum >= 128
}

func blockSADCoarse2x2(prev, curr []uint8, width, bx, by, sx, sy int) int {
	sad := 0
	for ry := 0; ry < gmeBlockSize; ry += 2 {
		pRow0 := (by+ry)*width + bx
		pRow1 := pRow0 + width
		cRow0 := (by+sy+ry)*width + (bx + sx)
		cRow1 := cRow0 + width
		for rx := 0; rx < gmeBlockSize; rx += 2 {
			pSum := int(prev[pRow0+rx]) + int(prev[pRow0+rx+1]) + int(prev[pRow1+rx]) + int(prev[pRow1+rx+1])
			cSum := int(curr[cRow0+rx]) + int(curr[cRow0+rx+1]) + int(curr[cRow1+rx]) + int(curr[cRow1+rx+1])
			sad += absInt(pSum - cSum)
		}
	}
	return sad
}

func blockSADFull(prev, curr []uint8, width, bx, by, sx, sy int) int {
	sad := 0
	for ry := 0; ry < gmeBlockSize; ry++ {
		pRow := (by+ry)*width + bx
		cRow := (by+sy+ry)*width + (bx + sx)
		for rx := 0; rx < gmeBlockSize; rx++ {
			sad += absInt(int(prev[pRow+rx]) - int(curr[cRow+rx]))
		}
	}
	return sad
}

// medianFloatSlice computes the median in-place via insertion sort (small N <= 24, zero alloc).
func medianFloatSlice(vals []float64) float64 {
	n := len(vals)
	if n == 0 {
		return 0
	}
	for i := 1; i < n; i++ {
		key := vals[i]
		j := i - 1
		for j >= 0 && vals[j] > key {
			vals[j+1] = vals[j]
			j--
		}
		vals[j+1] = key
	}
	mid := n / 2
	if n%2 == 1 {
		return vals[mid]
	}
	return 0.5 * (vals[mid-1] + vals[mid])
}

// MotionBreakdown records per-component motion evidence scores for a candidate track.
type MotionBreakdown struct {
	NetDispPx          float64 `json:"net_disp_px"`
	VerticalRatio      float64 `json:"vertical_ratio"`
	ContinuityScore    float64 `json:"continuity_score"`
	OscillationPenalty float64 `json:"oscillation_penalty"`
	PausePreserved     bool    `json:"pause_preserved"`
	ShoulderCorr       float64 `json:"shoulder_corr"`
	SufficientEvidence bool    `json:"sufficient_evidence"`
	Total              float64 `json:"total"`
}

type globalOffsetSample struct {
	tsNS int64
	cumX float64
	cumY float64
	dx   float64
	dy   float64
}

type shoulderVelSample struct {
	prevTSNS int64
	tsNS     int64
	vy       float64
}

type motionPoint struct {
	tsNS int64
	wx   float64
	wy   float64
}

// MotionScorer evaluates background-compensated vertical barbell motion, continuity,
// oscillation suppression, pause protection, and optional low-rate shoulder correlation.
type MotionScorer struct {
	cfg Config

	// Ring buffer of cumulative camera global translation offsets.
	globalHist  []globalOffsetSample
	globalHead  int
	globalCount int
	cumCamX     float64
	cumCamY     float64

	// Preallocated low-rate shoulder velocity history (strictly for correlation weighting only).
	shoulderHist    [shoulderHistCap]shoulderVelSample
	shoulderHead    int
	shoulderCount   int
	hasPrevShoulder bool
	prevShoulderTS  int64
	prevShoulderY   float64
}

// NewMotionScorer constructs a MotionScorer with preallocated history buffers.
func NewMotionScorer(cfg Config) *MotionScorer {
	histCap := cfg.MaxHistoryFrames
	if histCap < 256 {
		histCap = 256
	}
	return &MotionScorer{
		cfg:        cfg,
		globalHist: make([]globalOffsetSample, histCap),
	}
}

// Reset clears accumulated camera motion and shoulder velocity histories without reallocating.
func (m *MotionScorer) Reset() {
	m.globalHead = 0
	m.globalCount = 0
	m.cumCamX = 0
	m.cumCamY = 0
	m.shoulderHead = 0
	m.shoulderCount = 0
	m.hasPrevShoulder = false
	m.prevShoulderTS = 0
	m.prevShoulderY = 0
}

// UpdateGlobalMotion appends one frame-to-frame camera translation delta (dx, dy) into the
// cumulative camera-jitter history.
func (m *MotionScorer) UpdateGlobalMotion(dx, dy float64, timestampNS int64) {
	if math.IsNaN(dx) || math.IsInf(dx, 0) || math.IsNaN(dy) || math.IsInf(dy, 0) {
		return
	}
	if m.globalCount > 0 {
		lastIdx := (m.globalHead + m.globalCount - 1) % len(m.globalHist)
		last := &m.globalHist[lastIdx]
		if timestampNS < last.tsNS {
			// Monotonicity broken (e.g. seek/restart): reset camera offset history.
			m.globalHead = 0
			m.globalCount = 0
			m.cumCamX = 0
			m.cumCamY = 0
		} else if timestampNS == last.tsNS {
			m.cumCamX += dx
			m.cumCamY += dy
			last.cumX = m.cumCamX
			last.cumY = m.cumCamY
			last.dx += dx
			last.dy += dy
			return
		}
	}

	m.cumCamX += dx
	m.cumCamY += dy
	sample := globalOffsetSample{
		tsNS: timestampNS,
		cumX: m.cumCamX,
		cumY: m.cumCamY,
		dx:   dx,
		dy:   dy,
	}
	capLen := len(m.globalHist)
	if m.globalCount < capLen {
		idx := (m.globalHead + m.globalCount) % capLen
		m.globalHist[idx] = sample
		m.globalCount++
	} else {
		m.globalHist[m.globalHead] = sample
		m.globalHead = (m.globalHead + 1) % capLen
	}
}

// UpdateShoulderMotion updates the low-rate vertical velocity history of the selected lifter's
// shoulder centroid, rate-limited by Config.ShoulderAssistMaxHz.
// Shoulder data is used strictly as a bounded correlation weight and never produces barbell
// coordinates or velocities.
func (m *MotionScorer) UpdateShoulderMotion(people []PersonCandidate, selectedLifterID int, timestampNS int64) {
	if !m.cfg.EnableShoulderAssist || m.cfg.ShoulderAssistMaxHz <= 0 || len(people) == 0 {
		return
	}

	minIntervalNS := int64(float64(time.Second) / m.cfg.ShoulderAssistMaxHz)
	if m.hasPrevShoulder {
		if timestampNS < m.prevShoulderTS {
			m.shoulderHead = 0
			m.shoulderCount = 0
			m.hasPrevShoulder = false
		} else if timestampNS-m.prevShoulderTS < minIntervalNS {
			return
		}
	}

	var lifter *PersonCandidate
	for i := range people {
		if people[i].ID == selectedLifterID {
			lifter = &people[i]
			break
		}
	}
	if lifter == nil {
		return
	}

	shoulderY, ok := extractLifterShoulderY(lifter)
	if !ok {
		return
	}

	// Subtract cumulative camera vertical offset so shoulder velocity is background-relative.
	_, camY, _ := m.cameraOffsetAt(timestampNS)
	relY := shoulderY - camY

	if m.hasPrevShoulder {
		dtSec := float64(timestampNS-m.prevShoulderTS) / 1e9
		if dtSec >= 0.02 && dtSec <= 1.25 {
			vy := (relY - m.prevShoulderY) / dtSec
			sample := shoulderVelSample{
				prevTSNS: m.prevShoulderTS,
				tsNS:     timestampNS,
				vy:       vy,
			}
			if m.shoulderCount < shoulderHistCap {
				idx := (m.shoulderHead + m.shoulderCount) % shoulderHistCap
				m.shoulderHist[idx] = sample
				m.shoulderCount++
			} else {
				m.shoulderHist[m.shoulderHead] = sample
				m.shoulderHead = (m.shoulderHead + 1) % shoulderHistCap
			}
		}
	}

	m.hasPrevShoulder = true
	m.prevShoulderTS = timestampNS
	m.prevShoulderY = relY
}

// ScoreTrack scores a candidate track's recent 2.5s background-compensated motion evidence,
// preserving score across brief pauses (< 2.5s) and optionally applying low-rate shoulder
// velocity correlation weighting.
func (m *MotionScorer) ScoreTrack(obs []TrackObservation, prevScore float64, nowNS int64) MotionBreakdown {
	if len(obs) == 0 {
		return MotionBreakdown{}
	}
	if nowNS <= 0 {
		nowNS = obs[len(obs)-1].TimestampNS
	}

	windowStartNS := nowNS - motionWindowNS

	// Collect camera-compensated measured points within the recent 2.5s window into a stack array.
	var pts [maxMotionStackPoints]motionPoint
	n := 0
	var radiusSum float64
	radiusCount := 0

	// First count measured points in window so we can stride cleanly if > maxMotionStackPoints.
	inWindowMeasured := 0
	for i := range obs {
		o := obs[i]
		if !o.Measured || o.TimestampNS < windowStartNS || o.TimestampNS > nowNS {
			continue
		}
		inWindowMeasured++
	}
	stride := 1
	if inWindowMeasured > maxMotionStackPoints {
		stride = (inWindowMeasured + maxMotionStackPoints - 1) / maxMotionStackPoints
	}

	seen := 0
	for i := range obs {
		o := obs[i]
		if !o.Measured || o.TimestampNS < windowStartNS || o.TimestampNS > nowNS {
			continue
		}
		seen++
		if stride > 1 && (seen-1)%stride != 0 && seen != inWindowMeasured {
			continue
		}
		if n >= maxMotionStackPoints {
			break
		}
		c := o.Box.Center()
		camX, camY, _ := m.cameraOffsetAt(o.TimestampNS)
		pts[n] = motionPoint{
			tsNS: o.TimestampNS,
			wx:   c.X - camX,
			wy:   c.Y - camY,
		}
		n++

		r := o.MajorRadiusPx
		if r <= 0 {
			r = 0.5 * o.Box.Height()
		}
		if r > 0 {
			radiusSum += r
			radiusCount++
		}
	}

	if n == 0 {
		return MotionBreakdown{}
	}

	majorDiameter := 40.0
	if radiusCount > 0 {
		majorDiameter = 2.0 * (radiusSum / float64(radiusCount))
	}
	if majorDiameter < 8.0 {
		majorDiameter = 8.0
	}

	dispThreshold := math.Max(minDispFloorPx, minDispDiameterRatio*majorDiameter)

	// Single-point window: check pause protection only.
	if n == 1 {
		var out MotionBreakdown
		m.applyPauseProtection(&out, obs, pts[:n], majorDiameter, prevScore, nowNS)
		return out
	}

	// Compute trajectory bounding span, extremal excursion, and total traveled path length.
	minX, maxX := pts[0].wx, pts[0].wx
	minY, maxY := pts[0].wy, pts[0].wy
	idxMinX, idxMaxX, idxMinY, idxMaxY := 0, 0, 0, 0
	totalPath := 0.0

	for i := 1; i < n; i++ {
		if pts[i].wx < minX {
			minX = pts[i].wx
			idxMinX = i
		}
		if pts[i].wx > maxX {
			maxX = pts[i].wx
			idxMaxX = i
		}
		if pts[i].wy < minY {
			minY = pts[i].wy
			idxMinY = i
		}
		if pts[i].wy > maxY {
			maxY = pts[i].wy
			idxMaxY = i
		}
		totalPath += math.Hypot(pts[i].wx-pts[i-1].wx, pts[i].wy-pts[i-1].wy)
	}

	// Approximate true trajectory diameter via extremal points (handles both 1-way lifts
	// and complete down-and-up repetitions whose endpoint displacement is near zero).
	extrema := [6]int{0, n - 1, idxMinX, idxMaxX, idxMinY, idxMaxY}
	netDisp := 0.0
	for i := 0; i < len(extrema); i++ {
		a := pts[extrema[i]]
		for j := i + 1; j < len(extrema); j++ {
			b := pts[extrema[j]]
			d := math.Hypot(b.wx-a.wx, b.wy-a.wy)
			if d > netDisp {
				netDisp = d
			}
		}
	}

	spanX := maxX - minX
	spanY := maxY - minY
	sufficient := netDisp >= dispThreshold

	// Evaluate step-level vertical energy ratio, velocity direction continuity, and reversals.
	var energyX, energyY float64
	var alignSum float64
	alignCount := 0
	reversals := 0
	prevDirSign := 0
	hasPrevVec := false
	var prevVX, prevVY float64

	// Aggregate steps across at least 45ms to suppress single-frame 1px quantization noise.
	const minStepNS = int64(45 * time.Millisecond)
	anchor := 0
	for i := 1; i < n; i++ {
		dtNS := pts[i].tsNS - pts[anchor].tsNS
		if dtNS < minStepNS && i < n-1 {
			continue
		}
		dx := pts[i].wx - pts[anchor].wx
		dy := pts[i].wy - pts[anchor].wy
		anchor = i
		if dtNS <= 0 {
			continue
		}
		stepDist := math.Hypot(dx, dy)
		energyX += dx * dx
		energyY += dy * dy

		if stepDist < 1.5 {
			continue
		}
		dtSec := float64(dtNS) / 1e9
		vx := dx / dtSec
		vy := dy / dtSec

		if hasPrevVec {
			magPrev := math.Hypot(prevVX, prevVY)
			magCurr := math.Hypot(vx, vy)
			if magPrev > 1e-6 && magCurr > 1e-6 {
				cosSim := (prevVX*vx + prevVY*vy) / (magPrev * magCurr)
				alignSum += 0.5 * (clampFloat(cosSim, -1, 1) + 1.0)
				alignCount++
			}
		}
		prevVX, prevVY = vx, vy
		hasPrevVec = true

		if math.Abs(vy) >= 18.0 {
			sign := 1
			if vy < 0 {
				sign = -1
			}
			if prevDirSign != 0 && sign != prevDirSign {
				reversals++
			}
			prevDirSign = sign
		}
	}

	stepVertRatio := 0.0
	if energyX+energyY > 1e-6 {
		stepVertRatio = energyY / (energyX + energyY)
	}
	spanVertRatio := 0.0
	if spanX*spanX+spanY*spanY > 1e-6 {
		spanVertRatio = (spanY * spanY) / (spanX*spanX + spanY*spanY)
	}
	verticalRatio := clampFloat(0.50*stepVertRatio+0.50*spanVertRatio, 0, 1)

	// Path efficiency distinguishes smooth lifts / full reciprocating reps (ratio >= 0.40)
	// from high-frequency jitter or spinning fan blades (ratio << 0.25).
	pathRatio := 0.0
	if totalPath > 1e-6 {
		pathRatio = clampFloat(netDisp/totalPath, 0, 1)
	}
	pathScore := clampFloat(pathRatio/0.40, 0, 1)

	// Allow up to 2 smooth turnaround reversals inside a 2.5s window without penalty.
	excessReversals := maxInt(reversals-2, 0)
	revPenalty := clampFloat(float64(excessReversals)/6.0, 0, 1)
	jitterPenalty := clampFloat(1.0-pathScore, 0, 1)
	oscPenalty := clampFloat(0.55*revPenalty+0.45*jitterPenalty, 0, 1)

	rawContinuity := 0.0
	if alignCount > 0 {
		rawContinuity = clampFloat(alignSum/float64(alignCount), 0, 1)
	} else if sufficient {
		rawContinuity = pathScore
	}
	continuity := clampFloat(rawContinuity*(0.35+0.65*pathScore), 0, 1)

	// Displacement score ramps from 0.5*dispThreshold to 1.2*majorDiameter.
	dispScore := clampFloat((netDisp-0.5*dispThreshold)/(1.2*majorDiameter), 0, 1)

	// Gate combined score by vertical dominance and oscillation suppression.
	verticalGate := 0.15 + 0.85*verticalRatio
	rawVision := (0.35*dispScore + 0.35*verticalRatio + 0.30*continuity) * verticalGate * (1.0 - 0.78*oscPenalty)
	if !sufficient {
		rawVision *= 0.30 * clampFloat(netDisp/dispThreshold, 0, 1)
	}
	total := clampFloat(pureVisionScoreCap*rawVision, 0, pureVisionScoreCap)

	// Optional low-rate shoulder vertical velocity correlation assist (strictly 0 when disabled).
	shoulderCorr := 0.0
	if m.cfg.EnableShoulderAssist && sufficient {
		shoulderCorr = m.computeShoulderCorrelation(pts[:n], windowStartNS, nowNS)
		if shoulderCorr > 0 {
			total = clampFloat(total+shoulderBonusCap*shoulderCorr, 0, 1)
		}
	}

	out := MotionBreakdown{
		NetDispPx:          netDisp,
		VerticalRatio:      verticalRatio,
		ContinuityScore:    continuity,
		OscillationPenalty: oscPenalty,
		PausePreserved:     false,
		ShoulderCorr:       shoulderCorr,
		SufficientEvidence: sufficient,
		Total:              total,
	}

	m.applyPauseProtection(&out, obs, pts[:n], majorDiameter, prevScore, nowNS)
	return out
}

// applyPauseProtection retains the majority of a strong prior motion score (prevScore >= 0.45)
// while a candidate is briefly stationary (< 2.5s), without masking high-frequency oscillation.
func (m *MotionScorer) applyPauseProtection(
	out *MotionBreakdown,
	allObs []TrackObservation,
	windowPts []motionPoint,
	majorDiameter float64,
	prevScore float64,
	nowNS int64,
) {
	if prevScore < pausePrevScoreMin || len(windowPts) == 0 {
		return
	}
	// Do not preserve score for actively oscillating distractors.
	if out.OscillationPenalty >= 0.35 && out.NetDispPx >= minDispFloorPx {
		return
	}

	lastPt := windowPts[len(windowPts)-1]
	moveTol := math.Max(4.0, 0.08*majorDiameter)

	// Walk backward across measured observations to find when the current contiguous
	// stationary pause started (earliest point still within moveTol of lastPt).
	pauseStartTS := lastPt.tsNS
	for i := len(allObs) - 1; i >= 0; i-- {
		o := allObs[i]
		if !o.Measured || o.TimestampNS > nowNS {
			continue
		}
		c := o.Box.Center()
		camX, camY, _ := m.cameraOffsetAt(o.TimestampNS)
		wx := c.X - camX
		wy := c.Y - camY
		if math.Hypot(wx-lastPt.wx, wy-lastPt.wy) >= moveTol {
			break
		}
		pauseStartTS = o.TimestampNS
	}

	pauseDurNS := nowNS - pauseStartTS
	if pauseDurNS < 0 || pauseDurNS >= motionWindowNS {
		return
	}

	decay := 1.0 - 0.25*(float64(pauseDurNS)/float64(motionWindowNS))
	preserved := clampFloat(prevScore*decay, 0, 1)
	if preserved > out.Total {
		out.Total = preserved
		out.PausePreserved = true
	}
}

// computeShoulderCorrelation calculates the normalized cosine correlation between the
// candidate's camera-compensated vertical velocity and the lifter's low-rate shoulder velocity
// over matching timestamp intervals.
func (m *MotionScorer) computeShoulderCorrelation(pts []motionPoint, windowStartNS, nowNS int64) float64 {
	if m.shoulderCount < 2 || len(pts) < 2 {
		return 0
	}

	var dot, normCandSq, normShSq float64
	matched := 0

	for i := 0; i < m.shoulderCount; i++ {
		idx := (m.shoulderHead + i) % shoulderHistCap
		sv := m.shoulderHist[idx]
		if sv.tsNS < windowStartNS || sv.tsNS > nowNS {
			continue
		}
		dtSec := float64(sv.tsNS-sv.prevTSNS) / 1e9
		if dtSec <= 1e-3 {
			continue
		}
		y0, ok0 := interpMotionY(pts, sv.prevTSNS)
		y1, ok1 := interpMotionY(pts, sv.tsNS)
		if !ok0 || !ok1 {
			continue
		}
		candVY := (y1 - y0) / dtSec
		dot += candVY * sv.vy
		normCandSq += candVY * candVY
		normShSq += sv.vy * sv.vy
		matched++
	}

	if matched < 2 || normCandSq < 25.0 || normShSq < 25.0 {
		return 0
	}
	return clampFloat(dot/(math.Sqrt(normCandSq)*math.Sqrt(normShSq)), -1, 1)
}

func interpMotionY(pts []motionPoint, tsNS int64) (float64, bool) {
	n := len(pts)
	if n == 0 {
		return 0, false
	}
	if tsNS < pts[0].tsNS || tsNS > pts[n-1].tsNS {
		return 0, false
	}
	// Binary search for the first point with ts >= tsNS.
	lo, hi := 0, n-1
	for lo < hi {
		mid := lo + (hi-lo)/2
		if pts[mid].tsNS < tsNS {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo == 0 || pts[lo].tsNS == tsNS {
		return pts[lo].wy, true
	}
	p0 := pts[lo-1]
	p1 := pts[lo]
	span := float64(p1.tsNS - p0.tsNS)
	if span <= 0 {
		return p1.wy, true
	}
	t := float64(tsNS-p0.tsNS) / span
	return p0.wy + t*(p1.wy-p0.wy), true
}

// cameraOffsetAt returns the linearly interpolated cumulative camera offset at tsNS.
func (m *MotionScorer) cameraOffsetAt(tsNS int64) (float64, float64, bool) {
	if m.globalCount == 0 {
		return 0, 0, false
	}
	capLen := len(m.globalHist)
	get := func(i int) globalOffsetSample {
		return m.globalHist[(m.globalHead+i)%capLen]
	}

	first := get(0)
	if tsNS < first.tsNS {
		// Return the baseline cumulative offset immediately prior to the first recorded delta.
		return first.cumX - first.dx, first.cumY - first.dy, true
	}
	if tsNS == first.tsNS || m.globalCount == 1 {
		return first.cumX, first.cumY, true
	}
	last := get(m.globalCount - 1)
	if tsNS >= last.tsNS {
		return last.cumX, last.cumY, true
	}

	lo, hi := 0, m.globalCount-1
	for lo < hi {
		mid := lo + (hi-lo)/2
		if get(mid).tsNS < tsNS {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	s1 := get(lo)
	if lo == 0 || s1.tsNS == tsNS {
		return s1.cumX, s1.cumY, true
	}
	s0 := get(lo - 1)
	span := float64(s1.tsNS - s0.tsNS)
	if span <= 0 {
		return s1.cumX, s1.cumY, true
	}
	t := float64(tsNS-s0.tsNS) / span
	return s0.cumX + t*(s1.cumX-s0.cumX), s0.cumY + t*(s1.cumY-s0.cumY), true
}

// extractLifterShoulderY extracts the lifter's shoulder centroid Y coordinate from explicit
// LeftShoulder/RightShoulder fields or fallback Pose keypoints (COCO17/Halpe26 IDs 5 and 6).
func extractLifterShoulderY(p *PersonCandidate) (float64, bool) {
	leftValid := isValidShoulderKeypoint(p.LeftShoulder)
	rightValid := isValidShoulderKeypoint(p.RightShoulder)
	if leftValid && rightValid {
		return 0.5 * (p.LeftShoulder.Y + p.RightShoulder.Y), true
	}
	if leftValid {
		return p.LeftShoulder.Y, true
	}
	if rightValid {
		return p.RightShoulder.Y, true
	}

	if p.Pose != nil && len(p.Pose.Keypoints) > 0 {
		var sumY float64
		count := 0
		for _, kp := range p.Pose.Keypoints {
			if (kp.ID == 5 || kp.ID == 6) && isValidShoulderKeypoint(kp) {
				sumY += kp.Y
				count++
			}
		}
		if count > 0 {
			return sumY / float64(count), true
		}
	}
	return 0, false
}

func isValidShoulderKeypoint(kp model.Keypoint) bool {
	return kp.Confidence >= shoulderMinConf &&
		!math.IsNaN(kp.X) && !math.IsInf(kp.X, 0) &&
		!math.IsNaN(kp.Y) && !math.IsInf(kp.Y, 0)
}
