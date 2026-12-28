package markerless

import (
	"math"
	"sort"
)

const (
	// sectorActiveThreshold is the minimum per-sector support required to treat one
	// of the 12 perimeter sectors as actively supported.
	sectorActiveThreshold = 0.25

	// defaultHubWeight and minHubWeight define the adaptive weight range assigned
	// to the hub-and-sleeve term as HubVisibility drops below Config.HubMinVisibility.
	defaultHubWeight = 0.25
	minHubWeight     = 0.04

	// Base weights for outer rim completeness and perspective plausibility when
	// the hub is fully visible. Together with defaultHubWeight they sum to 1.0.
	baseOuterWeight       = 0.55
	basePerspectiveWeight = 0.20

	// sleeveAngleCount is the number of precomputed ray angles within [-15, +15] degrees.
	sleeveAngleCount = 5
)

// StructureBreakdown records per-component structural evidence scores for ablation
// and candidate ranking audit.
type StructureBreakdown struct {
	OuterSupport     float64 `json:"outer_support"`
	ContinuityScore  float64 `json:"continuity_score"`
	SectorCoverage   float64 `json:"sector_coverage"`
	HubScore         float64 `json:"hub_score"`
	SleeveAxisScore  float64 `json:"sleeve_axis_score"`
	PerspectiveScore float64 `json:"perspective_score"`
	HubVisibility    float64 `json:"hub_visibility"`
	HubWeightUsed    float64 `json:"hub_weight_used"`
	Total            float64 `json:"total"`
}

// RankChange describes how a candidate's ordinal rank shifted between two scoring stages.
type RankChange struct {
	CandidateIndex int     `json:"candidate_index"`
	BeforeRank     int     `json:"before_rank"`
	AfterRank      int     `json:"after_rank"`
	RankDelta      int     `json:"rank_delta"`
	BeforeScore    float64 `json:"before_score"`
	AfterScore     float64 `json:"after_score"`
}

// StructureScorer evaluates elliptical barbell plate geometry, 12-sector rim continuity,
// hub/sleeve axial consistency, and perspective plausibility without per-frame heap allocations.
type StructureScorer struct {
	cfg       Config
	sleeveCos [sleeveAngleCount]float64
	sleeveSin [sleeveAngleCount]float64
}

// NewStructureScorer creates a StructureScorer with precomputed sleeve-ray trig tables.
func NewStructureScorer(cfg Config) *StructureScorer {
	if cfg.MinRadiusPx <= 0 {
		cfg.MinRadiusPx = DefaultConfig().MinRadiusPx
	}
	if cfg.MaxRadiusPx < cfg.MinRadiusPx {
		cfg.MaxRadiusPx = DefaultConfig().MaxRadiusPx
	}
	if cfg.HubMinVisibility < 0 {
		cfg.HubMinVisibility = DefaultConfig().HubMinVisibility
	}

	s := &StructureScorer{cfg: cfg}
	// Precompute angles spanning [-15 deg, +15 deg] in 7.5 deg steps.
	for i := 0; i < sleeveAngleCount; i++ {
		deg := -15.0 + float64(i)*7.5
		rad := deg * math.Pi / 180.0
		s.sleeveCos[i] = math.Cos(rad)
		s.sleeveSin[i] = math.Sin(rad)
	}
	return s
}

// Score computes the full structural evidence breakdown for one candidate on a grayscale luma plane.
func (s *StructureScorer) Score(gray []uint8, width, height int, roi ActiveROI, cand RawCandidate) StructureBreakdown {
	outerSupport, continuity, coverage := scoreSectorRim(cand.SectorSupport)
	hubScore := clampFloat(cand.HubScore, 0, 1)
	hubVis := clampFloat(cand.HubVisibility, 0, 1)
	sleeveAxis := s.probeSleeveAxis(gray, width, height, roi, cand)
	perspective := s.scorePerspective(width, height, roi, cand)

	// Smoothly down-weight the hub/sleeve term when hub visibility falls below HubMinVisibility
	// (e.g. strict side-on view or brief occlusion), redistributing freed weight to outer rim
	// completeness and perspective consistency.
	hubWeight := defaultHubWeight
	minVis := s.cfg.HubMinVisibility
	if minVis > 0 && hubVis < minVis {
		t := clampFloat(hubVis/minVis, 0, 1)
		hubWeight = minHubWeight + (defaultHubWeight-minHubWeight)*t
	}
	freed := defaultHubWeight - hubWeight
	nonHubBase := baseOuterWeight + basePerspectiveWeight
	outerWeight := baseOuterWeight + freed*(baseOuterWeight/nonHubBase)
	perspWeight := basePerspectiveWeight + freed*(basePerspectiveWeight/nonHubBase)

	hubAxisComposite := 0.60*hubScore + 0.40*sleeveAxis
	total := clampFloat(outerWeight*outerSupport+perspWeight*perspective+hubWeight*hubAxisComposite, 0, 1)

	return StructureBreakdown{
		OuterSupport:     outerSupport,
		ContinuityScore:  continuity,
		SectorCoverage:   coverage,
		HubScore:         hubScore,
		SleeveAxisScore:  sleeveAxis,
		PerspectiveScore: perspective,
		HubVisibility:    hubVis,
		HubWeightUsed:    hubWeight,
		Total:            total,
	}
}

// scoreSectorRim evaluates the 12-sector outer rim distribution for coverage, circular
// arc continuity, left/right & top/bottom symmetry, and fragmentation.
func scoreSectorRim(sectors [sectorCount]float64) (outerSupport, continuity, coverage float64) {
	var active [sectorCount]bool
	activeCount := 0
	meanSum := 0.0

	var leftSum, rightSum, topSum, botSum float64
	for i := 0; i < sectorCount; i++ {
		v := clampFloat(sectors[i], 0, 1)
		meanSum += v
		if v >= sectorActiveThreshold {
			active[i] = true
			activeCount++
		}
		// Sector indices follow ang = 2*pi*i/12:
		// cos(ang) >= 0 on {0,1,2,9,10,11} (right), < 0 on {3,4,5,6,7,8} (left).
		// sin(ang) >= 0 on {0..5} (bottom), < 0 on {6..11} (top).
		if i >= 3 && i <= 8 {
			leftSum += v
		} else {
			rightSum += v
		}
		if i < 6 {
			botSum += v
		} else {
			topSum += v
		}
	}

	if activeCount == 0 {
		return 0, 0, 0
	}

	coverage = float64(activeCount) / float64(sectorCount)
	meanSupport := meanSum / float64(sectorCount)

	// Find longest contiguous active arc on the circular 12-sector ring and count islands.
	maxRun := 0
	islands := 0
	if activeCount == sectorCount {
		maxRun = sectorCount
		islands = 1
	} else {
		curRun := 0
		for k := 0; k < sectorCount*2; k++ {
			if active[k%sectorCount] {
				curRun++
				if curRun > maxRun {
					maxRun = curRun
				}
			} else {
				curRun = 0
			}
		}
		if maxRun > sectorCount {
			maxRun = sectorCount
		}
		for i := 0; i < sectorCount; i++ {
			if active[i] && !active[(i+sectorCount-1)%sectorCount] {
				islands++
			}
		}
	}
	continuity = float64(maxRun) / float64(sectorCount)

	// Measure left/right and top/bottom azimuthal balance.
	lrBalance := 0.0
	if leftSum+rightSum > 1e-6 {
		lrBalance = 2.0 * math.Min(leftSum, rightSum) / (leftSum + rightSum)
	}
	tbBalance := 0.0
	if topSum+botSum > 1e-6 {
		tbBalance = 2.0 * math.Min(topSum, botSum) / (topSum + botSum)
	}
	symBalance := 0.5 * (lrBalance + tbBalance)

	// Penalize fragmented contours (e.g. window panes / cross contours / fan spokes)
	// while keeping full or single-side occluded barbell plates unpenalized.
	fragFactor := 1.0
	switch {
	case islands <= 1:
		fragFactor = 1.0
	case islands == 2:
		fragFactor = 0.85
	case islands == 3:
		fragFactor = 0.55
	default:
		fragFactor = 0.30
	}

	// Suppress very sparse straight-line contours (< 6 active sectors).
	covGate := 1.0
	if activeCount < 6 {
		covGate = 0.45 + 0.55*(float64(activeCount)/6.0)
	}

	raw := 0.35*coverage + 0.35*continuity + 0.15*symBalance + 0.15*meanSupport
	outerSupport = clampFloat(raw*fragFactor*covGate, 0, 1)
	return outerSupport, continuity, coverage
}

// probeSleeveAxis samples along rays within +/-15 deg of the horizontal minor-axis normal
// from the inner hub region across the outer rim to detect a coherent barbell sleeve/shaft ridge.
func (s *StructureScorer) probeSleeveAxis(gray []uint8, width, height int, roi ActiveROI, cand RawCandidate) float64 {
	if len(gray) < width*height || width <= 4 || height <= 4 || cand.MajorRadiusPx < 6.0 {
		return 0
	}

	minX, minY, maxX, maxY := 1, 1, width-2, height-2
	if roi.Valid {
		minX = maxInt(roi.X0+1, 1)
		minY = maxInt(roi.Y0+1, 1)
		maxX = minInt(roi.X1-2, width-2)
		maxY = minInt(roi.Y1-2, height-2)
	}
	if minX >= maxX || minY >= maxY {
		return 0
	}

	r := cand.MajorRadiusPx
	a := clampFloat(cand.AxisRatio, 0.45, 1.0)
	rx := r * a
	flankOff := clampFloat(0.16*r, 3.0, 12.0)

	// Sample 4 points inside the plate (inner sleeve/collar) and 6 points extending outside the rim.
	var dists [10]float64
	dists[0] = 0.28 * rx
	dists[1] = 0.46 * rx
	dists[2] = 0.64 * rx
	dists[3] = 0.82 * rx
	dists[4] = rx + 0.12*r
	dists[5] = rx + 0.24*r
	dists[6] = rx + 0.36*r
	dists[7] = rx + 0.48*r
	dists[8] = rx + 0.60*r
	dists[9] = rx + 0.72*r

	evalSide := func(dir float64) float64 {
		bestRay := 0.0
		for ai := 0; ai < sleeveAngleCount; ai++ {
			ux := dir * s.sleeveCos[ai]
			uy := dir * s.sleeveSin[ai]
			// Perpendicular normal to the ray for upper/lower flank comparison.
			nx := -s.sleeveSin[ai]
			ny := s.sleeveCos[ai]

			valid := 0
			var brightSum, darkSum float64
			brightHits, darkHits := 0, 0

			for k := 0; k < len(dists); k++ {
				d := dists[k]
				fx := cand.CX + ux*d
				fy := cand.CY + uy*d

				px := int(math.Round(fx))
				py := int(math.Round(fy))
				u1x := int(math.Round(fx + nx*flankOff))
				u1y := int(math.Round(fy + ny*flankOff))
				u2x := int(math.Round(fx - nx*flankOff))
				u2y := int(math.Round(fy - ny*flankOff))

				if px < minX || px > maxX || py < minY || py > maxY ||
					u1x < minX || u1x > maxX || u1y < minY || u1y > maxY ||
					u2x < minX || u2x > maxX || u2y < minY || u2y > maxY {
					continue
				}
				valid++

				vc := int(gray[py*width+px])
				v1 := int(gray[u1y*width+u1x])
				v2 := int(gray[u2y*width+u2x])
				d1 := vc - v1
				d2 := vc - v2

				// Require a true ridge (centerline brighter or darker than both flanks)
				// so background step edges (e.g. wall/floor seams) contribute zero score.
				if d1 > 0 && d2 > 0 {
					ridge := minInt(d1, d2)
					brightSum += float64(ridge)
					if ridge >= 12 {
						brightHits++
					}
				} else if d1 < 0 && d2 < 0 {
					ridge := minInt(-d1, -d2)
					darkSum += float64(ridge)
					if ridge >= 12 {
						darkHits++
					}
				}
			}

			if valid < 4 {
				continue
			}

			domSum := brightSum
			domHits := brightHits
			if darkSum > domSum {
				domSum = darkSum
				domHits = darkHits
			}
			meanContrast := clampFloat(domSum/(float64(valid)*45.0), 0, 1)
			hitRatio := float64(domHits) / float64(valid)
			rayScore := meanContrast * (0.45 + 0.55*hitRatio)
			if rayScore > bestRay {
				bestRay = rayScore
			}
		}
		return bestRay
	}

	leftScore := evalSide(-1.0)
	rightScore := evalSide(1.0)
	bestSide := math.Max(leftScore, rightScore)
	otherSide := math.Min(leftScore, rightScore)
	return clampFloat(0.70*bestSide+0.30*otherSide, 0, 1)
}

// scorePerspective evaluates axis-ratio plausibility ([0.45, 1.0]), radius plausibility,
// and active-ROI border clipping.
func (s *StructureScorer) scorePerspective(width, height int, roi ActiveROI, cand RawCandidate) float64 {
	// Axis ratio plausibility: [0.45, 1.0] is valid foreshortening for a circular plate.
	a := cand.AxisRatio
	var axisScore float64
	switch {
	case a >= 0.50 && a <= 1.0:
		axisScore = 1.0
	case a >= 0.45 && a < 0.50:
		axisScore = 0.85 + 0.15*((a-0.45)/0.05)
	case a > 1.0 && a <= 1.15:
		axisScore = clampFloat(1.0-(a-1.0)/0.15, 0, 1)
	case a > 0 && a < 0.45:
		axisScore = clampFloat(0.85*(a/0.45)*(a/0.45), 0, 0.85)
	default:
		axisScore = 0.0
	}

	// Radius plausibility relative to configured bounds and ROI height.
	r := cand.MajorRadiusPx
	minR := float64(s.cfg.MinRadiusPx)
	maxR := float64(s.cfg.MaxRadiusPx)
	radiusScore := 1.0
	if r <= 0 {
		radiusScore = 0
	} else if r < minR {
		radiusScore = clampFloat(r/minR, 0, 1)
	} else if r > maxR {
		radiusScore = clampFloat(1.0-(r-maxR)/math.Max(maxR*0.5, 1.0), 0, 1)
	}

	x0, y0, x1, y1 := 0.0, 0.0, float64(width), float64(height)
	if roi.Valid {
		x0, y0, x1, y1 = float64(roi.X0), float64(roi.Y0), float64(roi.X1), float64(roi.Y1)
	}
	roiH := y1 - y0
	if roiH > 0 && 2.0*r > 0.85*roiH {
		excess := (2.0*r - 0.85*roiH) / (0.35 * roiH)
		radiusScore *= clampFloat(1.0-excess, 0, 1)
	}

	// Border clipping check: compute fraction of bounding box inside ActiveROI.
	clipScore := 1.0
	if x1 > x0 && y1 > y0 && r > 0 {
		rx := r * clampFloat(a, 0.25, 1.0)
		ry := r
		bx0, by0 := cand.CX-rx, cand.CY-ry
		bx1, by1 := cand.CX+rx, cand.CY+ry
		boxArea := (bx1 - bx0) * (by1 - by0)
		if boxArea > 0 {
			ix0 := math.Max(bx0, x0)
			iy0 := math.Max(by0, y0)
			ix1 := math.Min(bx1, x1)
			iy1 := math.Min(by1, y1)
			inArea := 0.0
			if ix1 > ix0 && iy1 > iy0 {
				inArea = (ix1 - ix0) * (iy1 - iy0)
			}
			insideFrac := inArea / boxArea
			// Allow up to 10% mild border overlap without penalty; penalize heavy clipping smoothly.
			if insideFrac < 0.90 {
				clipScore = clampFloat((insideFrac-0.25)/0.65, 0, 1)
			}
		}
	}

	return clampFloat(axisScore*(0.25+0.30*radiusScore+0.45*clipScore), 0, 1)
}

// RankImpact compares candidate ordering between before and after StructureBreakdown slices
// (descending by Total score) and returns per-candidate rank shifts.
func RankImpact(before, after []StructureBreakdown) []RankChange {
	n := minInt(len(before), len(after))
	if n == 0 {
		return nil
	}

	beforeScores := make([]float64, n)
	afterScores := make([]float64, n)
	for i := 0; i < n; i++ {
		beforeScores[i] = before[i].Total
		afterScores[i] = after[i].Total
	}
	return computeRankImpact(beforeScores, afterScores)
}

// RankImpactFromEdge compares pure RawCandidate.EdgeScore ranking against a blended
// (1-structWeight)*EdgeScore + structWeight*StructureBreakdown.Total ranking.
func RankImpactFromEdge(cands []RawCandidate, breakdowns []StructureBreakdown, structWeight float64) []RankChange {
	n := minInt(len(cands), len(breakdowns))
	if n == 0 {
		return nil
	}
	if structWeight <= 0 || structWeight > 1.0 || math.IsNaN(structWeight) {
		structWeight = 0.50
	}

	before := make([]StructureBreakdown, n)
	after := make([]StructureBreakdown, n)
	for i := 0; i < n; i++ {
		edge := clampFloat(cands[i].EdgeScore, 0, 1)
		before[i] = StructureBreakdown{Total: edge}
		after[i] = breakdowns[i]
		after[i].Total = clampFloat((1.0-structWeight)*edge+structWeight*breakdowns[i].Total, 0, 1)
	}
	return RankImpact(before, after)
}

func computeRankImpact(beforeScores, afterScores []float64) []RankChange {
	n := len(beforeScores)
	orderBefore := make([]int, n)
	orderAfter := make([]int, n)
	for i := 0; i < n; i++ {
		orderBefore[i] = i
		orderAfter[i] = i
	}

	sort.SliceStable(orderBefore, func(i, j int) bool {
		return beforeScores[orderBefore[i]] > beforeScores[orderBefore[j]]
	})
	sort.SliceStable(orderAfter, func(i, j int) bool {
		return afterScores[orderAfter[i]] > afterScores[orderAfter[j]]
	})

	rankBefore := make([]int, n)
	rankAfter := make([]int, n)
	for r, idx := range orderBefore {
		rankBefore[idx] = r
	}
	for r, idx := range orderAfter {
		rankAfter[idx] = r
	}

	out := make([]RankChange, n)
	for i := 0; i < n; i++ {
		out[i] = RankChange{
			CandidateIndex: i,
			BeforeRank:     rankBefore[i],
			AfterRank:      rankAfter[i],
			RankDelta:      rankBefore[i] - rankAfter[i],
			BeforeScore:    beforeScores[i],
			AfterScore:     afterScores[i],
		}
	}
	return out
}
