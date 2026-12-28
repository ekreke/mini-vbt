package markerless

import (
	"math"
	"slices"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// tpVelocityEMAAlpha controls responsiveness of the per-track pixel velocity estimator.
	tpVelocityEMAAlpha = 0.45

	// tpMaxVelPxPerSec clamps estimated track speed to prevent outlier spikes from causing runaway prediction.
	tpMaxVelPxPerSec = 2500.0

	// tpLinearPredictHorizonSec keeps constant-velocity extrapolation exact across brief 1-3 frame occlusions.
	tpLinearPredictHorizonSec = 0.10

	// tpPredictDampTauSec smoothly attenuates extrapolation beyond tpLinearPredictHorizonSec.
	tpPredictDampTauSec = 0.15

	// tpMaxPredictHorizonSec caps total forward extrapolation time.
	tpMaxPredictHorizonSec = 0.40

	// Association gating thresholds.
	tpAssocMaxNormDistBase = 1.60
	tpAssocMissNormStep    = 0.25
	tpAssocMaxMissRelax    = 1.00
	tpAssocMinDistGatePx   = 32.0
	tpAssocMissDistStepPx  = 6.0
	tpAssocMaxScaleLogDiff = 0.45

	// Association cost weights.
	tpAssocWeightDist  = 1.00
	tpAssocWeightScale = 1.50
	tpAssocWeightIoU   = 0.50
	tpAssocWeightAxis  = 0.15

	// tpPoolEvictionMargin requires a new unmatched candidate to significantly outperform the weakest
	// non-protected track before replacing it in a full pool.
	tpPoolEvictionMargin = 0.12
)

// CandidateTrack maintains multi-frame state, constant-velocity prediction, scoring history,
// and a fixed-capacity ring buffer of observations for one tracked plate candidate.
type CandidateTrack struct {
	ID                uint64
	CreatedAtNS       int64
	LastSeenNS        int64
	LastMeasuredNS    int64
	ConsecutiveMisses int
	MeasuredCount     int
	TotalFrames       int

	LastRaw RawCandidate
	PredCX  float64
	PredCY  float64
	VelX    float64
	VelY    float64

	StructureScore float64
	MotionScore    float64
	LifterScore    float64
	TotalScore     float64
	ScoreEMA       float64
	LeadSinceNS    int64

	EvictedOrigin bool

	obsRing           []TrackObservation
	ringHead          int
	ringCount         int
	historyDurationNS int64
}

func (t *CandidateTrack) resetSlot(id uint64, cand RawCandidate, timestampNS int64, frameIdx int) {
	t.ID = id
	t.CreatedAtNS = timestampNS
	t.LastSeenNS = timestampNS
	t.LastMeasuredNS = timestampNS
	t.ConsecutiveMisses = 0
	t.MeasuredCount = 1
	t.TotalFrames = 1

	t.LastRaw = cand
	t.PredCX = cand.CX
	t.PredCY = cand.CY
	t.VelX = 0
	t.VelY = 0

	t.StructureScore = 0
	t.MotionScore = 0
	t.LifterScore = 0
	t.TotalScore = 0
	t.ScoreEMA = 0
	t.LeadSinceNS = 0

	t.EvictedOrigin = false
	t.ringHead = 0
	t.ringCount = 0

	t.pushObservation(TrackObservation{
		TimestampNS:      timestampNS,
		SourceFrameIndex: frameIdx,
		Measured:         true,
		Box:              cand.Box,
		MajorRadiusPx:    cand.MajorRadiusPx,
		AxisRatio:        cand.AxisRatio,
		EdgeScore:        cand.EdgeScore,
	})
}

func (t *CandidateTrack) pushObservation(obs TrackObservation) {
	capLen := len(t.obsRing)
	if capLen == 0 {
		return
	}
	if t.ringCount == capLen {
		t.obsRing[t.ringHead] = obs
		t.ringHead = (t.ringHead + 1) % capLen
		t.EvictedOrigin = true
	} else {
		writeIdx := (t.ringHead + t.ringCount) % capLen
		t.obsRing[writeIdx] = obs
		t.ringCount++
	}

	if t.historyDurationNS > 0 && obs.TimestampNS > math.MinInt64+t.historyDurationNS {
		cutoff := obs.TimestampNS - t.historyDurationNS
		for t.ringCount > 1 && t.obsRing[t.ringHead].TimestampNS < cutoff {
			t.ringHead = (t.ringHead + 1) % capLen
			t.ringCount--
			t.EvictedOrigin = true
		}
	}
}

// ObservationsSince copies observations with TimestampNS >= minTimestampNS into dst in strictly
// ascending TimestampNS order, reusing dst's backing array when capacity permits.
func (t *CandidateTrack) ObservationsSince(minTimestampNS int64, dst []TrackObservation) []TrackObservation {
	dst = dst[:0]
	if t == nil || t.ringCount == 0 || len(t.obsRing) == 0 {
		return dst
	}
	capLen := len(t.obsRing)
	outOfOrder := false
	for i := 0; i < t.ringCount; i++ {
		obs := t.obsRing[(t.ringHead+i)%capLen]
		if obs.TimestampNS < minTimestampNS {
			continue
		}
		if n := len(dst); n > 0 {
			prevTS := dst[n-1].TimestampNS
			if obs.TimestampNS == prevTS {
				dst[n-1] = obs
				continue
			}
			if obs.TimestampNS < prevTS {
				outOfOrder = true
			}
		}
		dst = append(dst, obs)
	}
	if outOfOrder && len(dst) > 1 {
		slices.SortStableFunc(dst, cmpTrackObservationTS)
		write := 0
		for i := 0; i < len(dst); i++ {
			if write > 0 && dst[i].TimestampNS == dst[write-1].TimestampNS {
				dst[write-1] = dst[i]
				continue
			}
			dst[write] = dst[i]
			write++
		}
		dst = dst[:write]
	}
	return dst
}

// MeasuredBoxesSince copies only measured detection boxes (Measured == true) with
// TimestampNS >= minTimestampNS into dst in ascending TimestampNS order.
func (t *CandidateTrack) MeasuredBoxesSince(minTimestampNS int64, dst []model.DetectionBox) []model.DetectionBox {
	dst = dst[:0]
	if t == nil || t.ringCount == 0 || len(t.obsRing) == 0 {
		return dst
	}
	capLen := len(t.obsRing)
	for i := 0; i < t.ringCount; i++ {
		obs := t.obsRing[(t.ringHead+i)%capLen]
		if obs.Measured && obs.TimestampNS >= minTimestampNS {
			dst = append(dst, obs.Box)
		}
	}
	return dst
}

// LatestObservation returns the most recent observation in the ring buffer.
func (t *CandidateTrack) LatestObservation() (TrackObservation, bool) {
	if t == nil || t.ringCount == 0 || len(t.obsRing) == 0 {
		return TrackObservation{}, false
	}
	lastIdx := (t.ringHead + t.ringCount - 1) % len(t.obsRing)
	return t.obsRing[lastIdx], true
}

// HasCompleteHistorySince reports whether this track still holds unbroken history starting at or
// before startNS (or has never evicted any early observation since creation).
func (t *CandidateTrack) HasCompleteHistorySince(startNS int64) bool {
	if t == nil || t.ringCount == 0 || len(t.obsRing) == 0 {
		return false
	}
	if !t.EvictedOrigin {
		return true
	}
	return t.obsRing[t.ringHead].TimestampNS <= startNS
}

// HistoryLen returns the current number of observations retained in the ring buffer.
func (t *CandidateTrack) HistoryLen() int {
	if t == nil {
		return 0
	}
	return t.ringCount
}

type trackAssocPair struct {
	trackIdx int
	candIdx  int
	trackID  uint64
	cost     float64
}

func cmpTrackAssocPair(a, b trackAssocPair) int {
	if a.cost < b.cost {
		return -1
	}
	if a.cost > b.cost {
		return 1
	}
	if a.trackID < b.trackID {
		return -1
	}
	if a.trackID > b.trackID {
		return 1
	}
	if a.candIdx < b.candIdx {
		return -1
	}
	if a.candIdx > b.candIdx {
		return 1
	}
	return 0
}

func cmpTrackObservationTS(a, b TrackObservation) int {
	if a.TimestampNS < b.TimestampNS {
		return -1
	}
	if a.TimestampNS > b.TimestampNS {
		return 1
	}
	return 0
}

// TrackPool manages a fixed-capacity pool of CandidateTrack slots with preallocated ring buffers
// and scratch workspaces for zero-allocation steady-state multi-target tracking.
type TrackPool struct {
	// MaxTrackMissNS is the maximum elapsed time since LastMeasuredNS before an unprotected track is pruned.
	MaxTrackMissNS int64

	maxCandidates     int
	maxHistoryFrames  int
	historyDurationNS int64
	maxMissFrames     int

	nextID      uint64
	protectedID uint64

	slots  []CandidateTrack
	free   []*CandidateTrack
	active []*CandidateTrack

	// Preallocated scratch buffers for zero-allocation AssociateAndUpdate.
	candUsed       []bool
	trackMatched   []bool
	pairs          []trackAssocPair
	unmatchedCands []int
}

// NewTrackPool allocates a TrackPool and preallocates all track slots, ring buffers, and scratch slices.
func NewTrackPool(cfg Config) *TrackPool {
	def := DefaultConfig()
	maxCand := cfg.MaxCandidates
	if maxCand <= 0 {
		maxCand = def.MaxCandidates
	}
	maxHist := cfg.MaxHistoryFrames
	if maxHist <= 0 {
		maxHist = def.MaxHistoryFrames
	}
	histDur := cfg.HistoryDurationNS
	if histDur <= 0 {
		histDur = def.HistoryDurationNS
	}
	lostTimeout := cfg.LostTimeoutNS
	if lostTimeout <= 0 {
		lostTimeout = def.LostTimeoutNS
	}

	// Derive a frame-count ceiling compatible with 30 FPS plus a small margin above LostTimeoutNS.
	maxMissFrames := int(lostTimeout/int64(33*time.Millisecond)) + 3
	if maxMissFrames < 6 {
		maxMissFrames = 6
	}

	p := &TrackPool{
		MaxTrackMissNS:    lostTimeout,
		maxCandidates:     maxCand,
		maxHistoryFrames:  maxHist,
		historyDurationNS: histDur,
		maxMissFrames:     maxMissFrames,
		nextID:            1,
		slots:             make([]CandidateTrack, maxCand),
		free:              make([]*CandidateTrack, maxCand),
		active:            make([]*CandidateTrack, 0, maxCand),
		candUsed:          make([]bool, maxCand),
		trackMatched:      make([]bool, maxCand),
		pairs:             make([]trackAssocPair, 0, maxCand*maxCand),
		unmatchedCands:    make([]int, 0, maxCand),
	}

	for i := 0; i < maxCand; i++ {
		p.slots[i].obsRing = make([]TrackObservation, maxHist)
		p.slots[i].historyDurationNS = histDur
		// Populate free stack in reverse so slot 0 is allocated first.
		p.free[maxCand-1-i] = &p.slots[i]
	}
	return p
}

// Reset clears all active tracks and protection state while preserving nextID monotonicity.
func (p *TrackPool) Reset() {
	for i := range p.active {
		t := p.active[i]
		t.ID = 0
		t.ringHead = 0
		t.ringCount = 0
		t.EvictedOrigin = false
		p.free = append(p.free, t)
		p.active[i] = nil
	}
	p.active = p.active[:0]
	p.protectedID = 0
}

// SetProtectedID marks a track ID (typically the currently locked barbell track) as protected
// from miss-timeout pruning and pool-full eviction. Passing 0 clears protection.
func (p *TrackPool) SetProtectedID(id uint64) {
	p.protectedID = id
}

// ProtectedID returns the currently protected track ID (0 if none).
func (p *TrackPool) ProtectedID() uint64 {
	return p.protectedID
}

// Predict extrapolates (PredCX, PredCY) for all active tracks to timestampNS using bounded
// constant-velocity prediction. Predict is idempotent for identical timestampNS values.
func (p *TrackPool) Predict(timestampNS int64) {
	for _, t := range p.active {
		p.predictTrack(t, timestampNS)
	}
}

func (p *TrackPool) predictTrack(t *CandidateTrack, timestampNS int64) {
	dtSec := float64(timestampNS-t.LastMeasuredNS) / 1e9
	if dtSec <= 0 {
		t.PredCX = t.LastRaw.CX
		t.PredCY = t.LastRaw.CY
		return
	}
	if dtSec > tpMaxPredictHorizonSec {
		dtSec = tpMaxPredictHorizonSec
	}

	effDt := dtSec
	if dtSec > tpLinearPredictHorizonSec {
		excess := dtSec - tpLinearPredictHorizonSec
		effDt = tpLinearPredictHorizonSec + tpPredictDampTauSec*(1.0-math.Exp(-excess/tpPredictDampTauSec))
	}

	dx := t.VelX * effDt
	dy := t.VelY * effDt

	maxDisp := math.Max(140.0, 2.5*math.Max(t.LastRaw.MajorRadiusPx, 20.0))
	disp := math.Hypot(dx, dy)
	if disp > maxDisp && disp > 1e-9 {
		scale := maxDisp / disp
		dx *= scale
		dy *= scale
	}

	t.PredCX = t.LastRaw.CX + dx
	t.PredCY = t.LastRaw.CY + dy
}

// AssociateAndUpdate predicts active tracks to timestampNS, associates extracted candidates via
// gated deterministic minimum-cost greedy matching, updates matched and missed observations,
// prunes expired unprotected tracks, and admits or replaces new candidates within pool capacity.
func (p *TrackPool) AssociateAndUpdate(candidates []RawCandidate, timestampNS int64, frameIdx int) {
	// Ensure predicted centers are current for timestampNS before building association costs.
	p.Predict(timestampNS)

	numTracks := len(p.active)
	numCands := len(candidates)

	if cap(p.candUsed) < numCands {
		p.candUsed = make([]bool, numCands)
	} else {
		p.candUsed = p.candUsed[:numCands]
		clear(p.candUsed)
	}

	if cap(p.trackMatched) < numTracks {
		p.trackMatched = make([]bool, numTracks)
	} else {
		p.trackMatched = p.trackMatched[:numTracks]
		clear(p.trackMatched)
	}

	// Build gated association cost pairs.
	p.pairs = p.pairs[:0]
	for ti := 0; ti < numTracks; ti++ {
		t := p.active[ti]
		predBox := trackPredictedBox(t)
		rTrack := math.Max(t.LastRaw.MajorRadiusPx, 1.0)
		aTrack := trackAxisRatioOrOne(t.LastRaw.AxisRatio)
		missRelax := math.Min(float64(t.ConsecutiveMisses)*tpAssocMissNormStep, tpAssocMaxMissRelax)
		maxNormDist := tpAssocMaxNormDistBase + missRelax
		minGatePx := tpAssocMinDistGatePx + float64(minInt(t.ConsecutiveMisses, 4))*tpAssocMissDistStepPx

		for ci := 0; ci < numCands; ci++ {
			c := candidates[ci]
			if !isValidTrackCandidate(c) {
				continue
			}

			rCand := math.Max(c.MajorRadiusPx, 1.0)
			sizeDiff := math.Abs(math.Log(rCand / rTrack))
			if sizeDiff > tpAssocMaxScaleLogDiff {
				continue
			}

			rRef := math.Max(0.5*(rTrack+rCand), 12.0)
			dist := math.Hypot(c.CX-t.PredCX, c.CY-t.PredCY)
			maxDistPx := math.Max(maxNormDist*rRef, minGatePx)
			if dist > maxDistPx {
				continue
			}

			normDist := dist / rRef
			candBox := trackCandidateBox(c)
			iou := trackBoxIoU(predBox, candBox)
			axisDiff := math.Abs(trackAxisRatioOrOne(c.AxisRatio) - aTrack)

			cost := tpAssocWeightDist*normDist +
				tpAssocWeightScale*sizeDiff +
				tpAssocWeightIoU*(1.0-iou) +
				tpAssocWeightAxis*axisDiff

			p.pairs = append(p.pairs, trackAssocPair{
				trackIdx: ti,
				candIdx:  ci,
				trackID:  t.ID,
				cost:     cost,
			})
		}
	}

	if len(p.pairs) > 1 {
		slices.SortFunc(p.pairs, cmpTrackAssocPair)
	}

	// Deterministic minimum-cost greedy assignment.
	for i := range p.pairs {
		pr := p.pairs[i]
		if p.trackMatched[pr.trackIdx] || p.candUsed[pr.candIdx] {
			continue
		}
		p.trackMatched[pr.trackIdx] = true
		p.candUsed[pr.candIdx] = true
		p.updateMatchedTrack(p.active[pr.trackIdx], normalizeTrackCandidate(candidates[pr.candIdx]), timestampNS, frameIdx)
	}

	// Update unmatched tracks as missed frames and prune expired unprotected tracks in place.
	writeIdx := 0
	for ti := 0; ti < numTracks; ti++ {
		t := p.active[ti]
		if !p.trackMatched[ti] {
			t.ConsecutiveMisses++
			t.TotalFrames++
			t.LastSeenNS = timestampNS

			t.pushObservation(TrackObservation{
				TimestampNS:      timestampNS,
				SourceFrameIndex: frameIdx,
				Measured:         false,
				Box:              trackPredictedBox(t),
				MajorRadiusPx:    t.LastRaw.MajorRadiusPx,
				AxisRatio:        t.LastRaw.AxisRatio,
				EdgeScore:        0,
				StructureScore:   t.StructureScore,
				MotionScore:      t.MotionScore,
				TotalScore:       t.TotalScore,
			})

			isProtected := p.protectedID != 0 && t.ID == p.protectedID
			expiredByTime := p.MaxTrackMissNS > 0 && (timestampNS-t.LastMeasuredNS) > p.MaxTrackMissNS
			expiredByFrames := p.maxMissFrames > 0 && t.ConsecutiveMisses > p.maxMissFrames
			if !isProtected && (expiredByTime || expiredByFrames) {
				t.ID = 0
				t.ringHead = 0
				t.ringCount = 0
				t.EvictedOrigin = false
				p.free = append(p.free, t)
				continue
			}
		}
		p.active[writeIdx] = t
		writeIdx++
	}
	for i := writeIdx; i < numTracks; i++ {
		p.active[i] = nil
	}
	p.active = p.active[:writeIdx]

	// Collect unmatched valid candidates and order them by descending quality so the strongest
	// candidates win available slots or eviction checks deterministically.
	p.unmatchedCands = p.unmatchedCands[:0]
	for ci := 0; ci < numCands; ci++ {
		if p.candUsed[ci] || !isValidTrackCandidate(candidates[ci]) {
			continue
		}
		p.unmatchedCands = append(p.unmatchedCands, ci)
	}
	for i := 1; i < len(p.unmatchedCands); i++ {
		key := p.unmatchedCands[i]
		keyQ := trackRawCandidateQuality(candidates[key])
		j := i - 1
		for j >= 0 {
			prev := p.unmatchedCands[j]
			prevQ := trackRawCandidateQuality(candidates[prev])
			if prevQ > keyQ || (prevQ == keyQ && prev < key) {
				break
			}
			p.unmatchedCands[j+1] = prev
			j--
		}
		p.unmatchedCands[j+1] = key
	}

	// Admit unmatched candidates into free slots or evict the weakest unprotected track when full.
	for _, ci := range p.unmatchedCands {
		cand := normalizeTrackCandidate(candidates[ci])
		if len(p.active) < p.maxCandidates && len(p.free) > 0 {
			lastFree := len(p.free) - 1
			slot := p.free[lastFree]
			p.free[lastFree] = nil
			p.free = p.free[:lastFree]

			id := p.nextID
			p.nextID++
			slot.resetSlot(id, cand, timestampNS, frameIdx)
			p.active = append(p.active, slot)
			continue
		}

		// Pool is full: replace the weakest non-protected track only if significantly better.
		victimIdx, victimQuality := p.findWeakestEvictable()
		if victimIdx < 0 {
			break
		}
		if trackRawCandidateQuality(cand) > victimQuality+tpPoolEvictionMargin {
			victim := p.active[victimIdx]
			id := p.nextID
			p.nextID++
			victim.resetSlot(id, cand, timestampNS, frameIdx)
		}
	}
}

func (p *TrackPool) updateMatchedTrack(t *CandidateTrack, cand RawCandidate, timestampNS int64, frameIdx int) {
	dtSec := float64(timestampNS-t.LastMeasuredNS) / 1e9
	if dtSec > 1e-4 && dtSec <= 1.0 {
		instVX := clampFloat((cand.CX-t.LastRaw.CX)/dtSec, -tpMaxVelPxPerSec, tpMaxVelPxPerSec)
		instVY := clampFloat((cand.CY-t.LastRaw.CY)/dtSec, -tpMaxVelPxPerSec, tpMaxVelPxPerSec)
		if t.MeasuredCount <= 1 {
			t.VelX = instVX
			t.VelY = instVY
		} else {
			t.VelX = clampFloat((1.0-tpVelocityEMAAlpha)*t.VelX+tpVelocityEMAAlpha*instVX, -tpMaxVelPxPerSec, tpMaxVelPxPerSec)
			t.VelY = clampFloat((1.0-tpVelocityEMAAlpha)*t.VelY+tpVelocityEMAAlpha*instVY, -tpMaxVelPxPerSec, tpMaxVelPxPerSec)
		}
	}

	t.LastRaw = cand
	t.LastSeenNS = timestampNS
	t.LastMeasuredNS = timestampNS
	t.ConsecutiveMisses = 0
	t.MeasuredCount++
	t.TotalFrames++
	t.PredCX = cand.CX
	t.PredCY = cand.CY

	t.pushObservation(TrackObservation{
		TimestampNS:      timestampNS,
		SourceFrameIndex: frameIdx,
		Measured:         true,
		Box:              cand.Box,
		MajorRadiusPx:    cand.MajorRadiusPx,
		AxisRatio:        cand.AxisRatio,
		EdgeScore:        cand.EdgeScore,
		StructureScore:   t.StructureScore,
		MotionScore:      t.MotionScore,
		TotalScore:       t.TotalScore,
	})
}

func (p *TrackPool) findWeakestEvictable() (int, float64) {
	victimIdx := -1
	victimQ := math.Inf(1)
	for i, t := range p.active {
		if p.protectedID != 0 && t.ID == p.protectedID {
			continue
		}
		q := trackRetentionQuality(t)
		if victimIdx < 0 || q < victimQ || (q == victimQ && isWeakerTrackTieBreak(t, p.active[victimIdx])) {
			victimIdx = i
			victimQ = q
		}
	}
	return victimIdx, victimQ
}

func isWeakerTrackTieBreak(a, b *CandidateTrack) bool {
	if a.ConsecutiveMisses != b.ConsecutiveMisses {
		return a.ConsecutiveMisses > b.ConsecutiveMisses
	}
	if a.MeasuredCount != b.MeasuredCount {
		return a.MeasuredCount < b.MeasuredCount
	}
	return a.ID > b.ID
}

// Tracks returns the slice of tracks currently maintained in the pool.
// Callers must not mutate the returned slice header or reorder its elements.
func (p *TrackPool) Tracks() []*CandidateTrack {
	return p.active
}

// Get returns the active track with the given unique ID, if present in the pool.
func (p *TrackPool) Get(id uint64) (*CandidateTrack, bool) {
	if id == 0 {
		return nil, false
	}
	for _, t := range p.active {
		if t.ID == id {
			return t, true
		}
	}
	return nil, false
}

// Len returns the total number of tracks currently held in the pool (including temporarily missed tracks).
func (p *TrackPool) Len() int {
	return len(p.active)
}

// ActiveCount returns the number of tracks that were measured on the most recent frame
// (ConsecutiveMisses == 0).
func (p *TrackPool) ActiveCount() int {
	count := 0
	for _, t := range p.active {
		if t.ConsecutiveMisses == 0 {
			count++
		}
	}
	return count
}

func isValidTrackCandidate(c RawCandidate) bool {
	if math.IsNaN(c.CX) || math.IsInf(c.CX, 0) ||
		math.IsNaN(c.CY) || math.IsInf(c.CY, 0) ||
		math.IsNaN(c.MajorRadiusPx) || math.IsInf(c.MajorRadiusPx, 0) ||
		math.IsNaN(c.EdgeScore) || math.IsInf(c.EdgeScore, 0) {
		return false
	}
	return c.MajorRadiusPx > 0
}

func trackAxisRatioOrOne(a float64) float64 {
	if math.IsNaN(a) || math.IsInf(a, 0) || a <= 0 {
		return 1.0
	}
	if a > 1.0 {
		return 1.0
	}
	return a
}

func trackCandidateBox(c RawCandidate) model.DetectionBox {
	if c.Box.X2 > c.Box.X1 && c.Box.Y2 > c.Box.Y1 {
		return c.Box
	}
	r := math.Max(c.MajorRadiusPx, 1.0)
	rx := r * trackAxisRatioOrOne(c.AxisRatio)
	return model.DetectionBox{
		ClassID:    c.Box.ClassID,
		Label:      "barbell_plate",
		X1:         c.CX - rx,
		Y1:         c.CY - r,
		X2:         c.CX + rx,
		Y2:         c.CY + r,
		Confidence: c.EdgeScore,
	}
}

func normalizeTrackCandidate(c RawCandidate) RawCandidate {
	c.AxisRatio = trackAxisRatioOrOne(c.AxisRatio)
	c.Box = trackCandidateBox(c)
	return c
}

func trackPredictedBox(t *CandidateTrack) model.DetectionBox {
	halfW := t.LastRaw.Box.Width() * 0.5
	halfH := t.LastRaw.Box.Height() * 0.5
	if halfW <= 0 || halfH <= 0 {
		r := math.Max(t.LastRaw.MajorRadiusPx, 1.0)
		halfW = r * trackAxisRatioOrOne(t.LastRaw.AxisRatio)
		halfH = r
	}
	return model.DetectionBox{
		ClassID:    t.LastRaw.Box.ClassID,
		Label:      t.LastRaw.Box.Label,
		X1:         t.PredCX - halfW,
		Y1:         t.PredCY - halfH,
		X2:         t.PredCX + halfW,
		Y2:         t.PredCY + halfH,
		Confidence: 0,
	}
}

func trackBoxIoU(a, b model.DetectionBox) float64 {
	interX1 := math.Max(a.X1, b.X1)
	interY1 := math.Max(a.Y1, b.Y1)
	interX2 := math.Min(a.X2, b.X2)
	interY2 := math.Min(a.Y2, b.Y2)
	iw := interX2 - interX1
	ih := interY2 - interY1
	if iw <= 0 || ih <= 0 {
		return 0
	}
	inter := iw * ih
	areaA := math.Max(a.X2-a.X1, 0) * math.Max(a.Y2-a.Y1, 0)
	areaB := math.Max(b.X2-b.X1, 0) * math.Max(b.Y2-b.Y1, 0)
	union := areaA + areaB - inter
	if union <= 1e-9 {
		return 0
	}
	return inter / union
}

func trackRawCandidateQuality(c RawCandidate) float64 {
	q := clampFloat(c.EdgeScore, 0, 1)
	if c.HubVisibility >= 0.25 {
		q += 0.10 * clampFloat(c.HubScore, 0, 1)
	}
	if c.ForegroundMotion > 0 {
		q += 0.25 * clampFloat(c.ForegroundMotion, 0, 1)
	}
	return q
}

func trackRetentionQuality(t *CandidateTrack) float64 {
	var base float64
	switch {
	case t.ScoreEMA > 0:
		base = t.ScoreEMA
	case t.TotalScore > 0:
		base = t.TotalScore
	default:
		base = trackRawCandidateQuality(t.LastRaw)
	}
	missPenalty := math.Min(float64(t.ConsecutiveMisses)*0.08, 0.45)

	// Prevent long-lived completely stationary background circles (e.g., spare plates,
	// window frames, rack fixtures) from hoarding all pool slots forever via continuity
	// bonus and starving newly appearing moving barbell plates.
	speedPx := math.Hypot(t.VelX, t.VelY)
	if t.MeasuredCount > 12 && t.MotionScore < 0.08 && speedPx < 12.0 {
		staticDecay := math.Min(float64(t.MeasuredCount-12)*0.015, 0.35)
		return math.Max(0.15, base-staticDecay) - missPenalty
	}

	continuity := math.Min(float64(maxInt(t.MeasuredCount-1, 0))*0.03, 0.18)
	return base + continuity - missPenalty
}
