package markerless

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ekreke/mini-vbt/internal/kinematics"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

const (
	// Anomaly thresholds that trigger immediate global re-evaluation while locked.
	coordPosJumpRadiusRatio = 0.60
	coordScaleJumpRatio     = 0.25
	coordMinOuterSupport    = 0.25
	coordAnomalyMissFrames  = 2

	// Scoring and confirmation thresholds.
	coordMinLockMeasuredFrames   = 3
	coordMinLockMotionScore      = 0.24
	coordMinLockTotalScore       = 0.36
	coordMinLockStructScore      = 0.50
	coordMinLockEdgeScore        = 0.38
	coordMinStaticLockTotalScore = 0.44
	coordMinLockNetDispPx        = 20.0
	coordMinLockVerticalRatio    = 0.55
	coordMinLockContinuity       = 0.36
	coordMinSufficientDispPx     = 14.0
	coordLeadConfirmMargin       = 0.04
	coordFastLeadMotionScore     = 0.46
	coordFastLeadMargin          = 0.14
	coordFastConfirmCapNS        = int64(160 * time.Millisecond)
	coordConfirmMaxGraceMisses   = 2
	// Early high-structure translation confirmation: requires genuine barbell translation
	// (e.g., unrack or walkout >= 7px) plus strong plate geometry so 0px static distractors never lock.
	coordEarlyTransMinDispPx    = 7.0
	coordEarlyTransMinStraight  = 0.35
	coordEarlyTransMinRadiusPx  = 36.0
	coordEarlyTransMinEdgeScore = 0.45
	coordEarlyTransMinStruct    = 0.55
	coordEarlyTransMinMeasured  = 5
	coordEarlyTransConfirmNS    = int64(80 * time.Millisecond)

	// Concentric/enclosed inner-feature suppression and scale prior thresholds.
	coordEnclosedMaxRatio     = 0.72
	coordEnclosedMaxInnerR    = 28.0
	coordEnclosedContainMult  = 1.10
	coordEnclosedMinOuterR    = 32.0
	coordEnclosedMinOuterStr  = 0.52
	coordEnclosedMinOuterEdg  = 0.40
	coordConcentricInnerScale = 0.45
	coordConcentricOuterBonus = 0.08
	coordSmallRadiusPivotPx   = 32.0
	coordSmallRadiusFloorPx   = 14.0

	// Locked-plate oriented-gradient & appearance template (24 rim 0.90R + 16 inner-rim 0.76R + 12 hub 0.20R + 1 center).
	coordTemplatePoints = 53

	// Temporal subsampling step for MotionScorer input to eliminate 60 FPS 1px quantization path inflation.
	coordMotionSampleStepNS = int64(50 * time.Millisecond)

	// Per-track radius and aspect-ratio anchor regularization bounds:
	// flexible before lock so initial global candidates converge to true plate geometry,
	// asymmetric after lock to allow depth foreshortening shrinkage while blocking upward ballooning.
	coordAnchorMaxRadiusDrift        = 0.20
	coordAnchorMaxAxisDrift          = 0.14
	coordLockedAnchorMaxRadiusShrink = 0.32
	coordLockedAnchorMaxRadiusGrow   = 0.03
	coordLockedAnchorMaxAxisDrift    = 0.10

	// Two-stage adaptive 1-Euro pixel smoother: attenuates high-FPS sub-pixel jitter
	// without introducing perceptible phase lag during rapid turnarounds or descents.
	coordPixelFilterMinCutoff = 4.2
	coordPixelFilterBeta      = 0.22
	coordPixelFilterDCutoff   = 10.0

	// Hysteresis switch and recovery margins.
	coordSuspectMarginNormal     = 0.14
	coordSuspectMarginHealthy    = 0.28
	coordSuspectMarginConcentric = 0.32
	coordSuspectMotionLead       = 0.20
	coordConcentricVelPxPerSec   = 35.0
	coordRecoverLeadTol          = 0.05
	coordRecoverConfirmCapNS     = int64(150 * time.Millisecond)
	coordMaxCorrectingExtraNS    = int64(250 * time.Millisecond)

	// Auto-scale calibration minimum sample count.
	coordMinAutoScaleSamples = 3

	// Pre-motion lead-in retained when slicing retroactive replay observations.
	coordReplayLeadInNS     = int64(350 * time.Millisecond)
	coordReplayMaxGapNS     = int64(250 * time.Millisecond)
	coordOriginGraceNS      = int64(200 * time.Millisecond)
	coordStationaryVelPxSec = 28.0
)

// StageTimings records per-stage processing latencies in milliseconds for diagnostics and profiling.
type StageTimings struct {
	PrepareMS      float64 `json:"prepare_ms"`
	GlobalMotionMS float64 `json:"global_motion_ms"`
	PeopleMS       float64 `json:"people_ms"`
	LocalRefineMS  float64 `json:"local_refine_ms"`
	GlobalSearchMS float64 `json:"global_search_ms"`
	AssociateMS    float64 `json:"associate_ms"`
	ScoreMS        float64 `json:"score_ms"`
	DecideMS       float64 `json:"decide_ms"`
	TotalMS        float64 `json:"total_ms"`
}

// FrameDiagnostics exposes per-frame internal state, scoring breakdowns, and timings for
// evaluation CSV export, ablation reports, and debugging.
type FrameDiagnostics struct {
	FrameIndex         int                  `json:"frame_index"`
	TimestampNS        int64                `json:"timestamp_ns"`
	Generation         uint64               `json:"generation"`
	State              TrackingState        `json:"state"`
	Action             DecisionAction       `json:"action"`
	ActiveROI          ActiveROI            `json:"active_roi"`
	GlobalSearchRan    bool                 `json:"global_search_ran"`
	SliceIdx           int                  `json:"slice_idx"`
	RawCandidatesCount int                  `json:"raw_candidates_count"`
	ActiveTracks       int                  `json:"active_tracks"`
	BestTrackID        uint64               `json:"best_track_id"`
	LockedTrackID      uint64               `json:"locked_track_id"`
	StructureBreakdown StructureBreakdown   `json:"structure_breakdown"`
	MotionBreakdown    MotionBreakdown      `json:"motion_breakdown"`
	LifterState        LifterSelectionState `json:"lifter_state"`
	SwitchCount        int                  `json:"switch_count"`
	ReevalTriggered    bool                 `json:"reeval_triggered"`
	AnomalyReason      string               `json:"anomaly_reason,omitempty"`
	CameraDX           float64              `json:"camera_dx"`
	CameraDY           float64              `json:"camera_dy"`
	StageMS            StageTimings         `json:"stage_ms"`
}

// CandidateTrackSummary is a lightweight immutable snapshot of one tracked candidate for
// visualization overlays and comparison videos.
type CandidateTrackSummary struct {
	ID                uint64             `json:"id"`
	CX                float64            `json:"cx"`
	CY                float64            `json:"cy"`
	MajorRadiusPx     float64            `json:"major_radius_px"`
	AxisRatio         float64            `json:"axis_ratio"`
	Box               model.DetectionBox `json:"box"`
	EdgeScore         float64            `json:"edge_score"`
	StructureScore    float64            `json:"structure_score"`
	MotionScore       float64            `json:"motion_score"`
	LifterScore       float64            `json:"lifter_score"`
	TotalScore        float64            `json:"total_score"`
	ScoreEMA          float64            `json:"score_ema"`
	MeasuredCount     int                `json:"measured_count"`
	ConsecutiveMisses int                `json:"consecutive_misses"`
	Measured          bool               `json:"measured"`
	Locked            bool               `json:"locked"`
	SuspectChallenger bool               `json:"suspect_challenger"`
	SufficientMotion  bool               `json:"sufficient_motion"`
	AllowedByLifter   bool               `json:"allowed_by_lifter"`
}

type scoredTrackEval struct {
	track             *CandidateTrack
	structBreakdown   StructureBreakdown
	motionBreakdown   MotionBreakdown
	lifterScore       float64
	allowedByLifter   bool
	appearScore       float64
	effMotionScore    float64
	totalScore        float64
	sufficientMotion  bool
	isConcentricInner bool
	hasOuterBonus     bool
}

type slicedCandidate struct {
	cand     RawCandidate
	sliceIdx int
}

type trackScaleAnchor struct {
	id        uint64
	radiusPx  float64
	axisRatio float64
	sampleCnt int
}

type asyncSearchJob struct {
	gen         uint64
	sliceIdx    int
	totalSlices int
	fullGlobal  bool
	width       int
	height      int
	stride      int
	format      model.PixelFormat
	seq         uint64
	timestampNS int64
	data        []byte
}

type asyncSearchResult struct {
	gen      uint64
	sliceIdx int
	cands    []RawCandidate
}

// Coordinator orchestrates ROI detection, candidate extraction, multi-target tracking,
// structural and motion evidence fusion, multi-person lifter selection, hysteresis switching,
// single-source auto-calibration, and retroactive repetition recomputation.
type Coordinator struct {
	mu sync.Mutex

	cfg    Config
	width  int
	height int
	people PersonProvider

	extractor       *CandidateExtractor
	pool            *TrackPool
	structureScorer *StructureScorer
	globalMotion    *GlobalMotionEstimator
	motionScorer    *MotionScorer
	lifterSelector  *LifterSelector

	// Set/session isolation and stale-result rejection.
	generation atomic.Uint64
	sessionID  string
	setIndex   int
	epoch      uint64

	// State machine fields.
	state                   TrackingState
	lockedID                uint64
	lockedAtNS              int64
	lockedPrevRaw           RawCandidate
	hasLockedPrev           bool
	lockedHadValidMotion    bool
	lockedTemplateValid     bool
	lockedTemplateFullInROI bool
	lockedTemplate          [coordTemplatePoints]float64
	lockedGradFixX          [coordTemplatePoints]float64
	lockedGradFixY          [coordTemplatePoints]float64
	lockedGradPrvX          [coordTemplatePoints]float64
	lockedGradPrvY          [coordTemplatePoints]float64
	lockedGradPrvValid      bool
	lockedTemplateAnchorR   float64
	lockedTemplateAnchorA   float64
	lockedPolaritySign      int
	lockedColorValid        bool
	lockedColorR            float64
	lockedColorG            float64
	lockedColorB            float64
	lockedFilterX           vision.OneEuroFilter
	lockedFilterY           vision.OneEuroFilter
	lockedFilterX2          vision.OneEuroFilter
	lockedFilterY2          vision.OneEuroFilter
	challengerID            uint64
	challengerLeadSinceNS   int64
	suspectSinceNS          int64
	recoverSinceNS          int64
	lostSinceNS             int64
	confirmLeadID           uint64
	confirmLeadSinceNS      int64
	confirmGraceMisses      int
	lifterHoldActive        bool
	lockedDisallowedStreak  int
	switchCount             int

	// First-frame and motion onset tracking for origin completeness checks.
	hasFirstFrame       bool
	firstFrameTS        int64
	firstMotionStartNS  int64
	frameCounter        int
	lastFrameTS         int64
	hasGlobalReeval     bool
	lastGlobalReevalNS  int64
	lastLostGlobalNS    int64
	sliceCycleActive    bool
	sliceIdx            int
	sliceAccum          []slicedCandidate
	sliceAccumGen       uint64
	lastLifterDec       LifterDecision
	lastLockedLifterDec LifterDecision
	lastPeople          []PersonCandidate
	lastDiag            FrameDiagnostics
	lastDecision        Decision

	// Pre-allocated per-frame scratch buffers.
	localCands    []RawCandidate
	localTrackIDs []uint64
	mergedCands   []RawCandidate
	evalScratch   []scoredTrackEval
	obsScratch    []TrackObservation
	motionScratch []TrackObservation
	boxScratch    []model.DetectionBox
	predXScratch  []float64
	predYScratch  []float64
	scaleAnchors  []trackScaleAnchor
	lockedPatchGX []float64
	lockedPatchGY []float64

	// Lagged luma snapshot (~50ms behind current frame) for zero-alloc foreground rim-motion scoring.
	lagGray       []uint8
	lagGrayPrev   []uint8
	lagGrayTS     int64
	lagGrayPrevTS int64
	lagGrayValid  bool
	lagGrayW      int
	lagGrayH      int
	lagCamDX      float64
	lagCamDY      float64

	// Optional rate-limited background async global search worker.
	asyncEnabled  bool
	asyncStopCh   chan struct{}
	asyncJobCh    chan asyncSearchJob
	asyncResCh    chan asyncSearchResult
	asyncWG       sync.WaitGroup
	asyncInFlight atomic.Bool
	asyncFrameBuf []byte
}

// NewCoordinator initializes a Coordinator with preallocated buffers and validated configuration.
func NewCoordinator(cfg Config, width, height int, people PersonProvider) (*Coordinator, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if width < 0 || height < 0 {
		return nil, fmt.Errorf("markerless: invalid frame dimensions %dx%d", width, height)
	}

	extractor, err := NewCandidateExtractor(cfg)
	if err != nil {
		return nil, err
	}
	if width > 0 && height > 0 {
		extractor.ensureBuffers(width, height)
	}

	maxC := cfg.MaxCandidates
	c := &Coordinator{
		cfg:             cfg,
		width:           width,
		height:          height,
		people:          people,
		extractor:       extractor,
		pool:            NewTrackPool(cfg),
		structureScorer: NewStructureScorer(cfg),
		globalMotion:    NewGlobalMotionEstimator(),
		motionScorer:    NewMotionScorer(cfg),
		lifterSelector:  NewLifterSelector(cfg),
		state:           StateSearching,
		sliceAccum:      make([]slicedCandidate, 0, maxC*2),
		localCands:      make([]RawCandidate, 0, maxC),
		localTrackIDs:   make([]uint64, 0, maxC),
		mergedCands:     make([]RawCandidate, 0, maxC*2),
		evalScratch:     make([]scoredTrackEval, 0, maxC),
		obsScratch:      make([]TrackObservation, 0, cfg.MaxHistoryFrames),
		motionScratch:   make([]TrackObservation, 0, cfg.MaxHistoryFrames),
		boxScratch:      make([]model.DetectionBox, 0, cfg.MaxHistoryFrames),
		predXScratch:    make([]float64, 0, maxC),
		predYScratch:    make([]float64, 0, maxC),
		scaleAnchors:    make([]trackScaleAnchor, 0, maxC),
		lockedFilterX:   vision.NewOneEuroFilter(coordPixelFilterMinCutoff, coordPixelFilterBeta, coordPixelFilterDCutoff),
		lockedFilterY:   vision.NewOneEuroFilter(coordPixelFilterMinCutoff, coordPixelFilterBeta, coordPixelFilterDCutoff),
		lockedFilterX2:  vision.NewOneEuroFilter(coordPixelFilterMinCutoff, coordPixelFilterBeta, coordPixelFilterDCutoff),
		lockedFilterY2:  vision.NewOneEuroFilter(coordPixelFilterMinCutoff, coordPixelFilterBeta, coordPixelFilterDCutoff),
	}
	c.generation.Store(1)
	return c, nil
}

// SetAsyncGlobalSearch enables or disables the optional rate-limited background worker
// for steady-state sliced global re-evaluation. Stale results across Reset boundaries are
// discarded via the atomic generation counter.
func (c *Coordinator) SetAsyncGlobalSearch(enabled bool) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if enabled == c.asyncEnabled {
		return nil
	}
	if !enabled {
		c.stopAsyncWorkerLocked()
		return nil
	}

	bgExtractor, err := NewCandidateExtractor(c.cfg)
	if err != nil {
		return err
	}
	if c.width > 0 && c.height > 0 {
		bgExtractor.ensureBuffers(c.width, c.height)
	}

	c.asyncStopCh = make(chan struct{})
	c.asyncJobCh = make(chan asyncSearchJob, 1)
	c.asyncResCh = make(chan asyncSearchResult, 1)
	c.asyncEnabled = true
	c.asyncInFlight.Store(false)

	stopCh := c.asyncStopCh
	jobCh := c.asyncJobCh
	resCh := c.asyncResCh

	c.asyncWG.Add(1)
	go func() {
		defer c.asyncWG.Done()
		for {
			select {
			case <-stopCh:
				return
			case job := <-jobCh:
				if job.gen != c.generation.Load() {
					c.asyncInFlight.Store(false)
					continue
				}
				frame := &model.Frame{
					Seq:         job.seq,
					TimestampNS: job.timestampNS,
					Width:       job.width,
					Height:      job.height,
					Format:      job.format,
					Stride:      job.stride,
					Data:        job.data,
				}
				var cands []RawCandidate
				if job.fullGlobal {
					cands = bgExtractor.ExtractGlobal(frame, c.cfg.MaxCandidates)
				} else {
					cands = bgExtractor.ExtractGlobalSlice(frame, job.sliceIdx, job.totalSlices)
				}
				if job.gen == c.generation.Load() {
					// Non-blocking latest-result delivery.
					select {
					case <-resCh:
					default:
					}
					select {
					case resCh <- asyncSearchResult{gen: job.gen, sliceIdx: job.sliceIdx, cands: cands}:
					default:
					}
				}
				c.asyncInFlight.Store(false)
			}
		}
	}()
	return nil
}

// Close stops any optional background async search worker cleanly.
func (c *Coordinator) Close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.stopAsyncWorkerLocked()
}

func (c *Coordinator) stopAsyncWorkerLocked() {
	if !c.asyncEnabled {
		return
	}
	close(c.asyncStopCh)
	c.asyncEnabled = false
	// Release mutex while waiting for worker exit to avoid lock-order inversion.
	c.mu.Unlock()
	c.asyncWG.Wait()
	c.mu.Lock()
	c.asyncInFlight.Store(false)
}

// Reset isolates tracking state for a new set/session/seek epoch: increments generation,
// clears TrackPool, GlobalMotionEstimator, MotionScorer, and LifterSelector, resets the
// state machine to StateSearching, and drops any unconsumed async or sliced global results.
func (c *Coordinator) Reset(sessionID string, setIndex int, epoch uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()

	gen := c.generation.Add(1)
	c.sessionID = sessionID
	c.setIndex = setIndex
	c.epoch = epoch

	c.pool.Reset()
	c.globalMotion.Reset()
	c.motionScorer.Reset()
	c.lifterSelector.ResetForNewSet()

	c.state = StateSearching
	c.lockedID = 0
	c.lockedAtNS = 0
	c.lockedPrevRaw = RawCandidate{}
	c.hasLockedPrev = false
	c.lockedHadValidMotion = false
	c.lockedTemplateValid = false
	c.lockedTemplateFullInROI = false
	c.lockedGradPrvValid = false
	c.lockedColorValid = false
	c.lockedTemplateAnchorR = 0
	c.lockedTemplateAnchorA = 0
	c.lockedPolaritySign = 0
	c.lockedColorValid = false
	c.lockedColorR = 0
	c.lockedColorG = 0
	c.lockedColorB = 0
	c.resetLockedFilters()
	c.challengerID = 0
	c.challengerLeadSinceNS = 0
	c.suspectSinceNS = 0
	c.recoverSinceNS = 0
	c.lostSinceNS = 0
	c.confirmLeadID = 0
	c.confirmLeadSinceNS = 0
	c.confirmGraceMisses = 0
	c.lifterHoldActive = false
	c.lockedDisallowedStreak = 0
	c.switchCount = 0

	c.hasFirstFrame = false
	c.firstFrameTS = 0
	c.firstMotionStartNS = 0
	c.frameCounter = 0
	c.lastFrameTS = 0
	c.hasGlobalReeval = false
	c.lastGlobalReevalNS = 0
	c.lastLostGlobalNS = 0
	c.sliceCycleActive = false
	c.sliceIdx = 0
	c.sliceAccum = c.sliceAccum[:0]
	c.sliceAccumGen = gen
	c.lastLifterDec = LifterDecision{State: LifterStateSearching}
	c.lastLockedLifterDec = LifterDecision{State: LifterStateSearching}
	c.lastPeople = c.lastPeople[:0]
	c.evalScratch = c.evalScratch[:0]
	c.scaleAnchors = c.scaleAnchors[:0]
	c.lagGrayValid = false
	c.lagGrayTS = 0
	c.lagGrayPrevTS = 0
	c.lagCamDX = 0
	c.lagCamDY = 0
	c.lastDiag = FrameDiagnostics{Generation: gen, State: StateSearching}
	c.lastDecision = Decision{State: StateSearching}

	// Drain any pending async global search jobs or results from prior generations.
	if c.asyncEnabled {
		select {
		case <-c.asyncJobCh:
			c.asyncInFlight.Store(false)
		default:
		}
		select {
		case <-c.asyncResCh:
		default:
		}
	}
}

// InjectLock forces a specified candidate (for example, a background fan or window distractor)
// into the TrackPool and locks onto it immediately. Used by tests and vbt-eval to verify
// mislock recovery within <= 1.0s once genuine barbell motion starts.
func (c *Coordinator) InjectLock(cand RawCandidate, timestampNS int64, frameIdx int) uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()

	norm := normalizeTrackCandidate(cand)
	if !isValidTrackCandidate(norm) {
		return 0
	}

	// Reuse an existing matching track if already present in the pool so other tracks stay intact.
	var target *CandidateTrack
	bestDist := math.Inf(1)
	for _, tr := range c.pool.active {
		rRef := math.Max(0.5*(tr.LastRaw.MajorRadiusPx+norm.MajorRadiusPx), 12.0)
		d := math.Hypot(tr.LastRaw.CX-norm.CX, tr.LastRaw.CY-norm.CY)
		scaleDiff := math.Abs(tr.LastRaw.MajorRadiusPx-norm.MajorRadiusPx) / rRef
		if d <= math.Max(12.0, 0.45*rRef) && scaleDiff <= 0.35 && d < bestDist {
			bestDist = d
			target = tr
		}
	}

	if target == nil {
		if len(c.pool.active) < c.pool.maxCandidates && len(c.pool.free) > 0 {
			lastFree := len(c.pool.free) - 1
			slot := c.pool.free[lastFree]
			c.pool.free[lastFree] = nil
			c.pool.free = c.pool.free[:lastFree]

			id := c.pool.nextID
			c.pool.nextID++
			slot.resetSlot(id, norm, timestampNS, frameIdx)
			c.pool.active = append(c.pool.active, slot)
			target = slot
		} else {
			// Evict the weakest unprotected slot to admit the injected lock.
			victimIdx, _ := c.pool.findWeakestEvictable()
			if victimIdx < 0 && len(c.pool.active) > 0 {
				victimIdx = 0
			}
			if victimIdx >= 0 {
				victim := c.pool.active[victimIdx]
				id := c.pool.nextID
				c.pool.nextID++
				victim.resetSlot(id, norm, timestampNS, frameIdx)
				target = victim
			}
		}
	} else {
		target.LastRaw = norm
		target.PredCX = norm.CX
		target.PredCY = norm.CY
		target.LastSeenNS = timestampNS
		target.LastMeasuredNS = timestampNS
		target.ConsecutiveMisses = 0
	}

	if target == nil {
		return 0
	}

	c.lockedID = target.ID
	c.pool.SetProtectedID(target.ID)
	c.state = StateLocked
	c.lockedAtNS = timestampNS
	c.lockedPrevRaw = target.LastRaw
	c.hasLockedPrev = true
	c.lockedHadValidMotion = false
	c.lockedTemplateValid = false
	c.lockedTemplateFullInROI = false
	c.lockedGradPrvValid = false
	c.lockedColorValid = false
	c.lockedTemplateAnchorR = target.LastRaw.MajorRadiusPx
	c.lockedTemplateAnchorA = trackAxisRatioOrOne(target.LastRaw.AxisRatio)
	c.lockedColorValid = false
	c.resetLockedFilters()
	c.challengerID = 0
	c.challengerLeadSinceNS = 0
	c.suspectSinceNS = 0
	c.recoverSinceNS = 0
	c.lostSinceNS = 0
	c.confirmLeadID = 0
	c.confirmLeadSinceNS = 0
	if !c.hasFirstFrame {
		c.hasFirstFrame = true
		c.firstFrameTS = timestampNS
	}
	return target.ID
}

// LastDiagnostics returns a value copy of the most recent frame's diagnostic snapshot.
func (c *Coordinator) LastDiagnostics() FrameDiagnostics {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.lastDiag
}

// TracksSnapshot appends visualization summaries of all tracks currently in the pool into dst,
// reusing dst's backing array when capacity permits.
func (c *Coordinator) TracksSnapshot(dst []CandidateTrackSummary) []CandidateTrackSummary {
	c.mu.Lock()
	defer c.mu.Unlock()

	dst = dst[:0]
	for _, tr := range c.pool.active {
		suffMotion := false
		allowed := true
		for i := range c.evalScratch {
			if c.evalScratch[i].track == tr {
				suffMotion = c.evalScratch[i].sufficientMotion
				allowed = c.evalScratch[i].allowedByLifter
				break
			}
		}
		dst = append(dst, CandidateTrackSummary{
			ID:                tr.ID,
			CX:                tr.LastRaw.CX,
			CY:                tr.LastRaw.CY,
			MajorRadiusPx:     tr.LastRaw.MajorRadiusPx,
			AxisRatio:         tr.LastRaw.AxisRatio,
			Box:               tr.LastRaw.Box,
			EdgeScore:         tr.LastRaw.EdgeScore,
			StructureScore:    tr.StructureScore,
			MotionScore:       tr.MotionScore,
			LifterScore:       tr.LifterScore,
			TotalScore:        tr.TotalScore,
			ScoreEMA:          tr.ScoreEMA,
			MeasuredCount:     tr.MeasuredCount,
			ConsecutiveMisses: tr.ConsecutiveMisses,
			Measured:          tr.ConsecutiveMisses == 0,
			Locked:            c.lockedID != 0 && tr.ID == c.lockedID,
			SuspectChallenger: c.challengerID != 0 && tr.ID == c.challengerID,
			SufficientMotion:  suffMotion,
			AllowedByLifter:   allowed,
		})
	}
	return dst
}

// ProcessFrame executes one full markerless tracking, evidence fusion, and state-machine cycle.
func (c *Coordinator) ProcessFrame(frame *model.Frame, lastCommittedRepEndNS int64) (Decision, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if frame == nil {
		return Decision{}, errors.New("markerless: nil frame")
	}

	tStart := time.Now()
	gen := c.generation.Load()
	ts := frame.TimestampNS
	frameIdx := c.frameCounter
	if frame.HasSourceIndex {
		frameIdx = frame.SourceIndex
	}
	c.frameCounter++

	if !c.hasFirstFrame {
		c.hasFirstFrame = true
		c.firstFrameTS = ts
	}
	c.lastFrameTS = ts

	diag := FrameDiagnostics{
		FrameIndex:  frameIdx,
		TimestampNS: ts,
		Generation:  gen,
		SliceIdx:    -1,
		LifterState: c.lastLifterDec.State,
		SwitchCount: c.switchCount,
	}

	// Stage 1: Frame preparation and letterbox ROI detection.
	tStage := time.Now()
	roi, err := c.extractor.PrepareFrame(frame)
	diag.StageMS.PrepareMS = msSince(tStage)
	if err != nil {
		return Decision{}, err
	}
	diag.ActiveROI = roi

	// Handle blackout / completely dark occlusion frames safely without emitting bogus velocity.
	if !roi.Valid {
		dec := c.handleBlackoutFrame(ts, frameIdx, &diag)
		diag.State = dec.State
		diag.Action = dec.Action
		diag.LockedTrackID = c.lockedID
		diag.ActiveTracks = c.pool.Len()
		diag.SwitchCount = c.switchCount
		diag.StageMS.TotalMS = msSince(tStart)
		c.lastDiag = diag
		c.lastDecision = dec
		return dec, nil
	}

	gray := c.extractor.luma
	w := c.extractor.width
	h := c.extractor.height

	// Stage 2: Global camera-jitter estimation for background-compensated motion scoring.
	tStage = time.Now()
	if c.cfg.EnableMotionEvidence {
		camDX, camDY, ok := c.globalMotion.Estimate(gray, w, h, roi)
		if ok {
			diag.CameraDX = camDX
			diag.CameraDY = camDY
			c.lagCamDX += camDX
			c.lagCamDY += camDY
			c.motionScorer.UpdateGlobalMotion(camDX, camDY, ts)
		}
	}
	diag.StageMS.GlobalMotionMS = msSince(tStage)

	// Stage 3: Predict active tracks and run low-latency local refinement on known candidates.
	tStage = time.Now()
	// Damp stale velocity on locked track after prolonged occlusion (>= 4 missed frames) so
	// turnaround overshoot cannot push PredCY away from the returning barbell plate.
	if c.lockedID != 0 {
		if ltr, ok := c.pool.Get(c.lockedID); ok && ltr.ConsecutiveMisses >= 4 {
			ltr.VelX *= 0.25
			ltr.VelY *= 0.25
		}
	}
	c.pool.Predict(ts)

	tracksBefore := c.pool.Tracks()
	nBefore := len(tracksBefore)
	if cap(c.predXScratch) < nBefore {
		c.predXScratch = make([]float64, nBefore)
		c.predYScratch = make([]float64, nBefore)
	} else {
		c.predXScratch = c.predXScratch[:nBefore]
		c.predYScratch = c.predYScratch[:nBefore]
	}

	var lockedPredX, lockedPredY float64
	hasLockedPred := false
	c.localCands = c.localCands[:0]
	c.localTrackIDs = c.localTrackIDs[:0]

	// In StateLocked, focus per-frame local refinement on the locked plate plus the
	// strongest challenger(s) so dual-core ARM64 stays well within 30 FPS (<= 33.3ms P95)
	// while preserving <= 1.0s mislock recovery and anomaly responsiveness.
	lockedThrottle := c.state == StateLocked && c.lockedID != 0 && len(tracksBefore) > 1
	var chalID1, chalID2 uint64
	if lockedThrottle {
		var s1, s2 float64 = -1, -1
		for _, tr := range tracksBefore {
			if tr.ID == c.lockedID {
				continue
			}
			sc := math.Max(tr.TotalScore, tr.ScoreEMA)
			if sc > s1 {
				s2, chalID2 = s1, chalID1
				s1, chalID1 = sc, tr.ID
			} else if sc > s2 {
				s2, chalID2 = sc, tr.ID
			}
		}
	}
	// Pre-evaluate active-track refinement helper (100% read-only on extractor once PrepareFrame ran).
	refineOne := func(tr *CandidateTrack, useLockedTemplate bool, anchor *trackScaleAnchor) (RawCandidate, bool) {
		prior := tr.LastRaw
		if !useLockedTemplate && anchor != nil && anchor.radiusPx > 0 {
			prior.MajorRadiusPx = 0.72*prior.MajorRadiusPx + 0.28*anchor.radiusPx
			prior.AxisRatio = 0.72*trackAxisRatioOrOne(prior.AxisRatio) + 0.28*anchor.axisRatio
		}
		dx := tr.PredCX - tr.LastRaw.CX
		dy := tr.PredCY - tr.LastRaw.CY
		var refined RawCandidate
		var ok bool
		if useLockedTemplate {
			dtSec := float64(ts-tr.LastMeasuredNS) / 1e9
			if dtSec <= 0 || dtSec > 0.25 {
				dtSec = 1.0 / 30.0
			}
			refined, ok = c.refineLockedWithTemplate(frame, gray, w, h, roi, prior, dx, dy, math.Abs(tr.VelY), dtSec)
		}
		if !ok {
			refined, ok = c.extractor.RefineLocal(frame, prior, dx, dy)
			// If extrapolation overshot a turnaround during a multi-frame occlusion/miss, also
			// probe the last confirmed position directly before falling back to global search.
			if !ok && tr.ConsecutiveMisses >= 2 && (math.Abs(dx) > 4.0 || math.Abs(dy) > 4.0) {
				refined, ok = c.extractor.RefineLocal(frame, prior, 0, 0)
			}
		}
		if ok && !useLockedTemplate && anchor != nil && anchor.radiusPx > 0 {
			minR := math.Max(float64(c.cfg.MinRadiusPx), anchor.radiusPx*(1.0-coordAnchorMaxRadiusDrift))
			maxR := math.Min(float64(c.cfg.MaxRadiusPx), anchor.radiusPx*(1.0+coordAnchorMaxRadiusDrift))
			minA := clampFloat(anchor.axisRatio-coordAnchorMaxAxisDrift, 0.48, 1.0)
			maxA := clampFloat(anchor.axisRatio+coordAnchorMaxAxisDrift, 0.48, 1.0)
			if refined.MajorRadiusPx < minR || refined.MajorRadiusPx > maxR ||
				refined.AxisRatio < minA || refined.AxisRatio > maxA {
				// Clamp runaway radius/aspect drift and re-score candidate geometry cleanly.
				refined.MajorRadiusPx = clampFloat(refined.MajorRadiusPx, minR, maxR)
				refined.AxisRatio = clampFloat(refined.AxisRatio, minA, maxA)
				c.extractor.populateCandidateDetails(frame, &refined)
				if refined.EdgeScore < minLocalRefineScore {
					ok = false
				}
			}
		}
		return refined, ok
	}

	// During unconfirmed/searching startup with many tracks, parallelize read-only RefineLocal
	// across 2 cores with deterministic index ordering so ARM64 startup stays within 30 FPS.
	if !lockedThrottle && nBefore >= 8 && runtime.GOMAXPROCS(0) >= 2 {
		type parJob struct {
			tr     *CandidateTrack
			anchor trackScaleAnchor
			hasAnc bool
		}
		jobs := make([]parJob, nBefore)
		for i, tr := range tracksBefore {
			c.predXScratch[i] = tr.PredCX
			c.predYScratch[i] = tr.PredCY
			if c.lockedID != 0 && tr.ID == c.lockedID {
				lockedPredX = tr.PredCX
				lockedPredY = tr.PredCY
				hasLockedPred = true
			}
			jobs[i].tr = tr
			if anc := c.getOrInitScaleAnchor(tr); anc != nil {
				jobs[i].anchor = *anc
				jobs[i].hasAnc = true
			}
		}
		resCands := make([]RawCandidate, nBefore)
		resOK := make([]bool, nBefore)
		var nextIdx atomic.Int64
		runWorker := func() {
			for {
				i := int(nextIdx.Add(1)) - 1
				if i >= nBefore {
					return
				}
				var ancPtr *trackScaleAnchor
				if jobs[i].hasAnc {
					ancPtr = &jobs[i].anchor
				}
				resCands[i], resOK[i] = refineOne(jobs[i].tr, false, ancPtr)
			}
		}
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			runWorker()
		}()
		runWorker()
		wg.Wait()
		for i := 0; i < nBefore; i++ {
			if resOK[i] {
				c.localCands = append(c.localCands, resCands[i])
				c.localTrackIDs = append(c.localTrackIDs, jobs[i].tr.ID)
			}
		}
	} else {
		for i, tr := range tracksBefore {
			c.predXScratch[i] = tr.PredCX
			c.predYScratch[i] = tr.PredCY
			if c.lockedID != 0 && tr.ID == c.lockedID {
				lockedPredX = tr.PredCX
				lockedPredY = tr.PredCY
				hasLockedPred = true
			}
			if lockedThrottle && tr.ID != c.lockedID {
				// Track top 2 challengers alternating at 15Hz each to stay comfortably within
				// dual-core ARM64 30 FPS budget while preserving <= 1.0s mislock recovery.
				if c.frameCounter%2 == 0 {
					if tr.ID != chalID1 {
						continue
					}
				} else {
					if chalID2 != 0 && tr.ID != chalID2 {
						continue
					}
					if chalID2 == 0 && tr.ID != chalID1 {
						continue
					}
				}
			}

			anchor := c.getOrInitScaleAnchor(tr)
			useLockedTemplate := c.lockedID != 0 && tr.ID == c.lockedID && tr.ConsecutiveMisses == 0 && c.lockedTemplateValid
			if refined, ok := refineOne(tr, useLockedTemplate, anchor); ok {
				c.localCands = append(c.localCands, refined)
				c.localTrackIDs = append(c.localTrackIDs, tr.ID)
			}
		}
	}
	diag.StageMS.LocalRefineMS = msSince(tStage)

	// Detect locked-track anomalies before global search scheduling so abnormal events
	// trigger an immediate early global re-evaluation on the current frame.
	anomalyReason := c.detectLockedAnomaly(gray, w, h, roi, lockedPredX, lockedPredY, hasLockedPred)
	if anomalyReason != "" {
		diag.ReevalTriggered = true
		diag.AnomalyReason = anomalyReason
	}

	// Stage 4: Global / amortized sliced candidate extraction.
	tStage = time.Now()
	globalBatch := c.runGlobalSearch(frame, gray, w, h, roi, ts, gen, anomalyReason != "", &diag)
	diag.StageMS.GlobalSearchMS = msSince(tStage)

	// Merge local refinements and global candidates with scale-aware spatial deduplication.
	c.mergeCandidates(globalBatch)
	diag.RawCandidatesCount = len(c.mergedCands)

	// Stage 5: Optional multi-person detection, lifter selection, and low-rate shoulder assist.
	// Keypoints never enter barbell coordinate or velocity calculations.
	tStage = time.Now()
	lifterDec := LifterDecision{State: LifterStateSearching}
	var peopleList []PersonCandidate
	if c.people != nil && (c.cfg.EnableMultiPerson || c.cfg.EnableShoulderAssist) {
		detected, pErr := c.people.DetectPeople(frame)
		if pErr == nil {
			peopleList = detected
		}
		if c.cfg.EnableMultiPerson {
			lifterDec = c.lifterSelector.Update(peopleList, c.mergedCands, roi, ts)
			if lifterDec.State == LifterStateDeparted &&
				c.lockedID != 0 && c.lockedHadValidMotion &&
				c.lifterSelector.TryResumeFromBacklightDropout(peopleList, roi, ts) {
				lifterDec = c.lifterSelector.lastDecision
			}
			if lifterDec.State == LifterStateLocked {
				c.lastLockedLifterDec = lifterDec
			}
			c.lastLifterDec = lifterDec
			diag.LifterState = lifterDec.State
		}
		if c.cfg.EnableShoulderAssist && len(peopleList) > 0 {
			selectedID := 0
			if c.cfg.EnableMultiPerson && lifterDec.State == LifterStateLocked {
				if lifterDec.LockedTrack != nil && lifterDec.LockedTrack.SourcePersonID != 0 {
					selectedID = lifterDec.LockedTrack.SourcePersonID
				} else {
					selectedID = lifterDec.LockedLifterID
				}
			} else {
				// Pick person closest to ActiveROI center when multi-person lock is disabled.
				selectedID = closestPersonToROI(peopleList, roi)
			}
			if selectedID != 0 {
				c.motionScorer.UpdateShoulderMotion(peopleList, selectedID, ts)
			}
		}
	}
	diag.StageMS.PeopleMS = msSince(tStage)

	// When a locked primary lifter stands close to the top ActiveROI edge during startup
	// (before barbell lock is confirmed), a shoulder-mounted barbell plate can have its top
	// arc clipped above roi.Y0, depressing standard full-circle Hough scores until descent.
	// Probe the visible lower/side rim arc near the locked lifter's upper torso column.
	if c.state != StateLocked && c.cfg.EnableMultiPerson && c.people != nil &&
		lifterDec.State == LifterStateLocked && lifterDec.LockedTrack != nil &&
		lifterDec.LockedTrack.Box.Y1 <= float64(roi.Y0)+12.0 {
		if topCand, ok := c.probeTopClippedLifterPlate(frame, roi, lifterDec); ok {
			c.mergedCands = append([]RawCandidate{topCand}, c.mergedCands...)
		}
	}

	// Stage 6: Associate merged candidates into the multi-target TrackPool.
	// While occluded (StateLost or locked track with >= 3 consecutive misses) with a valid
	// locked template, probe the vertical barbell channel directly for the returning locked
	// plate (preventing stale local refinement onto rack uprights or occluder fabric from
	// blocking re-acquisition or hijacking lockedID).
	var lockedPrevMisses int
	var lockedPrevMeasuredNS int64
	var lockedPrevObsCount int
	var lockedPrevMeasuredCount int
	var lockedWasOccluded bool
	if c.lockedID != 0 && c.hasLockedPrev && c.lockedTemplateValid {
		if ltr, exists := c.pool.Get(c.lockedID); exists {
			lockedPrevMisses = ltr.ConsecutiveMisses
			lockedPrevMeasuredNS = ltr.LastMeasuredNS
			lockedPrevObsCount = ltr.ringCount
			lockedPrevMeasuredCount = ltr.MeasuredCount
			lockedWasOccluded = c.state == StateLost || ltr.ConsecutiveMisses >= 5
			if c.state == StateLost || ltr.ConsecutiveMisses >= 5 {
				if recCand, ok := c.probeLostVerticalChannel(frame, gray, w, h, roi); ok {
					recCand.ForegroundMotion = 1.0
					// Center prediction near the template-verified returning plate and clear stale
					// pre-occlusion velocity so association snaps lockedID directly onto it.
					ltr.PredCX = recCand.CX
					ltr.PredCY = recCand.CY
					ltr.LastRaw.CX = recCand.CX
					ltr.LastRaw.CY = recCand.CY
					ltr.VelX = 0
					ltr.VelY = 0
					// Prepend ahead of all other candidates so protected lockedID matches it first.
					c.mergedCands = append([]RawCandidate{recCand}, c.mergedCands...)
				}
			}
		}
	}
	tStage = time.Now()
	c.pool.AssociateAndUpdate(c.mergedCands, ts, frameIdx)
	// Reject bogus mid-occlusion re-associations onto occluder fabric/background circles
	// whose scale or interior appearance contradicts the locked plate template.
	if lockedWasOccluded && c.lockedID != 0 && c.hasLockedPrev && c.lockedTemplateValid {
		if ltr, exists := c.pool.Get(c.lockedID); exists && ltr.ConsecutiveMisses == 0 {
			prevR := math.Max(c.lockedPrevRaw.MajorRadiusPx, 12.0)
			scaleDiff := math.Abs(ltr.LastRaw.MajorRadiusPx-prevR) / prevR
			sim, validFrac := c.scoreLockedRecoveryAppearance(frame, gray, w, h, roi, ltr.LastRaw.CX, ltr.LastRaw.CY, ltr.LastRaw.MajorRadiusPx, trackAxisRatioOrOne(ltr.LastRaw.AxisRatio))
			if scaleDiff > 0.22 || validFrac < 0.55 || sim < 0.60 {
				ltr.ConsecutiveMisses = lockedPrevMisses + 1
				ltr.LastMeasuredNS = lockedPrevMeasuredNS
				ltr.LastRaw = c.lockedPrevRaw
				ltr.PredCX = c.lockedPrevRaw.CX
				ltr.PredCY = c.lockedPrevRaw.CY
				ltr.VelX = 0
				ltr.VelY = 0
				ltr.MeasuredCount = lockedPrevMeasuredCount
				if ltr.ringCount > lockedPrevObsCount && ltr.ringCount > 0 {
					ltr.ringCount--
				}
			}
		}
	}
	c.syncScaleAnchors()
	diag.ActiveTracks = c.pool.Len()
	diag.StageMS.AssociateMS = msSince(tStage)

	// Bridge severe backlighting/dark-clothing pose-detector dropouts when:
	// (1) a genuine moving barbell plate was already locked on the primary lifter,
	// (2) the locked plate remains within the lost-recovery window in its horizontal channel.
	// If another person briefly crosses in front of the locked channel during that window,
	// hold commits as LifterStateAmbiguous instead of aborting the active rep immediately;
	// if the original plate stays missing past bridgeWindowNS, fall through to LifterStateDeparted.
	effectiveLifterDec := lifterDec
	if c.cfg.EnableMultiPerson && c.people != nil &&
		(lifterDec.State == LifterStateAmbiguous || lifterDec.State == LifterStateDeparted) &&
		c.lastLockedLifterDec.State == LifterStateLocked &&
		c.lockedID != 0 && c.lockedHadValidMotion {
		if ltr, ok := c.pool.Get(c.lockedID); ok {
			bridgeWindowNS := c.cfg.LostTimeoutNS
			if bridgeWindowNS < int64(900*time.Millisecond) {
				bridgeWindowNS = int64(900 * time.Millisecond)
			}
			withinLostWindow := (ts - ltr.LastMeasuredNS) <= bridgeWindowNS
			// Check horizontal barbell channel (X within the locked lifter's NearPlateROI)
			// rather than the static standing Y band so deep squat bottoms during backlit
			// pose dropouts never clip 1px past the standing NearPlateROI.Y1.
			nearROI := c.lastLockedLifterDec.NearPlateROI
			inLockedChannel := !nearROI.Valid ||
				(ltr.LastRaw.CX >= float64(nearROI.X0) && ltr.LastRaw.CX < float64(nearROI.X1))
			if withinLostWindow && inLockedChannel {
				if c.lifterSelector.HasOtherPersonNearLocked(peopleList) {
					effectiveLifterDec = c.lastLockedLifterDec
					effectiveLifterDec.State = LifterStateAmbiguous
				} else {
					effectiveLifterDec = c.lastLockedLifterDec
					// Allow full active vertical travel inside the locked horizontal channel while bridging,
					// and drop stale bystander anchors saved from earlier frames.
					effectiveLifterDec.bystanderCount = 0
					if effectiveLifterDec.NearPlateROI.Valid && roi.Valid {
						effectiveLifterDec.NearPlateROI.Y0 = roi.Y0
						effectiveLifterDec.NearPlateROI.Y1 = roi.Y1
						effectiveLifterDec.lockedAnchor.barY = roi.CenterY
						effectiveLifterDec.lockedAnchor.barBandY = math.Max(effectiveLifterDec.lockedAnchor.barBandY, float64(roi.Height())*0.55)
					}
				}
			}
		}
	}

	// Stage 7: Multi-dimensional evidence scoring across all tracks in the pool.
	tStage = time.Now()
	anySufficientMotion := c.scoreAllTracks(gray, w, h, roi, effectiveLifterDec, ts)
	diag.StageMS.ScoreMS = msSince(tStage)

	// Track consecutive frames where the active locked track failed lifter association so
	// isolated 1-2 frame wrist-keypoint jitters do not spuriously kick a healthy locked track
	// into StateCorrecting.
	if c.state == StateLocked && c.lockedID != 0 && c.cfg.EnableMultiPerson && c.people != nil && effectiveLifterDec.State == LifterStateLocked {
		if li := c.findEvalIndex(c.lockedID); li >= 0 {
			ev := &c.evalScratch[li]
			if !ev.allowedByLifter && c.lockedHadValidMotion && ev.track.ConsecutiveMisses == 0 {
				c.lockedDisallowedStreak++
				if c.lockedDisallowedStreak < 3 {
					ev.allowedByLifter = true
					ev.totalScore = math.Max(ev.totalScore, 0.50*ev.effMotionScore+0.30*ev.appearScore)
					ev.track.TotalScore = ev.totalScore
				}
			} else if ev.allowedByLifter {
				c.lockedDisallowedStreak = 0
			}
		}
	} else {
		c.lockedDisallowedStreak = 0
	}

	// Stage 8: State machine transition, hysteresis confirmation, auto-scale, and replay decision.
	tStage = time.Now()
	dec := c.decide(frame, gray, w, h, roi, ts, lastCommittedRepEndNS, effectiveLifterDec, peopleList, anySufficientMotion, anomalyReason != "", &diag)
	diag.StageMS.DecideMS = msSince(tStage)

	// Update locked previous reference and oriented-gradient/luma template ONLY on clean locked frames
	// (never overwrite lockedPrevRaw while StateLost, or stale local drift onto a rack upright
	// during occlusion will shift the recovery corridor off the true barbell channel).
	if c.lockedID != 0 {
		if ltr, ok := c.pool.Get(c.lockedID); ok && ltr.ConsecutiveMisses == 0 {
			if c.state == StateLocked && dec.Action == ActionRealtimeSample {
				c.lockedPrevRaw = ltr.LastRaw
				c.hasLockedPrev = true
				if c.lockedPolaritySign == 0 {
					c.lockedPolaritySign = c.extractor.measureRimPolarity(frame, ltr.LastRaw.CX, ltr.LastRaw.CY, ltr.LastRaw.MajorRadiusPx, ltr.LastRaw.AxisRatio)
				}
				c.updateLockedTemplate(frame, gray, w, h, roi, ltr.LastRaw)
			}
		} else {
			// Clear short-horizon prev-frame gradient on misses so occlusion recovery stays anchored to gradFix + edge.
			c.lockedGradPrvValid = false
		}
	} else {
		c.hasLockedPrev = false
		c.lockedTemplateValid = false
		c.lockedGradPrvValid = false
	}

	// Refresh ~50ms lagged luma reference for next frame's foreground rim-motion cue.
	c.updateLagGray(gray, w, h, ts)

	diag.State = dec.State
	diag.Action = dec.Action
	diag.LockedTrackID = c.lockedID
	diag.SwitchCount = c.switchCount
	diag.StageMS.TotalMS = msSince(tStart)
	c.lastDiag = diag
	c.lastDecision = dec
	return dec, nil
}

func (c *Coordinator) handleBlackoutFrame(ts int64, frameIdx int, diag *FrameDiagnostics) Decision {
	c.pool.AssociateAndUpdate(nil, ts, frameIdx)

	switch c.state {
	case StateLocked, StateCorrecting:
		ltr, ok := c.pool.Get(c.lockedID)
		if !ok || (ts-ltr.LastMeasuredNS) > c.cfg.LostTimeoutNS {
			c.state = StateLost
			c.lostSinceNS = ts
			c.challengerID = 0
			c.challengerLeadSinceNS = 0
			c.suspectSinceNS = 0
			c.recoverSinceNS = 0
			return Decision{
				State:         StateLost,
				Action:        ActionNone,
				VelocityValid: false,
				ActiveTrackID: int(c.lockedID),
			}
		}
		act := ActionNone
		if c.state == StateCorrecting {
			act = ActionHoldCommit
		}
		return Decision{
			State:         c.state,
			Action:        act,
			VelocityValid: false,
			ActiveTrackID: int(c.lockedID),
		}
	case StateLost:
		return Decision{
			State:         StateLost,
			Action:        ActionNone,
			VelocityValid: false,
			ActiveTrackID: int(c.lockedID),
		}
	default:
		c.state = StateSearching
		c.confirmLeadID = 0
		c.confirmLeadSinceNS = 0
		return Decision{
			State:         StateSearching,
			Action:        ActionNone,
			VelocityValid: false,
		}
	}
}

func (c *Coordinator) detectLockedAnomaly(
	gray []uint8,
	w, h int,
	roi ActiveROI,
	lockedPredX, lockedPredY float64,
	hasLockedPred bool,
) string {
	if c.state != StateLocked || c.lockedID == 0 {
		return ""
	}
	ltr, ok := c.pool.Get(c.lockedID)
	if !ok {
		return "locked_track_missing"
	}

	// Check if local refinement succeeded for the locked track on the current frame.
	var refined RawCandidate
	foundLocal := false
	for i, tid := range c.localTrackIDs {
		if tid == c.lockedID {
			refined = c.localCands[i]
			foundLocal = true
			break
		}
	}

	if !foundLocal {
		if ltr.ConsecutiveMisses+1 >= coordAnomalyMissFrames {
			return "consecutive_misses"
		}
		return ""
	}

	if c.hasLockedPrev && c.lockedPrevRaw.MajorRadiusPx > 0 {
		prevR := c.lockedPrevRaw.MajorRadiusPx
		refX, refY := c.lockedPrevRaw.CX, c.lockedPrevRaw.CY
		if hasLockedPred && ltr.ConsecutiveMisses == 0 {
			refX, refY = lockedPredX, lockedPredY
		}
		// Allow larger displacement when re-acquiring immediately after multi-frame occlusion.
		jumpLimit := coordPosJumpRadiusRatio * prevR
		if ltr.ConsecutiveMisses > 0 {
			jumpLimit = math.Max(jumpLimit*2.2, 48.0)
		}
		if math.Hypot(refined.CX-refX, refined.CY-refY) > jumpLimit {
			return "position_jump"
		}
		if math.Abs(refined.MajorRadiusPx-prevR)/prevR > coordScaleJumpRatio {
			return "scale_jump"
		}
	}

	if c.cfg.EnableStructureEvidence {
		sb := c.structureScorer.Score(gray, w, h, roi, refined)
		if sb.OuterSupport < coordMinOuterSupport {
			return "outer_support_drop"
		}
	} else if refined.EdgeScore < coordMinOuterSupport {
		return "edge_score_drop"
	}
	return ""
}

func (c *Coordinator) runGlobalSearch(
	frame *model.Frame,
	gray []uint8,
	w, h int,
	roi ActiveROI,
	ts int64,
	gen uint64,
	earlyAnomaly bool,
	diag *FrameDiagnostics,
) []RawCandidate {
	// Discard any accumulated slices from a previous generation.
	if c.sliceAccumGen != gen {
		c.sliceAccum = c.sliceAccum[:0]
		c.sliceAccumGen = gen
		c.sliceCycleActive = false
		c.sliceIdx = 0
	}

	totalSlices := c.cfg.GlobalSearchSlices
	if totalSlices <= 0 {
		totalSlices = 1
	}

	// 1. Cold start (empty pool) or anomaly-triggered early re-eval or immediate lost recovery:
	// run full global scan synchronously to guarantee rapid recall (<= 0.5s after occlusion).
	needFullNow := false
	switch {
	case c.pool.Len() == 0:
		needFullNow = true
	case earlyAnomaly:
		needFullNow = true
	case c.state == StateLost:
		// Run full global scan immediately upon loss and periodically (every ~60ms) until found.
		if c.lastLostGlobalNS == 0 || (ts-c.lastLostGlobalNS) >= int64(60*time.Millisecond) {
			needFullNow = true
			c.lastLostGlobalNS = ts
		}
	case (c.state == StateSearching || c.state == StateUnconfirmed) && !c.hasGlobalReeval:
		needFullNow = true
	}

	if needFullNow {
		c.sliceCycleActive = false
		c.sliceIdx = 0
		c.sliceAccum = c.sliceAccum[:0]
		c.hasGlobalReeval = true
		c.lastGlobalReevalNS = ts
		diag.GlobalSearchRan = true
		diag.SliceIdx = -1
		askCap := c.cfg.MaxCandidates
		if c.lagGrayValid && (c.state == StateSearching || c.state == StateUnconfirmed || c.state == StateLost) {
			askCap = c.cfg.MaxCandidates * 2
		}
		batch := c.extractor.ExtractGlobal(frame, askCap)
		return c.prioritizeGlobalBatch(batch, gray, w, h, roi, c.cfg.MaxCandidates)
	}

	// 2. Periodic amortized sliced global re-evaluation.
	// In StateLocked, relax periodic cadence so dual-core ARM64 steady-state P95 stays
	// well below 33.3ms (anomalies still trigger immediate full re-evaluation, and
	// unvalidated/injected locks still re-evaluate every 750ms for <= 1.0s mislock recovery).
	effectiveInterval := c.cfg.PeriodicReevalIntervalNS
	if c.state == StateLocked {
		if c.lockedHadValidMotion {
			if effectiveInterval < int64(3000*time.Millisecond) {
				effectiveInterval = int64(3000 * time.Millisecond)
			}
			if totalSlices < 10 {
				totalSlices = 10
			}
		} else {
			if effectiveInterval < int64(900*time.Millisecond) {
				effectiveInterval = int64(900 * time.Millisecond)
			}
			if totalSlices < 8 {
				totalSlices = 8
			}
		}
	}
	periodicDue := c.cfg.EnablePeriodicReeval &&
		(!c.hasGlobalReeval || (ts-c.lastGlobalReevalNS) >= effectiveInterval)

	if c.state == StateSearching || c.state == StateUnconfirmed || c.state == StateCorrecting {
		// When multi-person gating is active, refresh every 200ms during unconfirmed startup so
		// plates on the newly confirmed lifter enter quickly. In single-person mode with a full
		// candidate pool (>=8), relax to >=600ms so dual-core ARM64 clears cold-start latency
		// well inside the 30 FPS real-time budget without piling up backlog frames.
		interval := c.cfg.PeriodicReevalIntervalNS
		if c.state == StateUnconfirmed && c.pool.Len() >= 8 {
			if c.cfg.EnableMultiPerson && c.people != nil {
				if interval > int64(200*time.Millisecond) {
					interval = int64(200 * time.Millisecond)
				}
			} else if interval < int64(600*time.Millisecond) {
				interval = int64(600 * time.Millisecond)
			}
		} else if interval > int64(250*time.Millisecond) {
			interval = int64(250 * time.Millisecond)
		}
		if c.cfg.EnablePeriodicReeval || c.state == StateSearching || c.state == StateUnconfirmed {
			periodicDue = !c.hasGlobalReeval || (ts-c.lastGlobalReevalNS) >= interval
		}
	}

	// Optional rate-limited background async path for steady-state periodic re-evaluation.
	if c.asyncEnabled && (c.state == StateLocked || (c.state == StateUnconfirmed && c.pool.Len() >= 8)) {
		batch := c.stepAsyncGlobalSlice(frame, ts, gen, totalSlices, periodicDue, diag)
		return c.prioritizeGlobalBatch(batch, gray, w, h, roi, c.cfg.MaxCandidates)
	}

	if !c.sliceCycleActive && periodicDue {
		c.sliceCycleActive = true
		c.sliceIdx = 0
		c.sliceAccum = c.sliceAccum[:0]
		c.sliceAccumGen = gen
	}

	if !c.sliceCycleActive {
		return nil
	}

	curSlice := c.sliceIdx
	diag.GlobalSearchRan = true
	diag.SliceIdx = curSlice

	sliceCands := c.extractor.ExtractGlobalSlice(frame, curSlice, totalSlices)
	c.sliceIdx++

	// While searching/unconfirmed/correcting, emit fresh current-frame detections immediately
	// when multi-person gating is active (avoiding stale 4-frame realignment drops on fast-moving
	// plates), while keeping standard slice accumulation when multi-person is disabled so slow
	// startup walkouts still accumulate cleanly.
	if c.state != StateLocked && c.cfg.EnableMultiPerson && c.people != nil {
		if c.sliceIdx >= totalSlices {
			c.sliceCycleActive = false
			c.sliceIdx = 0
			c.lastGlobalReevalNS = ts
		}
		return c.prioritizeGlobalBatch(sliceCands, gray, w, h, roi, c.cfg.MaxCandidates)
	}

	for i := range sliceCands {
		c.sliceAccum = append(c.sliceAccum, slicedCandidate{
			cand:     sliceCands[i],
			sliceIdx: curSlice,
		})
	}

	if c.sliceIdx < totalSlices {
		// Wait until a full slice cycle has been collected before merging into TrackPool.
		return nil
	}

	// Full cycle complete: re-align earlier-slice candidates that aren't already covered by local
	// refinements onto the current frame before returning the merged batch.
	c.sliceCycleActive = false
	c.sliceIdx = 0
	c.lastGlobalReevalNS = ts
	batch := c.finalizeSliceAccum(frame, totalSlices-1)
	return c.prioritizeGlobalBatch(batch, gray, w, h, roi, c.cfg.MaxCandidates)
}

// prioritizeGlobalBatch annotates global/sliced candidates with camera-compensated foreground
// rim motion (when lagGray is ready) and trims oversized batches so moving barbell plates
// outrank static background circles (spare plates, rack fixtures, windows) without extra scan cost.
func (c *Coordinator) prioritizeGlobalBatch(
	batch []RawCandidate,
	gray []uint8,
	w, h int,
	roi ActiveROI,
	capN int,
) []RawCandidate {
	if len(batch) == 0 {
		return batch
	}
	if c.lagGrayValid && c.cfg.EnableMotionEvidence {
		for i := range batch {
			batch[i].ForegroundMotion = c.scoreRimTemporalMotion(
				gray, w, h, roi,
				batch[i].CX, batch[i].CY, batch[i].MajorRadiusPx,
				trackAxisRatioOrOne(batch[i].AxisRatio),
			)
		}
	}
	if capN > 0 && len(batch) > capN {
		for i := 1; i < len(batch); i++ {
			cur := batch[i]
			curScore := rankScore(cur) + 0.35*cur.ForegroundMotion
			j := i - 1
			for j >= 0 && (rankScore(batch[j])+0.35*batch[j].ForegroundMotion) < curScore {
				batch[j+1] = batch[j]
				j--
			}
			batch[j+1] = cur
		}
		batch = batch[:capN]
	}
	return batch
}

func (c *Coordinator) stepAsyncGlobalSlice(
	frame *model.Frame,
	ts int64,
	gen uint64,
	totalSlices int,
	periodicDue bool,
	diag *FrameDiagnostics,
) []RawCandidate {
	var completed []RawCandidate

	// Harvest any finished async slice result matching current generation.
	select {
	case res := <-c.asyncResCh:
		if res.gen == gen {
			for i := range res.cands {
				c.sliceAccum = append(c.sliceAccum, slicedCandidate{
					cand:     res.cands[i],
					sliceIdx: res.sliceIdx,
				})
			}
			if res.sliceIdx >= totalSlices-1 {
				c.sliceCycleActive = false
				c.sliceIdx = 0
				c.lastGlobalReevalNS = ts
				completed = c.finalizeSliceAccum(frame, res.sliceIdx)
			}
		}
	default:
	}

	if !c.sliceCycleActive && periodicDue {
		c.sliceCycleActive = true
		c.sliceIdx = 0
		c.sliceAccum = c.sliceAccum[:0]
		c.sliceAccumGen = gen
	}

	// Submit at most one in-flight background slice job at a time (rate-limited).
	if c.sliceCycleActive && c.sliceIdx < totalSlices && c.asyncInFlight.CompareAndSwap(false, true) {
		curSlice := c.sliceIdx
		c.sliceIdx++
		diag.GlobalSearchRan = true
		diag.SliceIdx = curSlice

		if cap(c.asyncFrameBuf) < len(frame.Data) {
			c.asyncFrameBuf = make([]byte, len(frame.Data))
		} else {
			c.asyncFrameBuf = c.asyncFrameBuf[:len(frame.Data)]
		}
		copy(c.asyncFrameBuf, frame.Data)
		job := asyncSearchJob{
			gen:         gen,
			sliceIdx:    curSlice,
			totalSlices: totalSlices,
			width:       frame.Width,
			height:      frame.Height,
			stride:      frameStride(frame),
			format:      frame.Format,
			seq:         frame.Seq,
			timestampNS: frame.TimestampNS,
			data:        c.asyncFrameBuf,
		}
		select {
		case c.asyncJobCh <- job:
		default:
			c.asyncInFlight.Store(false)
		}
	}

	return completed
}

func (c *Coordinator) finalizeSliceAccum(frame *model.Frame, lastSliceIdx int) []RawCandidate {
	if len(c.sliceAccum) == 0 {
		return nil
	}

	out := make([]RawCandidate, 0, len(c.sliceAccum))
	realigned := 0
	maxRealign := len(c.sliceAccum)
	if c.state == StateLocked {
		// Prioritize strongest plate candidates by rankScore before bounding main-thread re-alignment.
		for i := 1; i < len(c.sliceAccum); i++ {
			cur := c.sliceAccum[i]
			curRank := rankScore(cur.cand)
			j := i - 1
			for j >= 0 && rankScore(c.sliceAccum[j].cand) < curRank {
				c.sliceAccum[j+1] = c.sliceAccum[j]
				j--
			}
			c.sliceAccum[j+1] = cur
		}
		maxRealign = 6
	}
	for i := range c.sliceAccum {
		sc := c.sliceAccum[i]
		cand := sc.cand

		// Skip re-refining candidates already closely covered by a local refinement on this frame.
		coveredByLocal := false
		for j := range c.localCands {
			if isMergeDuplicate(c.localCands[j], cand) {
				coveredByLocal = true
				break
			}
		}
		if coveredByLocal {
			continue
		}

		// Re-align candidates collected on earlier slices onto the current frame so moving
		// barbell plates enter TrackPool at their exact current-frame coordinates.
		if sc.sliceIdx < lastSliceIdx {
			if realigned >= maxRealign {
				continue
			}
			realigned++
			if refined, ok := c.extractor.RefineLocal(frame, cand, 0, 0); ok {
				cand = refined
			} else {
				continue
			}
		}

		dup := false
		for j := range out {
			if isMergeDuplicate(out[j], cand) {
				if rankScore(cand) > rankScore(out[j]) {
					out[j] = cand
				}
				dup = true
				break
			}
		}
		if !dup {
			out = append(out, cand)
		}
	}
	c.sliceAccum = c.sliceAccum[:0]
	return out
}

func (c *Coordinator) mergeCandidates(globalBatch []RawCandidate) {
	c.mergedCands = c.mergedCands[:0]

	// Prioritize the locked track's local refinement first so no duplicate can displace it.
	if c.lockedID != 0 {
		for i, tid := range c.localTrackIDs {
			if tid == c.lockedID {
				c.mergedCands = append(c.mergedCands, c.localCands[i])
				break
			}
		}
	}

	// Add remaining local refinements, deduplicating tracks that converged onto the same feature.
	for i, cand := range c.localCands {
		if c.lockedID != 0 && c.localTrackIDs[i] == c.lockedID {
			continue
		}
		dup := false
		for j := range c.mergedCands {
			if isStrictLocalDuplicate(c.mergedCands[j], cand) {
				dup = true
				break
			}
		}
		if !dup {
			c.mergedCands = append(c.mergedCands, cand)
		}
	}

	// Merge global/sliced discoveries that do not duplicate an existing local refinement.
	for i := range globalBatch {
		cand := globalBatch[i]
		dup := false
		for j := range c.mergedCands {
			if isMergeDuplicate(c.mergedCands[j], cand) {
				dup = true
				break
			}
		}
		if !dup {
			c.mergedCands = append(c.mergedCands, cand)
		}
	}
}

func (c *Coordinator) scoreAllTracks(
	gray []uint8,
	w, h int,
	roi ActiveROI,
	lifterDec LifterDecision,
	ts int64,
) bool {
	tracks := c.pool.Tracks()
	c.evalScratch = c.evalScratch[:0]

	multiPersonActive := c.cfg.EnableMultiPerson && c.people != nil
	lifterLocked := multiPersonActive && lifterDec.State == LifterStateLocked

	// Pass 1: compute structure, scale-neutral motion, and lifter association evidence per track.
	roiH := math.Max(float64(roi.Height()), 240.0)
	anySufficientMotion := false
	for _, tr := range tracks {
		var sb StructureBreakdown
		var structScore float64
		edgeScore := clampFloat(tr.LastRaw.EdgeScore, 0, 1)

		if c.cfg.EnableStructureEvidence {
			if tr.ConsecutiveMisses == 0 {
				sb = c.structureScorer.Score(gray, w, h, roi, tr.LastRaw)
				structScore = sb.Total
			} else {
				structScore = clampFloat(tr.StructureScore*0.92, 0, 1)
				sb.Total = structScore
			}
		} else {
			structScore = edgeScore
			sb.Total = edgeScore
		}

		var appearScore float64
		if c.cfg.EnableStructureEvidence {
			appearScore = clampFloat(0.70*structScore+0.30*edgeScore, 0, 1)
		} else {
			appearScore = edgeScore
		}

		var mb MotionBreakdown
		var effMotion float64
		if c.cfg.EnableMotionEvidence {
			obs := tr.ObservationsSince(0, c.obsScratch)
			subObs := subsampleForMotion(obs, coordMotionSampleStepNS, c.motionScratch)
			mb = c.motionScorer.ScoreTrack(subObs, tr.MotionScore, ts)
			effMotion = computeScaleNeutralMotionScore(mb, tr.MotionScore, roiH, c.cfg.EnableShoulderAssist)
		}

		lifterScore := 0.0
		allowed := true
		if lifterLocked {
			lifterScore, allowed = lifterDec.PlateAssociationScore(tr.LastRaw)
		} else if multiPersonActive && lifterDec.State == LifterStateDeparted {
			allowed = false
		}

		// Gate scene-wide motion dominance on plausible plate appearance AND recent active
		// displacement so a background distractor that jumped once at track birth and then
		// froze (even if PausePreserved fired) cannot hijack initial lock from the true plate.
		suffMotion := (mb.NetDispPx >= coordMinSufficientDispPx && mb.VerticalRatio >= 0.42 && effMotion >= 0.22) ||
			(mb.PausePreserved && effMotion >= 0.32)
		if suffMotion && tr.ID != c.lockedID {
			recentDisp := trackRecentDispPx(tr, ts-int64(250*time.Millisecond), c.obsScratch)
			nd, _, maxStep := trackTranslationStats(tr, c.obsScratch)
			// Reject single-frame association jumps where over half the claimed travel occurred in 1 frame.
			if recentDisp < 6.0 || mb.NetDispPx < 18.0 || (nd > 0 && maxStep > 0.50*nd) {
				suffMotion = false
			}
		}
		// Allow high-structure, near-circular plates in strong backlit/low-contrast scenes
		// (where grayscale edge magnitude dips to 0.30..0.39) to qualify once genuine motion exists.
		edgeOK := edgeScore >= 0.40 ||
			(edgeScore >= 0.30 &&
				tr.LastRaw.MajorRadiusPx >= 30.0 &&
				trackAxisRatioOrOne(tr.LastRaw.AxisRatio) >= 0.78 &&
				(!c.cfg.EnableStructureEvidence || math.Max(structScore, tr.StructureScore) >= 0.62))
		crediblePlate := tr.ConsecutiveMisses == 0 &&
			tr.LastRaw.MajorRadiusPx >= 26.0 &&
			edgeOK &&
			(!c.cfg.EnableStructureEvidence || math.Max(structScore, tr.StructureScore) >= 0.50)
		if allowed && suffMotion && crediblePlate {
			anySufficientMotion = true
		}

		c.evalScratch = append(c.evalScratch, scoredTrackEval{
			track:            tr,
			structBreakdown:  sb,
			motionBreakdown:  mb,
			lifterScore:      lifterScore,
			allowedByLifter:  allowed,
			appearScore:      appearScore,
			effMotionScore:   effMotion,
			sufficientMotion: suffMotion,
		})
	}

	// Pass 2: suppress smaller inner sub-circles (metallic hubs, inner logos, inner shadows)
	// geometrically enclosed inside a strong coherently moving outer barbell plate rim.
	hasOuterBonus := make([]bool, len(c.evalScratch))
	for i := range c.evalScratch {
		outer := &c.evalScratch[i]
		if !outer.allowedByLifter || outer.track.ConsecutiveMisses > 0 {
			continue
		}
		outerR := outer.track.LastRaw.MajorRadiusPx
		if outerR < coordEnclosedMinOuterR ||
			outer.structBreakdown.Total < coordEnclosedMinOuterStr ||
			outer.track.LastRaw.EdgeScore < coordEnclosedMinOuterEdg {
			continue
		}
		for j := range c.evalScratch {
			if i == j {
				continue
			}
			inner := &c.evalScratch[j]
			innerR := inner.track.LastRaw.MajorRadiusPx
			if innerR > coordEnclosedMaxInnerR || innerR >= coordEnclosedMaxRatio*outerR {
				continue
			}
			dist := math.Hypot(inner.track.LastRaw.CX-outer.track.LastRaw.CX, inner.track.LastRaw.CY-outer.track.LastRaw.CY)
			if dist+innerR > coordEnclosedContainMult*outerR {
				continue
			}
			// Guard against a stationary background circle swallowing an independently moving plate.
			if c.cfg.EnableMotionEvidence && inner.sufficientMotion &&
				outer.motionBreakdown.NetDispPx < 0.45*inner.motionBreakdown.NetDispPx {
				continue
			}
			inner.isConcentricInner = true
			// Only award the concentric-hub bonus when the inner hub is genuinely concentric
			// inside a strong, high-edge outer rim (preventing oversized halos from gaining bonus).
			if dist <= 0.28*outerR && outer.structBreakdown.Total >= 0.65 && outer.track.LastRaw.EdgeScore >= 0.45 {
				hasOuterBonus[i] = true
			}
		}
	}

	// Pass 3: compute fused TotalScore with motion dominance when active motion exists,
	// preserving full [0, 1] retention scale when stationary so TrackPool never evicts true plates.
	for i := range c.evalScratch {
		ev := &c.evalScratch[i]
		tr := ev.track

		var total float64
		if !ev.allowedByLifter {
			total = 0
		} else if !c.cfg.EnableMotionEvidence {
			// Motion-disabled ablation mode: rely on structural/edge appearance (+ optional lifter).
			if lifterLocked {
				total = 0.80*ev.appearScore + 0.20*ev.lifterScore
			} else {
				total = ev.appearScore
			}
		} else if anySufficientMotion {
			// Active motion present in scene: motion consistency dominates for moving tracks,
			// while non-moving distractors (!sufficientMotion) are kept well below moving plates
			// (TrackPool eviction protection still uses appearance-anchored ScoreEMA below).
			if !ev.sufficientMotion {
				if lifterLocked {
					total = 0.25*ev.appearScore + 0.10*ev.lifterScore
				} else {
					total = 0.28 * ev.appearScore
				}
			} else if lifterLocked {
				total = 0.62*ev.effMotionScore + 0.23*ev.appearScore + 0.15*ev.lifterScore
			} else {
				total = 0.72*ev.effMotionScore + 0.28*ev.appearScore
			}
		} else {
			// Scene currently stationary: keep full [0, 1] appearance scale for TrackPool retention;
			// lock confirmation remains strictly gated on motion evidence in decideUnconfirmed.
			if lifterLocked {
				total = 0.80*ev.appearScore + 0.20*ev.lifterScore
			} else {
				total = ev.appearScore
			}
		}

		if ev.allowedByLifter && total > 0 {
			// Radius plausibility prior suppresses tiny r<32px hubs/joints vs genuine barbell plates.
			r := tr.LastRaw.MajorRadiusPx
			if r < coordSmallRadiusPivotPx {
				scaleFactor := 0.64 + 0.36*clampFloat((r-coordSmallRadiusFloorPx)/(coordSmallRadiusPivotPx-coordSmallRadiusFloorPx), 0, 1)
				total *= scaleFactor
			}
			if hasOuterBonus[i] {
				ev.hasOuterBonus = true
				total = clampFloat(total+coordConcentricOuterBonus, 0, 1)
			}
			if ev.isConcentricInner {
				total *= coordConcentricInnerScale
			}
			// Small continuity bonus discourages 1-frame transient flickers.
			if tr.MeasuredCount >= 3 {
				contBonus := 0.03 * math.Min(float64(tr.MeasuredCount)/15.0, 1.0)
				total = clampFloat(total+contBonus, 0, 1)
			}
			// Decay missed tracks slightly so live measured tracks take precedence.
			if tr.ConsecutiveMisses > 0 {
				total *= math.Pow(0.88, float64(tr.ConsecutiveMisses))
			}
		}

		ev.totalScore = clampFloat(total, 0, 1)

		tr.StructureScore = ev.structBreakdown.Total
		tr.MotionScore = ev.effMotionScore
		tr.LifterScore = ev.lifterScore
		tr.TotalScore = ev.totalScore
		// TrackPool uses ScoreEMA for pool-full eviction retention; keep it anchored by
		// appearance quality so genuine stationary barbell plates are never evicted before
		// lifting starts when another noisy track moves first.
		retentionScore := math.Max(ev.totalScore, 0.90*ev.appearScore)
		if !ev.allowedByLifter {
			retentionScore = 0
		}
		if tr.ScoreEMA == 0 {
			tr.ScoreEMA = retentionScore
		} else {
			tr.ScoreEMA = 0.65*tr.ScoreEMA + 0.35*retentionScore
		}

		// Mirror latest scores into the newest ring-buffer observation for replay/diagnostics.
		if tr.ringCount > 0 && len(tr.obsRing) > 0 {
			lastIdx := (tr.ringHead + tr.ringCount - 1) % len(tr.obsRing)
			tr.obsRing[lastIdx].StructureScore = tr.StructureScore
			tr.obsRing[lastIdx].MotionScore = tr.MotionScore
			tr.obsRing[lastIdx].TotalScore = tr.TotalScore
		}
	}

	return anySufficientMotion
}

func (c *Coordinator) decide(
	frame *model.Frame,
	gray []uint8,
	w, h int,
	roi ActiveROI,
	ts int64,
	lastCommittedRepEndNS int64,
	lifterDec LifterDecision,
	peopleList []PersonCandidate,
	anySufficientMotion bool,
	anomalyDetected bool,
	diag *FrameDiagnostics,
) Decision {
	multiPersonActive := c.cfg.EnableMultiPerson && c.people != nil
	selectedLifter := resolveSelectedLifter(lifterDec, peopleList)

	// Record best eligible and runner-up candidates for diagnostics and transitions.
	bestIdx, secondIdx := c.findTopEligibleTracks(0)
	if bestIdx >= 0 {
		diag.BestTrackID = c.evalScratch[bestIdx].track.ID
		diag.StructureBreakdown = c.evalScratch[bestIdx].structBreakdown
		diag.MotionBreakdown = c.evalScratch[bestIdx].motionBreakdown
	}

	// Hard multi-person departure rule: immediately pause counting without switching lifters.
	if multiPersonActive && lifterDec.State == LifterStateDeparted {
		prevState := c.state
		c.state = StateLost
		c.lostSinceNS = ts
		c.challengerID = 0
		c.challengerLeadSinceNS = 0
		c.suspectSinceNS = 0
		c.recoverSinceNS = 0
		c.confirmLeadID = 0
		c.confirmLeadSinceNS = 0
		c.lifterHoldActive = false

		act := ActionNone
		if prevState == StateLocked || prevState == StateCorrecting {
			act = ActionAbortCurrentRep
		}
		return Decision{
			State:          StateLost,
			Action:         act,
			VelocityValid:  false,
			ActiveTrackID:  int(c.lockedID),
			SelectedLifter: selectedLifter,
		}
	}

	// Multi-person ambiguity rule: hold commits and block new locks or switches until resolved.
	if multiPersonActive && lifterDec.State == LifterStateAmbiguous {
		c.confirmLeadID = 0
		c.confirmLeadSinceNS = 0
		if c.state == StateLost {
			return Decision{
				State:          StateLost,
				Action:         ActionNone,
				VelocityValid:  false,
				ActiveTrackID:  int(c.lockedID),
				SelectedLifter: selectedLifter,
			}
		}
		if c.state == StateLocked || c.state == StateCorrecting {
			c.lifterHoldActive = true
			if c.lockedID != 0 {
				if ltr, ok := c.pool.Get(c.lockedID); ok && ltr.ConsecutiveMisses > 0 && (ts-ltr.LastMeasuredNS) > c.cfg.LostTimeoutNS {
					c.state = StateLost
					c.lostSinceNS = ts
					return Decision{
						State:          StateLost,
						Action:         ActionNone,
						VelocityValid:  false,
						ActiveTrackID:  int(c.lockedID),
						SelectedLifter: selectedLifter,
					}
				}
			}
			return Decision{
				State:          StateCorrecting,
				Action:         ActionHoldCommit,
				VelocityValid:  false,
				ActiveTrackID:  int(c.lockedID),
				SelectedLifter: selectedLifter,
			}
		}
		return Decision{
			State:          StateUnconfirmed,
			Action:         ActionNone,
			VelocityValid:  false,
			SelectedLifter: selectedLifter,
		}
	}

	// While multi-person is enabled and no primary lifter has been locked yet, stay unconfirmed
	// while TrackPool continues caching plate observations for retroactive first-rep recovery.
	if multiPersonActive && lifterDec.State == LifterStateSearching {
		c.confirmLeadID = 0
		c.confirmLeadSinceNS = 0
		if c.pool.Len() > 0 {
			c.state = StateUnconfirmed
		} else {
			c.state = StateSearching
		}
		return Decision{
			State:          c.state,
			Action:         ActionNone,
			VelocityValid:  false,
			SelectedLifter: selectedLifter,
		}
	}

	switch c.state {
	case StateSearching, StateUnconfirmed:
		return c.decideUnconfirmed(ts, lastCommittedRepEndNS, bestIdx, secondIdx, anySufficientMotion, lifterDec, selectedLifter)

	case StateLocked:
		return c.decideLocked(ts, lastCommittedRepEndNS, anomalyDetected, selectedLifter, diag)

	case StateCorrecting:
		return c.decideCorrecting(ts, lastCommittedRepEndNS, selectedLifter, diag)

	case StateLost:
		return c.decideLost(frame, gray, w, h, roi, ts, lastCommittedRepEndNS, bestIdx, secondIdx, anySufficientMotion, selectedLifter, diag)

	default:
		c.state = StateSearching
		return Decision{State: StateSearching, Action: ActionNone, VelocityValid: false, SelectedLifter: selectedLifter}
	}
}

func (c *Coordinator) decideUnconfirmed(
	ts int64,
	lastCommittedRepEndNS int64,
	bestIdx, secondIdx int,
	anySufficientMotion bool,
	lifterDec LifterDecision,
	selectedLifter *PersonCandidate,
) Decision {
	if bestIdx < 0 {
		c.state = StateSearching
		c.confirmLeadID = 0
		c.confirmLeadSinceNS = 0
		return Decision{
			State:          StateSearching,
			Action:         ActionNone,
			VelocityValid:  false,
			SelectedLifter: selectedLifter,
		}
	}

	c.state = StateUnconfirmed
	best := &c.evalScratch[bestIdx]
	bestTrack := best.track

	// Track first obvious motion onset timestamp across the session for origin checks.
	if c.cfg.EnableMotionEvidence && anySufficientMotion && c.firstMotionStartNS == 0 {
		onset := estimateMotionOnsetNS(bestTrack, lastCommittedRepEndNS, ts)
		c.firstMotionStartNS = onset
	}

	// Require genuine barbell motion when motion scoring is enabled so static
	// background distractors (0px displacement) are never locked prematurely.
	smoothStruct := math.Max(best.structBreakdown.Total, bestTrack.StructureScore)
	eligibleToConfirm := bestTrack.ConsecutiveMisses == 0 &&
		bestTrack.MeasuredCount >= coordMinLockMeasuredFrames &&
		bestTrack.LastRaw.MajorRadiusPx >= float64(c.cfg.MinRadiusPx) &&
		!best.isConcentricInner
	earlyTranslationEligible := false
	if c.cfg.EnableMotionEvidence {
		lockEdgeOK := bestTrack.LastRaw.EdgeScore >= coordMinLockEdgeScore ||
			(bestTrack.LastRaw.EdgeScore >= 0.32 &&
				bestTrack.LastRaw.MajorRadiusPx >= 30.0 &&
				trackAxisRatioOrOne(bestTrack.LastRaw.AxisRatio) >= 0.78 &&
				smoothStruct >= 0.62 &&
				best.effMotionScore >= 0.45)
		verticalMotionEligible := best.sufficientMotion &&
			best.motionBreakdown.NetDispPx >= coordMinLockNetDispPx &&
			best.motionBreakdown.VerticalRatio >= coordMinLockVerticalRatio &&
			best.motionBreakdown.ContinuityScore >= coordMinLockContinuity &&
			best.effMotionScore >= coordMinLockMotionScore &&
			best.totalScore >= coordMinLockTotalScore &&
			lockEdgeOK &&
			(!c.cfg.EnableStructureEvidence || smoothStruct >= coordMinLockStructScore)

		// Early high-confidence plate translation path (e.g., unrack/walkout) when full
		// replay history is configured. Strictly requires >= 7px net translation from track
		// birth so static fans, windows, and spare plates (0px travel) never qualify.
		// Also prefer a clear large-plate translation over a borderline small (<36px) weak-score track.
		leadBlocked := secondIdx >= 0 && best.totalScore-c.evalScratch[secondIdx].totalScore < coordLeadConfirmMargin
		allowEarlyCheck := !verticalMotionEligible || leadBlocked || (bestTrack.LastRaw.MajorRadiusPx < coordEarlyTransMinRadiusPx && best.totalScore < 0.60)
		if allowEarlyCheck && c.cfg.HistoryDurationNS >= coordReplayLeadInNS+c.cfg.SwitchConfirmDurationNS {
			bestEarlyIdx := -1
			bestEarlyScore := -1.0
			for i := range c.evalScratch {
				ev := &c.evalScratch[i]
				tr := ev.track
				if !ev.allowedByLifter || ev.isConcentricInner || tr.ConsecutiveMisses > 0 {
					continue
				}
				// When genuine vertical motion is already active in the scene, reject elongated
				// low-hub body/thigh silhouettes that lack sufficient vertical motion from
				// hijacking the 7px early translation shortcut.
				if anySufficientMotion && !ev.sufficientMotion &&
					trackAxisRatioOrOne(tr.LastRaw.AxisRatio) < 0.68 && tr.LastRaw.HubScore < 0.25 {
					continue
				}
				ss := math.Max(ev.structBreakdown.Total, tr.StructureScore)
				if tr.MeasuredCount < coordEarlyTransMinMeasured ||
					tr.LastRaw.MajorRadiusPx < coordEarlyTransMinRadiusPx ||
					tr.LastRaw.EdgeScore < coordEarlyTransMinEdgeScore ||
					(c.cfg.EnableStructureEvidence && ss < coordEarlyTransMinStruct) {
					continue
				}
				netDisp, straight, _ := trackTranslationStats(tr, c.obsScratch)
				if netDisp < coordEarlyTransMinDispPx || straight < coordEarlyTransMinStraight {
					continue
				}
				// Reject oversized outer halos that enclose a crisper co-located plate candidate.
				enclosesCrisperPlate := false
				for j := range c.evalScratch {
					if i == j {
						continue
					}
					iev := &c.evalScratch[j]
					itr := iev.track
					if !iev.allowedByLifter || iev.isConcentricInner || itr.ConsecutiveMisses > 0 {
						continue
					}
					if itr.MeasuredCount < coordEarlyTransMinMeasured ||
						itr.LastRaw.MajorRadiusPx < coordEarlyTransMinRadiusPx ||
						itr.LastRaw.MajorRadiusPx >= 0.88*tr.LastRaw.MajorRadiusPx {
						continue
					}
					coD := math.Hypot(itr.LastRaw.CX-tr.LastRaw.CX, itr.LastRaw.CY-tr.LastRaw.CY)
					if coD <= 0.55*tr.LastRaw.MajorRadiusPx && itr.LastRaw.EdgeScore >= tr.LastRaw.EdgeScore+0.02 {
						enclosesCrisperPlate = true
						break
					}
				}
				if enclosesCrisperPlate {
					continue
				}
				sc := 0.40*ev.appearScore + 0.40*tr.LastRaw.EdgeScore + 0.20*tr.LastRaw.HubScore
				if ev.hasOuterBonus {
					sc += coordConcentricOuterBonus
				}
				if sc > bestEarlyScore {
					bestEarlyScore = sc
					bestEarlyIdx = i
				}
			}
			if bestEarlyIdx >= 0 {
				winTr := c.evalScratch[bestEarlyIdx].track
				secondEarlyScore := -1.0
				for i := range c.evalScratch {
					if i == bestEarlyIdx {
						continue
					}
					ev := &c.evalScratch[i]
					tr := ev.track
					if !ev.allowedByLifter || ev.isConcentricInner || tr.ConsecutiveMisses > 0 {
						continue
					}
					ss := math.Max(ev.structBreakdown.Total, tr.StructureScore)
					if tr.MeasuredCount < coordEarlyTransMinMeasured ||
						tr.LastRaw.MajorRadiusPx < coordEarlyTransMinRadiusPx ||
						tr.LastRaw.EdgeScore < coordEarlyTransMinEdgeScore ||
						(c.cfg.EnableStructureEvidence && ss < coordEarlyTransMinStruct) {
						continue
					}
					nd, st, _ := trackTranslationStats(tr, c.obsScratch)
					if nd < coordEarlyTransMinDispPx || st < coordEarlyTransMinStraight {
						continue
					}
					// Ignore co-located concentric halo rings around the same physical plate.
					maxR := math.Max(tr.LastRaw.MajorRadiusPx, winTr.LastRaw.MajorRadiusPx)
					coDist := math.Hypot(tr.LastRaw.CX-winTr.LastRaw.CX, tr.LastRaw.CY-winTr.LastRaw.CY)
					if coDist <= 0.65*maxR {
						continue
					}
					// Ignore the lower-edge/lower-score opposite-end plate (or its halo) of the exact same
					// horizontal barbell moving in lockstep so oblique views do not deadlock between both ends.
					sc := 0.40*ev.appearScore + 0.40*tr.LastRaw.EdgeScore + 0.20*tr.LastRaw.HubScore
					if ev.hasOuterBonus {
						sc += coordConcentricOuterBonus
					}
					if math.Abs(tr.LastRaw.CY-winTr.LastRaw.CY) <= 0.75*maxR &&
						math.Abs(tr.LastRaw.CX-winTr.LastRaw.CX) >= 1.5*maxR &&
						winTr.LastRaw.EdgeScore >= tr.LastRaw.EdgeScore &&
						bestEarlyScore >= sc {
						continue
					}
					if sc > secondEarlyScore {
						secondEarlyScore = sc
					}
				}
				if secondEarlyScore < 0 || bestEarlyScore-secondEarlyScore >= coordLeadConfirmMargin {
					bestIdx = bestEarlyIdx
					best = &c.evalScratch[bestIdx]
					bestTrack = best.track
					earlyTranslationEligible = true
				}
			}
		}
		// When multi-person pose already confirmed the primary lifter holding a barbell,
		// allow an unambiguous circular high-structure plate directly on that lifter's torso
		// column (excluding rectangular window frames ar<0.78 and distant rack spare plates)
		// to confirm during stationary setup without waiting for Rep 1 displacement.
		lifterSetupEligible := false
		if c.cfg.EnableMultiPerson &&
			c.people != nil &&
			lifterDec.State == LifterStateLocked &&
			lifterDec.LockedTrack != nil {
			bestSetupIdx := -1
			bestSetupScore := -1.0
			for i := range c.evalScratch {
				ev := &c.evalScratch[i]
				tr := ev.track
				if !ev.allowedByLifter || ev.isConcentricInner || tr.ConsecutiveMisses > 0 {
					continue
				}
				ss := math.Max(ev.structBreakdown.Total, tr.StructureScore)
				dxTorso := math.Abs(tr.LastRaw.CX - lifterDec.LockedTrack.TorsoCX)
				highCircPlate := trackAxisRatioOrOne(tr.LastRaw.AxisRatio) >= 0.92 &&
					tr.LastRaw.EdgeScore >= 0.30 &&
					ss >= 0.72 &&
					dxTorso <= 0.65*lifterDec.LockedTrack.Box.Width() &&
					ev.lifterScore >= 0.43
				if (!highCircPlate && (ev.lifterScore < 0.48 || tr.LastRaw.EdgeScore < 0.36 || ss < 0.68)) ||
					dxTorso > math.Max(1.05*lifterDec.LockedTrack.Box.Width(), 75.0) ||
					tr.MeasuredCount < coordMinLockMeasuredFrames ||
					tr.LastRaw.MajorRadiusPx < 32.0 ||
					trackAxisRatioOrOne(tr.LastRaw.AxisRatio) < 0.78 ||
					ev.totalScore < 0.56 {
					continue
				}
				sc := 0.50*ev.totalScore + 0.30*ev.lifterScore + 0.20*ss
				if sc > bestSetupScore {
					bestSetupScore = sc
					bestSetupIdx = i
				}
			}
			if bestSetupIdx >= 0 {
				winEv := &c.evalScratch[bestSetupIdx]
				winTr := winEv.track
				runnerScore := -1.0
				for i := range c.evalScratch {
					if i == bestSetupIdx {
						continue
					}
					ev := &c.evalScratch[i]
					tr := ev.track
					if !ev.allowedByLifter || ev.isConcentricInner || tr.ConsecutiveMisses > 0 {
						continue
					}
					if trackAxisRatioOrOne(tr.LastRaw.AxisRatio) < 0.75 || tr.LastRaw.MajorRadiusPx < 28.0 {
						continue
					}
					coDist := math.Hypot(tr.LastRaw.CX-winTr.LastRaw.CX, tr.LastRaw.CY-winTr.LastRaw.CY)
					if coDist <= 0.65*math.Max(tr.LastRaw.MajorRadiusPx, winTr.LastRaw.MajorRadiusPx) {
						continue
					}
					if math.Abs(tr.LastRaw.CX-lifterDec.LockedTrack.TorsoCX) > math.Max(1.05*lifterDec.LockedTrack.Box.Width(), 75.0) {
						continue
					}
					ss := math.Max(ev.structBreakdown.Total, tr.StructureScore)
					sc := 0.50*ev.totalScore + 0.30*ev.lifterScore + 0.20*ss
					if sc > runnerScore {
						runnerScore = sc
					}
				}
				if runnerScore < 0 || bestSetupScore-runnerScore >= coordLeadConfirmMargin {
					bestIdx = bestSetupIdx
					best = winEv
					bestTrack = winTr
					lifterSetupEligible = true
					earlyTranslationEligible = true
				}
			}
		}
		eligibleToConfirm = eligibleToConfirm && (verticalMotionEligible || lifterSetupEligible)
		if earlyTranslationEligible {
			eligibleToConfirm = true
		}
	} else {
		eligibleToConfirm = eligibleToConfirm && best.totalScore >= coordMinStaticLockTotalScore
	}

	leadMargin := best.totalScore
	if secondIdx >= 0 {
		leadMargin = best.totalScore - c.evalScratch[secondIdx].totalScore
	}
	if !earlyTranslationEligible && secondIdx >= 0 && leadMargin < coordLeadConfirmMargin {
		eligibleToConfirm = false
	}

	if !eligibleToConfirm {
		// Tolerate brief 1-2 frame edge/structure dips on the same leading candidate so
		// oblique low-contrast frames do not endlessly reset the confirmation timer.
		if c.confirmLeadID == bestTrack.ID &&
			bestTrack.ConsecutiveMisses == 0 &&
			c.confirmGraceMisses < coordConfirmMaxGraceMisses &&
			(secondIdx < 0 || leadMargin >= 0) {
			c.confirmGraceMisses++
		} else {
			c.confirmLeadID = 0
			c.confirmLeadSinceNS = 0
			c.confirmGraceMisses = 0
		}
		return Decision{
			State:          StateUnconfirmed,
			Action:         ActionNone,
			VelocityValid:  false,
			Confidence:     best.totalScore,
			SelectedLifter: selectedLifter,
		}
	}

	c.confirmGraceMisses = 0
	if c.confirmLeadID != bestTrack.ID {
		c.confirmLeadID = bestTrack.ID
		c.confirmLeadSinceNS = ts
	}

	requiredDur := c.cfg.SwitchConfirmDurationNS
	if earlyTranslationEligible && requiredDur > coordEarlyTransConfirmNS {
		requiredDur = coordEarlyTransConfirmNS
	} else if c.cfg.EnableMotionEvidence &&
		best.effMotionScore >= coordFastLeadMotionScore &&
		leadMargin >= coordFastLeadMargin &&
		requiredDur > coordFastConfirmCapNS {
		requiredDur = coordFastConfirmCapNS
	}

	if ts-c.confirmLeadSinceNS < requiredDur {
		return Decision{
			State:          StateUnconfirmed,
			Action:         ActionNone,
			VelocityValid:  false,
			Confidence:     best.totalScore,
			SelectedLifter: selectedLifter,
		}
	}

	// Lock confirmed! Perform single-source auto-calibration and retroactive first-rep decision.
	return c.commitNewLock(best, ts, lastCommittedRepEndNS, selectedLifter, false)
}

func (c *Coordinator) decideLocked(
	ts int64,
	lastCommittedRepEndNS int64,
	anomalyDetected bool,
	selectedLifter *PersonCandidate,
	diag *FrameDiagnostics,
) Decision {
	lockedIdx := c.findEvalIndex(c.lockedID)
	if lockedIdx < 0 {
		c.state = StateLost
		c.lostSinceNS = ts
		return Decision{
			State:          StateLost,
			Action:         ActionNone,
			VelocityValid:  false,
			ActiveTrackID:  int(c.lockedID),
			SelectedLifter: selectedLifter,
		}
	}

	locked := &c.evalScratch[lockedIdx]
	ltr := locked.track
	diag.StructureBreakdown = locked.structBreakdown
	diag.MotionBreakdown = locked.motionBreakdown

	// Handle temporary occlusion without switching target or emitting bogus velocity.
	if ltr.ConsecutiveMisses > 0 {
		// If the locked track is returning from an occlusion (>= 2 misses) and a freshly
		// measured track of matching scale re-acquired the exact same plate location, adopt it
		// immediately to achieve <= 0.5s occlusion recovery without waiting for LostTimeoutNS.
		if ltr.ConsecutiveMisses >= 2 && c.hasLockedPrev {
			prevR := math.Max(c.lockedPrevRaw.MajorRadiusPx, 12.0)
			for i := range c.evalScratch {
				ev := &c.evalScratch[i]
				if ev.track.ID == c.lockedID || !ev.allowedByLifter || ev.track.ConsecutiveMisses > 0 || ev.appearScore < 0.50 || ev.track.LastRaw.EdgeScore < 0.42 {
					continue
				}
				dist := math.Hypot(ev.track.LastRaw.CX-c.lockedPrevRaw.CX, ev.track.LastRaw.CY-c.lockedPrevRaw.CY)
				scaleDiff := math.Abs(ev.track.LastRaw.MajorRadiusPx-prevR) / prevR
				if dist <= math.Max(32.0, 0.95*prevR) && scaleDiff <= 0.15 {
					c.lockedID = ev.track.ID
					c.pool.SetProtectedID(ev.track.ID)
					c.lockedPrevRaw = ev.track.LastRaw
					diag.StructureBreakdown = ev.structBreakdown
					diag.MotionBreakdown = ev.motionBreakdown
					box := confirmedDetectionBox(ev.track.LastRaw, ev.totalScore)
					return Decision{
						State:          StateLocked,
						Action:         ActionRealtimeSample,
						VelocityValid:  true,
						ActiveTrackID:  int(c.lockedID),
						Confidence:     ev.totalScore,
						RealtimeBox:    &box,
						SelectedLifter: selectedLifter,
					}
				}
			}
		}
		if ts-ltr.LastMeasuredNS > c.cfg.LostTimeoutNS {
			c.state = StateLost
			c.lostSinceNS = ts
			return Decision{
				State:          StateLost,
				Action:         ActionNone,
				VelocityValid:  false,
				ActiveTrackID:  int(c.lockedID),
				SelectedLifter: selectedLifter,
			}
		}
		return Decision{
			State:          StateLocked,
			Action:         ActionNone,
			VelocityValid:  false,
			ActiveTrackID:  int(c.lockedID),
			Confidence:     locked.totalScore,
			SelectedLifter: selectedLifter,
		}
	}

	// Check whether a strong eligible challenger warrants entering StateCorrecting.
	chalIdx, _ := c.findTopEligibleTracks(c.lockedID)
	if chalIdx >= 0 {
		chal := &c.evalScratch[chalIdx]
		if c.shouldEnterCorrecting(locked, chal, anomalyDetected) {
			c.state = StateCorrecting
			c.challengerID = chal.track.ID
			c.challengerLeadSinceNS = ts
			c.suspectSinceNS = ts
			c.recoverSinceNS = 0
			return Decision{
				State:          StateCorrecting,
				Action:         ActionHoldCommit,
				VelocityValid:  false,
				ActiveTrackID:  int(c.lockedID),
				Confidence:     locked.totalScore,
				SelectedLifter: selectedLifter,
			}
		}
	}

	// Promote early-locked tracks to motion-validated once genuine vertical motion arrives.
	if locked.sufficientMotion {
		c.lockedHadValidMotion = true
	}

	// Healthy locked frame: emit real-time measured detection box with pixel-space jitter filtering.
	// If a temporary LifterStateAmbiguous previously held commits while locked, release the hold cleanly.
	action := ActionRealtimeSample
	if c.lifterHoldActive {
		c.lifterHoldActive = false
		action = ActionReleaseCommit
		c.lockedFilterX.Reset()
		c.lockedFilterY.Reset()
		c.lockedFilterX2.Reset()
		c.lockedFilterY2.Reset()
	}
	box := c.filteredConfirmedBox(ltr.LastRaw, locked.totalScore, ts)
	return Decision{
		State:          StateLocked,
		Action:         action,
		VelocityValid:  true,
		ActiveTrackID:  int(c.lockedID),
		Confidence:     locked.totalScore,
		RealtimeBox:    &box,
		SelectedLifter: selectedLifter,
	}
}

func (c *Coordinator) decideCorrecting(
	ts int64,
	lastCommittedRepEndNS int64,
	selectedLifter *PersonCandidate,
	diag *FrameDiagnostics,
) Decision {
	lockedIdx := c.findEvalIndex(c.lockedID)
	var locked *scoredTrackEval
	if lockedIdx >= 0 {
		locked = &c.evalScratch[lockedIdx]
	}

	chalIdx, _ := c.findTopEligibleTracks(c.lockedID)
	var chal *scoredTrackEval
	if chalIdx >= 0 {
		chal = &c.evalScratch[chalIdx]
	}

	// Evaluate whether challenger still decisively leads the locked track.
	challengerLeads := false
	if chal != nil && !chal.isConcentricInner && chal.track.ConsecutiveMisses == 0 && chal.track.MeasuredCount >= coordMinLockMeasuredFrames {
		if locked == nil || locked.track.ConsecutiveMisses > 0 || !locked.allowedByLifter {
			challengerLeads = !c.cfg.EnableMotionEvidence || (chal.sufficientMotion && chal.motionBreakdown.NetDispPx >= coordMinLockNetDispPx)
		} else if c.cfg.EnableMotionEvidence && !locked.sufficientMotion && chal.sufficientMotion &&
			chal.track.LastRaw.MajorRadiusPx >= 28.0 &&
			chal.track.LastRaw.EdgeScore >= 0.44 &&
			chal.appearScore >= 0.56 &&
			chal.motionBreakdown.NetDispPx >= 32.0 &&
			chal.motionBreakdown.VerticalRatio >= 0.62 &&
			chal.effMotionScore >= coordMinLockMotionScore &&
			chal.totalScore >= locked.totalScore+0.12 {
			// Fast recovery when locked onto a stationary/mislocked distractor while a credible plate moves.
			challengerLeads = true
		} else {
			margin := coordSuspectMarginNormal
			if isActiveConcentricTrack(locked) {
				margin = coordSuspectMarginConcentric
			} else if locked.sufficientMotion && locked.appearScore >= 0.48 {
				margin = coordSuspectMarginHealthy
			}
			scoreDiff := chal.totalScore - locked.totalScore
			motionAdvantage := !c.cfg.EnableMotionEvidence ||
				(chal.sufficientMotion && (chal.effMotionScore >= locked.effMotionScore+coordSuspectMotionLead || !locked.sufficientMotion))
			challengerLeads = scoreDiff >= margin && motionAdvantage
		}
	}

	if challengerLeads {
		c.recoverSinceNS = 0
		if c.challengerID != chal.track.ID {
			c.challengerID = chal.track.ID
			c.challengerLeadSinceNS = ts
		}

		confirmDur := c.cfg.SwitchConfirmDurationNS
		if locked != nil && isActiveConcentricTrack(locked) {
			confirmDur = confirmDur * 2
		}
		if ts-c.challengerLeadSinceNS >= confirmDur {
			return c.commitNewLock(chal, ts, lastCommittedRepEndNS, selectedLifter, true)
		}
		return Decision{
			State:          StateCorrecting,
			Action:         ActionHoldCommit,
			VelocityValid:  false,
			ActiveTrackID:  int(c.lockedID),
			Confidence:     chal.totalScore,
			SelectedLifter: selectedLifter,
		}
	}

	// No qualifying challenger is beating the locked track: recover promptly back to StateLocked
	// instead of deadlocking in StateCorrecting against a stationary distractor.
	c.challengerID = 0
	c.challengerLeadSinceNS = 0

	if locked != nil && locked.track.ConsecutiveMisses == 0 && locked.allowedByLifter {
		if c.recoverSinceNS == 0 {
			c.recoverSinceNS = ts
		}
		recoverDur := c.cfg.SwitchConfirmDurationNS
		if recoverDur > coordRecoverConfirmCapNS {
			recoverDur = coordRecoverConfirmCapNS
		}
		maxCorrectDur := 2*c.cfg.SwitchConfirmDurationNS + coordMaxCorrectingExtraNS
		if ts-c.recoverSinceNS >= recoverDur || (c.suspectSinceNS > 0 && ts-c.suspectSinceNS >= maxCorrectDur) {
			c.state = StateLocked
			c.suspectSinceNS = 0
			c.recoverSinceNS = 0
			diag.StructureBreakdown = locked.structBreakdown
			diag.MotionBreakdown = locked.motionBreakdown
			c.lockedFilterX.Reset()
			c.lockedFilterY.Reset()
			c.lockedFilterX2.Reset()
			c.lockedFilterY2.Reset()
			box := c.filteredConfirmedBox(locked.track.LastRaw, locked.totalScore, ts)
			return Decision{
				State:          StateLocked,
				Action:         ActionReleaseCommit,
				VelocityValid:  true,
				ActiveTrackID:  int(c.lockedID),
				Confidence:     locked.totalScore,
				RealtimeBox:    &box,
				SelectedLifter: selectedLifter,
			}
		}
		return Decision{
			State:          StateCorrecting,
			Action:         ActionHoldCommit,
			VelocityValid:  false,
			ActiveTrackID:  int(c.lockedID),
			Confidence:     locked.totalScore,
			SelectedLifter: selectedLifter,
		}
	}

	// Original locked track disappeared while correcting without a valid challenger.
	if locked == nil || ts-locked.track.LastMeasuredNS > c.cfg.LostTimeoutNS {
		c.state = StateLost
		c.lostSinceNS = ts
		c.suspectSinceNS = 0
		c.recoverSinceNS = 0
		return Decision{
			State:          StateLost,
			Action:         ActionNone,
			VelocityValid:  false,
			ActiveTrackID:  int(c.lockedID),
			SelectedLifter: selectedLifter,
		}
	}

	return Decision{
		State:          StateCorrecting,
		Action:         ActionHoldCommit,
		VelocityValid:  false,
		ActiveTrackID:  int(c.lockedID),
		SelectedLifter: selectedLifter,
	}
}

func (c *Coordinator) decideLost(
	frame *model.Frame,
	gray []uint8,
	w, h int,
	roi ActiveROI,
	ts int64,
	lastCommittedRepEndNS int64,
	bestIdx, secondIdx int,
	anySufficientMotion bool,
	selectedLifter *PersonCandidate,
	diag *FrameDiagnostics,
) Decision {
	// Helper: verify returning candidate against the locked plate's interior appearance +
	// polarity-invariant gradient template so background-polarity flips (dark rack -> bright
	// window) recover immediately while foreground pant creases / rack bars are rejected.
	templateMatchesLocked := func(cand RawCandidate) (float64, bool) {
		if !c.lockedTemplateValid || len(gray) < w*h {
			return 0.65, true
		}
		sim, validFrac := c.scoreLockedRecoveryAppearance(frame, gray, w, h, roi, cand.CX, cand.CY, cand.MajorRadiusPx, trackAxisRatioOrOne(cand.AxisRatio))
		if validFrac < 0.55 {
			return 0, false
		}
		return sim, sim >= 0.60
	}

	// Fast path 1: original locked track re-acquired with valid structure within recovery window.
	// Guard against locking onto a low-edge clothing/foreground crease during mid-occlusion by
	// requiring solid edge/structure quality, template consistency, and proximity to the channel.
	if c.lockedID != 0 {
		if lockedIdx := c.findEvalIndex(c.lockedID); lockedIdx >= 0 {
			locked := &c.evalScratch[lockedIdx]
			prevR := math.Max(c.lockedPrevRaw.MajorRadiusPx, 12.0)
			scaleDiff := math.Abs(locked.track.LastRaw.MajorRadiusPx-prevR) / prevR
			nearOrigChannel := !c.hasLockedPrev ||
				(math.Abs(locked.track.LastRaw.CX-c.lockedPrevRaw.CX) <= math.Max(36.0, 1.15*prevR) &&
					math.Abs(locked.track.LastRaw.CY-c.lockedPrevRaw.CY) <= math.Max(85.0, 2.8*prevR) &&
					scaleDiff <= 0.22)
			qualityOK := locked.appearScore >= 0.30
			if c.hasLockedPrev && c.lockedTemplateValid {
				tmplSim, tmplOK := templateMatchesLocked(locked.track.LastRaw)
				qualityOK = tmplOK &&
					((locked.appearScore >= 0.45 && locked.track.LastRaw.EdgeScore >= 0.38) ||
						(tmplSim >= 0.62 && locked.track.LastRaw.EdgeScore >= 0.24))
			} else if c.hasLockedPrev && (ts-c.lostSinceNS) >= int64(100*time.Millisecond) {
				qualityOK = locked.appearScore >= 0.48 && locked.track.LastRaw.EdgeScore >= 0.40
			}
			if locked.allowedByLifter && locked.track.ConsecutiveMisses == 0 && qualityOK && nearOrigChannel {
				c.state = StateLocked
				c.lostSinceNS = 0
				c.confirmLeadID = 0
				c.confirmLeadSinceNS = 0
				diag.StructureBreakdown = locked.structBreakdown
				diag.MotionBreakdown = locked.motionBreakdown
				c.lockedFilterX.Reset()
				c.lockedFilterY.Reset()
				c.lockedFilterX2.Reset()
				c.lockedFilterY2.Reset()
				box := c.filteredConfirmedBox(locked.track.LastRaw, locked.totalScore, ts)
				act := ActionRealtimeSample
				if c.lifterHoldActive {
					c.lifterHoldActive = false
					act = ActionReleaseCommit
				}
				return Decision{
					State:          StateLocked,
					Action:         act,
					VelocityValid:  true,
					ActiveTrackID:  int(c.lockedID),
					Confidence:     locked.totalScore,
					RealtimeBox:    &box,
					SelectedLifter: selectedLifter,
				}
			}
		}
	}

	// Fast path 2: a fresh candidate matching the lost track's vertical barbell channel, scale,
	// and oriented-gradient template reappears immediately after occlusion under a new track ID
	// (allowing up to ~2.8R vertical ascent/descent during a <=0.9s walk-by occlusion).
	fastRecWindowNS := c.cfg.LostTimeoutNS
	if fastRecWindowNS < int64(900*time.Millisecond) {
		fastRecWindowNS = int64(900 * time.Millisecond)
	}
	if c.hasLockedPrev && (ts-c.lostSinceNS) <= fastRecWindowNS {
		prevR := math.Max(c.lockedPrevRaw.MajorRadiusPx, 12.0)
		bestRecIdx := -1
		bestRecScore := -1.0
		for i := range c.evalScratch {
			ev := &c.evalScratch[i]
			if !ev.allowedByLifter || ev.isConcentricInner || ev.track.ConsecutiveMisses > 0 {
				continue
			}
			dx := math.Abs(ev.track.LastRaw.CX - c.lockedPrevRaw.CX)
			dy := math.Abs(ev.track.LastRaw.CY - c.lockedPrevRaw.CY)
			scaleDiff := math.Abs(ev.track.LastRaw.MajorRadiusPx-prevR) / prevR
			if dx <= math.Max(36.0, 1.15*prevR) && dy <= math.Max(85.0, 2.8*prevR) && scaleDiff <= 0.22 {
				tmplSim, tmplOK := templateMatchesLocked(ev.track.LastRaw)
				if !tmplOK {
					continue
				}
				// Accept high-confidence template re-acquisitions even when the returning plate
				// stands near the top ROI border (slightly lower raw edge score due to top clip).
				edgeOK := (ev.appearScore >= 0.45 && ev.track.LastRaw.EdgeScore >= 0.40) ||
					(tmplSim >= 0.62 && ev.track.LastRaw.EdgeScore >= 0.24)
				if !edgeOK {
					continue
				}
				sc := ev.appearScore + 0.35*ev.track.LastRaw.EdgeScore + 0.50*tmplSim - 0.002*dx - 0.001*dy
				if sc > bestRecScore {
					bestRecScore = sc
					bestRecIdx = i
				}
			}
		}
		if bestRecIdx >= 0 {
			ev := &c.evalScratch[bestRecIdx]
			c.lockedID = ev.track.ID
			c.pool.SetProtectedID(ev.track.ID)
			c.state = StateLocked
			c.lostSinceNS = 0
			c.confirmLeadID = 0
			c.confirmLeadSinceNS = 0
			diag.StructureBreakdown = ev.structBreakdown
			diag.MotionBreakdown = ev.motionBreakdown
			c.lockedFilterX.Reset()
			c.lockedFilterY.Reset()
			c.lockedFilterX2.Reset()
			c.lockedFilterY2.Reset()
			box := c.filteredConfirmedBox(ev.track.LastRaw, ev.totalScore, ts)
			act := ActionRealtimeSample
			if c.lifterHoldActive {
				c.lifterHoldActive = false
				act = ActionReleaseCommit
			}
			return Decision{
				State:          StateLocked,
				Action:         act,
				VelocityValid:  true,
				ActiveTrackID:  int(c.lockedID),
				Confidence:     ev.totalScore,
				RealtimeBox:    &box,
				SelectedLifter: selectedLifter,
			}
		}
	}

	// Path 3: if original track stays gone and a new eligible candidate passes hysteresis confirmation, switch.
	if bestIdx >= 0 {
		best := &c.evalScratch[bestIdx]
		leadOK := best.track.ConsecutiveMisses == 0 && best.track.MeasuredCount >= coordMinLockMeasuredFrames
		if c.cfg.EnableMotionEvidence {
			leadOK = leadOK && anySufficientMotion && best.sufficientMotion && best.motionBreakdown.Total >= coordMinLockMotionScore
		} else {
			leadOK = leadOK && best.totalScore >= coordMinStaticLockTotalScore
		}
		if secondIdx >= 0 && best.totalScore-c.evalScratch[secondIdx].totalScore < coordLeadConfirmMargin {
			leadOK = false
		}
		if leadOK {
			if c.confirmLeadID != best.track.ID {
				c.confirmLeadID = best.track.ID
				c.confirmLeadSinceNS = ts
			}
			if ts-c.confirmLeadSinceNS >= c.cfg.SwitchConfirmDurationNS {
				return c.commitNewLock(best, ts, lastCommittedRepEndNS, selectedLifter, c.lockedID != 0)
			}
		} else {
			c.confirmLeadID = 0
			c.confirmLeadSinceNS = 0
		}
	}

	// Return to StateSearching if completely empty for an extended interval.
	if c.pool.Len() == 0 && c.lostSinceNS > 0 && (ts-c.lostSinceNS) > 2*c.cfg.LostTimeoutNS {
		c.state = StateSearching
		c.lockedID = 0
		c.pool.SetProtectedID(0)
		c.lostSinceNS = 0
		c.confirmLeadID = 0
		c.confirmLeadSinceNS = 0
		return Decision{
			State:          StateSearching,
			Action:         ActionNone,
			VelocityValid:  false,
			SelectedLifter: selectedLifter,
		}
	}

	return Decision{
		State:          StateLost,
		Action:         ActionNone,
		VelocityValid:  false,
		ActiveTrackID:  int(c.lockedID),
		SelectedLifter: selectedLifter,
	}
}

func (c *Coordinator) shouldEnterCorrecting(locked, chal *scoredTrackEval, anomalyDetected bool) bool {
	if chal == nil || chal.isConcentricInner || chal.track.ConsecutiveMisses > 0 || chal.track.MeasuredCount < coordMinLockMeasuredFrames {
		return false
	}
	if !locked.allowedByLifter {
		return true
	}

	// Never casually interrupt an active smooth concentric ascent unless locked has an anomaly
	// or challenger exhibits an overwhelming score margin.
	if isActiveConcentricTrack(locked) && !anomalyDetected {
		return chal.totalScore >= locked.totalScore+coordSuspectMarginConcentric &&
			(!c.cfg.EnableMotionEvidence || (chal.sufficientMotion && chal.effMotionScore > locked.effMotionScore+0.20))
	}

	// If locked track is stationary / low-motion (e.g. mislocked fan or window) while challenger
	// displays real barbell motion, enter correcting promptly. However, if the locked track
	// already proved genuine barbell motion earlier in this set and is merely resting in a long
	// inter-rep top pause, require a strong, clearly moving barbell challenger before doubting it.
	if c.cfg.EnableMotionEvidence && !locked.sufficientMotion {
		if !chal.sufficientMotion || chal.motionBreakdown.NetDispPx < coordMinLockNetDispPx || chal.effMotionScore < coordMinLockMotionScore {
			return false
		}
		if !c.lockedHadValidMotion {
			return chal.track.LastRaw.MajorRadiusPx >= 28.0 &&
				chal.track.LastRaw.EdgeScore >= 0.44 &&
				chal.appearScore >= 0.56 &&
				chal.motionBreakdown.NetDispPx >= 32.0 &&
				chal.motionBreakdown.VerticalRatio >= 0.62 &&
				chal.totalScore >= locked.totalScore+0.12
		}
		return chal.track.LastRaw.MajorRadiusPx >= 28.0 &&
			chal.appearScore >= 0.55 &&
			chal.motionBreakdown.NetDispPx >= 40.0 &&
			chal.effMotionScore >= 0.42 &&
			chal.totalScore >= locked.totalScore+0.20
	}

	if anomalyDetected && chal.totalScore >= locked.totalScore+0.08 &&
		(!c.cfg.EnableMotionEvidence || (chal.sufficientMotion && chal.effMotionScore >= coordMinLockMotionScore)) {
		// If the locked track is actively moving cleanly with zero misses, do not let a
		// single-frame oblique outer-support dip hand control to a weaker or coaxial halo track.
		if locked.track.ConsecutiveMisses == 0 && locked.sufficientMotion && c.lockedHadValidMotion {
			dist := math.Hypot(chal.track.LastRaw.CX-locked.track.LastRaw.CX, chal.track.LastRaw.CY-locked.track.LastRaw.CY)
			if dist < 0.40*math.Max(locked.track.LastRaw.MajorRadiusPx, 20.0) ||
				chal.track.LastRaw.EdgeScore < 0.44 ||
				(c.cfg.EnableMotionEvidence && chal.effMotionScore < locked.effMotionScore+0.15) {
				return false
			}
		}
		return true
	}

	// If locked track is healthy (actively moving/paused with solid structure), require a
	// decisive margin before doubting it to avoid spurious lateral switches to body features.
	smoothLockedAppear := math.Max(locked.appearScore, 0.70*locked.track.StructureScore+0.30*locked.track.LastRaw.EdgeScore)
	margin := coordSuspectMarginNormal
	if locked.sufficientMotion && (smoothLockedAppear >= 0.48 || c.lockedHadValidMotion) && !anomalyDetected {
		margin = coordSuspectMarginHealthy
	}

	return chal.totalScore >= locked.totalScore+margin &&
		(!c.cfg.EnableMotionEvidence || (chal.sufficientMotion && chal.effMotionScore >= math.Max(coordMinLockMotionScore, locked.effMotionScore+coordSuspectMotionLead)))
}

func (c *Coordinator) commitNewLock(
	winner *scoredTrackEval,
	ts int64,
	lastCommittedRepEndNS int64,
	selectedLifter *PersonCandidate,
	isSwitch bool,
) Decision {
	tr := winner.track
	if isSwitch && c.lockedID != 0 && c.lockedID != tr.ID {
		c.switchCount++
	}
	c.lockedID = tr.ID
	c.pool.SetProtectedID(tr.ID)
	c.state = StateLocked
	c.lockedAtNS = ts
	c.lockedPrevRaw = tr.LastRaw
	c.hasLockedPrev = true
	c.lockedHadValidMotion = winner.sufficientMotion || !c.cfg.EnableMotionEvidence
	c.lockedTemplateValid = false
	c.lockedTemplateFullInROI = false
	c.lockedGradPrvValid = false
	c.lockedColorValid = false
	c.lockedPolaritySign = 0
	c.lockedTemplateAnchorR = tr.LastRaw.MajorRadiusPx
	c.lockedTemplateAnchorA = trackAxisRatioOrOne(tr.LastRaw.AxisRatio)
	c.lockedDisallowedStreak = 0
	c.challengerID = 0
	c.challengerLeadSinceNS = 0
	c.suspectSinceNS = 0
	c.recoverSinceNS = 0
	c.lostSinceNS = 0
	c.confirmLeadID = 0
	c.confirmLeadSinceNS = 0
	c.confirmGraceMisses = 0

	// Compute single-source auto-scale exclusively from winner's measured boxes.
	measuredBoxes := tr.MeasuredBoxesSince(0, c.boxScratch)
	autoScale := computeSingleSourceAutoScale(measuredBoxes, c.cfg.PlateDiameterM, ts)
	// Anchor locked radius to the IQR-filtered median plate radius (rather than a single
	// noisy confirmation frame) so perspective foreshortening tracks accurately without
	// getting trapped by a one-frame radius dip or halo spike.
	if autoScale != nil && autoScale.Valid && autoScale.PixelsPerMeter > 0 {
		medR := 0.5 * autoScale.PixelsPerMeter * c.cfg.PlateDiameterM
		if medR >= float64(c.cfg.MinRadiusPx) && medR <= float64(c.cfg.MaxRadiusPx) {
			c.lockedTemplateAnchorR = medR
		}
	}

	// Extract chronological history and determine whether the current rep's origin is intact.
	replayStartNS, complete := c.determineReplayWindow(tr, lastCommittedRepEndNS, ts)
	c.resetLockedFilters()

	if complete {
		rawObs := tr.ObservationsSince(replayStartNS, c.obsScratch)
		replayObs := c.buildFilteredConfirmedReplayObs(rawObs, winner.totalScore)
		if len(replayObs) >= 2 {
			box := replayObs[len(replayObs)-1].Box
			return Decision{
				State:          StateLocked,
				Action:         ActionRetroactiveCommit,
				VelocityValid:  true,
				ActiveTrackID:  int(tr.ID),
				Confidence:     winner.totalScore,
				RealtimeBox:    &box,
				AutoScale:      autoScale,
				ReplayTrackID:  int(tr.ID),
				ReplayObs:      replayObs,
				SelectedLifter: selectedLifter,
			}
		}
	}

	box := c.filteredConfirmedBox(tr.LastRaw, winner.totalScore, ts)
	// Origin is missing or evicted: discard only the incomplete current rep and wait for next fresh rep.
	return Decision{
		State:          StateLocked,
		Action:         ActionAbortCurrentRep,
		VelocityValid:  false,
		ActiveTrackID:  int(tr.ID),
		Confidence:     winner.totalScore,
		RealtimeBox:    &box,
		AutoScale:      autoScale,
		SelectedLifter: selectedLifter,
	}
}

// determineReplayWindow finds the starting timestamp for retroactive single-target replay
// and reports whether the track contains an unbroken history covering the active rep's origin.
func (c *Coordinator) determineReplayWindow(
	tr *CandidateTrack,
	lastCommittedRepEndNS int64,
	nowNS int64,
) (startNS int64, complete bool) {
	allObs := tr.ObservationsSince(0, c.obsScratch)
	if len(allObs) < 2 {
		return 0, false
	}

	oldestTS := allObs[0].TimestampNS

	// Determine the lower-bound boundary after the previous committed repetition.
	minBoundNS := int64(0)
	if lastCommittedRepEndNS > 0 {
		minBoundNS = lastCommittedRepEndNS + 1
	}

	// Estimate where the current active movement started on this track by scanning backward
	// from nowNS so walkout motion several seconds earlier does not pollute active-rep origin.
	onsetNS := estimateActiveRepOnsetNS(allObs, minBoundNS, tr.LastRaw.MajorRadiusPx)

	// Check 1: If the ring buffer evicted observations, verify the current active repetition's
	// stationary pre-motion origin is still intact inside the retained buffer rather than evicted.
	if tr.EvictedOrigin {
		if oldestTS > onsetNS || !hasStationaryLeadInBefore(allObs, minBoundNS, onsetNS) {
			return 0, false
		}
	}

	// Check 2: If the track was born well after the set/rep began, verify it actually observed a
	// stationary pre-motion lead-in rather than jumping into the middle of an active descent/ascent.
	createdAfterStart := false
	if lastCommittedRepEndNS > 0 {
		createdAfterStart = tr.CreatedAtNS > lastCommittedRepEndNS+coordOriginGraceNS
	} else if c.hasFirstFrame {
		createdAfterStart = tr.CreatedAtNS > c.firstFrameTS+coordOriginGraceNS
	}
	if createdAfterStart {
		if !hasStationaryLeadInBefore(allObs, minBoundNS, onsetNS) {
			return 0, false
		}
	}

	// Check 3: Choose startNS with a small pre-motion lead-in while strictly respecting minBoundNS.
	startNS = onsetNS - coordReplayLeadInNS
	if startNS < minBoundNS {
		startNS = minBoundNS
	}
	if startNS < oldestTS {
		startNS = oldestTS
	}

	// Check 4: Verify there is no > coordReplayMaxGapNS missing-frame hole inside the active rep
	// portion [onsetNS, nowNS] that would break VBTTracker continuity during replay.
	var prevMeasuredTS int64
	for i := range allObs {
		o := allObs[i]
		if !o.Measured || o.TimestampNS < startNS {
			continue
		}
		if prevMeasuredTS > 0 && o.TimestampNS-prevMeasuredTS > coordReplayMaxGapNS {
			if prevMeasuredTS >= onsetNS {
				return 0, false
			}
			// Gap happened during pre-motion idle; start replay right after the gap.
			startNS = o.TimestampNS
		}
		prevMeasuredTS = o.TimestampNS
	}

	if !tr.HasCompleteHistorySince(startNS) && oldestTS > startNS {
		return 0, false
	}
	return startNS, true
}

func (c *Coordinator) findEvalIndex(id uint64) int {
	if id == 0 {
		return -1
	}
	for i := range c.evalScratch {
		if c.evalScratch[i].track.ID == id {
			return i
		}
	}
	return -1
}

func (c *Coordinator) findTopEligibleTracks(excludeID uint64) (bestIdx, secondIdx int) {
	bestIdx, secondIdx = -1, -1
	bestScore, secondScore := -1.0, -1.0
	for i := range c.evalScratch {
		ev := &c.evalScratch[i]
		if !ev.allowedByLifter || ev.track.ID == excludeID {
			continue
		}
		sc := ev.totalScore
		if sc > bestScore || (sc == bestScore && bestIdx >= 0 && ev.track.ID < c.evalScratch[bestIdx].track.ID) {
			secondIdx, secondScore = bestIdx, bestScore
			bestIdx, bestScore = i, sc
		} else if sc > secondScore || (sc == secondScore && secondIdx >= 0 && ev.track.ID < c.evalScratch[secondIdx].track.ID) {
			secondIdx, secondScore = i, sc
		}
	}
	return bestIdx, secondIdx
}

// RunPipelineStep executes the canonical downstream VBT pipeline orchestration for one
// Coordinator Decision: single-source auto-scale application, commit hold/release,
// active-rep abort, single-target retroactive replay into VBTEngine with live VBTTracker
// state handoff, or normal real-time tracking.
func RunPipelineStep(
	tracker *vision.VBTTracker,
	engine *kinematics.VBTEngine,
	scale *vision.ScaleCalibration,
	tilt model.CameraTiltCalibration,
	dec Decision,
	ts int64,
) (*model.RepMetrics, kinematics.VBTState) {
	if engine == nil {
		return nil, kinematics.VBTState{}
	}

	// Apply single-source auto-scale unless the caller pinned a manual calibration.
	var activeScale vision.ScaleCalibration
	if scale != nil {
		activeScale = *scale
	}
	if dec.AutoScale != nil && dec.AutoScale.Valid && (!activeScale.Valid || !activeScale.Manual) {
		activeScale = *dec.AutoScale
		if scale != nil {
			*scale = activeScale
		}
	}

	switch dec.Action {
	case ActionNone:
		st := engine.State()
		if !dec.VelocityValid {
			st.InstantVelocityMPS = 0
		}
		return nil, st

	case ActionHoldCommit:
		engine.SetCommitHold(true)
		st := engine.State()
		st.InstantVelocityMPS = 0
		return nil, st

	case ActionReleaseCommit:
		rep, st := engine.ReleaseCommitHold()
		if dec.VelocityValid && dec.RealtimeBox != nil && tracker != nil && activeScale.Valid {
			tracker.UpdateCalibration(activeScale, tilt)
			sample := tracker.Update([]model.DetectionBox{*dec.RealtimeBox}, ts)
			r2, st2 := engine.Update(sample)
			if r2 != nil {
				rep = r2
			}
			st = st2
		}
		return rep, st

	case ActionAbortCurrentRep:
		engine.DiscardActiveRep()
		if tracker != nil {
			tracker.UpdateCalibration(activeScale, tilt)
			tracker.Reset()
			// Prime tracker lock on the newly selected target without triggering a rep.
			if dec.RealtimeBox != nil && activeScale.Valid {
				sample := tracker.Update([]model.DetectionBox{*dec.RealtimeBox}, ts)
				_, _ = engine.Update(sample)
			}
		}
		st := engine.State()
		st.InstantVelocityMPS = 0
		return nil, st

	case ActionRetroactiveCommit:
		if !activeScale.Valid || len(dec.ReplayObs) == 0 {
			engine.DiscardActiveRep()
			if tracker != nil {
				tracker.Reset()
			}
			st := engine.State()
			st.InstantVelocityMPS = 0
			return nil, st
		}

		// Step 1: validate single-target replay cleanly in an isolated temporary VBTTracker.
		tmpCfg := vision.DefaultTrackerConfig()
		tmpCfg.MinConfidence = 0.01
		tmpTracker := vision.NewVBTTracker(activeScale, tilt, tmpCfg)
		samples := buildReplaySamples(tmpTracker, dec.ReplayObs, dec.RealtimeBox, ts)
		if len(samples) == 0 {
			engine.DiscardActiveRep()
			if tracker != nil {
				tracker.Reset()
			}
			st := engine.State()
			st.InstantVelocityMPS = 0
			return nil, st
		}

		// Step 2: if a live tracker is provided, reset and replay the exact same chronological
		// sequence through it so engine.activeTrackID, originPx, and 1-Euro filters remain
		// 100% continuous on subsequent ActionRealtimeSample frames.
		if tracker != nil {
			tracker.UpdateCalibration(activeScale, tilt)
			tracker.Reset()
			liveSamples := buildReplaySamples(tracker, dec.ReplayObs, dec.RealtimeBox, ts)
			if len(liveSamples) > 0 {
				samples = liveSamples
			}
		}

		return engine.ReplayActiveRep(samples)

	case ActionRealtimeSample:
		if !dec.VelocityValid || dec.RealtimeBox == nil || tracker == nil || !activeScale.Valid {
			st := engine.State()
			if !dec.VelocityValid {
				st.InstantVelocityMPS = 0
			}
			return nil, st
		}
		tracker.UpdateCalibration(activeScale, tilt)
		sample := tracker.Update([]model.DetectionBox{*dec.RealtimeBox}, ts)
		return engine.Update(sample)

	default:
		return nil, engine.State()
	}
}

func buildReplaySamples(
	tr *vision.VBTTracker,
	obs []TrackObservation,
	realtimeBox *model.DetectionBox,
	nowTS int64,
) []vision.TrackSample {
	samples := make([]vision.TrackSample, 0, len(obs)+1)
	var activeTrackID uint64
	var lastTS int64
	var boxBuf [1]model.DetectionBox

	appendSample := func(s vision.TrackSample) {
		if s.Valid && s.TrackID != 0 {
			if activeTrackID != 0 && s.TrackID != activeTrackID {
				// Keep only the latest continuous single-TrackID segment to satisfy ReplayActiveRep.
				samples = samples[:0]
			}
			activeTrackID = s.TrackID
		}
		samples = append(samples, s)
	}

	for i := range obs {
		o := obs[i]
		if !o.Measured {
			continue
		}
		if len(samples) > 0 && o.TimestampNS <= lastTS {
			continue
		}
		boxBuf[0] = o.Box
		s := tr.Update(boxBuf[:], o.TimestampNS)
		lastTS = o.TimestampNS
		appendSample(s)
	}

	if realtimeBox != nil && (len(samples) == 0 || nowTS > lastTS) {
		boxBuf[0] = *realtimeBox
		s := tr.Update(boxBuf[:], nowTS)
		appendSample(s)
	}
	return samples
}

func computeSingleSourceAutoScale(
	boxes []model.DetectionBox,
	plateDiameterM float64,
	ts int64,
) *vision.ScaleCalibration {
	if len(boxes) < coordMinAutoScaleSamples {
		return nil
	}
	cal := vision.NewScaleCalibrator(
		plateDiameterM,
		vision.WithCalibratorMinConfidence(0.01),
		vision.WithCalibratorTargetSamples(coordMinAutoScaleSamples),
	)
	for i := range boxes {
		b := boxes[i]
		if b.Confidence < 0.05 {
			b.Confidence = 0.50
		}
		cal.AddDetection(b, ts)
	}
	if !cal.Ready() {
		return nil
	}
	sc, err := cal.Finalize(ts)
	if err != nil || !sc.Valid {
		return nil
	}
	return &sc
}

func (c *Coordinator) resetLockedFilters() {
	c.lockedFilterX.Reset()
	c.lockedFilterY.Reset()
	c.lockedFilterX2.Reset()
	c.lockedFilterY2.Reset()
}

func (c *Coordinator) filterLockedCenter(x, y float64, ts int64) (float64, float64) {
	fx1, _ := c.lockedFilterX.Filter(x, ts)
	fy1, _ := c.lockedFilterY.Filter(y, ts)
	fx2, _ := c.lockedFilterX2.Filter(fx1, ts)
	fy2, _ := c.lockedFilterY2.Filter(fy1, ts)
	return fx2, fy2
}

func (c *Coordinator) filteredConfirmedBox(cand RawCandidate, totalScore float64, ts int64) model.DetectionBox {
	box := confirmedDetectionBox(cand, totalScore)
	center := box.Center()
	fx, fy := c.filterLockedCenter(center.X, center.Y, ts)
	halfW := box.Width() * 0.5
	halfH := box.Height() * 0.5
	box.X1 = fx - halfW
	box.X2 = fx + halfW
	box.Y1 = fy - halfH
	box.Y2 = fy + halfH
	return box
}

func (c *Coordinator) buildFilteredConfirmedReplayObs(src []TrackObservation, fallbackScore float64) []TrackObservation {
	out := buildConfirmedReplayObs(src, fallbackScore)
	for i := range out {
		if !out[i].Measured {
			continue
		}
		b := out[i].Box
		center := b.Center()
		fx, fy := c.filterLockedCenter(center.X, center.Y, out[i].TimestampNS)
		halfW := b.Width() * 0.5
		halfH := b.Height() * 0.5
		b.X1 = fx - halfW
		b.X2 = fx + halfW
		b.Y1 = fy - halfH
		b.Y2 = fy + halfH
		out[i].Box = b
	}
	return out
}

func confirmedDetectionBox(cand RawCandidate, totalScore float64) model.DetectionBox {
	box := trackCandidateBox(cand)
	// Confirmed multi-frame detections pass VBTTracker's default MinConfidence even on
	// oblique/low-contrast frames while keeping raw EdgeScore in TrackObservation.EdgeScore.
	conf := math.Max(box.Confidence, 0.55+0.40*clampFloat(totalScore, 0, 1))
	box.Confidence = clampFloat(conf, 0.55, 0.99)
	if box.Label == "" {
		box.Label = "barbell_plate"
	}
	return box
}

func buildConfirmedReplayObs(src []TrackObservation, fallbackScore float64) []TrackObservation {
	out := make([]TrackObservation, 0, len(src))
	for i := range src {
		o := src[i]
		if o.Measured {
			sc := o.TotalScore
			if sc <= 0 {
				sc = fallbackScore
			}
			conf := math.Max(o.Box.Confidence, 0.55+0.40*clampFloat(sc, 0, 1))
			o.Box.Confidence = clampFloat(conf, 0.55, 0.99)
			if o.Box.Label == "" {
				o.Box.Label = "barbell_plate"
			}
		}
		out = append(out, o)
	}
	return out
}

// estimateActiveRepOnsetNS walks backward from the latest measured observation to find the
// most recent stationary pre-motion plateau after minBoundNS, ignoring older walkout motion.
func estimateActiveRepOnsetNS(obs []TrackObservation, minBoundNS int64, radiusPx float64) int64 {
	// Collect indices of measured observations at or after minBoundNS.
	lastIdx := -1
	firstIdx := -1
	for i := range obs {
		if obs[i].Measured && obs[i].TimestampNS >= minBoundNS {
			if firstIdx < 0 {
				firstIdx = i
			}
			lastIdx = i
		}
	}
	if firstIdx < 0 {
		return 0
	}
	if firstIdx == lastIdx {
		return obs[firstIdx].TimestampNS
	}

	// Walk backward across ~60ms steps: first pass through any current active movement, then
	// stop at the latest stationary plateau (>= 2 consecutive low-speed steps).
	const stepNS = int64(60 * time.Millisecond)
	seenActive := false
	lowSpeedRun := 0
	anchorIdx := lastIdx
	plateauEndTS := obs[firstIdx].TimestampNS

	for i := lastIdx - 1; i >= firstIdx; i-- {
		if !obs[i].Measured {
			continue
		}
		dtNS := obs[anchorIdx].TimestampNS - obs[i].TimestampNS
		if dtNS < stepNS && i > firstIdx {
			continue
		}
		dtSec := float64(dtNS) / 1e9
		vy := math.Abs(obs[anchorIdx].Box.Center().Y-obs[i].Box.Center().Y) / math.Max(dtSec, 1e-3)
		if vy > coordStationaryVelPxSec*1.35 {
			seenActive = true
			lowSpeedRun = 0
		} else if seenActive {
			lowSpeedRun++
			if lowSpeedRun == 1 {
				plateauEndTS = obs[anchorIdx].TimestampNS
			}
			if lowSpeedRun >= 2 {
				return plateauEndTS
			}
		}
		anchorIdx = i
	}
	return obs[firstIdx].TimestampNS
}

// hasStationaryLeadInBefore reports whether obs contains at least 2 consecutive low-speed
// steps at or before onsetNS (within [minBoundNS, onsetNS + 120ms]), proving the active
// repetition's pre-motion origin was actually observed.
func hasStationaryLeadInBefore(obs []TrackObservation, minBoundNS, onsetNS int64) bool {
	limitTS := onsetNS + int64(120*time.Millisecond)
	stationarySteps := 0
	var prevTS int64
	var prevY float64
	hasPrev := false

	for i := range obs {
		o := obs[i]
		if !o.Measured || o.TimestampNS < minBoundNS {
			continue
		}
		if o.TimestampNS > limitTS {
			break
		}
		cy := o.Box.Center().Y
		if hasPrev {
			dt := float64(o.TimestampNS-prevTS) / 1e9
			if dt >= 0.025 {
				vy := math.Abs(cy-prevY) / dt
				if vy <= coordStationaryVelPxSec*1.25 {
					stationarySteps++
					if stationarySteps >= 2 {
						return true
					}
				} else {
					stationarySteps = 0
				}
				prevTS = o.TimestampNS
				prevY = cy
			}
		} else {
			prevTS = o.TimestampNS
			prevY = cy
			hasPrev = true
		}
	}
	return false
}

type lockedTemplatePoint struct {
	ux float64
	uy float64
	wt float64
}

var (
	lockedTemplatePts   [coordTemplatePoints]lockedTemplatePoint
	lockedTemplateWtSum float64
)

func init() {
	idx := 0
	for k := 0; k < 24; k++ {
		ang := float64(k) * (2.0 * math.Pi / 24.0)
		lockedTemplatePts[idx] = lockedTemplatePoint{ux: 0.90 * math.Cos(ang), uy: 0.90 * math.Sin(ang), wt: 1.0}
		lockedTemplateWtSum += 1.0
		idx++
	}
	for k := 0; k < 16; k++ {
		ang := float64(k) * (2.0 * math.Pi / 16.0)
		lockedTemplatePts[idx] = lockedTemplatePoint{ux: 0.76 * math.Cos(ang), uy: 0.76 * math.Sin(ang), wt: 0.70}
		lockedTemplateWtSum += 0.70
		idx++
	}
	for k := 0; k < 12; k++ {
		ang := float64(k) * (2.0 * math.Pi / 12.0)
		lockedTemplatePts[idx] = lockedTemplatePoint{ux: 0.20 * math.Cos(ang), uy: 0.20 * math.Sin(ang), wt: 1.0}
		lockedTemplateWtSum += 1.0
		idx++
	}
	lockedTemplatePts[idx] = lockedTemplatePoint{ux: 0, uy: 0, wt: 1.0}
	lockedTemplateWtSum += 1.0
}

// sampleOrientedGradTemplateStrided samples normalized 2D image gradients (Gx, Gy) and luma
// across the 53-point template (step=1 for full fine scoring, step=2 for fast coarse screening).
func (c *Coordinator) sampleOrientedGradTemplateStrided(
	gray []uint8,
	w, h int,
	roi ActiveROI,
	cx, cy, r, axisRatio float64,
	step int,
	dstLuma, dstGX, dstGY *[coordTemplatePoints]float64,
) bool {
	if len(gray) < w*h || r < 8.0 {
		return false
	}
	rx := r * clampFloat(axisRatio, 0.45, 1.0)
	ry := r
	minX := maxInt(roi.X0+3, 3)
	maxX := minInt(roi.X1-4, w-4)
	minY := maxInt(roi.Y0+3, 3)
	maxY := minInt(roi.Y1-4, h-4)
	w2 := w * 2

	for i := 0; i < coordTemplatePoints; i += step {
		pt := lockedTemplatePts[i]
		fpx := cx + pt.ux*rx
		fpy := cy + pt.uy*ry
		px := int(fpx + 0.5)
		py := int(fpy + 0.5)
		if fpx < 0 || fpy < 0 || px < minX || px > maxX || py < minY || py > maxY {
			return false
		}
		off := py*w + px
		if dstLuma != nil {
			dstLuma[i] = float64(gray[off])
		}
		dx := float64(int(gray[off+2]) - int(gray[off-2]))
		dy := float64(int(gray[off+w2]) - int(gray[off-w2]))
		// Soft L2 normalization suppresses flat-region sensor noise without distorting oblique angles.
		mag := math.Sqrt(dx*dx+dy*dy) + 12.0
		invMag := 1.0 / mag
		dstGX[i] = dx * invMag
		dstGY[i] = dy * invMag
	}
	return true
}

func (c *Coordinator) sampleOrientedGradTemplate(
	gray []uint8,
	w, h int,
	roi ActiveROI,
	cx, cy, r, axisRatio float64,
	dstLuma, dstGX, dstGY *[coordTemplatePoints]float64,
) bool {
	return c.sampleOrientedGradTemplateStrided(gray, w, h, roi, cx, cy, r, axisRatio, 1, dstLuma, dstGX, dstGY)
}

func orientedGradCosSimStrided(ax, ay, bx, by *[coordTemplatePoints]float64, step int) float64 {
	var dotSum, wtSum float64
	for i := 0; i < coordTemplatePoints; i += step {
		w := lockedTemplatePts[i].wt
		dotSum += w * (ax[i]*bx[i] + ay[i]*by[i])
		wtSum += w
	}
	if wtSum <= 0 {
		return 0.5
	}
	return clampFloat(0.5*(dotSum/wtSum+1.0), 0, 1)
}

func orientedGradCosSim(ax, ay, bx, by *[coordTemplatePoints]float64) float64 {
	return orientedGradCosSimStrided(ax, ay, bx, by, 1)
}

func weightedLumaZNCCStrided(a, b *[coordTemplatePoints]float64, step int) float64 {
	var ma, mb, wtSum float64
	for i := 0; i < coordTemplatePoints; i += step {
		w := lockedTemplatePts[i].wt
		ma += w * a[i]
		mb += w * b[i]
		wtSum += w
	}
	if wtSum <= 0 {
		return 0.5
	}
	ma /= wtSum
	mb /= wtSum
	var num, da2, db2 float64
	for i := 0; i < coordTemplatePoints; i += step {
		w := lockedTemplatePts[i].wt
		da := a[i] - ma
		db := b[i] - mb
		num += w * da * db
		da2 += w * da * da
		db2 += w * db * db
	}
	den := math.Sqrt(da2*db2) + 1e-6
	return clampFloat(0.5*(num/den+1.0), 0, 1)
}

// samplePlateInteriorRGB computes the mean RGB color over the inner plate body (0.35R..0.72R),
// strictly inside the outer rim so background brightness changes never contaminate the prototype.
func (c *Coordinator) samplePlateInteriorRGB(
	frame *model.Frame,
	w, h int,
	roi ActiveROI,
	cx, cy, r, axisRatio float64,
) (mr, mg, mb float64, ok bool) {
	if frame == nil || frame.Format != model.PixelFormatRGB24 || len(frame.Data) < w*h*3 || r < 8 {
		return 0, 0, 0, false
	}
	stride := frameStride(frame)
	minX := maxInt(roi.X0+2, 2)
	maxX := minInt(roi.X1-3, w-3)
	minY := maxInt(roi.Y0+2, 2)
	maxY := minInt(roi.Y1-3, h-3)
	rx := r * axisRatio
	var sr, sg, sb float64
	cnt := 0
	for _, radFrac := range [2]float64{0.45, 0.70} {
		for i := 0; i < perimeterSamples; i += 4 {
			px := int(math.Round(cx + c.extractor.cosTab[i]*rx*radFrac))
			py := int(math.Round(cy + c.extractor.sinTab[i]*r*radFrac))
			if px < minX || px > maxX || py < minY || py > maxY {
				continue
			}
			off := py*stride + px*3
			sr += float64(frame.Data[off])
			sg += float64(frame.Data[off+1])
			sb += float64(frame.Data[off+2])
			cnt++
		}
	}
	if cnt < 10 {
		return 0, 0, 0, false
	}
	inv := 1.0 / float64(cnt)
	return sr * inv, sg * inv, sb * inv, true
}

// scoreLockedRecoveryAppearance evaluates a candidate during StateLost recovery using
// background-polarity-invariant radial edge alignment combined with interior RGB color
// consistency (when RGB24 and lockedColorValid are available).
func (c *Coordinator) scoreLockedRecoveryAppearance(
	frame *model.Frame,
	gray []uint8,
	w, h int,
	roi ActiveROI,
	cx, cy, r, axisRatio float64,
) (sim, validFrac float64) {
	if !c.lockedTemplateValid || r <= 0 || len(gray) < w*h {
		return 0, 0
	}
	minX := maxInt(roi.X0+3, 3)
	maxX := minInt(roi.X1-4, w-4)
	minY := maxInt(roi.Y0+3, 3)
	maxY := minInt(roi.Y1-4, h-4)
	rx := r * axisRatio
	w2 := w * 2

	var dotSigned, dotAbs, validWt float64
	for i := 0; i < coordTemplatePoints; i++ {
		px := int(math.Round(cx + lockedTemplatePts[i].ux*rx))
		py := int(math.Round(cy + lockedTemplatePts[i].uy*r))
		if px < minX || px > maxX || py < minY || py > maxY {
			continue
		}
		off := py*w + px
		gx := float64(int(gray[off+2]) - int(gray[off-2]))
		gy := float64(int(gray[off+w2]) - int(gray[off-w2]))
		invMag := 1.0 / (math.Sqrt(gx*gx+gy*gy) + 12.0)
		wt := lockedTemplatePts[i].wt
		d := c.lockedGradFixX[i]*(gx*invMag) + c.lockedGradFixY[i]*(gy*invMag)
		dotSigned += wt * d
		dotAbs += wt * math.Abs(d)
		validWt += wt
	}
	if validWt <= 1e-6 {
		return 0, 0
	}
	validFrac = validWt / lockedTemplateWtSum
	signedSim := clampFloat(0.5*(dotSigned/validWt+1.0), 0, 1)
	absSim := clampFloat(0.5*(dotAbs/validWt+1.0), 0, 1)

	if c.lockedColorValid {
		mr, mg, mb, ok := c.samplePlateInteriorRGB(frame, w, h, roi, cx, cy, r, axisRatio)
		if !ok {
			return 0, validFrac
		}
		// Compute illumination-tolerant RGB distance (separating brightness shift from
		// zero-mean chromaticity) so moving in front of a bright window still matches
		// the locked plate while rejecting gray pants / dark racks.
		meanCur := (mr + mg + mb) / 3.0
		meanRef := (c.lockedColorR + c.lockedColorG + c.lockedColorB) / 3.0
		dL := math.Abs(meanCur - meanRef)
		cr := (mr - meanCur) - (c.lockedColorR - meanRef)
		cg := (mg - meanCur) - (c.lockedColorG - meanRef)
		cb := (mb - meanCur) - (c.lockedColorB - meanRef)
		dChroma := math.Sqrt(cr*cr + cg*cg + cb*cb)
		effDist := 0.35*dL + 1.15*dChroma
		colorSim := math.Exp(-effDist / 42.0)
		if colorSim < 0.52 {
			return 0.45 * colorSim, validFrac
		}
		// Combine interior color match with polarity-invariant gradient alignment on the same [0,1] scale.
		gradScore := math.Max(signedSim, 0.92*absSim)
		return clampFloat(0.72*colorSim+0.28*gradScore, 0, 1), validFrac
	}
	return signedSim, validFrac
}

// probeLostVerticalChannel searches a narrow vertical corridor around the last confirmed
// locked plate's X coordinate using background-polarity-invariant appearance + rim matching
// so a barbell that traveled vertically during a brief occlusion is re-acquired immediately.
func (c *Coordinator) probeLostVerticalChannel(
	frame *model.Frame,
	gray []uint8,
	w, h int,
	roi ActiveROI,
) (RawCandidate, bool) {
	if !c.hasLockedPrev || !c.lockedTemplateValid || len(gray) < w*h {
		return RawCandidate{}, false
	}
	r := c.lockedPrevRaw.MajorRadiusPx
	if r < float64(c.cfg.MinRadiusPx) {
		return RawCandidate{}, false
	}
	a := trackAxisRatioOrOne(c.lockedPrevRaw.AxisRatio)
	halfX := math.Max(28.0, 0.85*r)
	x0 := maxInt(roi.X0+12, int(math.Floor(c.lockedPrevRaw.CX-halfX)))
	x1 := minInt(roi.X1-13, int(math.Ceil(c.lockedPrevRaw.CX+halfX)))
	maxDY := math.Max(90.0, 2.8*r)
	y0 := maxInt(roi.Y0+14, int(math.Floor(c.lockedPrevRaw.CY-maxDY)))
	y1 := minInt(roi.Y1-18, int(math.Ceil(c.lockedPrevRaw.CY+maxDY)))
	if x0 > x1 || y0 > y1 {
		return RawCandidate{}, false
	}

	tab := c.extractor.buildNormalTable(a)
	bestComb := 0.0
	bestSim := 0.0
	bestX, bestY := 0.0, 0.0
	for y := y0; y <= y1; y += 6 {
		for x := x0; x <= x1; x += 6 {
			sim, frac := c.scoreLockedRecoveryAppearance(frame, gray, w, h, roi, float64(x), float64(y), r, a)
			if frac < 0.58 || sim < 0.58 {
				continue
			}
			edg := c.extractor.scoreEllipseWithTable(frame, float64(x), float64(y), r, a, &tab, 2, false, nil)
			if edg < 0.16 {
				continue
			}
			comb := 0.55*sim + 0.45*edg
			if comb > bestComb {
				bestComb = comb
				bestSim = sim
				bestX = float64(x)
				bestY = float64(y)
			}
		}
	}
	if bestSim < 0.60 {
		return RawCandidate{}, false
	}
	// Fine 2px local refinement around best coarse match using joint appearance + rim edge.
	fx, fy := bestX, bestY
	for dy := -4; dy <= 4; dy += 2 {
		for dx := -4; dx <= 4; dx += 2 {
			cx := bestX + float64(dx)
			cy := bestY + float64(dy)
			sim, frac := c.scoreLockedRecoveryAppearance(frame, gray, w, h, roi, cx, cy, r, a)
			if frac < 0.58 || sim < 0.58 {
				continue
			}
			edg := c.extractor.scoreEllipseWithTable(frame, cx, cy, r, a, &tab, 2, true, nil)
			comb := 0.55*sim + 0.45*edg
			if comb > bestComb {
				bestComb = comb
				bestSim = sim
				fx, fy = cx, cy
			}
		}
	}
	if bestSim < 0.62 {
		return RawCandidate{}, false
	}
	cand := RawCandidate{
		CX:            fx,
		CY:            fy,
		MajorRadiusPx: r,
		AxisRatio:     a,
	}
	c.extractor.populateCandidateDetails(frame, &cand)
	if cand.EdgeScore < 0.22 {
		return RawCandidate{}, false
	}
	return cand, true
}

func (c *Coordinator) updateLockedTemplate(frame *model.Frame, gray []uint8, w, h int, roi ActiveROI, cand RawCandidate) {
	if mr, mg, mb, ok := c.samplePlateInteriorRGB(frame, w, h, roi, cand.CX, cand.CY, cand.MajorRadiusPx, trackAxisRatioOrOne(cand.AxisRatio)); ok {
		if !c.lockedColorValid {
			c.lockedColorR, c.lockedColorG, c.lockedColorB = mr, mg, mb
			c.lockedColorValid = true
		} else {
			c.lockedColorR = 0.96*c.lockedColorR + 0.04*mr
			c.lockedColorG = 0.96*c.lockedColorG + 0.04*mg
			c.lockedColorB = 0.96*c.lockedColorB + 0.04*mb
		}
	}
	// Check whether the full circular rim is strictly inside ActiveROI.
	fullyInsideROI := !roi.Valid ||
		(cand.CY-cand.MajorRadiusPx >= float64(roi.Y0+4) && cand.CY+cand.MajorRadiusPx <= float64(roi.Y1-5))
	// Once a full-circle template has been captured inside ActiveROI, do not overwrite or
	// dilute it with border-clipped frames.
	if c.lockedTemplateValid && c.lockedTemplateFullInROI && !fullyInsideROI {
		return
	}
	var curL, curGX, curGY [coordTemplatePoints]float64
	if !c.sampleOrientedGradTemplate(gray, w, h, roi, cand.CX, cand.CY, cand.MajorRadiusPx, cand.AxisRatio, &curL, &curGX, &curGY) {
		return
	}
	if !c.lockedTemplateValid || (!c.lockedTemplateFullInROI && fullyInsideROI && cand.EdgeScore >= 0.45) {
		c.lockedTemplate = curL
		c.lockedGradFixX = curGX
		c.lockedGradFixY = curGY
		c.lockedGradPrvX = curGX
		c.lockedGradPrvY = curGY
		c.lockedTemplateValid = true
		c.lockedTemplateFullInROI = fullyInsideROI
		c.lockedGradPrvValid = true
		if c.lockedTemplateAnchorR <= 0 {
			c.lockedTemplateAnchorR = cand.MajorRadiusPx
		}
		if c.lockedTemplateAnchorA <= 0 {
			c.lockedTemplateAnchorA = trackAxisRatioOrOne(cand.AxisRatio)
		}
		return
	}
	// Refresh short-horizon previous-frame gradient descriptor on every clean locked frame.
	c.lockedGradPrvX = curGX
	c.lockedGradPrvY = curGY
	c.lockedGradPrvValid = true

	// Slowly adapt the long-horizon anchor template when gradient agreement is positive
	// (0.50 is orthogonal; >=0.51 confirms consistent orientation) so lighting/perspective
	// shifts adapt cleanly without background contamination.
	sim := orientedGradCosSim(&c.lockedGradFixX, &c.lockedGradFixY, &curGX, &curGY)
	if sim >= 0.51 && cand.EdgeScore >= 0.16 {
		alpha := 0.005
		if !c.lockedHadValidMotion {
			// Adapt slightly faster during initial unrack/walkout so rack J-cup clutter sheds cleanly.
			alpha = 0.015
		}
		for i := 0; i < coordTemplatePoints; i++ {
			c.lockedTemplate[i] = (1.0-alpha)*c.lockedTemplate[i] + alpha*curL[i]
			c.lockedGradFixX[i] = (1.0-alpha)*c.lockedGradFixX[i] + alpha*curGX[i]
			c.lockedGradFixY[i] = (1.0-alpha)*c.lockedGradFixY[i] + alpha*curGY[i]
		}
		if cand.MajorRadiusPx < c.lockedTemplateAnchorR {
			c.lockedTemplateAnchorR = 0.92*c.lockedTemplateAnchorR + 0.08*cand.MajorRadiusPx
		}
	}
}

// updateLagGray maintains a ~50ms-lagged grayscale snapshot (double-buffered, zero per-frame
// allocation) so refineLockedWithTemplate can distinguish moving plate rims from static
// background shadows/racks even at 60-120 FPS.
func (c *Coordinator) updateLagGray(gray []uint8, w, h int, ts int64) {
	size := w * h
	if size <= 0 || len(gray) < size {
		return
	}
	if c.lagGrayW != w || c.lagGrayH != h || len(c.lagGray) < size {
		c.lagGrayW = w
		c.lagGrayH = h
		c.lagGray = make([]uint8, size)
		c.lagGrayPrev = make([]uint8, size)
		copy(c.lagGray, gray[:size])
		copy(c.lagGrayPrev, gray[:size])
		c.lagGrayTS = ts
		c.lagGrayPrevTS = ts
		c.lagCamDX = 0
		c.lagCamDY = 0
		c.lagGrayValid = false
		return
	}
	if ts-c.lagGrayTS >= int64(50*time.Millisecond) {
		c.lagGrayPrev, c.lagGray = c.lagGray, c.lagGrayPrev
		c.lagGrayPrevTS = c.lagGrayTS
		copy(c.lagGray, gray[:size])
		c.lagGrayTS = ts
		c.lagCamDX = 0
		c.lagCamDY = 0
		c.lagGrayValid = true
	}
}

// scoreRimTemporalMotion measures average camera-compensated temporal luma change along the
// candidate's 24 perimeter samples against the ~50ms-lagged reference frame.
func (c *Coordinator) scoreRimTemporalMotion(
	gray []uint8,
	w, h int,
	roi ActiveROI,
	cx, cy, r, axisRatio float64,
) float64 {
	if !c.lagGrayValid || c.lagGrayW != w || c.lagGrayH != h || len(c.lagGrayPrev) < w*h {
		return 0
	}
	// If the camera itself shifted significantly since lagGrayPrev, skip temporal bonus to stay conservative.
	if math.Abs(c.lagCamDX) > 3.0 || math.Abs(c.lagCamDY) > 3.0 {
		return 0
	}
	minX := maxInt(roi.X0+2, 2)
	maxX := minInt(roi.X1-3, w-3)
	minY := maxInt(roi.Y0+2, 2)
	maxY := minInt(roi.Y1-3, h-3)

	rx := r * axisRatio
	prev := c.lagGrayPrev
	diffSum := 0
	count := 0
	for i := 0; i < perimeterSamples; i += 2 {
		x := int(math.Round(cx + c.extractor.cosTab[i]*rx))
		y := int(math.Round(cy + c.extractor.sinTab[i]*r))
		if x < minX || x > maxX || y < minY || y > maxY {
			continue
		}
		off := y*w + x
		diffSum += absInt(int(gray[off]) - int(prev[off]))
		count++
	}
	if count == 0 {
		return 0
	}
	meanDiff := float64(diffSum) / float64(count)
	return clampFloat((meanDiff-5.0)/18.0, 0, 1)
}

// refineLockedWithTemplate performs fast joint perimeter-edge + long-horizon and
// frame-to-frame oriented-gradient correlation for the confirmed locked barbell plate.
// Oriented gradients across the rim-band and hub collar stay rigidly locked to the moving
// barbell plate even when low-contrast oblique rims cross dark squat racks or shadows.
func (c *Coordinator) refineLockedWithTemplate(
	frame *model.Frame,
	gray []uint8,
	w, h int,
	roi ActiveROI,
	prior RawCandidate,
	predDX, predDY float64,
	absVelY float64,
	dtSec float64,
) (RawCandidate, bool) {
	if !c.lockedTemplateValid || prior.MajorRadiusPx <= 0 {
		return RawCandidate{}, false
	}

	predX := clampFloat(prior.CX+predDX, float64(roi.X0+4), float64(roi.X1-5))
	predY := clampFloat(prior.CY+predDY, float64(roi.Y0+4), float64(roi.Y1-5))
	minR := math.Max(float64(c.cfg.MinRadiusPx), c.lockedTemplateAnchorR*(1.0-coordLockedAnchorMaxRadiusShrink))
	maxR := math.Min(float64(c.cfg.MaxRadiusPx), c.lockedTemplateAnchorR*(1.0+coordLockedAnchorMaxRadiusGrow))
	r := clampFloat(prior.MajorRadiusPx, minR, maxR)
	a := clampFloat(prior.AxisRatio, 0.48, 1.0)
	tab := c.extractor.buildNormalTable(a)

	wEdge := 0.15
	wFix := 0.35
	wPrv := 0.35
	wLumFix := 0.15
	if !c.lockedGradPrvValid {
		wEdge = 0.25
		wFix = 0.55
		wPrv = 0.0
		wLumFix = 0.20
	}

	// Precompute centered luma template and local normalized gradient field once over the
	// search patch so Stage 1, Stage 2, and sub-pixel centroid scoring do zero sqrt per sample.
	minX := maxInt(roi.X0+3, 3)
	maxX := minInt(roi.X1-4, w-4)
	minY := maxInt(roi.Y0+3, 3)
	maxY := minInt(roi.Y1-4, h-4)
	searchMaxR := math.Min(maxR, r+3.0)
	padX := int(math.Ceil(0.90*searchMaxR*a)) + 11
	padY := int(math.Ceil(0.90*searchMaxR)) + 13
	pX0 := maxInt(minX, int(math.Floor(predX))-padX)
	pX1 := minInt(maxX, int(math.Ceil(predX))+padX)
	pY0 := maxInt(minY, int(math.Floor(predY))-padY)
	pY1 := minInt(maxY, int(math.Ceil(predY))+padY)
	pW := pX1 - pX0 + 1
	pH := pY1 - pY0 + 1
	if pW <= 0 || pH <= 0 || len(gray) < w*h {
		return RawCandidate{}, false
	}
	pSize := pW * pH
	if cap(c.lockedPatchGX) < pSize {
		c.lockedPatchGX = make([]float64, pSize)
		c.lockedPatchGY = make([]float64, pSize)
	}
	patchGX := c.lockedPatchGX[:pSize]
	patchGY := c.lockedPatchGY[:pSize]
	w2 := w * 2
	// Skip the unsampled dead band between hub (0.20*r) and rim rings (0.76..0.90*r) and outer corners.
	searchMinR := math.Max(minR, r-3.0)
	invA := 1.0 / a
	hubOuter := 0.20*searchMaxR + 12.0
	rimInner := math.Max(0, 0.76*searchMinR-12.0)
	rimOuter := 0.90*searchMaxR + 12.0
	hubOuter2 := hubOuter * hubOuter
	rimInner2 := rimInner * rimInner
	rimOuter2 := rimOuter * rimOuter
	fillGradRows := func(yStart, yEnd int) {
		for py := yStart; py <= yEnd; py++ {
			dyc := float64(py) - predY
			dyc2 := dyc * dyc
			gRow := py * w
			pRow := (py - pY0) * pW
			for px := pX0; px <= pX1; px++ {
				dxc := (float64(px) - predX) * invA
				d2 := dxc*dxc + dyc2
				if d2 > rimOuter2 || (d2 > hubOuter2 && d2 < rimInner2) {
					continue
				}
				off := gRow + px
				dx := float64(int(gray[off+2]) - int(gray[off-2]))
				dy := float64(int(gray[off+w2]) - int(gray[off-w2]))
				invMag := 1.0 / (math.Sqrt(dx*dx+dy*dy) + 12.0)
				idx := pRow + (px - pX0)
				patchGX[idx] = dx * invMag
				patchGY[idx] = dy * invMag
			}
		}
	}
	if pH >= 32 && runtime.GOMAXPROCS(0) >= 2 {
		midY := pY0 + pH/2
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			fillGradRows(midY, pY1)
		}()
		fillGradRows(pY0, midY-1)
		wg.Wait()
	} else {
		fillGradRows(pY0, pY1)
	}

	var tmplMean, tmplVar float64
	for i := 0; i < coordTemplatePoints; i++ {
		tmplMean += lockedTemplatePts[i].wt * c.lockedTemplate[i]
	}
	invWtSum := 1.0 / lockedTemplateWtSum
	tmplMean *= invWtSum
	var wFixX, wFixY, wPrvX, wPrvY, wTmplC [coordTemplatePoints]float64
	for i := 0; i < coordTemplatePoints; i++ {
		wt := lockedTemplatePts[i].wt
		d := c.lockedTemplate[i] - tmplMean
		tmplVar += wt * d * d
		wFixX[i] = wt * c.lockedGradFixX[i]
		wFixY[i] = wt * c.lockedGradFixY[i]
		wPrvX[i] = wt * c.lockedGradPrvX[i]
		wPrvY[i] = wt * c.lockedGradPrvY[i]
		wTmplC[i] = wt * d
	}

	eMinX := maxInt(roi.X0+4, 4)
	eMaxX := minInt(roi.X1-5, w-5)
	eMinY := maxInt(roi.Y0+4, 4)
	eMaxY := minInt(roi.Y1-5, h-5)
	rgb := frame.Data
	rgbContig := frame.Format == model.PixelFormatRGB24 && frameStride(frame) == w*3
	const inv190 = 1.0 / 190.0
	const inv160 = 1.0 / 160.0

	type radiusTemplateOffsets struct {
		baseCX, baseCY float64
		nr, rx         float64
		tOffX, tOffY   [coordTemplatePoints]float64
		eOffX, eOffY   [perimeterSamples]float64
		tPOff, tGOff   [coordTemplatePoints]int
		tMinX, tMaxX   int
		tMinY, tMaxY   int
		tValid         bool
		eOffOut        [24]int
		eOffIn         [24]int
		ePOut          [24]int
		ePIn           [24]int
		eP1Out         [24]int
		eP1In          [24]int
		eSec           [24]int
		eMinX, eMaxX   int
		eMinY, eMaxY   int
		eValid         bool
	}
	makeRadiusOffsets := func(baseCX, baseCY, nr float64) radiusTemplateOffsets {
		var ro radiusTemplateOffsets
		ro.baseCX = baseCX
		ro.baseCY = baseCY
		ro.nr = nr
		ro.rx = nr * a
		ro.tMinX, ro.tMaxX = w, -1
		ro.tMinY, ro.tMaxY = h, -1
		ro.tValid = true
		for i := 0; i < coordTemplatePoints; i++ {
			ox := lockedTemplatePts[i].ux * ro.rx
			oy := lockedTemplatePts[i].uy * nr
			ro.tOffX[i] = ox
			ro.tOffY[i] = oy
			fx := baseCX + ox
			fy := baseCY + oy
			if fx < 0 || fy < 0 {
				ro.tValid = false
			}
			bx := int(fx + 0.5)
			by := int(fy + 0.5)
			if bx < ro.tMinX {
				ro.tMinX = bx
			}
			if bx > ro.tMaxX {
				ro.tMaxX = bx
			}
			if by < ro.tMinY {
				ro.tMinY = by
			}
			if by > ro.tMaxY {
				ro.tMaxY = by
			}
			ro.tPOff[i] = (by-pY0)*pW + (bx - pX0)
			ro.tGOff[i] = by*w + bx
		}
		ro.eMinX, ro.eMaxX = w, -1
		ro.eMinY, ro.eMaxY = h, -1
		ro.eValid = rgbContig
		pIdx := 0
		for i := 0; i < perimeterSamples; i += 2 {
			ox := c.extractor.cosTab[i] * ro.rx
			oy := c.extractor.sinTab[i] * nr
			ro.eOffX[i] = ox
			ro.eOffY[i] = oy
			fx := baseCX + ox
			fy := baseCY + oy
			if fx < 0 || fy < 0 {
				ro.eValid = false
			}
			bx := int(fx + 0.5)
			by := int(fy + 0.5)
			if bx < ro.eMinX {
				ro.eMinX = bx
			}
			if bx > ro.eMaxX {
				ro.eMaxX = bx
			}
			if by < ro.eMinY {
				ro.eMinY = by
			}
			if by > ro.eMaxY {
				ro.eMaxY = by
			}
			ox3 := int(tab.ox3[i])
			oy3 := int(tab.oy3[i])
			oo := (by+oy3)*w + (bx + ox3)
			oi := (by-oy3)*w + (bx - ox3)
			ro.eOffOut[pIdx] = oo
			ro.eOffIn[pIdx] = oi
			ro.ePOut[pIdx] = oo * 3
			ro.ePIn[pIdx] = oi * 3
			ox1 := int(tab.ox1[i])
			oy1 := int(tab.oy1[i])
			ro.eP1Out[pIdx] = ((by+oy1)*w + (bx + ox1)) * 3
			ro.eP1In[pIdx] = ((by-oy1)*w + (bx - ox1)) * 3
			ro.eSec[pIdx] = i / samplesPerSector
			pIdx++
		}
		return ro
	}

	scoreAtDelta := func(dx, dy int, ro *radiusTemplateOffsets, tight bool) (edge, fixSim, combined float64, ok bool) {
		if ro.nr < 8.0 {
			return 0, 0, 0, false
		}
		var dotFix, dotPrv, sumL, sumLL, sumLT float64
		effWtSum := lockedTemplateWtSum
		effInvWtSum := invWtSum
		effTmplVar := tmplVar
		if ro.tValid &&
			ro.tMinX+dx >= pX0 && ro.tMaxX+dx <= pX1 &&
			ro.tMinY+dy >= pY0 && ro.tMaxY+dy <= pY1 {
			dP := dy*pW + dx
			dG := dy*w + dx
			for i := 0; i < coordTemplatePoints; i++ {
				pIdx := ro.tPOff[i] + dP
				gx := patchGX[pIdx]
				gy := patchGY[pIdx]
				lv := float64(gray[ro.tGOff[i]+dG])
				dotFix += wFixX[i]*gx + wFixY[i]*gy
				if wPrv > 0 {
					dotPrv += wPrvX[i]*gx + wPrvY[i]*gy
				}
				wt := lockedTemplatePts[i].wt
				sumL += wt * lv
				sumLL += wt * lv * lv
				sumLT += lv * wTmplC[i]
			}
		} else {
			// Only allow partial-crop scoring when the plate is actually near the active ROI top/bottom
			// border (minY/maxY, not the local patch window pY0/pY1), preventing interior border bias.
			cx := ro.baseCX + float64(dx)
			cy := ro.baseCY + float64(dy)
			nearBorder := prior.CY-0.92*r <= float64(minY+6) || prior.CY+0.92*r >= float64(maxY-6)
			if !nearBorder {
				return 0, 0, 0, false
			}
			var validWt, sumT, sumTT, sumRawLT float64
			for i := 0; i < coordTemplatePoints; i++ {
				fpx := cx + ro.tOffX[i]
				fpy := cy + ro.tOffY[i]
				px := int(fpx + 0.5)
				py := int(fpy + 0.5)
				if px < pX0 || px > pX1 {
					return 0, 0, 0, false
				}
				if fpx < 0 || fpy < 0 || py < pY0 || py > pY1 {
					continue
				}
				pIdx := (py-pY0)*pW + (px - pX0)
				gx := patchGX[pIdx]
				gy := patchGY[pIdx]
				lv := float64(gray[py*w+px])
				dotFix += wFixX[i]*gx + wFixY[i]*gy
				if wPrv > 0 {
					dotPrv += wPrvX[i]*gx + wPrvY[i]*gy
				}
				wt := lockedTemplatePts[i].wt
				tv := c.lockedTemplate[i]
				validWt += wt
				sumL += wt * lv
				sumLL += wt * lv * lv
				sumT += wt * tv
				sumTT += wt * tv * tv
				sumRawLT += wt * lv * tv
			}
			if validWt < 0.60*lockedTemplateWtSum {
				return 0, 0, 0, false
			}
			effWtSum = validWt
			effInvWtSum = 1.0 / validWt
			meanT := sumT * effInvWtSum
			effTmplVar = sumTT - validWt*meanT*meanT
			if effTmplVar < 0 {
				effTmplVar = 0
			}
			sumLT = sumRawLT - meanT*sumL
		}

		if ro.eValid &&
			ro.eMinX+dx >= eMinX && ro.eMaxX+dx <= eMaxX &&
			ro.eMinY+dy >= eMinY && ro.eMaxY+dy <= eMaxY {
			delta := dy*w + dx
			delta3 := delta * 3
			var sectorSums [sectorCount]float64
			var total, posWeight, negWeight float64
			if !tight {
				for p := 0; p < 24; p++ {
					d := int(gray[ro.eOffOut[p]+delta]) - int(gray[ro.eOffIn[p]+delta])
					pOut := ro.ePOut[p] + delta3
					pIn := ro.ePIn[p] + delta3
					o := rgb[pOut : pOut+3 : pOut+3]
					in := rgb[pIn : pIn+3 : pIn+3]
					c3 := absInt(int(o[0])-int(in[0])) +
						absInt(int(o[1])-int(in[1])) +
						absInt(int(o[2])-int(in[2]))
					f3 := float64(c3) * inv190
					if f3 > 1.0 {
						f3 = 1.0
					}
					ptScore := f3
					if d <= 0 {
						ptScore = f3 * 0.88
					}
					total += ptScore
					sectorSums[ro.eSec[p]] += ptScore
					if d > 4 {
						posWeight += ptScore
					} else if d < -4 {
						negWeight += ptScore
					}
				}
			} else {
				for p := 0; p < 24; p++ {
					d := int(gray[ro.eOffOut[p]+delta]) - int(gray[ro.eOffIn[p]+delta])
					pOut := ro.ePOut[p] + delta3
					pIn := ro.ePIn[p] + delta3
					o := rgb[pOut : pOut+3 : pOut+3]
					in := rgb[pIn : pIn+3 : pIn+3]
					c3 := absInt(int(o[0])-int(in[0])) +
						absInt(int(o[1])-int(in[1])) +
						absInt(int(o[2])-int(in[2]))
					f3 := float64(c3) * inv190
					if f3 > 1.0 {
						f3 = 1.0
					}
					p1Out := ro.eP1Out[p] + delta3
					p1In := ro.eP1In[p] + delta3
					o1 := rgb[p1Out : p1Out+3 : p1Out+3]
					in1 := rgb[p1In : p1In+3 : p1In+3]
					c1 := absInt(int(o1[0])-int(in1[0])) +
						absInt(int(o1[1])-int(in1[1])) +
						absInt(int(o1[2])-int(in1[2]))
					f1 := float64(c1) * inv160
					if f1 > 1.0 {
						f1 = 1.0
					}
					contrast := 0.35*f1 + 0.65*f3
					ptScore := contrast
					if d <= 0 {
						ptScore = contrast * 0.88
					}
					total += ptScore
					sectorSums[ro.eSec[p]] += ptScore
					if d > 4 {
						posWeight += ptScore
					} else if d < -4 {
						negWeight += ptScore
					}
				}
			}
			edge = total / 24.0
			activeSectors := 0
			for s := 0; s < sectorCount; s++ {
				if sectorSums[s]*0.5 >= 0.20 {
					activeSectors++
				}
			}
			if activeSectors < 7 {
				edge *= 0.55 + 0.45*(float64(activeSectors)/7.0)
			}
			polSum := posWeight + negWeight
			if polSum > 1e-6 {
				coherence := math.Abs(posWeight-negWeight) / polSum
				edge *= 0.68 + 0.32*coherence
			}
		} else {
			edge = c.extractor.scoreEllipseWithOffsets(frame, ro.baseCX+float64(dx), ro.baseCY+float64(dy), ro.rx, ro.nr, &ro.eOffX, &ro.eOffY, &tab, 2, tight, -1.0)
		}
		if edge < 0.08 {
			return 0, 0, 0, false
		}
		fixSim = clampFloat(0.5*(dotFix*effInvWtSum+1.0), 0, 1)
		prvSim := 0.0
		if wPrv > 0 {
			prvSim = clampFloat(0.5*(dotPrv*effInvWtSum+1.0), 0, 1)
		}
		meanL := sumL * effInvWtSum
		varL := sumLL - effWtSum*meanL*meanL
		if varL < 0 {
			varL = 0
		}
		lumFixSim := clampFloat(0.5*(sumLT/(math.Sqrt(effTmplVar*varL)+1e-6)+1.0), 0, 1)
		return edge, fixSim, wEdge*edge + wFix*fixSim + wPrv*prvSim + wLumFix*lumFixSim, true
	}
	scoreAt := func(cx, cy, nr float64, tight bool) (edge, fixSim, combined float64, ok bool) {
		ro := makeRadiusOffsets(cx, cy, nr)
		return scoreAtDelta(0, 0, &ro, tight)
	}

	// Stage 1: 2px coarse scan over predicted neighborhood and radii [r-2, r, r+2].
	// Precompute per-radius integer offsets once and split read-only row range across 2 goroutines.
	var stage1RO [3]radiusTemplateOffsets
	nStage1R := 0
	for kr := -2; kr <= 2; kr += 2 {
		nr := clampFloat(r+float64(kr), minR, maxR)
		if kr != 0 && math.Abs(nr-r) < 0.5 {
			continue
		}
		stage1RO[nStage1R] = makeRadiusOffsets(predX, predY, nr)
		nStage1R++
	}
	type coarseHit struct {
		x, y, r float64
		score   float64
	}
	scanRows := func(dyStart, dyEnd int) [2]coarseHit {
		var loc [2]coarseHit
		loc[0].score = -1.0
		loc[1].score = -1.0
		for ri := 0; ri < nStage1R; ri++ {
			ro := &stage1RO[ri]
			rPen := 0.004 * math.Abs(ro.nr-r)
			for dy := dyStart; dy <= dyEnd; dy += 2 {
				cy := predY + float64(dy)
				yPen := rPen + 0.001*math.Abs(float64(dy))
				for dx := -6; dx <= 6; dx += 2 {
					cx := predX + float64(dx)
					_, _, baseSc, ok := scoreAtDelta(dx, dy, ro, false)
					if !ok {
						continue
					}
					sc := baseSc - yPen - 0.002*math.Abs(float64(dx))
					if sc > loc[1].score {
						if sc > loc[0].score {
							loc[1] = loc[0]
							loc[0] = coarseHit{x: cx, y: cy, r: ro.nr, score: sc}
						} else {
							loc[1] = coarseHit{x: cx, y: cy, r: ro.nr, score: sc}
						}
					}
				}
			}
		}
		return loc
	}
	var top [2]coarseHit
	top[0].score = -1.0
	top[1].score = -1.0
	if runtime.GOMAXPROCS(0) >= 2 {
		var topA, topB [2]coarseHit
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			topB = scanRows(0, 8)
		}()
		topA = scanRows(-8, -2)
		wg.Wait()
		for _, h := range [4]coarseHit{topA[0], topA[1], topB[0], topB[1]} {
			if h.score > top[1].score {
				if h.score > top[0].score {
					top[1] = top[0]
					top[0] = h
				} else {
					top[1] = h
				}
			}
		}
	} else {
		top = scanRows(-8, 8)
	}

	if top[0].score < 0 {
		return RawCandidate{}, false
	}

	// Stage 2: 1px fine refinement around top coarse hits (±1px covers the entire 2px coarse cell).
	type fineResult struct {
		obj    float64
		fixSim float64
		cand   RawCandidate
	}
	refineHit := func(hit coarseHit) fineResult {
		res := fineResult{obj: -1.0}
		if hit.score < 0 {
			return res
		}
		baseR := hit.r
		for dr := -1; dr <= 1; dr++ {
			nr := clampFloat(baseR+float64(dr), minR, maxR)
			ro := makeRadiusOffsets(hit.x, hit.y, nr)
			rPen := 0.004 * math.Abs(nr-r)
			for dy := -1; dy <= 1; dy++ {
				cy := hit.y + float64(dy)
				yPen := rPen + 0.001*math.Abs(cy-predY)
				for dx := -1; dx <= 1; dx++ {
					cx := hit.x + float64(dx)
					edge, fixSim, baseSc, ok := scoreAtDelta(dx, dy, &ro, true)
					if !ok {
						continue
					}
					obj := baseSc - yPen - 0.002*math.Abs(cx-predX)
					if obj > res.obj {
						res.obj = obj
						res.fixSim = fixSim
						res.cand = RawCandidate{
							CX:            cx,
							CY:            cy,
							MajorRadiusPx: nr,
							AxisRatio:     a,
							EdgeScore:     edge,
						}
					}
				}
			}
		}
		return res
	}

	var bestRes fineResult
	if top[1].score >= 0 && runtime.GOMAXPROCS(0) >= 2 {
		var r0, r1 fineResult
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			r1 = refineHit(top[1])
		}()
		r0 = refineHit(top[0])
		wg.Wait()
		bestRes = r0
		if r1.obj > bestRes.obj {
			bestRes = r1
		}
	} else {
		bestRes = refineHit(top[0])
		if top[1].score >= 0 {
			r1 := refineHit(top[1])
			if r1.obj > bestRes.obj {
				bestRes = r1
			}
		}
	}
	bestObj := bestRes.obj
	bestFixSim := bestRes.fixSim
	best := bestRes.cand

	if bestObj < 0 {
		return RawCandidate{}, false
	}

	// Sub-pixel 3x3 weighted centroid refinement around the Stage 2 peak eliminates
	// discrete 1px integer-grid stepping at 60 FPS without adding phase lag.
	var sumW, sumWX, sumWY float64
	bestR := best.MajorRadiusPx
	for dy := -1; dy <= 1; dy++ {
		cy := best.CY + float64(dy)
		for dx := -1; dx <= 1; dx++ {
			cx := best.CX + float64(dx)
			_, _, sc, ok := scoreAt(cx, cy, bestR, true)
			if !ok {
				continue
			}
			wt := math.Max(0, sc-(bestObj-0.035))
			if wt > 0 {
				sumW += wt
				sumWX += wt * cx
				sumWY += wt * cy
			}
		}
	}
	if sumW > 1e-6 {
		best.CX = sumWX / sumW
		best.CY = sumWY / sumW
	}
	// Smooth radius transition gently so single-frame ±1px radius flips do not kick the center.
	best.MajorRadiusPx = clampFloat(0.55*r+0.45*best.MajorRadiusPx, minR, maxR)

	c.extractor.populateCandidateDetails(frame, &best)
	// Allow low-contrast dark-rack crossings (edge >= 0.14) when oriented-gradient correlation
	// confirms the plate is still rigidly present; reject genuine occlusion/loss cleanly.
	strongGradMatch := bestFixSim >= 0.53 && bestObj >= 0.44 && best.EdgeScore >= 0.14
	if (best.EdgeScore < minLocalRefineScore && !strongGradMatch) || !roi.Contains(best.CX, best.CY) {
		return RawCandidate{}, false
	}
	return best, true
}

func trackTranslationStats(tr *CandidateTrack, scratch []TrackObservation) (netDisp, straightness, maxStep float64) {
	obs := tr.ObservationsSince(0, scratch)
	var first, prev, last model.Vec2
	var pathLen float64
	found := 0
	for _, o := range obs {
		if !o.Measured {
			continue
		}
		pt := o.Box.Center()
		if found == 0 {
			first = pt
		} else {
			step := math.Hypot(pt.X-prev.X, pt.Y-prev.Y)
			pathLen += step
			if step > maxStep {
				maxStep = step
			}
		}
		prev = pt
		last = pt
		found++
	}
	if found < 2 {
		return 0, 0, 0
	}
	netDisp = math.Hypot(last.X-first.X, last.Y-first.Y)
	if pathLen > 1e-6 {
		straightness = netDisp / pathLen
	}
	return netDisp, straightness, maxStep
}

func trackNetTranslationPx(tr *CandidateTrack, scratch []TrackObservation) float64 {
	return trackRecentDispPx(tr, 0, scratch)
}

func trackRecentDispPx(tr *CandidateTrack, sinceNS int64, scratch []TrackObservation) float64 {
	obs := tr.ObservationsSince(sinceNS, scratch)
	var first, last model.Vec2
	found := 0
	for _, o := range obs {
		if !o.Measured {
			continue
		}
		pt := o.Box.Center()
		if found == 0 {
			first = pt
		}
		last = pt
		found++
	}
	if found < 2 {
		return 0
	}
	return math.Hypot(last.X-first.X, last.Y-first.Y)
}

func estimateMotionOnsetNS(tr *CandidateTrack, lastCommittedRepEndNS, nowNS int64) int64 {
	if tr == nil || tr.ringCount == 0 {
		return nowNS
	}
	capLen := len(tr.obsRing)
	minBound := int64(0)
	if lastCommittedRepEndNS > 0 {
		minBound = lastCommittedRepEndNS + 1
	}

	// Collect measured indices after minBound and locate the first clear displacement from the
	// stationary pre-rep baseline.
	firstTS := int64(0)
	var baseY float64
	hasBase := false
	moveTol := math.Max(6.0, 0.12*2.0*math.Max(tr.LastRaw.MajorRadiusPx, 15.0))

	for i := 0; i < tr.ringCount; i++ {
		o := tr.obsRing[(tr.ringHead+i)%capLen]
		if !o.Measured || o.TimestampNS < minBound {
			continue
		}
		cy := o.Box.Center().Y
		if !hasBase {
			baseY = cy
			firstTS = o.TimestampNS
			hasBase = true
			continue
		}
		if math.Abs(cy-baseY) >= moveTol {
			// Walk back slightly to the last point near baseY.
			onset := firstTS
			for j := i - 1; j >= 0; j-- {
				p := tr.obsRing[(tr.ringHead+j)%capLen]
				if !p.Measured || p.TimestampNS < minBound {
					continue
				}
				if math.Abs(p.Box.Center().Y-baseY) <= 0.35*moveTol {
					onset = p.TimestampNS
					break
				}
			}
			return onset
		}
	}
	if hasBase {
		return firstTS
	}
	return nowNS
}

func hasStationaryLeadIn(obs []TrackObservation, minBoundNS int64) bool {
	stationarySteps := 0
	var prevTS int64
	var prevY float64
	hasPrev := false

	// Inspect the leading measured observations after minBoundNS (up to first 12 measured samples).
	checked := 0
	for i := range obs {
		o := obs[i]
		if !o.Measured || o.TimestampNS < minBoundNS {
			continue
		}
		cy := o.Box.Center().Y
		if hasPrev {
			dt := float64(o.TimestampNS-prevTS) / 1e9
			if dt > 1e-3 {
				vy := math.Abs(cy-prevY) / dt
				if vy <= coordStationaryVelPxSec {
					stationarySteps++
					if stationarySteps >= 2 {
						return true
					}
				} else {
					// Already moving briskly from the start of the track without a stationary anchor.
					return false
				}
			}
		}
		prevTS = o.TimestampNS
		prevY = cy
		hasPrev = true
		checked++
		if checked >= 12 {
			break
		}
	}
	return false
}

func isActiveConcentricTrack(ev *scoredTrackEval) bool {
	if ev == nil || ev.track == nil {
		return false
	}
	// Image Y decreases when the barbell rises upward.
	return ev.track.ConsecutiveMisses == 0 &&
		ev.track.VelY < -coordConcentricVelPxPerSec &&
		ev.effMotionScore >= 0.40 &&
		ev.appearScore >= 0.35
}

// computeScaleNeutralMotionScore computes a purely ROI-normalized motion evidence score
// from MotionBreakdown so large genuine barbell plates (r=40..65px) are never penalized
// relative to tiny hubs or body features (r=18..26px) moving the exact same vertical distance.
func computeScaleNeutralMotionScore(mb MotionBreakdown, prevEff, roiH float64, shoulderAssist bool) float64 {
	if mb.PausePreserved {
		if prevEff > mb.Total {
			return clampFloat(0.95*prevEff, 0, 1)
		}
		return mb.Total
	}
	if mb.NetDispPx <= 0 {
		return 0
	}
	normSpan := math.Max(0.22*roiH, 65.0)
	absDispScore := clampFloat((mb.NetDispPx-10.0)/normSpan, 0, 1)
	verticalGate := 0.15 + 0.85*mb.VerticalRatio
	absVision := (0.38*absDispScore + 0.34*mb.VerticalRatio + 0.28*mb.ContinuityScore) *
		verticalGate * (1.0 - 0.78*mb.OscillationPenalty)
	if mb.NetDispPx < coordMinSufficientDispPx {
		absVision *= 0.25 * clampFloat(mb.NetDispPx/coordMinSufficientDispPx, 0, 1)
	}
	eff := clampFloat(pureVisionScoreCap*absVision, 0, pureVisionScoreCap)
	if shoulderAssist && mb.ShoulderCorr > 0 && mb.NetDispPx >= coordMinSufficientDispPx {
		eff = clampFloat(eff+shoulderBonusCap*mb.ShoulderCorr, 0, 1)
	}
	return eff
}

func resolveSelectedLifter(dec LifterDecision, people []PersonCandidate) *PersonCandidate {
	if dec.State != LifterStateLocked || dec.LockedTrack == nil {
		return nil
	}
	tr := dec.LockedTrack
	for i := range people {
		if tr.SourcePersonID != 0 && people[i].ID == tr.SourcePersonID {
			cp := people[i]
			return &cp
		}
	}
	return &PersonCandidate{
		ID:            tr.TrackID,
		Box:           tr.Box,
		Score:         tr.LiftingEvidence,
		LeftShoulder:  tr.LeftShoulder,
		RightShoulder: tr.RightShoulder,
		LeftWrist:     tr.LeftWrist,
		RightWrist:    tr.RightWrist,
	}
}

func closestPersonToROI(people []PersonCandidate, roi ActiveROI) int {
	bestID := 0
	bestDist := math.Inf(1)
	for i := range people {
		c := people[i].Box.Center()
		d := math.Hypot(c.X-roi.CenterX, c.Y-roi.CenterY)
		if d < bestDist {
			bestDist = d
			bestID = people[i].ID
		}
	}
	return bestID
}

func isStrictLocalDuplicate(a, b RawCandidate) bool {
	dist := math.Hypot(a.CX-b.CX, a.CY-b.CY)
	minR := math.Min(a.MajorRadiusPx, b.MajorRadiusPx)
	maxR := math.Max(a.MajorRadiusPx, b.MajorRadiusPx)
	rDiff := math.Abs(a.MajorRadiusPx - b.MajorRadiusPx)
	return dist < math.Max(6.0, 0.22*minR) && rDiff <= math.Max(5.0, 0.20*maxR)
}

func isMergeDuplicate(a, b RawCandidate) bool {
	dist := math.Hypot(a.CX-b.CX, a.CY-b.CY)
	minRx := math.Min(a.MajorRadiusPx*trackAxisRatioOrOne(a.AxisRatio), b.MajorRadiusPx*trackAxisRatioOrOne(b.AxisRatio))
	maxR := math.Max(a.MajorRadiusPx, b.MajorRadiusPx)
	rDiff := math.Abs(a.MajorRadiusPx - b.MajorRadiusPx)
	return dist < math.Max(10.0, 0.35*minRx) && rDiff <= math.Max(8.0, 0.30*maxR)
}

func msSince(t time.Time) float64 {
	return float64(time.Since(t)) / float64(time.Millisecond)
}

func (c *Coordinator) getOrInitScaleAnchor(tr *CandidateTrack) *trackScaleAnchor {
	if tr == nil || tr.ID == 0 {
		return nil
	}
	for i := range c.scaleAnchors {
		if c.scaleAnchors[i].id == tr.ID {
			return &c.scaleAnchors[i]
		}
	}
	r := clampFloat(tr.LastRaw.MajorRadiusPx, float64(c.cfg.MinRadiusPx), float64(c.cfg.MaxRadiusPx))
	a := clampFloat(trackAxisRatioOrOne(tr.LastRaw.AxisRatio), 0.48, 1.0)
	c.scaleAnchors = append(c.scaleAnchors, trackScaleAnchor{
		id:        tr.ID,
		radiusPx:  r,
		axisRatio: a,
		sampleCnt: 1,
	})
	return &c.scaleAnchors[len(c.scaleAnchors)-1]
}

func (c *Coordinator) syncScaleAnchors() {
	// Prune anchors for expired tracks and slowly adapt anchors for live measured tracks.
	write := 0
	for i := range c.scaleAnchors {
		anc := c.scaleAnchors[i]
		tr, ok := c.pool.Get(anc.id)
		if !ok {
			continue
		}
		if tr.ConsecutiveMisses == 0 && tr.LastRaw.MajorRadiusPx > 0 {
			// Gentle pre-lock adaptation (alpha=0.04) lets an initially coarse global radius
			// converge onto the true plate rim before lock confirmation.
			const alpha = 0.04
			anc.radiusPx = (1.0-alpha)*anc.radiusPx + alpha*tr.LastRaw.MajorRadiusPx
			anc.axisRatio = (1.0-alpha)*anc.axisRatio + alpha*trackAxisRatioOrOne(tr.LastRaw.AxisRatio)
			anc.sampleCnt++
		}
		c.scaleAnchors[write] = anc
		write++
	}
	c.scaleAnchors = c.scaleAnchors[:write]

	// Ensure newly admitted tracks get an anchor initialized at discovery.
	for _, tr := range c.pool.Tracks() {
		if tr.ConsecutiveMisses == 0 {
			_ = c.getOrInitScaleAnchor(tr)
		}
	}
}

// subsampleForMotion thins high-framerate (e.g. 60 FPS) measured observations to at most
// 1 sample per minStepNS while preserving the first and most recent measured points.
// This eliminates 1px integer quantization zigzag inflation in MotionScorer's path-ratio term.
func subsampleForMotion(src []TrackObservation, minStepNS int64, dst []TrackObservation) []TrackObservation {
	dst = dst[:0]
	if len(src) == 0 {
		return dst
	}
	if minStepNS <= 0 {
		return append(dst, src...)
	}
	var lastKeptTS int64
	lastMeasuredIdx := -1
	for i := range src {
		o := src[i]
		if !o.Measured {
			continue
		}
		lastMeasuredIdx = i
		if len(dst) == 0 || o.TimestampNS-lastKeptTS >= minStepNS {
			dst = append(dst, o)
			lastKeptTS = o.TimestampNS
		}
	}
	if lastMeasuredIdx >= 0 && (len(dst) == 0 || dst[len(dst)-1].TimestampNS != src[lastMeasuredIdx].TimestampNS) {
		dst = append(dst, src[lastMeasuredIdx])
	}
	return dst
}

// probeTopClippedLifterPlate scans for a high-contrast circular barbell plate whose top rim is
// partially clipped by the top ActiveROI border while a locked lifter stands upright before lifting.
func (c *Coordinator) probeTopClippedLifterPlate(frame *model.Frame, roi ActiveROI, lifterDec LifterDecision) (RawCandidate, bool) {
	if frame == nil || !roi.Valid || lifterDec.LockedTrack == nil {
		return RawCandidate{}, false
	}
	ext := c.extractor
	luma := ext.luma
	stride := ext.lumaStride
	rgb := frame.Data
	isRGB24 := frame.Format == model.PixelFormatRGB24 && frameStride(frame) == stride*3
	if len(luma) < ext.width*ext.height {
		return RawCandidate{}, false
	}

	minX := maxInt(roi.X0+4, 4)
	maxX := minInt(roi.X1-5, ext.width-5)
	minY := maxInt(roi.Y0+4, 4)
	maxY := minInt(roi.Y1-5, ext.height-5)

	tr := lifterDec.LockedTrack
	expR := clampFloat(0.5*lifterDec.lockedAnchor.expectedPlateDiamPx, 28.0, 50.0)
	rMin := int(math.Max(float64(c.cfg.MinRadiusPx), math.Round(0.80*expR)))
	rMax := int(math.Min(float64(c.cfg.MaxRadiusPx), math.Round(1.22*expR)))
	if rMin > rMax {
		return RawCandidate{}, false
	}

	xHalf := math.Max(0.55*tr.Box.Width(), 40.0)
	x0 := maxInt(int(math.Round(tr.TorsoCX-xHalf)), roi.X0+rMin)
	x1 := minInt(int(math.Round(tr.TorsoCX+xHalf)), roi.X1-rMin)
	y0 := roi.Y0 + 14
	y1 := minInt(roi.Y0+rMax+6, roi.Y1-rMax)
	if x0 >= x1 || y0 >= y1 {
		return RawCandidate{}, false
	}

	const axisRatio = 0.94
	tab := ext.buildNormalTable(axisRatio)
	const inv190 = 1.0 / 190.0
	const inv160 = 1.0 / 160.0

	scoreArc := func(cx, cy, r float64, idxStep int, tight bool) (float64, [sectorCount]float64, bool) {
		var secSum [sectorCount]float64
		var secVis [sectorCount]int
		var sectors [sectorCount]float64
		rx := axisRatio * r
		totalPts := 0
		visPts := 0
		var total, posW, negW float64
		for i := 0; i < perimeterSamples; i += idxStep {
			totalPts++
			fx := cx + ext.cosTab[i]*rx
			fy := cy + ext.sinTab[i]*r
			x := int(fx + 0.5)
			y := int(fy + 0.5)
			// Only allow top-border clipping; reject side or bottom clipping.
			if x < minX || x > maxX || y > maxY {
				return 0, sectors, false
			}
			if y < minY {
				continue
			}
			visPts++
			sIdx := i / samplesPerSector
			secVis[sIdx]++
			ox3 := int(tab.ox3[i])
			oy3 := int(tab.oy3[i])
			offOut := (y+oy3)*stride + (x + ox3)
			offIn := (y-oy3)*stride + (x - ox3)
			d := int(luma[offOut]) - int(luma[offIn])
			var contrast float64
			if isRGB24 {
				pOut := offOut * 3
				pIn := offIn * 3
				c3 := absInt(int(rgb[pOut])-int(rgb[pIn])) +
					absInt(int(rgb[pOut+1])-int(rgb[pIn+1])) +
					absInt(int(rgb[pOut+2])-int(rgb[pIn+2]))
				f3 := float64(c3) * inv190
				if f3 > 1.0 {
					f3 = 1.0
				}
				if tight {
					ox1 := int(tab.ox1[i])
					oy1 := int(tab.oy1[i])
					p1Out := ((y+oy1)*stride + (x + ox1)) * 3
					p1In := ((y-oy1)*stride + (x - ox1)) * 3
					c1 := absInt(int(rgb[p1Out])-int(rgb[p1In])) +
						absInt(int(rgb[p1Out+1])-int(rgb[p1In+1])) +
						absInt(int(rgb[p1Out+2])-int(rgb[p1In+2]))
					f1 := float64(c1) * inv160
					if f1 > 1.0 {
						f1 = 1.0
					}
					contrast = 0.35*f1 + 0.65*f3
				} else {
					contrast = f3
				}
			} else {
				contrast = math.Min(1.0, float64(absInt(d)*3)*inv190)
			}
			pt := contrast
			if d <= 0 {
				pt = contrast * 0.88
			}
			total += pt
			secSum[sIdx] += pt
			if d > 4 {
				posW += pt
			} else if d < -4 {
				negW += pt
			}
		}
		// Require genuine partial top clip (not fully inside ROI) and at least 58% visible perimeter.
		if visPts == totalPts || float64(visPts) < 0.58*float64(totalPts) {
			return 0, sectors, false
		}
		visSectors := 0
		activeSectors := 0
		for s := 0; s < sectorCount; s++ {
			if secVis[s] > 0 {
				visSectors++
				avg := secSum[s] / float64(secVis[s])
				sectors[s] = avg
				if avg >= 0.22 {
					activeSectors++
				}
			}
		}
		if visSectors < 5 || activeSectors < visSectors-1 {
			return 0, sectors, false
		}
		mean := total / float64(visPts)
		polSum := posW + negW
		if polSum > 1e-6 {
			coh := math.Abs(posW-negW) / polSum
			mean *= 0.68 + 0.32*coh
		}
		// Mild 0.94 discount so full interior plates always rank ahead of border-clipped arcs.
		return mean * 0.94, sectors, true
	}

	bestScore := -1.0
	var bestX, bestY, bestR float64
	for r := rMin; r <= rMax; r += 3 {
		fr := float64(r)
		for cy := y0; cy <= y1; cy += 4 {
			if float64(cy)-fr >= float64(minY) {
				continue
			}
			for cx := x0; cx <= x1; cx += 4 {
				sc, _, ok := scoreArc(float64(cx), float64(cy), fr, 2, false)
				if ok && sc > bestScore {
					bestScore = sc
					bestX = float64(cx)
					bestY = float64(cy)
					bestR = fr
				}
			}
		}
	}
	if bestScore < 0.28 {
		return RawCandidate{}, false
	}

	// 1px fine refinement around coarse peak.
	fineScore := -1.0
	var fineSectors [sectorCount]float64
	var fineX, fineY, fineR float64
	for dr := -2; dr <= 2; dr++ {
		nr := clampFloat(bestR+float64(dr), float64(rMin), float64(rMax))
		for dy := -3; dy <= 3; dy++ {
			ny := bestY + float64(dy)
			if ny-nr >= float64(minY) {
				continue
			}
			for dx := -3; dx <= 3; dx++ {
				nx := bestX + float64(dx)
				sc, secs, ok := scoreArc(nx, ny, nr, 1, true)
				if ok && sc > fineScore {
					fineScore = sc
					fineSectors = secs
					fineX = nx
					fineY = ny
					fineR = nr
				}
			}
		}
	}
	if fineScore < 0.33 {
		return RawCandidate{}, false
	}

	cand := RawCandidate{
		CX:            fineX,
		CY:            fineY,
		MajorRadiusPx: fineR,
		AxisRatio:     axisRatio,
		EdgeScore:     fineScore,
	}
	ext.populateCandidateDetails(frame, &cand)
	// Restore visible-arc edge score and visible-sector support for top-clipped plate,
	// filling clipped top sectors with the visible-sector mean so StructureScorer evaluates
	// only the observed rim geometry without fabricating strength.
	visSum := 0.0
	visCnt := 0
	for s := 0; s < sectorCount; s++ {
		if fineSectors[s] > 0 {
			visSum += fineSectors[s]
			visCnt++
		}
	}
	visMean := 0.0
	if visCnt > 0 {
		visMean = visSum / float64(visCnt)
	}
	for s := 0; s < sectorCount; s++ {
		if fineSectors[s] > 0 {
			cand.SectorSupport[s] = fineSectors[s]
		} else {
			cand.SectorSupport[s] = visMean
		}
	}
	cand.EdgeScore = fineScore
	cand.Box.Confidence = fineScore
	// Require visible hub contrast or high edge sharpness so smooth round heads/lamps are rejected.
	if cand.HubScore < 0.08 && fineScore < 0.46 {
		return RawCandidate{}, false
	}
	cand.ForegroundMotion = 0.5
	return cand, true
}
