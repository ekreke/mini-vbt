package markerless

import (
	"fmt"
	"math"

	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

// LifterSelectionState represents the multi-person lifter selection lifecycle state.
type LifterSelectionState int

const (
	// LifterStateSearching indicates no lifter is locked yet and no ambiguity blocks selection.
	LifterStateSearching LifterSelectionState = iota
	// LifterStateAmbiguous indicates competing lifters are too close to center or occluded/overlapping,
	// instructing the caller to hold commits without switching lifters.
	LifterStateAmbiguous
	// LifterStateLocked indicates a primary lifter has been confirmed and is actively tracked.
	LifterStateLocked
	// LifterStateDeparted indicates the locked lifter left the frame past LifterAbsentTimeoutNS;
	// rep counting must pause without switching to a bystander until ResetForNewSet is called.
	LifterStateDeparted
)

// String returns the canonical lowercase name of the LifterSelectionState.
func (s LifterSelectionState) String() string {
	switch s {
	case LifterStateSearching:
		return "searching"
	case LifterStateAmbiguous:
		return "ambiguous"
	case LifterStateLocked:
		return "locked"
	case LifterStateDeparted:
		return "departed"
	default:
		return fmt.Sprintf("unknown(%d)", int(s))
	}
}

const (
	maxTrackedPeople    = 32
	maxBystanderAnchors = 16
	lockedSnapshotSlots = 16

	kpMinConfidence = 0.20

	defaultFrameWidth  = 640.0
	defaultFrameHeight = 480.0

	liftingEnterThreshold = 0.45
	liftingStayThreshold  = 0.35

	defaultMaxTrackRetentionNS = int64(2_000_000_000) // 2s for non-locked tracks
)

// LifterTrack maintains cross-frame kinematics, pose keypoints, torso scale,
// lifting evidence, and ROI-centering metrics for one candidate lifter.
type LifterTrack struct {
	TrackID           int                `json:"track_id"`
	SourcePersonID    int                `json:"source_person_id,omitempty"`
	TorsoCX           float64            `json:"torso_cx"`
	TorsoCY           float64            `json:"torso_cy"`
	VelX              float64            `json:"vel_x"`
	VelY              float64            `json:"vel_y"`
	Box               model.DetectionBox `json:"box"`
	LeftShoulder      model.Keypoint     `json:"left_shoulder,omitempty"`
	RightShoulder     model.Keypoint     `json:"right_shoulder,omitempty"`
	LeftWrist         model.Keypoint     `json:"left_wrist,omitempty"`
	RightWrist        model.Keypoint     `json:"right_wrist,omitempty"`
	LeftHip           model.Keypoint     `json:"left_hip,omitempty"`
	RightHip          model.Keypoint     `json:"right_hip,omitempty"`
	ShoulderWidth     float64            `json:"shoulder_width"`
	TorsoHeight       float64            `json:"torso_height"`
	LiftingEvidence   float64            `json:"lifting_evidence"`
	IsLifting         bool               `json:"is_lifting"`
	FirstSeenNS       int64              `json:"first_seen_ns"`
	LastSeenNS        int64              `json:"last_seen_ns"`
	CenterDistNorm    float64            `json:"center_dist_norm"`
	CenterHoldSinceNS int64              `json:"center_hold_since_ns"`

	// Internal state preserved across frames without heap allocations.
	hasCenterHold  bool
	observed       bool
	missedFrames   int
	anchor         plateAnchor
	lastPlateCount int
}

// plateAnchor captures the geometric barbell-plane and perspective scale reference
// of one person for near-side plate association and cross-lifter rejection.
type plateAnchor struct {
	trackID             int
	torsoCX             float64
	torsoCY             float64
	barY                float64
	barBandY            float64
	reachX              float64
	gripMinX            float64
	gripMaxX            float64
	expectedPlateDiamPx float64
	isLifting           bool
	valid               bool
}

// LifterDecision summarizes the per-frame lifter selection result and provides
// near-side plate association scoring for the locked lifter.
type LifterDecision struct {
	State          LifterSelectionState `json:"state"`
	LockedLifterID int                  `json:"locked_lifter_id"`
	LockedTrack    *LifterTrack         `json:"locked_track,omitempty"`
	NearPlateROI   ActiveROI            `json:"near_plate_roi"`

	// Inline value-copied anchors keep PlateAssociationScore allocation-free and race-safe.
	lockedAnchor   plateAnchor
	bystanders     [maxBystanderAnchors]plateAnchor
	bystanderCount int
}

// PlateAssociationScore evaluates whether a barbell plate candidate belongs to the
// locked lifter rather than a bystander or background structure.
func (d LifterDecision) PlateAssociationScore(cand RawCandidate) (score float64, allowed bool) {
	if d.State != LifterStateLocked || d.LockedLifterID == 0 || !d.lockedAnchor.valid {
		return 0, false
	}
	if !isFinite(cand.CX) || !isFinite(cand.CY) || !isFinite(cand.MajorRadiusPx) || cand.MajorRadiusPx <= 0 {
		return 0, false
	}

	// Enforce the locked lifter's near-side reachable plate ROI.
	if d.NearPlateROI.Valid && !d.NearPlateROI.Contains(cand.CX, cand.CY) {
		return 0, false
	}

	dyLocked, dxLocked, scaleErrLocked, costLocked := plateAnchorMetrics(cand, d.lockedAnchor)

	// Hard geometric and perspective bounds relative to the locked lifter.
	// Allow slightly higher upward vertical headroom directly on the locked lifter's torso
	// column for high-bar standing / overhead press or partially clipped upper-body boxes.
	maxDY := 1.25
	if cand.CY < d.lockedAnchor.barY && dxLocked <= 0.45 {
		maxDY = 1.75
	}
	if dyLocked > maxDY || dxLocked > 1.30 {
		return 0, false
	}
	if d.lockedAnchor.expectedPlateDiamPx > 0 {
		candDiam := 2.0 * cand.MajorRadiusPx
		ratio := candDiam / d.lockedAnchor.expectedPlateDiamPx
		if ratio > 2.35 || ratio < 0.25 {
			return 0, false
		}
	}

	// Multi-person cross-lifter rejection: filter out plates that clearly belong to a bystander.
	for i := 0; i < d.bystanderCount; i++ {
		other := d.bystanders[i]
		if !other.valid {
			continue
		}
		dyOther, dxOther, scaleErrOther, costOther := plateAnchorMetrics(cand, other)

		// Bystander must plausibly reach this plate to claim ownership.
		if dyOther > 1.20 || dxOther > 1.30 {
			continue
		}
		// A distant non-lifting bystander walking nearby must not steal a plate sitting directly
		// on the locked lifter's torso column just because a larger foreground box inflates reachX.
		if !other.isLifting && dxLocked <= 0.35 &&
			math.Abs(cand.CX-d.lockedAnchor.torsoCX) < 0.5*math.Abs(cand.CX-other.torsoCX) {
			continue
		}

		// Strong ownership claim: candidate is substantially closer to the bystander's
		// barbell plane, horizontal extension, and/or depth scale than to the locked lifter.
		if costOther < costLocked*0.65 {
			return 0, false
		}
		if costOther < costLocked*0.85 && (dyLocked > 0.45 || dxLocked > 0.55 || scaleErrLocked > 0.25) {
			return 0, false
		}
		// Explicitly reject foreground/bystander plates whose perspective size matches the bystander
		// while deviating significantly from the locked lifter's barbell height or scale.
		if other.isLifting && scaleErrLocked > 0.30 && scaleErrOther < 0.15 && costOther < costLocked {
			return 0, false
		}
	}

	// Convert anchor cost into a smooth association score in (0, 1].
	baseScore := math.Exp(-1.35 * costLocked)
	if cand.EdgeScore > 0 {
		edgeBonus := clamp01(cand.EdgeScore)
		baseScore = 0.85*baseScore + 0.15*edgeBonus
	}
	score = clamp01(baseScore)
	if score <= 0 {
		return 0, false
	}
	return score, true
}

// personObservation holds normalized per-frame geometry extracted from one PersonCandidate.
type personObservation struct {
	sourceID      int
	box           model.DetectionBox
	torsoBox      rect2D
	torsoCX       float64
	torsoCY       float64
	shoulderWidth float64
	torsoHeight   float64
	leftShoulder  model.Keypoint
	rightShoulder model.Keypoint
	leftWrist     model.Keypoint
	rightWrist    model.Keypoint
	leftHip       model.Keypoint
	rightHip      model.Keypoint
	anchor        plateAnchor
	postureScore  float64
	hasWrists     bool
	valid         bool
}

type rect2D struct {
	x1, y1, x2, y2 float64
}

type assocPair struct {
	trackIdx int
	obsIdx   int
	cost     float64
}

// LifterSelector maintains cross-frame multi-person identities, performs ROI-centered
// set-start lifter selection with ambiguity protection, preserves set-level identity lock,
// detects lifter departure, and scores near-side barbell plate associations.
type LifterSelector struct {
	cfg Config

	state          LifterSelectionState
	lockedLifterID int
	departed       bool
	nextTrackID    int

	hasLastTimestamp bool
	lastTimestampNS  int64

	tracks []LifterTrack

	// Pre-allocated per-frame working buffers to avoid steady-state heap allocations.
	obsBuf            []personObservation
	pairBuf           []assocPair
	matchedTrackBuf   []bool
	matchedObsBuf     []bool
	contestedTrackBuf []bool
	liftingIdxBuf     []int

	// Fixed snapshot ring avoids heap-allocating LockedTrack while keeping recent snapshots intact.
	snapshotRing [lockedSnapshotSlots]LifterTrack
	snapshotPos  int

	lastDecision LifterDecision
}

// NewLifterSelector creates a LifterSelector with pre-allocated working buffers.
func NewLifterSelector(cfg Config) *LifterSelector {
	def := DefaultConfig()
	if cfg.LifterAbsentTimeoutNS <= 0 {
		cfg.LifterAbsentTimeoutNS = def.LifterAbsentTimeoutNS
	}
	if cfg.CenterSelectWindowNS < 0 {
		cfg.CenterSelectWindowNS = def.CenterSelectWindowNS
	}
	if math.IsNaN(cfg.CenterAmbiguityMargin) || math.IsInf(cfg.CenterAmbiguityMargin, 0) || cfg.CenterAmbiguityMargin < 0 {
		cfg.CenterAmbiguityMargin = def.CenterAmbiguityMargin
	}
	if math.IsNaN(cfg.PlateDiameterM) || math.IsInf(cfg.PlateDiameterM, 0) || cfg.PlateDiameterM <= 0 {
		cfg.PlateDiameterM = def.PlateDiameterM
	}

	return &LifterSelector{
		cfg:               cfg,
		state:             LifterStateSearching,
		nextTrackID:       1,
		tracks:            make([]LifterTrack, 0, maxTrackedPeople),
		obsBuf:            make([]personObservation, 0, maxTrackedPeople),
		pairBuf:           make([]assocPair, 0, maxTrackedPeople*4),
		matchedTrackBuf:   make([]bool, 0, maxTrackedPeople),
		matchedObsBuf:     make([]bool, 0, maxTrackedPeople),
		contestedTrackBuf: make([]bool, 0, maxTrackedPeople),
		liftingIdxBuf:     make([]int, 0, maxTrackedPeople),
	}
}

// ResetForNewSet clears the locked lifter and all person tracks so the next set
// can select a fresh primary lifter from scratch.
func (s *LifterSelector) ResetForNewSet() {
	s.state = LifterStateSearching
	s.lockedLifterID = 0
	s.departed = false
	s.hasLastTimestamp = false
	s.lastTimestampNS = 0
	s.tracks = s.tracks[:0]
	s.lastDecision = LifterDecision{State: LifterStateSearching}
}

// AssociatePlate evaluates a barbell plate candidate against the latest lifter decision.
func (s *LifterSelector) AssociatePlate(cand RawCandidate) (score float64, allowed bool) {
	return s.lastDecision.PlateAssociationScore(cand)
}

// Update ingests per-frame person detections, raw plate candidates, and the active
// (de-letterboxed) image ROI, updating tracks and returning the current LifterDecision.
func (s *LifterSelector) Update(people []PersonCandidate, plateCands []RawCandidate, roi ActiveROI, timestampNS int64) LifterDecision {
	normROI := normalizeActiveROI(roi)
	dtSec := 0.0
	if s.hasLastTimestamp && timestampNS > s.lastTimestampNS {
		dtSec = float64(timestampNS-s.lastTimestampNS) / 1e9
	}
	s.hasLastTimestamp = true
	if timestampNS > s.lastTimestampNS || len(s.tracks) == 0 {
		s.lastTimestampNS = timestampNS
	}

	// If the locked lifter already departed in this set, never auto-switch to a bystander.
	if s.departed {
		dec := LifterDecision{
			State:          LifterStateDeparted,
			LockedLifterID: s.lockedLifterID,
		}
		s.lastDecision = dec
		return dec
	}

	// 1. Extract normalized person observations into pre-allocated buffer.
	s.obsBuf = s.obsBuf[:0]
	plateScaleRatio := s.cfg.PlateDiameterM / model.DefaultPlateDiameterM
	for i := range people {
		if len(s.obsBuf) >= maxTrackedPeople {
			break
		}
		obs := s.extractObservation(people[i], plateScaleRatio)
		if obs.valid {
			s.obsBuf = append(s.obsBuf, obs)
		}
	}

	// 2. Associate current observations with existing person tracks by torso distance + scale similarity.
	s.associateTracks(timestampNS, dtSec, normROI)

	// 3. Evaluate per-track lifting evidence using posture, nearby plate candidates, and vertical motion.
	s.updateLiftingEvidence(plateCands)

	// 4. Prune stale non-locked tracks to keep memory bounded.
	s.pruneStaleTracks(timestampNS)

	// 5. Run selection / lock / occlusion / departure state machine.
	var dec LifterDecision
	if s.lockedLifterID == 0 {
		dec = s.updateSearchingState(normROI, timestampNS)
	} else {
		dec = s.updateLockedState(normROI, timestampNS)
	}

	s.state = dec.State
	s.lastDecision = dec
	return dec
}

// extractObservation normalizes keypoints, torso center/scale, and barbell anchor geometry
// for a single PersonCandidate.
func (s *LifterSelector) extractObservation(p PersonCandidate, plateScaleRatio float64) personObservation {
	var obs personObservation
	obs.sourceID = p.ID
	obs.box = p.Box

	ls := resolveKeypoint(p.LeftShoulder, p.Pose, vision.KPLeftShoulder)
	rs := resolveKeypoint(p.RightShoulder, p.Pose, vision.KPRightShoulder)
	lw := resolveKeypoint(p.LeftWrist, p.Pose, vision.KPLeftWrist)
	rw := resolveKeypoint(p.RightWrist, p.Pose, vision.KPRightWrist)
	lh := resolveKeypoint(model.Keypoint{}, p.Pose, vision.KPLeftHip)
	rh := resolveKeypoint(model.Keypoint{}, p.Pose, vision.KPRightHip)

	obs.leftShoulder = ls
	obs.rightShoulder = rs
	obs.leftWrist = lw
	obs.rightWrist = rw
	obs.leftHip = lh
	obs.rightHip = rh

	hasLS := isValidKeypoint(ls)
	hasRS := isValidKeypoint(rs)
	hasLW := isValidKeypoint(lw)
	hasRW := isValidKeypoint(rw)
	hasLH := isValidKeypoint(lh)
	hasRH := isValidKeypoint(rh)

	boxValid := isValidBox(p.Box)
	if !boxValid && !hasLS && !hasRS && !hasLH && !hasRH && !hasLW && !hasRW {
		return obs
	}

	// Synthesize a fallback bounding box if only keypoints were supplied.
	if !boxValid {
		obs.box = synthesizeBoxFromKeypoints(ls, rs, lw, rw, lh, rh)
		boxValid = isValidBox(obs.box)
		if !boxValid {
			return obs
		}
	}

	boxW := obs.box.Width()
	boxH := obs.box.Height()

	// Shoulder midpoint and width.
	hasShoulderMid := hasLS || hasRS
	var shoulderMidX, shoulderMidY, rawShoulderW float64
	if hasLS && hasRS {
		shoulderMidX = 0.5 * (ls.X + rs.X)
		shoulderMidY = 0.5 * (ls.Y + rs.Y)
		rawShoulderW = math.Hypot(ls.X-rs.X, ls.Y-rs.Y)
	} else if hasLS {
		shoulderMidX = ls.X
		shoulderMidY = ls.Y
		rawShoulderW = 0.45 * boxW
	} else if hasRS {
		shoulderMidX = rs.X
		shoulderMidY = rs.Y
		rawShoulderW = 0.45 * boxW
	} else {
		shoulderMidX = 0.5 * (obs.box.X1 + obs.box.X2)
		shoulderMidY = obs.box.Y1 + 0.25*boxH
		rawShoulderW = 0.45 * boxW
	}

	// Hip midpoint.
	hasHipMid := hasLH || hasRH
	var hipMidX, hipMidY float64
	if hasLH && hasRH {
		hipMidX = 0.5 * (lh.X + rh.X)
		hipMidY = 0.5 * (lh.Y + rh.Y)
	} else if hasLH {
		hipMidX = lh.X
		hipMidY = lh.Y
	} else if hasRH {
		hipMidX = rh.X
		hipMidY = rh.Y
	} else {
		hipMidX = shoulderMidX
		hipMidY = obs.box.Y1 + 0.58*boxH
	}

	// Torso center and scale.
	isSupine := boxW >= 0.85*boxH && hasShoulderMid && hasHipMid &&
		math.Abs(hipMidX-shoulderMidX) >= 0.80*math.Abs(hipMidY-shoulderMidY)
	if hasShoulderMid && hasHipMid {
		obs.torsoCX = 0.5 * (shoulderMidX + hipMidX)
		obs.torsoCY = 0.5 * (shoulderMidY + hipMidY)
		obs.torsoHeight = math.Hypot(hipMidX-shoulderMidX, hipMidY-shoulderMidY)
	} else if hasShoulderMid {
		obs.torsoCX = shoulderMidX
		obs.torsoCY = 0.5 * (shoulderMidY + (obs.box.Y1 + 0.55*boxH))
		obs.torsoHeight = 0.35 * boxH
	} else {
		obs.torsoCX = 0.5 * (obs.box.X1 + obs.box.X2)
		obs.torsoCY = obs.box.Y1 + 0.42*boxH
		obs.torsoHeight = 0.35 * boxH
	}

	obs.shoulderWidth = math.Max(rawShoulderW, 0.25*boxW)
	obs.torsoHeight = math.Max(obs.torsoHeight, 0.22*boxH)
	if isSupine {
		obs.torsoHeight = math.Max(obs.torsoHeight, 0.26*boxW)
	}
	if obs.shoulderWidth < 12 {
		obs.shoulderWidth = 12
	}
	if obs.torsoHeight < 16 {
		obs.torsoHeight = 16
	}

	obs.torsoBox = buildTorsoRect(obs.torsoCX, obs.torsoCY, obs.shoulderWidth, obs.torsoHeight, obs.box)

	// Estimate barbell height plane, vertical span, grip span, and posture score from wrists and shoulders.
	obs.hasWrists = hasLW || hasRW
	var barY float64
	var extraBarHalfSpan float64
	gripMinX := obs.torsoCX - 0.5*obs.shoulderWidth
	gripMaxX := obs.torsoCX + 0.5*obs.shoulderWidth

	if hasLS && hasRS {
		gripMinX = math.Min(ls.X, rs.X)
		gripMaxX = math.Max(ls.X, rs.X)
	}

	if hasLW && hasRW {
		wristMidY := 0.5 * (lw.Y + rw.Y)
		wristYDiff := math.Abs(lw.Y - rw.Y)
		gripMinX = math.Min(gripMinX, math.Min(lw.X, rw.X))
		gripMaxX = math.Max(gripMaxX, math.Max(lw.X, rw.X))

		// Determine bar Y from wrist/shoulder relationship. When wrists sit far below
		// shoulders (either deadlift/clean OR side-profile squat where the plate occludes
		// the hands and pose keypoints drop toward the hip), span both shoulders and wrists
		// so shoulder-mounted plates are never falsely rejected by wrist-keypoint jitter.
		if isSupine && hasShoulderMid {
			// Supine bench press: barbell travels vertically above chest/shoulders.
			barY = math.Min(shoulderMidY, wristMidY) - 0.15*obs.torsoHeight
			extraBarHalfSpan = math.Max(0.85*obs.torsoHeight, math.Abs(wristMidY-shoulderMidY)+0.45*obs.torsoHeight)
		} else if hasShoulderMid {
			span := math.Abs(wristMidY - shoulderMidY)
			if span <= 0.65*obs.torsoHeight {
				barY = 0.65*wristMidY + 0.35*shoulderMidY
			} else if wristMidY > shoulderMidY && span <= 1.35*obs.torsoHeight {
				barY = 0.5 * (wristMidY + shoulderMidY)
				extraBarHalfSpan = 0.5 * span
			} else {
				barY = wristMidY
			}
			// Extend lower reach toward ankle/shin level for low-hang/deadlift setups
			// so rapid floor-return frames do not clip out of the vertical plate band.
			if wristMidY > shoulderMidY+0.40*obs.torsoHeight && boxH > 0 {
				floorReach := (obs.box.Y2 - 0.08*boxH) - barY
				if floorReach > extraBarHalfSpan {
					extraBarHalfSpan = math.Min(floorReach, 1.80*obs.torsoHeight)
				}
			}
		} else {
			barY = wristMidY
		}

		// Score barbell-holding posture: symmetric wrists near/above shoulders (squat/press/bench)
		// or symmetric wrists aligned at hip/lower pull height (deadlift/clean).
		symScore := clamp01(1.0 - wristYDiff/(0.55*obs.torsoHeight))
		relY := (wristMidY - shoulderMidY) / obs.torsoHeight
		var heightScore float64
		switch {
		case relY <= 0.40:
			// Wrists near shoulder/chest or overhead (squat, front squat, press, bench).
			heightScore = 1.0
		case relY <= 0.70:
			// Mid-torso / high-hang transition.
			heightScore = 0.65
		case relY <= 1.25:
			// Low wrists: could be deadlift grip OR relaxed standing arms; keep moderate
			// so plate proximity resolves whether the person is actually holding a barbell.
			heightScore = 0.28
		default:
			heightScore = 0.15
		}
		obs.postureScore = clamp01(symScore * heightScore)
	} else if hasLW || hasRW {
		w := lw
		if !hasLW {
			w = rw
		}
		gripMinX = math.Min(gripMinX, w.X)
		gripMaxX = math.Max(gripMaxX, w.X)
		if hasShoulderMid {
			span := math.Abs(w.Y - shoulderMidY)
			if span <= 0.65*obs.torsoHeight {
				barY = 0.60*w.Y + 0.40*shoulderMidY
			} else if w.Y > shoulderMidY && span <= 1.35*obs.torsoHeight {
				barY = 0.5 * (w.Y + shoulderMidY)
				extraBarHalfSpan = 0.5 * span
			} else {
				barY = w.Y
			}
		} else {
			barY = w.Y
		}
		relY := (w.Y - shoulderMidY) / obs.torsoHeight
		if relY <= 0.40 {
			obs.postureScore = 0.75
		} else if relY <= 0.70 {
			obs.postureScore = 0.45
		} else {
			obs.postureScore = 0.18
		}
	} else if hasShoulderMid {
		barY = shoulderMidY
		obs.postureScore = 0.20
	} else {
		barY = obs.box.Y1 + 0.32*boxH
		obs.postureScore = 0.15
	}

	// Build perspective-aware barbell plate anchor.
	expectedDiam := math.Max(obs.torsoHeight*0.865, obs.shoulderWidth*0.95)
	if boxH > 0 {
		expectedDiam = math.Max(expectedDiam, 0.25*boxH)
	}
	expectedDiam *= plateScaleRatio

	barBandY := math.Max(0.70*obs.torsoHeight, 0.90*obs.shoulderWidth)
	if extraBarHalfSpan > 0 {
		barBandY = math.Max(barBandY, extraBarHalfSpan+0.55*obs.torsoHeight)
	}
	if !obs.hasWrists && !hasShoulderMid {
		barBandY = math.Max(barBandY, 0.38*boxH)
	}
	if barBandY < 36 {
		barBandY = 36
	}

	reachX := math.Max(2.6*obs.shoulderWidth, 1.45*boxW)
	reachX = math.Max(reachX, 0.5*(gripMaxX-gripMinX)+1.5*obs.shoulderWidth)
	if reachX < 64 {
		reachX = 64
	}

	obs.anchor = plateAnchor{
		torsoCX:             obs.torsoCX,
		torsoCY:             obs.torsoCY,
		barY:                barY,
		barBandY:            barBandY,
		reachX:              reachX,
		gripMinX:            gripMinX,
		gripMaxX:            gripMaxX,
		expectedPlateDiamPx: expectedDiam,
		valid:               true,
	}
	obs.valid = true
	return obs
}

// associateTracks matches current frame observations to active LifterTracks using
// torso center proximity and torso/box scale similarity, then updates track state.
func (s *LifterSelector) associateTracks(timestampNS int64, dtSec float64, roi ActiveROI) {
	numTracks := len(s.tracks)
	numObs := len(s.obsBuf)

	s.matchedTrackBuf = resizeBoolSlice(s.matchedTrackBuf, numTracks)
	s.matchedObsBuf = resizeBoolSlice(s.matchedObsBuf, numObs)
	s.contestedTrackBuf = resizeBoolSlice(s.contestedTrackBuf, numTracks)
	s.pairBuf = s.pairBuf[:0]

	for ti := 0; ti < numTracks; ti++ {
		tr := &s.tracks[ti]
		tr.observed = false

		// Compute damped velocity prediction for short gaps.
		gapSec := 0.0
		if timestampNS > tr.LastSeenNS {
			gapSec = float64(timestampNS-tr.LastSeenNS) / 1e9
		}
		predDT := math.Min(gapSec, 0.20)
		damp := 1.0 / (1.0 + 0.5*float64(tr.missedFrames))
		predX := tr.TorsoCX + tr.VelX*predDT*damp
		predY := tr.TorsoCY + tr.VelY*predDT*damp

		maxNormDist := 1.65 + math.Min(0.65, 0.15*float64(tr.missedFrames))

		for oi := 0; oi < numObs; oi++ {
			obs := &s.obsBuf[oi]

			distPred := math.Hypot(obs.torsoCX-predX, obs.torsoCY-predY)
			distStatic := math.Hypot(obs.torsoCX-tr.TorsoCX, obs.torsoCY-tr.TorsoCY)
			dist := math.Min(distPred, distStatic)

			refScale := math.Max(math.Max(tr.TorsoHeight, tr.ShoulderWidth), math.Max(obs.torsoHeight, obs.shoulderWidth))
			if refScale < 32 {
				refScale = 32
			}
			normDist := dist / refScale
			if normDist > maxNormDist || dist > math.Max(180.0, 2.4*refScale) {
				continue
			}

			// Scale similarity protects a smaller/farther locked lifter from being hijacked
			// by a much larger/closer bystander passing through the same region.
			scaleSim := computeScaleSimilarity(tr, obs)
			if scaleSim < 0.52 {
				continue
			}
			scaleCost := 1.0 - scaleSim

			cost := 0.68*normDist + 0.32*(scaleCost*2.5)
			// Penalize stale unobserved tracks so a continuously tracked bystander walking
			// into a departed lifter's vacated spot keeps its own track ID instead of being
			// hijacked by the absent lifter's ghost track.
			if tr.missedFrames > 0 {
				cost += math.Min(0.65, 0.15*float64(tr.missedFrames))
			}
			if obs.sourceID > 0 && obs.sourceID == tr.SourcePersonID {
				cost = math.Max(0, cost-0.02)
			}

			s.pairBuf = append(s.pairBuf, assocPair{
				trackIdx: ti,
				obsIdx:   oi,
				cost:     cost,
			})
		}
	}

	// Insertion sort pairs by ascending cost (fast and allocation-free for small N).
	for i := 1; i < len(s.pairBuf); i++ {
		key := s.pairBuf[i]
		j := i - 1
		for j >= 0 && s.pairBuf[j].cost > key.cost {
			s.pairBuf[j+1] = s.pairBuf[j]
			j--
		}
		s.pairBuf[j+1] = key
	}

	// Greedy minimum-cost bipartite matching.
	for i := range s.pairBuf {
		p := s.pairBuf[i]
		if s.matchedTrackBuf[p.trackIdx] || s.matchedObsBuf[p.obsIdx] {
			continue
		}
		s.matchedTrackBuf[p.trackIdx] = true
		s.matchedObsBuf[p.obsIdx] = true
		s.applyObservationToTrack(&s.tracks[p.trackIdx], &s.obsBuf[p.obsIdx], timestampNS, roi)
	}

	// Detect contested observations: if an unmatched track also closely matches an observation
	// already claimed by another track (e.g., two people merged into one box during crossing),
	// mark both tracks contested to trigger ambiguity protection.
	for i := range s.pairBuf {
		p := s.pairBuf[i]
		if !s.matchedTrackBuf[p.trackIdx] && s.matchedObsBuf[p.obsIdx] && p.cost < 0.85 {
			s.contestedTrackBuf[p.trackIdx] = true
			// Find which track claimed obsIdx and mark it contested too.
			for j := range s.pairBuf {
				q := s.pairBuf[j]
				if q.obsIdx == p.obsIdx && s.matchedTrackBuf[q.trackIdx] {
					s.contestedTrackBuf[q.trackIdx] = true
					break
				}
			}
		}
	}

	// Increment missed frame counter for unmatched tracks.
	for ti := 0; ti < numTracks; ti++ {
		if !s.matchedTrackBuf[ti] {
			s.tracks[ti].missedFrames++
		}
	}

	// Spawn new tracks for unmatched observations.
	for oi := 0; oi < numObs; oi++ {
		if s.matchedObsBuf[oi] {
			continue
		}
		s.spawnTrack(&s.obsBuf[oi], timestampNS, roi)
	}

	_ = dtSec
}

func (s *LifterSelector) applyObservationToTrack(tr *LifterTrack, obs *personObservation, timestampNS int64, roi ActiveROI) {
	if timestampNS > tr.LastSeenNS {
		dt := float64(timestampNS-tr.LastSeenNS) / 1e9
		if dt > 1e-4 && dt <= 1.0 {
			instVX := (obs.torsoCX - tr.TorsoCX) / dt
			instVY := (obs.torsoCY - tr.TorsoCY) / dt
			const velAlpha = 0.45
			tr.VelX = (1-velAlpha)*tr.VelX + velAlpha*instVX
			tr.VelY = (1-velAlpha)*tr.VelY + velAlpha*instVY
		}
	}

	tr.SourcePersonID = obs.sourceID
	tr.TorsoCX = obs.torsoCX
	tr.TorsoCY = obs.torsoCY
	tr.Box = obs.box
	if isValidKeypoint(obs.leftShoulder) {
		tr.LeftShoulder = obs.leftShoulder
	}
	if isValidKeypoint(obs.rightShoulder) {
		tr.RightShoulder = obs.rightShoulder
	}
	if isValidKeypoint(obs.leftWrist) {
		tr.LeftWrist = obs.leftWrist
	}
	if isValidKeypoint(obs.rightWrist) {
		tr.RightWrist = obs.rightWrist
	}
	if isValidKeypoint(obs.leftHip) {
		tr.LeftHip = obs.leftHip
	}
	if isValidKeypoint(obs.rightHip) {
		tr.RightHip = obs.rightHip
	}

	const scaleAlpha = 0.35
	if tr.ShoulderWidth <= 0 {
		tr.ShoulderWidth = obs.shoulderWidth
	} else {
		tr.ShoulderWidth = (1-scaleAlpha)*tr.ShoulderWidth + scaleAlpha*obs.shoulderWidth
	}
	if tr.TorsoHeight <= 0 {
		tr.TorsoHeight = obs.torsoHeight
	} else {
		tr.TorsoHeight = (1-scaleAlpha)*tr.TorsoHeight + scaleAlpha*obs.torsoHeight
	}

	tr.LastSeenNS = timestampNS
	tr.CenterDistNorm = computeCenterDistNorm(tr.TorsoCX, tr.TorsoCY, roi)
	tr.observed = true
	tr.missedFrames = 0
	tr.anchor = obs.anchor
	tr.anchor.trackID = tr.TrackID
	tr.anchor.isLifting = tr.IsLifting
}

func (s *LifterSelector) spawnTrack(obs *personObservation, timestampNS int64, roi ActiveROI) {
	// Require solid detector confidence (>= 0.45 when supplied) before spawning a brand-new
	// person track so low-confidence rack/shadow false positives cannot create phantom
	// bystanders that contest or occlude a locked lifter.
	if obs.box.Confidence > 0 && obs.box.Confidence < 0.45 {
		return
	}
	if len(s.tracks) >= maxTrackedPeople {
		// Evict the oldest unobserved non-locked track to maintain bounded memory.
		evictIdx := -1
		var oldestNS int64 = math.MaxInt64
		for i := range s.tracks {
			if s.tracks[i].TrackID == s.lockedLifterID {
				continue
			}
			if !s.tracks[i].observed && s.tracks[i].LastSeenNS < oldestNS {
				oldestNS = s.tracks[i].LastSeenNS
				evictIdx = i
			}
		}
		if evictIdx < 0 {
			return
		}
		s.tracks[evictIdx] = s.tracks[len(s.tracks)-1]
		s.tracks = s.tracks[:len(s.tracks)-1]
	}

	id := s.nextTrackID
	s.nextTrackID++

	anchor := obs.anchor
	anchor.trackID = id

	s.tracks = append(s.tracks, LifterTrack{
		TrackID:        id,
		SourcePersonID: obs.sourceID,
		TorsoCX:        obs.torsoCX,
		TorsoCY:        obs.torsoCY,
		Box:            obs.box,
		LeftShoulder:   obs.leftShoulder,
		RightShoulder:  obs.rightShoulder,
		LeftWrist:      obs.leftWrist,
		RightWrist:     obs.rightWrist,
		LeftHip:        obs.leftHip,
		RightHip:       obs.rightHip,
		ShoulderWidth:  obs.shoulderWidth,
		TorsoHeight:    obs.torsoHeight,
		FirstSeenNS:    timestampNS,
		LastSeenNS:     timestampNS,
		CenterDistNorm: computeCenterDistNorm(obs.torsoCX, obs.torsoCY, roi),
		observed:       true,
		anchor:         anchor,
	})
}

// updateLiftingEvidence computes per-track evidence of lifting / ready-to-lift state,
// separating active lifters from walking passersby and standing/chatting bystanders.
func (s *LifterSelector) updateLiftingEvidence(plateCands []RawCandidate) {
	for i := range s.tracks {
		tr := &s.tracks[i]
		if !tr.observed {
			continue
		}

		// Recompute posture score from current track keypoints.
		postureScore, hasWrists := evaluateTrackPosture(tr)

		// Find the strongest plate candidate supporting this track (preferring plates
		// that are closer to this track's barbell plane & depth scale than to others).
		// Require closer horizontal and scale alignment for stationary low-posture people
		// (e.g., seated background judges or standing spectators with hands at knees/sides)
		// so a nearby foreground barbell does not falsely promote them to IsLifting.
		stationaryLowPosture := postureScore < 0.35 && math.Abs(tr.VelY) < 15.0
		bestPlateSupport := 0.0
		for ci := range plateCands {
			cand := plateCands[ci]
			if !isFinite(cand.CX) || !isFinite(cand.CY) || !isFinite(cand.MajorRadiusPx) || cand.MajorRadiusPx <= 0 {
				continue
			}
			dy, dx, scaleErr, cost := plateAnchorMetrics(cand, tr.anchor)
			if dy > 1.20 || dx > 1.30 || scaleErr > 1.10 {
				continue
			}
			if stationaryLowPosture && (dx > 0.70 || scaleErr > 0.22) {
				continue
			}

			// Discount plates that clearly belong to another observed track.
			claimedByOther := false
			for j := range s.tracks {
				if j == i || !s.tracks[j].observed {
					continue
				}
				dyO, dxO, _, costO := plateAnchorMetrics(cand, s.tracks[j].anchor)
				if dyO <= 1.20 && dxO <= 1.30 && costO < cost*0.65 {
					claimedByOther = true
					break
				}
			}
			if claimedByOther {
				continue
			}

			sup := math.Exp(-1.25 * cost)
			if sup > bestPlateSupport {
				bestPlateSupport = sup
			}
		}

		// Motion evidence: vertical motion supports lifting; strong horizontal walking penalizes it.
		absVX := math.Abs(tr.VelX)
		absVY := math.Abs(tr.VelY)
		motionScore := 0.0
		walkPenalty := 0.0
		if absVX > 45.0 && absVX > 1.6*absVY {
			walkPenalty = clamp01((absVX-45.0)/90.0) * 0.50
		} else if absVY >= 15.0 && absVY >= 1.1*absVX {
			motionScore = clamp01(absVY / 80.0)
		} else if absVX < 30.0 && (bestPlateSupport >= 0.35 || postureScore >= 0.55) {
			// Stationary ready-to-lift stance (e.g., setup or top pause).
			motionScore = 0.25
		}

		var rawEvidence float64
		if hasWrists {
			rawEvidence = 0.50*bestPlateSupport + 0.35*postureScore + 0.15*motionScore
			if bestPlateSupport >= 0.45 && postureScore >= 0.45 {
				rawEvidence += 0.10
			}
			// Strong symmetric rack/bar-hold posture still counts even during a brief plate miss.
			if postureScore >= 0.78 && walkPenalty == 0 && rawEvidence < 0.50 {
				rawEvidence = 0.50
			}
		} else {
			rawEvidence = 0.75*bestPlateSupport + 0.25*motionScore
		}
		rawEvidence = clamp01(rawEvidence - walkPenalty)

		// Temporal smoothing: initialize directly on first frame, then apply asymmetric EMA.
		if tr.FirstSeenNS == tr.LastSeenNS {
			tr.LiftingEvidence = rawEvidence
		} else {
			alpha := 0.35
			if rawEvidence > tr.LiftingEvidence || walkPenalty > 0.15 {
				alpha = 0.55
			}
			tr.LiftingEvidence = clamp01((1-alpha)*tr.LiftingEvidence + alpha*rawEvidence)
		}

		if tr.IsLifting {
			tr.IsLifting = tr.LiftingEvidence >= liftingStayThreshold
		} else {
			tr.IsLifting = tr.LiftingEvidence >= liftingEnterThreshold
		}
		tr.anchor.isLifting = tr.IsLifting
		tr.lastPlateCount = len(plateCands)
	}
}

func (s *LifterSelector) pruneStaleTracks(timestampNS int64) {
	retentionNS := s.cfg.LifterAbsentTimeoutNS * 2
	if retentionNS < defaultMaxTrackRetentionNS {
		retentionNS = defaultMaxTrackRetentionNS
	}
	dst := 0
	for i := range s.tracks {
		tr := &s.tracks[i]
		if tr.TrackID == s.lockedLifterID || tr.observed || timestampNS-tr.LastSeenNS <= retentionNS {
			if dst != i {
				s.tracks[dst] = s.tracks[i]
			}
			dst++
		}
	}
	s.tracks = s.tracks[:dst]
}

// updateSearchingState selects the set's primary lifter from currently lifting tracks
// ordered by distance to ActiveROI center, enforcing ambiguity gating and hold window.
func (s *LifterSelector) updateSearchingState(roi ActiveROI, timestampNS int64) LifterDecision {
	s.liftingIdxBuf = s.liftingIdxBuf[:0]
	for i := range s.tracks {
		if s.tracks[i].observed && s.tracks[i].IsLifting {
			s.liftingIdxBuf = append(s.liftingIdxBuf, i)
		}
	}

	if len(s.liftingIdxBuf) == 0 {
		s.clearAllCenterHolds(-1)
		return LifterDecision{State: LifterStateSearching}
	}

	// Sort lifting tracks by CenterDistNorm ascending (ties broken by TrackID for determinism).
	for i := 1; i < len(s.liftingIdxBuf); i++ {
		key := s.liftingIdxBuf[i]
		j := i - 1
		for j >= 0 && trackCenterLess(&s.tracks[key], &s.tracks[s.liftingIdxBuf[j]]) {
			s.liftingIdxBuf[j+1] = s.liftingIdxBuf[j]
			j--
		}
		s.liftingIdxBuf[j+1] = key
	}

	leaderIdx := s.liftingIdxBuf[0]
	leader := &s.tracks[leaderIdx]

	// Ambiguity check 1: top two lifting candidates have similar distance to ActiveROI center.
	if len(s.liftingIdxBuf) >= 2 {
		runnerUp := &s.tracks[s.liftingIdxBuf[1]]
		if runnerUp.CenterDistNorm-leader.CenterDistNorm < s.cfg.CenterAmbiguityMargin {
			s.clearAllCenterHolds(-1)
			return LifterDecision{State: LifterStateAmbiguous}
		}
	}

	// Ambiguity check 2: leader is overlapping/occluded with any other active person or contested.
	if s.isTrackOccludedOrContested(leaderIdx) {
		s.clearAllCenterHolds(-1)
		return LifterDecision{State: LifterStateAmbiguous}
	}

	// Unique unambiguous leader: accumulate continuous center hold duration.
	s.clearAllCenterHolds(leaderIdx)
	if !leader.hasCenterHold {
		leader.hasCenterHold = true
		leader.CenterHoldSinceNS = timestampNS
	}

	holdElapsedNS := timestampNS - leader.CenterHoldSinceNS
	if holdElapsedNS >= s.cfg.CenterSelectWindowNS {
		s.lockedLifterID = leader.TrackID
		return s.buildLockedDecision(leaderIdx, roi)
	}

	return LifterDecision{State: LifterStateSearching}
}

// updateLockedState maintains the confirmed lifter identity throughout the set:
// never switches to a bystander crossing center, protects temporary occlusion with
// LifterStateAmbiguous, and transitions to LifterStateDeparted once absent past timeout.
func (s *LifterSelector) updateLockedState(roi ActiveROI, timestampNS int64) LifterDecision {
	lockedIdx := s.findTrackIndex(s.lockedLifterID)
	if lockedIdx < 0 {
		s.departed = true
		return LifterDecision{
			State:          LifterStateDeparted,
			LockedLifterID: s.lockedLifterID,
		}
	}

	locked := &s.tracks[lockedIdx]
	if !locked.observed {
		absentNS := timestampNS - locked.LastSeenNS
		if absentNS >= s.cfg.LifterAbsentTimeoutNS {
			s.departed = true
			return LifterDecision{
				State:          LifterStateDeparted,
				LockedLifterID: s.lockedLifterID,
			}
		}
		// Bridge isolated 1-2 frame (< 80ms) pose-detector dropouts (e.g., side-profile
		// squat bottom where the plate briefly masks the torso) when no bystander overlaps
		// the locked lifter, avoiding spurious mid-rep StateCorrecting resets.
		const poseFlickerGraceNS = int64(80_000_000)
		if absentNS < poseFlickerGraceNS && locked.missedFrames <= 2 && !s.isTrackOccludedOrContested(lockedIdx) {
			return s.buildLockedDecision(lockedIdx, roi)
		}
		return LifterDecision{
			State:          LifterStateAmbiguous,
			LockedLifterID: s.lockedLifterID,
		}
	}

	// Guard against brief occlusion/crossing where a bystander overlaps the locked lifter.
	if s.isTrackOccludedOrContested(lockedIdx) {
		return LifterDecision{
			State:          LifterStateAmbiguous,
			LockedLifterID: s.lockedLifterID,
		}
	}

	return s.buildLockedDecision(lockedIdx, roi)
}

func (s *LifterSelector) buildLockedDecision(lockedIdx int, roi ActiveROI) LifterDecision {
	locked := &s.tracks[lockedIdx]

	// Store immutable copy into fixed snapshot ring to avoid heap allocation.
	slot := s.snapshotPos % lockedSnapshotSlots
	s.snapshotPos++
	s.snapshotRing[slot] = *locked
	snapPtr := &s.snapshotRing[slot]

	nearROI := computeNearPlateROI(locked.anchor, roi)

	dec := LifterDecision{
		State:          LifterStateLocked,
		LockedLifterID: locked.TrackID,
		LockedTrack:    snapPtr,
		NearPlateROI:   nearROI,
		lockedAnchor:   locked.anchor,
	}

	for i := range s.tracks {
		if i == lockedIdx || !s.tracks[i].observed || !s.tracks[i].anchor.valid {
			continue
		}
		if dec.bystanderCount >= maxBystanderAnchors {
			break
		}
		dec.bystanders[dec.bystanderCount] = s.tracks[i].anchor
		dec.bystanderCount++
	}

	return dec
}

func (s *LifterSelector) isTrackOccludedOrContested(trackIdx int) bool {
	if trackIdx < len(s.contestedTrackBuf) && s.contestedTrackBuf[trackIdx] {
		return true
	}
	target := &s.tracks[trackIdx]
	targetTorso := buildTorsoRect(target.TorsoCX, target.TorsoCY, target.ShoulderWidth, target.TorsoHeight, target.Box)

	for i := range s.tracks {
		if i == trackIdx || !s.tracks[i].observed {
			continue
		}
		other := &s.tracks[i]
		// Ignore isolated low-confidence transient detector ghosts (<0.45 confidence, <150ms old)
		// so a 1-frame rack/shadow false detection next to a locked lifter does not falsely
		// trigger LifterStateAmbiguous during a lift.
		if target.TrackID == s.lockedLifterID &&
			other.Box.Confidence > 0 && other.Box.Confidence < 0.45 &&
			other.LastSeenNS-other.FirstSeenNS < 150_000_000 {
			continue
		}
		otherTorso := buildTorsoRect(other.TorsoCX, other.TorsoCY, other.ShoulderWidth, other.TorsoHeight, other.Box)
		if rectsSeverelyOverlap(targetTorso, otherTorso, 0.30, 0.40) {
			return true
		}
		targetBox := boxToRect(target.Box)
		otherBox := boxToRect(other.Box)
		// For supine lifters (wide horizontal box, e.g., bench press), limbs/bench often
		// overlap a smaller background seated judge's bounding box even when their torsos
		// do not overlap at all; skip full-box containment false alarms when scale differs
		// substantially and torsos remain separated.
		targetArea := target.Box.Width() * target.Box.Height()
		otherArea := other.Box.Width() * other.Box.Height()
		supineDepthSeparated := (target.Box.Width() >= 0.80*target.Box.Height() || other.Box.Width() >= 0.80*other.Box.Height()) &&
			!rectsSeverelyOverlap(targetTorso, otherTorso, 0.15, 0.25) &&
			(targetArea >= 1.35*otherArea || otherArea >= 1.35*targetArea)
		if !supineDepthSeparated && rectsSeverelyOverlap(targetBox, otherBox, 0.50, 0.65) {
			return true
		}
	}
	return false
}

// HasOtherPersonNearLocked reports whether any currently detected person (other than the locked
// lifter itself) intrudes on or severely overlaps the locked lifter's last known torso region.
// Used by Coordinator to distinguish backlighting pose-detector dropouts from true lifter departure
// or bystander takeover.
func (s *LifterSelector) HasOtherPersonNearLocked(people []PersonCandidate) bool {
	if s.lockedLifterID == 0 {
		return false
	}
	lockedIdx := s.findTrackIndex(s.lockedLifterID)
	if lockedIdx < 0 {
		return false
	}
	locked := &s.tracks[lockedIdx]
	lockedTorso := buildTorsoRect(locked.TorsoCX, locked.TorsoCY, locked.ShoulderWidth, locked.TorsoHeight, locked.Box)
	refScale := math.Max(math.Max(locked.TorsoHeight, locked.ShoulderWidth), 36.0)
	plateScaleRatio := s.cfg.PlateDiameterM / model.DefaultPlateDiameterM

	for i := range people {
		// Ignore low-confidence transient detections (consistent with spawnTrack >= 0.45)
		// so a weak partial detection of the squatting lifter never falsely flags a bystander.
		if people[i].Box.Confidence > 0 && people[i].Box.Confidence < 0.45 {
			continue
		}
		obs := s.extractObservation(people[i], plateScaleRatio)
		if !obs.valid {
			continue
		}
		dist := math.Hypot(obs.torsoCX-locked.TorsoCX, obs.torsoCY-locked.TorsoCY)
		dx := math.Abs(obs.torsoCX - locked.TorsoCX)
		scaleSim := computeScaleSimilarity(locked, &obs)
		// If this observation stays in the locked lifter's vertical column (squatting down or
		// standing up changes torsoCY & boxH while torsoCX stays aligned), treat it as the
		// locked lifter reappearing rather than an intruding bystander.
		if dx <= 0.70*refScale && (scaleSim >= 0.55 || (obs.box.X1 <= locked.Box.X2 && obs.box.X2 >= locked.Box.X1)) {
			continue
		}
		if rectsSeverelyOverlap(lockedTorso, obs.torsoBox, 0.20, 0.30) || dist <= 1.25*refScale {
			return true
		}
	}
	return false
}

// TryResumeFromBacklightDropout clears a premature departed flag only when the original
// locked lifter itself reappears cleanly at its last known torso column and scale with
// zero bystander intrusion. Never switches LockedLifterID to another person.
func (s *LifterSelector) TryResumeFromBacklightDropout(people []PersonCandidate, roi ActiveROI, timestampNS int64) bool {
	if !s.departed || s.lockedLifterID == 0 {
		return false
	}
	if s.HasOtherPersonNearLocked(people) {
		return false
	}
	lockedIdx := s.findTrackIndex(s.lockedLifterID)
	if lockedIdx < 0 {
		return false
	}
	locked := &s.tracks[lockedIdx]
	refScale := math.Max(math.Max(locked.TorsoHeight, locked.ShoulderWidth), 36.0)
	plateScaleRatio := s.cfg.PlateDiameterM / model.DefaultPlateDiameterM
	normROI := normalizeActiveROI(roi)

	for i := range people {
		if people[i].Box.Confidence > 0 && people[i].Box.Confidence < 0.45 {
			continue
		}
		obs := s.extractObservation(people[i], plateScaleRatio)
		if !obs.valid {
			continue
		}
		dx := math.Abs(obs.torsoCX - locked.TorsoCX)
		scaleSim := computeScaleSimilarity(locked, &obs)
		if dx <= 0.70*refScale && scaleSim >= 0.55 {
			s.departed = false
			s.applyObservationToTrack(locked, &obs, timestampNS, normROI)
			s.state = LifterStateLocked
			s.lastDecision = s.buildLockedDecision(lockedIdx, normROI)
			return true
		}
	}
	return false
}

func (s *LifterSelector) clearAllCenterHolds(exceptIdx int) {
	for i := range s.tracks {
		if i == exceptIdx {
			continue
		}
		s.tracks[i].hasCenterHold = false
		s.tracks[i].CenterHoldSinceNS = 0
	}
}

func (s *LifterSelector) findTrackIndex(trackID int) int {
	for i := range s.tracks {
		if s.tracks[i].TrackID == trackID {
			return i
		}
	}
	return -1
}

// --- Pure geometry and scoring helpers ---

func normalizeActiveROI(roi ActiveROI) ActiveROI {
	if roi.Valid && roi.Width() > 0 && roi.Height() > 0 {
		out := roi
		if !isFinite(out.CenterX) || !isFinite(out.CenterY) || (out.CenterX == 0 && out.CenterY == 0) {
			out.CenterX = 0.5 * float64(out.X0+out.X1)
			out.CenterY = 0.5 * float64(out.Y0+out.Y1)
		}
		return out
	}
	return ActiveROI{
		X0:      0,
		Y0:      0,
		X1:      int(defaultFrameWidth),
		Y1:      int(defaultFrameHeight),
		CenterX: 0.5 * defaultFrameWidth,
		CenterY: 0.5 * defaultFrameHeight,
		Valid:   true,
	}
}

func computeCenterDistNorm(cx, cy float64, roi ActiveROI) float64 {
	w := float64(roi.Width())
	h := float64(roi.Height())
	halfDiag := 0.5 * math.Hypot(w, h)
	if halfDiag <= 1e-6 {
		return 1.0
	}
	return math.Hypot(cx-roi.CenterX, cy-roi.CenterY) / halfDiag
}

func computeNearPlateROI(anchor plateAnchor, roi ActiveROI) ActiveROI {
	if !anchor.valid {
		return ActiveROI{}
	}
	gripHalfSpan := 0.5 * math.Max(0, anchor.gripMaxX-anchor.gripMinX)
	halfX := math.Max(anchor.reachX*1.20, gripHalfSpan+anchor.reachX*1.05)
	halfY := anchor.barBandY * 1.25

	x0 := int(math.Floor(anchor.torsoCX - halfX))
	x1 := int(math.Ceil(anchor.torsoCX + halfX))
	y0 := int(math.Floor(anchor.barY - halfY))
	if roi.Valid && y0-roi.Y0 <= int(0.30*float64(roi.Height())) {
		y0 = roi.Y0
	}
	y1 := int(math.Ceil(anchor.barY + halfY))

	if roi.Valid && roi.Width() > 0 && roi.Height() > 0 {
		if x0 < roi.X0 {
			x0 = roi.X0
		}
		if x1 > roi.X1 {
			x1 = roi.X1
		}
		if y0 < roi.Y0 {
			y0 = roi.Y0
		}
		if y1 > roi.Y1 {
			y1 = roi.Y1
		}
	}

	if x1 <= x0 || y1 <= y0 {
		return ActiveROI{}
	}
	return ActiveROI{
		X0:      x0,
		Y0:      y0,
		X1:      x1,
		Y1:      y1,
		CenterX: 0.5 * float64(x0+x1),
		CenterY: 0.5 * float64(y0+y1),
		Valid:   true,
	}
}

func plateAnchorMetrics(cand RawCandidate, a plateAnchor) (dyNorm, dxNorm, scaleErr, cost float64) {
	bandY := math.Max(a.barBandY, 24.0)
	reachX := math.Max(a.reachX, 40.0)

	dyNorm = math.Abs(cand.CY-a.barY) / bandY

	// Measure horizontal distance from the lifter's grip/shoulder span plus a mild torso bias.
	var dxGrip float64
	if cand.CX < a.gripMinX {
		dxGrip = a.gripMinX - cand.CX
	} else if cand.CX > a.gripMaxX {
		dxGrip = cand.CX - a.gripMaxX
	}
	dxTorso := math.Abs(cand.CX - a.torsoCX)
	dxNorm = (0.75*dxGrip + 0.25*dxTorso) / reachX

	if a.expectedPlateDiamPx > 0 && cand.MajorRadiusPx > 0 {
		candDiam := 2.0 * cand.MajorRadiusPx
		ratio := candDiam / a.expectedPlateDiamPx
		if ratio < 1.0 && ratio > 1e-6 {
			ratio = 1.0 / ratio
		}
		if ratio > 1.30 {
			scaleErr = ratio - 1.30
		}
	}

	cost = 0.50*dyNorm + 0.35*dxNorm + 0.40*scaleErr
	return dyNorm, dxNorm, scaleErr, cost
}

func evaluateTrackPosture(tr *LifterTrack) (score float64, hasWrists bool) {
	hasLS := isValidKeypoint(tr.LeftShoulder)
	hasRS := isValidKeypoint(tr.RightShoulder)
	hasLW := isValidKeypoint(tr.LeftWrist)
	hasRW := isValidKeypoint(tr.RightWrist)

	hasShoulderMid := hasLS || hasRS
	var shoulderMidY float64
	if hasLS && hasRS {
		shoulderMidY = 0.5 * (tr.LeftShoulder.Y + tr.RightShoulder.Y)
	} else if hasLS {
		shoulderMidY = tr.LeftShoulder.Y
	} else if hasRS {
		shoulderMidY = tr.RightShoulder.Y
	} else {
		shoulderMidY = tr.Box.Y1 + 0.25*tr.Box.Height()
	}

	torsoH := math.Max(tr.TorsoHeight, 16.0)
	if hasLW && hasRW {
		wristMidY := 0.5 * (tr.LeftWrist.Y + tr.RightWrist.Y)
		wristYDiff := math.Abs(tr.LeftWrist.Y - tr.RightWrist.Y)
		symScore := clamp01(1.0 - wristYDiff/(0.55*torsoH))
		relY := (wristMidY - shoulderMidY) / torsoH
		var heightScore float64
		switch {
		case relY <= 0.40:
			heightScore = 1.0
		case relY <= 0.70:
			heightScore = 0.65
		case relY <= 1.25:
			heightScore = 0.28
		default:
			heightScore = 0.15
		}
		return clamp01(symScore * heightScore), true
	}
	if hasLW || hasRW {
		w := tr.LeftWrist
		if !hasLW {
			w = tr.RightWrist
		}
		relY := (w.Y - shoulderMidY) / torsoH
		if relY <= 0.40 {
			return 0.75, true
		}
		if relY <= 0.70 {
			return 0.45, true
		}
		return 0.18, true
	}
	if hasShoulderMid {
		return 0.20, false
	}
	return 0.15, false
}

func computeScaleSimilarity(tr *LifterTrack, obs *personObservation) float64 {
	swSim := ratioMinOverMax(tr.ShoulderWidth, obs.shoulderWidth)
	thSim := ratioMinOverMax(tr.TorsoHeight, obs.torsoHeight)
	if isValidBox(tr.Box) && isValidBox(obs.box) {
		bwSim := ratioMinOverMax(tr.Box.Width(), obs.box.Width())
		bhSim := ratioMinOverMax(tr.Box.Height(), obs.box.Height())
		return 0.30*swSim + 0.30*thSim + 0.20*bwSim + 0.20*bhSim
	}
	return 0.50*swSim + 0.50*thSim
}

func ratioMinOverMax(a, b float64) float64 {
	if a <= 0 || b <= 0 {
		return 1.0
	}
	if a < b {
		return a / b
	}
	return b / a
}

func trackCenterLess(a, b *LifterTrack) bool {
	if a.CenterDistNorm != b.CenterDistNorm {
		return a.CenterDistNorm < b.CenterDistNorm
	}
	return a.TrackID < b.TrackID
}

func buildTorsoRect(cx, cy, shoulderW, torsoH float64, box model.DetectionBox) rect2D {
	hw := math.Max(0.65*shoulderW, 16.0)
	hh := math.Max(0.65*torsoH, 20.0)
	if isValidBox(box) {
		hw = math.Max(hw, 0.28*box.Width())
		hh = math.Max(hh, 0.22*box.Height())
	}
	return rect2D{
		x1: cx - hw,
		y1: cy - hh,
		x2: cx + hw,
		y2: cy + hh,
	}
}

func boxToRect(b model.DetectionBox) rect2D {
	return rect2D{x1: b.X1, y1: b.Y1, x2: b.X2, y2: b.Y2}
}

func rectsSeverelyOverlap(a, b rect2D, iouThresh, containThresh float64) bool {
	areaA := math.Max(0, a.x2-a.x1) * math.Max(0, a.y2-a.y1)
	areaB := math.Max(0, b.x2-b.x1) * math.Max(0, b.y2-b.y1)
	if areaA <= 0 || areaB <= 0 {
		return false
	}
	ix1 := math.Max(a.x1, b.x1)
	iy1 := math.Max(a.y1, b.y1)
	ix2 := math.Min(a.x2, b.x2)
	iy2 := math.Min(a.y2, b.y2)
	inter := math.Max(0, ix2-ix1) * math.Max(0, iy2-iy1)
	if inter <= 0 {
		return false
	}
	union := areaA + areaB - inter
	iou := inter / union
	contain := inter / math.Min(areaA, areaB)
	return iou >= iouThresh || contain >= containThresh
}

func resolveKeypoint(direct model.Keypoint, pose *model.PoseResult, kpID int) model.Keypoint {
	if isValidKeypoint(direct) {
		return direct
	}
	if pose == nil {
		return model.Keypoint{}
	}
	for i := range pose.Keypoints {
		kp := pose.Keypoints[i]
		if kp.ID == kpID && isValidKeypoint(kp) {
			return kp
		}
	}
	return model.Keypoint{}
}

func isValidKeypoint(kp model.Keypoint) bool {
	return kp.Confidence >= kpMinConfidence && isFinite(kp.X) && isFinite(kp.Y)
}

func isValidBox(b model.DetectionBox) bool {
	return isFinite(b.X1) && isFinite(b.Y1) && isFinite(b.X2) && isFinite(b.Y2) && b.X2 > b.X1 && b.Y2 > b.Y1
}

func synthesizeBoxFromKeypoints(kps ...model.Keypoint) model.DetectionBox {
	minX := math.Inf(1)
	minY := math.Inf(1)
	maxX := math.Inf(-1)
	maxY := math.Inf(-1)
	count := 0
	for _, kp := range kps {
		if !isValidKeypoint(kp) {
			continue
		}
		if kp.X < minX {
			minX = kp.X
		}
		if kp.Y < minY {
			minY = kp.Y
		}
		if kp.X > maxX {
			maxX = kp.X
		}
		if kp.Y > maxY {
			maxY = kp.Y
		}
		count++
	}
	if count == 0 {
		return model.DetectionBox{}
	}
	padX := math.Max(24.0, 0.35*(maxX-minX))
	padY := math.Max(40.0, 0.50*(maxY-minY))
	return model.DetectionBox{
		X1: minX - padX,
		Y1: minY - padY,
		X2: maxX + padX,
		Y2: maxY + padY,
	}
}

func resizeBoolSlice(buf []bool, n int) []bool {
	if cap(buf) < n {
		buf = make([]bool, n)
	} else {
		buf = buf[:n]
		for i := range buf {
			buf[i] = false
		}
	}
	return buf
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
