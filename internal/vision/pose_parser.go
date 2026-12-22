package vision

import (
	"errors"
	"math"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// COCO17KeypointCount is the standard COCO 17-keypoint body schema size.
	COCO17KeypointCount = 17
	// Halpe26KeypointCount is the Halpe 26-keypoint schema size (COCO17 + head/neck/pelvis + 6 foot points).
	Halpe26KeypointCount = 26

	// DefaultPoseMinConfidence is the default confidence threshold for accepting a skeleton keypoint.
	DefaultPoseMinConfidence = 0.3
)

// Halpe-26 keypoint indices (indices 0..16 are identical to COCO17).
const (
	KPNose          = 0
	KPLeftEye       = 1
	KPRightEye      = 2
	KPLeftEar       = 3
	KPRightEar      = 4
	KPLeftShoulder  = 5
	KPRightShoulder = 6
	KPLeftElbow     = 7
	KPRightElbow    = 8
	KPLeftWrist     = 9
	KPRightWrist    = 10
	KPLeftHip       = 11
	KPRightHip      = 12
	KPLeftKnee      = 13
	KPRightKnee     = 14
	KPLeftAnkle     = 15
	KPRightAnkle    = 16

	// Halpe-26 upper/torso extensions.
	KPHead   = 17
	KPNeck   = 18
	KPPelvis = 19

	// Halpe-26 foot keypoints enabling true Knee-Ankle-Toe ankle dorsiflexion measurement.
	KPLeftBigToe    = 20
	KPRightBigToe   = 21
	KPLeftSmallToe  = 22
	KPRightSmallToe = 23
	KPLeftHeel      = 24
	KPRightHeel     = 25
)

// ParsedPose stores validated skeleton keypoints in fixed-size arrays to avoid per-frame allocations.
type ParsedPose struct {
	TimestampNS int64
	Topology    model.PoseTopology
	Score       float64
	Keypoints   [Halpe26KeypointCount]model.Keypoint
	Valid       [Halpe26KeypointCount]bool
}

// Joint returns the keypoint for the given Halpe-26/COCO17 index and whether it passed validation.
func (p ParsedPose) Joint(id int) (model.Keypoint, bool) {
	if id < 0 || id >= Halpe26KeypointCount || !p.Valid[id] {
		return model.Keypoint{}, false
	}
	return p.Keypoints[id], true
}

// HasFootKeypoints reports whether any Halpe-26 foot keypoint (indices 20..25) is valid.
func (p ParsedPose) HasFootKeypoints() bool {
	for id := KPLeftBigToe; id <= KPRightHeel; id++ {
		if p.Valid[id] {
			return true
		}
	}
	return false
}

// ValidCount returns the total number of valid keypoints in this pose.
func (p ParsedPose) ValidCount() int {
	n := 0
	for i := range p.Valid {
		if p.Valid[i] {
			n++
		}
	}
	return n
}

// CoordinateSpace specifies whether incoming PoseResult coordinates are in pixels or normalized [0, 1].
type CoordinateSpace string

const (
	// CoordSpaceAuto infers normalization strictly from valid keypoints above MinConfidence.
	CoordSpaceAuto CoordinateSpace = ""
	// CoordSpacePixels treats incoming keypoint coordinates as already in pixel space.
	CoordSpacePixels CoordinateSpace = "pixels"
	// CoordSpaceNormalized rescales incoming coordinates by FrameWidth and FrameHeight.
	CoordSpaceNormalized CoordinateSpace = "normalized"
)

// PoseParserConfig configures skeleton keypoint filtering and optional normalized-coordinate scaling.
type PoseParserConfig struct {
	MinConfidence float64
	// CoordSpace explicitly selects coordinate space handling (defaults to CoordSpaceAuto).
	CoordSpace CoordinateSpace
	// FrameWidth and FrameHeight are used to rescale normalized [0, 1] keypoints into pixel space.
	// Leave zero when inputs are already in pixel coordinates.
	FrameWidth  int
	FrameHeight int
}

// DefaultPoseParserConfig returns sensible defaults for pixel-space pose parsing.
func DefaultPoseParserConfig() PoseParserConfig {
	return PoseParserConfig{
		MinConfidence: DefaultPoseMinConfidence,
	}
}

// PoseParser normalizes raw COCO17 or Halpe-26 PoseResult outputs into fixed-size ParsedPose structs.
type PoseParser struct {
	cfg PoseParserConfig
}

// NewPoseParser constructs a PoseParser with the provided configuration.
func NewPoseParser(cfg PoseParserConfig) *PoseParser {
	if cfg.MinConfidence <= 0 {
		cfg.MinConfidence = DefaultPoseMinConfidence
	}
	return &PoseParser{cfg: cfg}
}

// Parse validates, deduplicates, optionally rescales, and indexes keypoints from res.
func (p *PoseParser) Parse(res *model.PoseResult) (ParsedPose, error) {
	if res == nil {
		return ParsedPose{}, errors.New("vision: pose result must not be nil")
	}

	out := ParsedPose{
		TimestampNS: res.TimestampNS,
		Topology:    res.Topology,
		Score:       res.Score,
	}

	maxID := -1
	validCount := 0
	allValidNormalized := true
	for _, kp := range res.Keypoints {
		if kp.ID < 0 || kp.ID >= Halpe26KeypointCount {
			continue
		}
		if kp.ID > maxID {
			maxID = kp.ID
		}
		if math.IsNaN(kp.X) || math.IsInf(kp.X, 0) || math.IsNaN(kp.Y) || math.IsInf(kp.Y, 0) {
			continue
		}
		if math.IsNaN(kp.Confidence) || kp.Confidence < p.cfg.MinConfidence {
			continue
		}
		validCount++
		if kp.X > 1.0 || kp.Y > 1.0 || kp.X < 0 || kp.Y < 0 {
			allValidNormalized = false
		}
	}

	if out.Topology == model.PoseTopologyUnknown {
		if maxID >= COCO17KeypointCount {
			out.Topology = model.PoseTopologyHalpe26
		} else {
			out.Topology = model.PoseTopologyCOCO17
		}
	}

	scaleX := 1.0
	scaleY := 1.0
	canRescale := p.cfg.FrameWidth > 0 && p.cfg.FrameHeight > 0
	switch p.cfg.CoordSpace {
	case CoordSpaceNormalized:
		if canRescale {
			scaleX = float64(p.cfg.FrameWidth)
			scaleY = float64(p.cfg.FrameHeight)
		}
	case CoordSpacePixels:
		// Keep 1:1 pixel coordinates.
	default:
		if canRescale && validCount > 0 && allValidNormalized {
			scaleX = float64(p.cfg.FrameWidth)
			scaleY = float64(p.cfg.FrameHeight)
		}
	}

	for _, kp := range res.Keypoints {
		if kp.ID < 0 || kp.ID >= Halpe26KeypointCount {
			continue
		}
		if math.IsNaN(kp.X) || math.IsInf(kp.X, 0) || math.IsNaN(kp.Y) || math.IsInf(kp.Y, 0) {
			continue
		}
		if math.IsNaN(kp.Confidence) || kp.Confidence < p.cfg.MinConfidence {
			continue
		}
		scaled := model.Keypoint{
			ID:         kp.ID,
			X:          kp.X * scaleX,
			Y:          kp.Y * scaleY,
			Confidence: kp.Confidence,
		}
		if !out.Valid[kp.ID] || scaled.Confidence > out.Keypoints[kp.ID].Confidence {
			out.Keypoints[kp.ID] = scaled
			out.Valid[kp.ID] = true
		}
	}

	return out, nil
}
