package markerless

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/ekreke/mini-vbt/internal/model"
)

// ClipSplit identifies which evaluation partition a clip belongs to.
type ClipSplit string

const (
	SplitRegression ClipSplit = "regression"
	SplitDev        ClipSplit = "dev"
	SplitBlind      ClipSplit = "blind"
)

// SceneTag classifies the camera angle, background, occlusion, and lighting properties of a clip.
type SceneTag string

const (
	SceneSide              SceneTag = "side"
	SceneOblique           SceneTag = "oblique"
	SceneMultiPerson       SceneTag = "multi_person"
	SceneComplexBG         SceneTag = "complex_bg"
	SceneNaturalOcclusion  SceneTag = "natural_occlusion"
	SceneLightingNormal    SceneTag = "lighting_normal"
	SceneLightingLow       SceneTag = "lighting_low"
	SceneLightingBacklight SceneTag = "lighting_backlight"
)

const (
	// GateMinVisibleHitRate is the minimum localization hit rate across readable visible frames.
	GateMinVisibleHitRate = 0.95
	// GateMaxCenterErrorRatio is the maximum center error as a fraction of reference plate diameter.
	GateMaxCenterErrorRatio = 0.10
	// GateMaxFirstMotionLockSec is the maximum allowed latency to lock after obvious barbell motion starts.
	GateMaxFirstMotionLockSec = 1.0
	// GateMaxOcclusionRecoverySec is the maximum allowed latency to re-acquire after occlusion ends.
	GateMaxOcclusionRecoverySec = 0.5
	// GateMaxMislockRecoverySec is the maximum allowed latency to correct an injected mislock.
	GateMaxMislockRecoverySec = 1.0
	// GateMinBoardPerfRounds is the required number of full board real-time replay rounds.
	GateMinBoardPerfRounds = 3
	// GateBoardWidth and GateBoardHeight are the required board replay frame dimensions.
	GateBoardWidth  = 640
	GateBoardHeight = 480
	// GateBoardMinFPS is the required real-time replay framerate floor.
	GateBoardMinFPS = 29.5
	// GateMaxSteadyP95MS is the maximum steady-state P95 frame processing latency in milliseconds.
	GateMaxSteadyP95MS = 33.3
	// GateMaxPeakRSSMB is the maximum board process resident memory ceiling in megabytes.
	GateMaxPeakRSSMB = 45.0
)

var requiredBlindScenes = []SceneTag{
	SceneSide,
	SceneOblique,
	SceneMultiPerson,
	SceneComplexBG,
	SceneNaturalOcclusion,
	SceneLightingNormal,
}

var validSplits = map[ClipSplit]bool{
	SplitRegression: true,
	SplitDev:        true,
	SplitBlind:      true,
}

var validSceneTags = map[SceneTag]bool{
	SceneSide:              true,
	SceneOblique:           true,
	SceneMultiPerson:       true,
	SceneComplexBG:         true,
	SceneNaturalOcclusion:  true,
	SceneLightingNormal:    true,
	SceneLightingLow:       true,
	SceneLightingBacklight: true,
}

// SceneSegment annotates a contiguous frame interval within a clip (for example, an occlusion window).
type SceneSegment struct {
	StartFrame  int      `json:"start_frame"`
	EndFrame    int      `json:"end_frame"`
	Tag         SceneTag `json:"tag"`
	Description string   `json:"description,omitempty"`
}

// Injection describes an artificial mislock candidate injected at a specific frame for recovery testing.
type Injection struct {
	Frame     int          `json:"frame"`
	Candidate RawCandidate `json:"candidate"`
}

// ClipEntry describes one evaluation clip registered in an evaluation manifest.
type ClipEntry struct {
	Injection   *Injection `json:"injection,omitempty"`
	PTSSHA256   string     `json:"pts_sha256"`
	PoseSHA256  string     `json:"pose_sha256,omitempty"`
	SourceID    string     `json:"source_id"`
	PTSPath     string     `json:"pts_path"`
	PosePath    string     `json:"pose_path,omitempty"`
	MotionFrame *int       `json:"motion_frame,omitempty"`
	RepWindows  [][2]int   `json:"rep_windows,omitempty"`

	ID               string             `json:"id"`
	Split            ClipSplit          `json:"split"`
	Exercise         model.ExerciseType `json:"exercise,omitempty"`
	VideoPath        string             `json:"video_path"`
	SHA256           string             `json:"sha256"`
	ReferenceGTPath  string             `json:"reference_gt_path,omitempty"`
	ReferenceSHA256  string             `json:"reference_sha256,omitempty"`
	Width            int                `json:"width"`
	Height           int                `json:"height"`
	FPS              float64            `json:"fps"`
	FrameCount       int                `json:"frame_count"`
	ExpectedReps     int                `json:"expected_reps"`
	RequireAutoScale bool               `json:"require_auto_scale"`
	SceneTags        []SceneTag         `json:"scene_tags"`
	Segments         []SceneSegment     `json:"segments,omitempty"`
	Description      string             `json:"description,omitempty"`
}

// HasTag reports whether the clip is tagged with tag in SceneTags or Segments.
func (c ClipEntry) HasTag(tag SceneTag) bool {
	for _, t := range c.SceneTags {
		if t == tag {
			return true
		}
	}
	for _, seg := range c.Segments {
		if seg.Tag == tag {
			return true
		}
	}
	return false
}

// EvalManifest lists all regression, dev, and blind evaluation clips and their integrity metadata.
type EvalManifest struct {
	Version     string      `json:"version"`
	GeneratedAt string      `json:"generated_at,omitempty"`
	Clips       []ClipEntry `json:"clips"`
}

// FrameReferenceGT holds per-frame ground-truth plate geometry and visibility flags.
type FrameReferenceGT struct {
	FrameIndex  int     `json:"frame_index"`
	TimestampNS int64   `json:"timestamp_ns"`
	CenterX     float64 `json:"center_x"`
	CenterY     float64 `json:"center_y"`
	DiameterPx  float64 `json:"diameter_px"`
	Visible     bool    `json:"visible"`
	Readable    bool    `json:"readable"`
}

// IsHit reports whether a tracker prediction counts as a localization hit on this frame.
// Only measured and confirmed frames within 0.10 * DiameterPx of the reference center count as hits;
// unconfirmed states and predicted fills never count as hits.
func (gt FrameReferenceGT) IsHit(predX, predY float64, measured, confirmed bool) bool {
	if !gt.Visible || !gt.Readable || !measured || !confirmed {
		return false
	}
	if gt.DiameterPx <= 0 || math.IsNaN(gt.DiameterPx) || math.IsInf(gt.DiameterPx, 0) {
		return false
	}
	if math.IsNaN(predX) || math.IsNaN(predY) || math.IsInf(predX, 0) || math.IsInf(predY, 0) {
		return false
	}
	return math.Hypot(predX-gt.CenterX, predY-gt.CenterY) <= GateMaxCenterErrorRatio*gt.DiameterPx
}

// SegmentScore holds independent localization and recovery measurements for one annotated SceneSegment.
type SegmentScore struct {
	SceneSegment
	Visible     int      `json:"visible"`
	Hits        int      `json:"hits"`
	RecoverySec *float64 `json:"recovery_sec,omitempty"`
}

// ClipEvalMetrics captures measured localization, recovery, rep counting, and auto-scale results for one clip.
type ClipEvalMetrics struct {
	Segments []SegmentScore `json:"segments,omitempty"`

	ClipID                      string    `json:"clip_id"`
	Split                       ClipSplit `json:"split"`
	ReadableVisibleFrames       int       `json:"readable_visible_frames"`
	MeasuredConfirmedHits       int       `json:"measured_confirmed_hits"`
	UnconfirmedOrPredictedCount int       `json:"unconfirmed_or_predicted_count,omitempty"`
	VisibleHitRate              float64   `json:"visible_hit_rate"`
	// Post-lock metrics are strictly diagnostic and never substitute for VisibleHitRate.
	PostLockReadableFrames  int     `json:"post_lock_readable_frames,omitempty"`
	PostLockMeasuredHits    int     `json:"post_lock_measured_hits,omitempty"`
	PostLockHitRate         float64 `json:"post_lock_hit_rate,omitempty"`
	FirstMotionLockTested   bool    `json:"first_motion_lock_tested"`
	FirstMotionLockSec      float64 `json:"first_motion_lock_sec"`
	OcclusionRecoveryTested bool    `json:"occlusion_recovery_tested"`
	OcclusionRecoverySec    float64 `json:"occlusion_recovery_sec"`
	MislockInjectionTested  bool    `json:"mislock_injection_tested"`
	MislockRecoverySec      float64 `json:"mislock_recovery_sec"`
	ExpectedReps            int     `json:"expected_reps"`
	DetectedReps            int     `json:"detected_reps"`
	MissedReps              int     `json:"missed_reps"`
	DuplicateReps           int     `json:"duplicate_reps"`
	FalseReps               int     `json:"false_reps"`
	ConcentricFalseSwitches int     `json:"concentric_false_switches"`
	AutoScaleTested         bool    `json:"auto_scale_tested"`
	AutoScalePassed         bool    `json:"auto_scale_passed"`
	AutoScalePixelsPerMeter float64 `json:"auto_scale_pixels_per_meter,omitempty"`
	MeanErrorPx             float64 `json:"mean_error_px,omitempty"`
	P95ErrorPx              float64 `json:"p95_error_px,omitempty"`
}

// PoseOverheadMetrics records measured on-board online pose inference overhead when
// pre-generated pose sidecars are used during offline evaluation.
type PoseOverheadMetrics struct {
	Model        string  `json:"model"`
	Frames       int     `json:"frames"`
	NPUP50MS     float64 `json:"npu_p50_ms"`
	NPUP95MS     float64 `json:"npu_p95_ms"`
	NPUMaxMS     float64 `json:"npu_max_ms"`
	CopyP95MS    float64 `json:"copy_p95_ms,omitempty"`
	PeakRSSMB    float64 `json:"peak_rss_mb"`
	CMMUsedKB    int     `json:"cmm_used_kb,omitempty"`
	MeasureScope string  `json:"measure_scope,omitempty"`
}

// BoardPerfMetrics records on-device real-time replay throughput, latency, and memory metrics.
type BoardPerfMetrics struct {
	Rounds    []BoardPerfMetrics `json:"rounds,omitempty"`
	ActualFPS float64            `json:"actual_fps"`

	RoundsCompleted    int                  `json:"rounds_completed"`
	Width              int                  `json:"width"`
	Height             int                  `json:"height"`
	TargetFPS          float64              `json:"target_fps"`
	RealtimePaced      bool                 `json:"realtime_paced"`
	SustainedBacklog   bool                 `json:"sustained_backlog"`
	ActiveFrameDrops   int                  `json:"active_frame_drops"`
	SteadyP95MS        float64              `json:"steady_p95_ms"`
	PeakRSSMB          float64              `json:"peak_rss_mb"`
	FramesProcessed    int                  `json:"frames_processed,omitempty"`
	ColdStartMS        float64              `json:"cold_start_ms,omitempty"`
	ReselectPeakMS     float64              `json:"reselect_peak_ms,omitempty"`
	MeasureScope       string               `json:"measure_scope,omitempty"`
	PoseOnlineOverhead *PoseOverheadMetrics `json:"pose_online_overhead,omitempty"`
}

// GateSummary aggregates the pass/fail decision and detailed diagnostics from EvaluateGate.
type GateSummary struct {
	Passed                   bool                `json:"passed"`
	TotalClips               int                 `json:"total_clips"`
	PassedClips              int                 `json:"passed_clips"`
	MissingRequiredScenes    []SceneTag          `json:"missing_required_scenes,omitempty"`
	MissingLightingCondition bool                `json:"missing_lighting_condition,omitempty"`
	MissingRequiredChecks    []string            `json:"missing_required_checks,omitempty"`
	Failures                 []string            `json:"failures,omitempty"`
	ClipPassed               map[string]bool     `json:"clip_passed,omitempty"`
	ClipFailures             map[string][]string `json:"clip_failures,omitempty"`
}

func isValidSHA256Hex(s string) bool {
	trimmed := strings.TrimSpace(s)
	if len(trimmed) != 64 {
		return false
	}
	_, err := hex.DecodeString(trimmed)
	return err == nil
}

func isSafeLocalID(id string) bool {
	if strings.TrimSpace(id) == "" || id != strings.TrimSpace(id) {
		return false
	}
	if !filepath.IsLocal(id) || filepath.Base(id) != id || id == "." || id == ".." {
		return false
	}
	return !strings.ContainsAny(id, `/\`)
}

// LoadManifest reads and validates a JSON evaluation manifest from disk.
func LoadManifest(path string) (EvalManifest, error) {
	if strings.TrimSpace(path) == "" {
		return EvalManifest{}, errors.New("markerless: manifest path must not be empty")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return EvalManifest{}, fmt.Errorf("markerless: read manifest %q: %w", path, err)
	}
	var m EvalManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return EvalManifest{}, fmt.Errorf("markerless: parse manifest %q: %w", path, err)
	}
	if len(m.Clips) == 0 {
		return EvalManifest{}, fmt.Errorf("markerless: manifest %q contains no clips", path)
	}

	var required struct {
		Clips []struct {
			ID       string `json:"id"`
			Expected *int   `json:"expected_reps"`
		} `json:"clips"`
	}
	if err := json.Unmarshal(raw, &required); err != nil {
		return EvalManifest{}, fmt.Errorf("markerless: parse required fields in %q: %w", path, err)
	}
	for i, c := range required.Clips {
		if c.Expected == nil {
			return EvalManifest{}, fmt.Errorf("markerless: clip[%d] (%q): missing required expected_reps field", i, c.ID)
		}
	}
	if err := validateManifest(m); err != nil {
		return EvalManifest{}, err
	}
	return m, nil
}

// ValidateManifest validates structural integrity, bounds, digests, and blind source isolation.
func ValidateManifest(m EvalManifest) error {
	return validateManifest(m)
}

func validateManifest(m EvalManifest) error {
	if len(m.Clips) == 0 {
		return errors.New("markerless: manifest contains no clips")
	}
	sources := make(map[string]ClipSplit, len(m.Clips)*3)
	seen := make(map[string]struct{}, len(m.Clips))
	for i, c := range m.Clips {
		if !isSafeLocalID(c.ID) {
			return fmt.Errorf("markerless: clip[%d] has invalid id %q", i, c.ID)
		}
		if _, dup := seen[c.ID]; dup {
			return fmt.Errorf("markerless: duplicate clip id %q", c.ID)
		}
		seen[c.ID] = struct{}{}

		if !validSplits[c.Split] {
			return fmt.Errorf("markerless: clip %q has invalid split %q", c.ID, c.Split)
		}
		if c.Exercise != "" {
			switch c.Exercise {
			case model.ExerciseSquat, model.ExerciseBenchPress, model.ExerciseDeadlift, model.ExerciseOverheadPress:
			default:
				return fmt.Errorf("markerless: clip %q has invalid exercise %q", c.ID, c.Exercise)
			}
		}
		if c.Width <= 0 || c.Width > 4096 || c.Height <= 0 || c.Height > 4096 {
			return fmt.Errorf("markerless: clip %q has invalid dimensions %dx%d", c.ID, c.Width, c.Height)
		}
		if math.IsNaN(c.FPS) || math.IsInf(c.FPS, 0) || c.FPS <= 0 {
			return fmt.Errorf("markerless: clip %q has invalid fps %v", c.ID, c.FPS)
		}
		if c.FrameCount <= 0 {
			return fmt.Errorf("markerless: clip %q has invalid frame_count %d", c.ID, c.FrameCount)
		}
		if c.ExpectedReps < 0 {
			return fmt.Errorf("markerless: clip %q has negative expected_reps %d", c.ID, c.ExpectedReps)
		}
		srcNorm := strings.ToLower(strings.TrimSpace(c.SourceID))
		if srcNorm == "" {
			return fmt.Errorf("markerless: clip %q missing required source_id", c.ID)
		}
		videoNorm := filepath.Clean(strings.TrimSpace(c.VideoPath))
		if strings.TrimSpace(c.VideoPath) == "" || videoNorm == "." {
			return fmt.Errorf("markerless: clip %q missing required video_path", c.ID)
		}
		if strings.TrimSpace(c.PTSPath) == "" {
			return fmt.Errorf("markerless: clip %q missing required pts_path", c.ID)
		}
		if !isValidSHA256Hex(c.SHA256) {
			return fmt.Errorf("markerless: clip %q has invalid sha256 %q", c.ID, c.SHA256)
		}
		if !isValidSHA256Hex(c.PTSSHA256) {
			return fmt.Errorf("markerless: clip %q has invalid pts_sha256 %q", c.ID, c.PTSSHA256)
		}
		if strings.TrimSpace(c.ReferenceGTPath) != "" {
			if !isValidSHA256Hex(c.ReferenceSHA256) {
				return fmt.Errorf("markerless: clip %q has invalid reference_sha256 %q", c.ID, c.ReferenceSHA256)
			}
		} else if c.Split != SplitRegression && c.ExpectedReps > 0 {
			return fmt.Errorf("markerless: clip %q (%s) with expected_reps=%d requires reference_gt_path", c.ID, c.Split, c.ExpectedReps)
		}
		if strings.TrimSpace(c.PosePath) != "" && !isValidSHA256Hex(c.PoseSHA256) {
			return fmt.Errorf("markerless: clip %q has invalid pose_sha256 %q", c.ID, c.PoseSHA256)
		}

		hashNorm := strings.ToLower(strings.TrimSpace(c.SHA256))
		for _, key := range []string{"src:" + srcNorm, "hash:" + hashNorm, "file:" + videoNorm} {
			if prev, ok := sources[key]; ok && (prev == SplitBlind || c.Split == SplitBlind) {
				return fmt.Errorf("markerless: clip %q reused blind source %q (previous split=%s, current split=%s)", c.ID, key, prev, c.Split)
			}
			if prev, ok := sources[key]; !ok || prev != SplitBlind {
				sources[key] = c.Split
			}
		}

		for _, tag := range c.SceneTags {
			if !validSceneTags[tag] {
				return fmt.Errorf("markerless: clip %q has unknown scene tag %q", c.ID, tag)
			}
		}
		for j, seg := range c.Segments {
			if seg.StartFrame < 0 || seg.EndFrame < seg.StartFrame || seg.EndFrame >= c.FrameCount {
				return fmt.Errorf("markerless: clip %q segment[%d] has out-of-bounds range [%d, %d] for frame_count=%d", c.ID, j, seg.StartFrame, seg.EndFrame, c.FrameCount)
			}
			if seg.Tag == "" || !validSceneTags[seg.Tag] {
				return fmt.Errorf("markerless: clip %q segment[%d] has invalid or empty tag %q", c.ID, j, seg.Tag)
			}
		}
		if c.MotionFrame != nil {
			if *c.MotionFrame < 0 || *c.MotionFrame >= c.FrameCount {
				return fmt.Errorf("markerless: clip %q has out-of-bounds motion_frame %d for frame_count=%d", c.ID, *c.MotionFrame, c.FrameCount)
			}
		}
		if c.Injection != nil {
			if c.Injection.Frame < 1 || c.Injection.Frame >= c.FrameCount {
				return fmt.Errorf("markerless: clip %q has out-of-bounds injection frame %d for frame_count=%d", c.ID, c.Injection.Frame, c.FrameCount)
			}
			if !finiteFloat(c.Injection.Candidate.MajorRadiusPx) || c.Injection.Candidate.MajorRadiusPx <= 0 {
				return fmt.Errorf("markerless: clip %q has invalid injection candidate radius %v", c.ID, c.Injection.Candidate.MajorRadiusPx)
			}
		}
		if len(c.RepWindows) > 0 {
			if c.ExpectedReps == 0 {
				return fmt.Errorf("markerless: clip %q has rep_windows on zero-rep sample", c.ID)
			}
			if len(c.RepWindows) != c.ExpectedReps {
				return fmt.Errorf("markerless: clip %q rep_windows count %d != expected_reps %d", c.ID, len(c.RepWindows), c.ExpectedReps)
			}
			lastEnd := -1
			for j, win := range c.RepWindows {
				if win[0] < 0 || win[1] < win[0] || win[1] >= c.FrameCount || win[0] <= lastEnd {
					return fmt.Errorf("markerless: clip %q rep_windows[%d]=%v invalid or overlapping for frame_count=%d", c.ID, j, win, c.FrameCount)
				}
				lastEnd = win[1]
			}
		}
	}
	return nil
}

func finiteFloat(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// VerifyFileSHA256 streams the file at path and checks that its SHA-256 hex digest matches expected.
func VerifyFileSHA256(path, expected string) error {
	want := strings.ToLower(strings.TrimSpace(expected))
	if !isValidSHA256Hex(want) {
		return fmt.Errorf("markerless: expected sha256 %q for %q must be 64 hex characters", expected, path)
	}
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("markerless: open %q for sha256 verification: %w", path, err)
	}
	defer f.Close()

	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return fmt.Errorf("markerless: hash %q: %w", path, err)
	}
	got := hex.EncodeToString(h.Sum(nil))
	if got != want {
		return fmt.Errorf("markerless: sha256 mismatch for %q: got %s, want %s", path, got, want)
	}
	return nil
}

// EvaluateGate enforces all mandatory localization, rep-counting, auto-scale, blind-scene coverage,
// zero-rep negative checks, and on-board performance gates. Any missing mandatory check or clip results in a fail verdict.
func EvaluateGate(manifest EvalManifest, results []ClipEvalMetrics, boardPerf *BoardPerfMetrics) GateSummary {
	summary := GateSummary{
		TotalClips:   len(manifest.Clips),
		ClipPassed:   make(map[string]bool, len(manifest.Clips)),
		ClipFailures: make(map[string][]string),
	}

	if len(manifest.Clips) == 0 {
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, "manifest has no clips")
		summary.Failures = append(summary.Failures, "manifest contains no clips")
		return summary
	}

	if err := validateManifest(manifest); err != nil {
		summary.Failures = append(summary.Failures, err.Error())
		return summary
	}

	manifestIDs := make(map[string]struct{}, len(manifest.Clips))
	for _, c := range manifest.Clips {
		manifestIDs[c.ID] = struct{}{}
	}
	if len(results) != len(manifest.Clips) {
		summary.Failures = append(summary.Failures, fmt.Sprintf("result count %d differs from manifest clip count %d", len(results), len(manifest.Clips)))
	}
	resultByID := make(map[string]ClipEvalMetrics, len(results))
	for _, r := range results {
		if _, dup := resultByID[r.ClipID]; dup {
			summary.Failures = append(summary.Failures, fmt.Sprintf("duplicate evaluation result for clip %q", r.ClipID))
			continue
		}
		if _, known := manifestIDs[r.ClipID]; !known {
			summary.Failures = append(summary.Failures, fmt.Sprintf("evaluation result for unknown clip %q not present in manifest", r.ClipID))
			continue
		}
		resultByID[r.ClipID] = r
	}

	blindScenePresent := make(map[SceneTag]bool, len(validSceneTags))
	blindSceneFailed := make(map[SceneTag]bool, len(validSceneTags))

	hasRegBenchmark := false
	hasGymBenchmark := false
	hasBlindDevBenchmark := false
	hasOcclusionTested := false
	hasMislockTested := false
	hasAutoScaleTested := false
	hasZeroRepNegative := false

	for _, clip := range manifest.Clips {
		var clipFails []string
		failedSegmentTags := make(map[SceneTag]bool)

		if clip.Split == SplitBlind && clip.ExpectedReps > 0 {
			for _, tag := range clip.SceneTags {
				blindScenePresent[tag] = true
			}
			for _, seg := range clip.Segments {
				blindScenePresent[seg.Tag] = true
			}
		}

		res, ok := resultByID[clip.ID]
		if !ok {
			msg := fmt.Sprintf("clip %q (%s): missing evaluation result", clip.ID, clip.Split)
			clipFails = append(clipFails, msg)
			summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		} else {
			if res.Split != "" && res.Split != clip.Split {
				clipFails = append(clipFails, fmt.Sprintf("clip %q: result split %q does not match manifest split %q", clip.ID, res.Split, clip.Split))
			}
			if res.ExpectedReps != clip.ExpectedReps {
				clipFails = append(clipFails, fmt.Sprintf("clip %q: result expected_reps %d does not match manifest expected_reps %d", clip.ID, res.ExpectedReps, clip.ExpectedReps))
			}

			// Independent per-segment verification: never substitute full-clip scores for segment scores.
			hasOcclusionSeg := false
			for _, seg := range clip.Segments {
				if seg.Tag == SceneNaturalOcclusion {
					hasOcclusionSeg = true
				}
			}
			if clip.Split == SplitBlind && clip.ExpectedReps > 0 && clip.HasTag(SceneNaturalOcclusion) && !hasOcclusionSeg {
				msg := fmt.Sprintf("clip %q: natural_occlusion clip must declare at least one natural_occlusion segment", clip.ID)
				clipFails = append(clipFails, msg)
				failedSegmentTags[SceneNaturalOcclusion] = true
			}

			if len(res.Segments) != len(clip.Segments) {
				msg := fmt.Sprintf("clip %q: segment evidence count %d != manifest segments %d (missing independent segment score)", clip.ID, len(res.Segments), len(clip.Segments))
				clipFails = append(clipFails, msg)
				for _, seg := range clip.Segments {
					failedSegmentTags[seg.Tag] = true
				}
			}
			for i, seg := range clip.Segments {
				if i >= len(res.Segments) {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: segment %s [%d,%d] missing independent score", clip.ID, seg.Tag, seg.StartFrame, seg.EndFrame))
					failedSegmentTags[seg.Tag] = true
					continue
				}
				e := res.Segments[i]
				segLen := seg.EndFrame - seg.StartFrame + 1
				if e.SceneSegment != seg {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: segment[%d] metadata mismatch (got %s [%d,%d], want %s [%d,%d])", clip.ID, i, e.Tag, e.StartFrame, e.EndFrame, seg.Tag, seg.StartFrame, seg.EndFrame))
					failedSegmentTags[seg.Tag] = true
					continue
				}
				if e.Visible < 0 || e.Visible > segLen || e.Hits < 0 || e.Hits > e.Visible {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: segment %s [%d,%d] has invalid counts (hits=%d, visible=%d, len=%d)", clip.ID, seg.Tag, seg.StartFrame, seg.EndFrame, e.Hits, e.Visible, segLen))
					failedSegmentTags[seg.Tag] = true
					continue
				}
				if seg.Tag == SceneNaturalOcclusion {
					if e.RecoverySec == nil {
						clipFails = append(clipFails, fmt.Sprintf("clip %q: segment %s [%d,%d] missing occlusion recovery latency (never recovered)", clip.ID, seg.Tag, seg.StartFrame, seg.EndFrame))
						failedSegmentTags[seg.Tag] = true
					} else if !finiteFloat(*e.RecoverySec) || *e.RecoverySec < 0 || *e.RecoverySec > GateMaxOcclusionRecoverySec {
						clipFails = append(clipFails, fmt.Sprintf("clip %q: segment %s [%d,%d] occlusion recovery %.3fs exceeds %.1fs limit", clip.ID, seg.Tag, seg.StartFrame, seg.EndFrame, *e.RecoverySec, GateMaxOcclusionRecoverySec))
						failedSegmentTags[seg.Tag] = true
					}
				} else if clip.ExpectedReps > 0 {
					if e.Visible == 0 {
						clipFails = append(clipFails, fmt.Sprintf("clip %q: segment %s [%d,%d] has 0 readable visible frames", clip.ID, seg.Tag, seg.StartFrame, seg.EndFrame))
						failedSegmentTags[seg.Tag] = true
					} else {
						segRate := float64(e.Hits) / float64(e.Visible)
						if segRate < GateMinVisibleHitRate {
							clipFails = append(clipFails, fmt.Sprintf("clip %q: segment %s [%d,%d] hit rate %.4f < %.2f (%d/%d)", clip.ID, seg.Tag, seg.StartFrame, seg.EndFrame, segRate, GateMinVisibleHitRate, e.Hits, e.Visible))
							failedSegmentTags[seg.Tag] = true
						}
					}
				}
			}

			// Marked regression clip `reg` without independent center reference is evaluated for
			// 4/4 rep counting and auto-calibration only, never as markerless localization proof.
			isMarkedRegWithoutRef := clip.ID == "reg" && clip.Split == SplitRegression && strings.TrimSpace(clip.ReferenceGTPath) == "" && res.ReadableVisibleFrames == 0
			if clip.ExpectedReps > 0 && !isMarkedRegWithoutRef {
				if res.ReadableVisibleFrames > clip.FrameCount {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: readable_visible_frames %d exceeds frame_count %d", clip.ID, res.ReadableVisibleFrames, clip.FrameCount))
				}
				if res.ReadableVisibleFrames <= 0 {
					msg := fmt.Sprintf("clip %q: readable_visible_frames must be > 0", clip.ID)
					clipFails = append(clipFails, msg)
					summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
				} else if res.MeasuredConfirmedHits < 0 || res.MeasuredConfirmedHits > res.ReadableVisibleFrames {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: invalid measured_confirmed_hits %d for %d readable visible frames", clip.ID, res.MeasuredConfirmedHits, res.ReadableVisibleFrames))
				} else {
					hitRate := float64(res.MeasuredConfirmedHits) / float64(res.ReadableVisibleFrames)
					if hitRate < GateMinVisibleHitRate {
						clipFails = append(clipFails, fmt.Sprintf("clip %q: measured confirmed hit rate %.4f < %.2f (%d/%d)", clip.ID, hitRate, GateMinVisibleHitRate, res.MeasuredConfirmedHits, res.ReadableVisibleFrames))
					}
					if res.VisibleHitRate > 0 && math.Abs(res.VisibleHitRate-hitRate) > 0.005 {
						clipFails = append(clipFails, fmt.Sprintf("clip %q: reported visible_hit_rate %.4f disagrees with measured_confirmed_hits/readable_visible_frames %.4f", clip.ID, res.VisibleHitRate, hitRate))
					}
				}

				// First obvious motion lock latency <= 1.0s; unexecuted lock must never pass with 0s.
				if !res.FirstMotionLockTested {
					msg := fmt.Sprintf("clip %q: first-motion lock test missing or never locked", clip.ID)
					clipFails = append(clipFails, msg)
					summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
				} else if !finiteFloat(res.FirstMotionLockSec) || res.FirstMotionLockSec < 0 || res.FirstMotionLockSec > GateMaxFirstMotionLockSec {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: first-motion lock %.3fs exceeds %.1fs limit", clip.ID, res.FirstMotionLockSec, GateMaxFirstMotionLockSec))
				}
			}

			// Occlusion re-acquisition latency <= 0.5s.
			needsOcclusion := clip.HasTag(SceneNaturalOcclusion)
			if res.OcclusionRecoveryTested {
				hasOcclusionTested = true
				if !finiteFloat(res.OcclusionRecoverySec) || res.OcclusionRecoverySec < 0 || res.OcclusionRecoverySec > GateMaxOcclusionRecoverySec {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: occlusion recovery %.3fs exceeds %.1fs limit", clip.ID, res.OcclusionRecoverySec, GateMaxOcclusionRecoverySec))
				}
			} else if needsOcclusion {
				msg := fmt.Sprintf("clip %q: occlusion recovery test missing for natural_occlusion clip", clip.ID)
				clipFails = append(clipFails, msg)
				summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
			}

			// Injected mislock correction latency <= 1.0s.
			if res.MislockInjectionTested {
				hasMislockTested = true
				if !finiteFloat(res.MislockRecoverySec) || res.MislockRecoverySec < 0 || res.MislockRecoverySec > GateMaxMislockRecoverySec {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: mislock recovery %.3fs exceeds %.1fs limit", clip.ID, res.MislockRecoverySec, GateMaxMislockRecoverySec))
				}
			} else if clip.Injection != nil {
				msg := fmt.Sprintf("clip %q: mislock injection configured at frame %d but recovery test was not recorded", clip.ID, clip.Injection.Frame)
				clipFails = append(clipFails, msg)
				summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
			}

			// Rep counting & zero-rep negative checks.
			expectedReps := clip.ExpectedReps
			if expectedReps == 0 {
				if res.DetectedReps != 0 || res.FalseReps != 0 || res.MissedReps != 0 || res.DuplicateReps != 0 {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: zero-rep sample failed (detected=%d, false=%d, missed=%d, duplicate=%d)", clip.ID, res.DetectedReps, res.FalseReps, res.MissedReps, res.DuplicateReps))
				}
			} else {
				if res.DetectedReps != expectedReps {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: detected reps %d != expected %d", clip.ID, res.DetectedReps, expectedReps))
				}
				if res.MissedReps != 0 || res.DuplicateReps != 0 || res.FalseReps != 0 {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: non-zero rep errors (missed=%d, duplicate=%d, false=%d)", clip.ID, res.MissedReps, res.DuplicateReps, res.FalseReps))
				}
			}
			if res.ConcentricFalseSwitches != 0 {
				clipFails = append(clipFails, fmt.Sprintf("clip %q: concentric_false_switches=%d (must be 0)", clip.ID, res.ConcentricFalseSwitches))
			}

			// Mandatory regression / dev baseline clips strictly bound to their split.
			switch {
			case clip.ID == "reg" && clip.Split == SplitRegression:
				hasRegBenchmark = true
				if expectedReps != 4 || res.DetectedReps != 4 {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: reg benchmark requires 4/4 reps, got %d/%d", clip.ID, res.DetectedReps, expectedReps))
				}
			case clip.ID == "gym" && clip.Split == SplitDev:
				hasGymBenchmark = true
				if expectedReps != 5 || res.DetectedReps != 5 {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: gym benchmark requires 5/5 reps, got %d/%d", clip.ID, res.DetectedReps, expectedReps))
				}
			case clip.Split == SplitDev && (clip.ID == "blind" || clip.ID == "blind_dev"):
				hasBlindDevBenchmark = true
				if expectedReps != 5 || res.DetectedReps != 5 {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: blind(dev) benchmark requires 5/5 reps, got %d/%d", clip.ID, res.DetectedReps, expectedReps))
				}
			}

			// Auto-calibration check.
			if res.AutoScaleTested {
				hasAutoScaleTested = true
				if !res.AutoScalePassed || !finiteFloat(res.AutoScalePixelsPerMeter) || res.AutoScalePixelsPerMeter <= 0 {
					clipFails = append(clipFails, fmt.Sprintf("clip %q: auto-scale calibration failed (passed=%v, px_per_m=%v)", clip.ID, res.AutoScalePassed, res.AutoScalePixelsPerMeter))
				}
			} else if clip.RequireAutoScale || (clip.Split == SplitBlind && clip.ExpectedReps > 0) || (clip.ID == "reg" && clip.Split == SplitRegression) || (clip.ID == "gym" && clip.Split == SplitDev) || (clip.Split == SplitDev && (clip.ID == "blind" || clip.ID == "blind_dev")) {
				msg := fmt.Sprintf("clip %q: auto-scale calibration test missing", clip.ID)
				clipFails = append(clipFails, msg)
				summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
			}
		}

		if len(clipFails) == 0 {
			summary.ClipPassed[clip.ID] = true
			summary.PassedClips++
			if clip.ExpectedReps == 0 {
				hasZeroRepNegative = true
			}
		} else {
			summary.ClipPassed[clip.ID] = false
			summary.ClipFailures[clip.ID] = clipFails
			summary.Failures = append(summary.Failures, clipFails...)
			if clip.Split == SplitBlind && clip.ExpectedReps > 0 {
				for _, tag := range clip.SceneTags {
					blindSceneFailed[tag] = true
				}
				for _, seg := range clip.Segments {
					blindSceneFailed[seg.Tag] = true
				}
				for tag := range failedSegmentTags {
					blindSceneFailed[tag] = true
				}
			}
		}
	}

	// Enforce mandatory baseline benchmark presence.
	if !hasRegBenchmark {
		msg := "missing required reg (regression split, 4/4) benchmark clip"
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		summary.Failures = append(summary.Failures, msg)
	}
	if !hasGymBenchmark {
		msg := "missing required gym (dev split, 5/5) benchmark clip"
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		summary.Failures = append(summary.Failures, msg)
	}
	if !hasBlindDevBenchmark {
		msg := "missing required blind(dev) (dev split, 5/5) benchmark clip"
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		summary.Failures = append(summary.Failures, msg)
	}
	if !hasZeroRepNegative {
		msg := "missing required passing zero-rep negative clip verification"
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		summary.Failures = append(summary.Failures, msg)
	}
	if !hasOcclusionTested {
		msg := "missing required occlusion recovery verification"
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		summary.Failures = append(summary.Failures, msg)
	}
	if !hasMislockTested {
		msg := "missing required mislock injection recovery verification"
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		summary.Failures = append(summary.Failures, msg)
	}
	if !hasAutoScaleTested {
		msg := "missing required auto-scale calibration verification"
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		summary.Failures = append(summary.Failures, msg)
	}

	// Enforce mandatory blind-split scene coverage and pass status.
	for _, scene := range requiredBlindScenes {
		if !blindScenePresent[scene] {
			summary.MissingRequiredScenes = append(summary.MissingRequiredScenes, scene)
			summary.Failures = append(summary.Failures, fmt.Sprintf("blind split missing required scene %q", scene))
		} else if blindSceneFailed[scene] {
			summary.Failures = append(summary.Failures, fmt.Sprintf("blind split scene %q did not pass all clips/segments", scene))
		}
	}
	hasLowOrBacklight := blindScenePresent[SceneLightingLow] || blindScenePresent[SceneLightingBacklight]
	if !hasLowOrBacklight {
		summary.MissingLightingCondition = true
		summary.Failures = append(summary.Failures, "blind split missing required challenging lighting scene (lighting_low or lighting_backlight)")
	} else {
		lowOK := blindScenePresent[SceneLightingLow] && !blindSceneFailed[SceneLightingLow]
		backlightOK := blindScenePresent[SceneLightingBacklight] && !blindSceneFailed[SceneLightingBacklight]
		if !lowOK && !backlightOK {
			summary.Failures = append(summary.Failures, "blind split challenging lighting scene (lighting_low / lighting_backlight) failed")
		}
	}

	// Enforce on-board real-time performance requirements across every round and aggregate.
	if boardPerf == nil {
		msg := "missing required on-board performance metrics (3 rounds 640x480@30FPS)"
		summary.MissingRequiredChecks = append(summary.MissingRequiredChecks, msg)
		summary.Failures = append(summary.Failures, msg)
	} else {
		if boardPerf.RoundsCompleted < GateMinBoardPerfRounds {
			summary.Failures = append(summary.Failures, fmt.Sprintf("board perf rounds_completed=%d < %d", boardPerf.RoundsCompleted, GateMinBoardPerfRounds))
		}
		if len(boardPerf.Rounds) != boardPerf.RoundsCompleted {
			summary.Failures = append(summary.Failures, fmt.Sprintf("board perf rounds len=%d != rounds_completed=%d", len(boardPerf.Rounds), boardPerf.RoundsCompleted))
		}
		var (
			minRoundFPS   = math.Inf(1)
			maxRoundP95   = 0.0
			maxRoundRSS   = 0.0
			sumRoundDrops = 0
			anyBacklog    = false
		)
		for i := range boardPerf.Rounds {
			r := &boardPerf.Rounds[i]
			checkBoardMetrics(&summary, fmt.Sprintf("board perf round %d", i+1), r)
			if r.ActualFPS < minRoundFPS {
				minRoundFPS = r.ActualFPS
			}
			if r.SteadyP95MS > maxRoundP95 {
				maxRoundP95 = r.SteadyP95MS
			}
			if r.PeakRSSMB > maxRoundRSS {
				maxRoundRSS = r.PeakRSSMB
			}
			sumRoundDrops += r.ActiveFrameDrops
			anyBacklog = anyBacklog || r.SustainedBacklog
		}
		checkBoardMetrics(&summary, "board perf aggregate", boardPerf)
		if len(boardPerf.Rounds) > 0 {
			if boardPerf.ActualFPS > minRoundFPS+1e-6 {
				summary.Failures = append(summary.Failures, fmt.Sprintf("board perf aggregate actual_fps=%.2f exceeds slowest round %.2f", boardPerf.ActualFPS, minRoundFPS))
			}
			if boardPerf.SteadyP95MS+1e-6 < maxRoundP95 {
				summary.Failures = append(summary.Failures, fmt.Sprintf("board perf aggregate steady_p95_ms=%.2f is better than worst round %.2f", boardPerf.SteadyP95MS, maxRoundP95))
			}
			if boardPerf.PeakRSSMB+1e-6 < maxRoundRSS {
				summary.Failures = append(summary.Failures, fmt.Sprintf("board perf aggregate peak_rss_mb=%.2f is lower than worst round %.2f", boardPerf.PeakRSSMB, maxRoundRSS))
			}
			if boardPerf.ActiveFrameDrops < sumRoundDrops {
				summary.Failures = append(summary.Failures, fmt.Sprintf("board perf aggregate active_frame_drops=%d < sum of rounds %d", boardPerf.ActiveFrameDrops, sumRoundDrops))
			}
			if anyBacklog && !boardPerf.SustainedBacklog {
				summary.Failures = append(summary.Failures, "board perf aggregate sustained_backlog=false disagrees with per-round backlog")
			}
		}
	}

	sort.Slice(summary.MissingRequiredScenes, func(i, j int) bool {
		return summary.MissingRequiredScenes[i] < summary.MissingRequiredScenes[j]
	})
	summary.Passed = len(summary.Failures) == 0 && len(summary.MissingRequiredChecks) == 0
	return summary
}

func checkBoardMetrics(summary *GateSummary, label string, bp *BoardPerfMetrics) {
	if bp.Width != GateBoardWidth || bp.Height != GateBoardHeight {
		summary.Failures = append(summary.Failures, fmt.Sprintf("%s resolution %dx%d != %dx%d", label, bp.Width, bp.Height, GateBoardWidth, GateBoardHeight))
	}
	if !finiteFloat(bp.TargetFPS) || bp.TargetFPS < GateBoardMinFPS {
		summary.Failures = append(summary.Failures, fmt.Sprintf("%s target_fps=%.2f < %.1f", label, bp.TargetFPS, GateBoardMinFPS))
	}
	if !finiteFloat(bp.ActualFPS) || bp.ActualFPS < GateBoardMinFPS {
		summary.Failures = append(summary.Failures, fmt.Sprintf("%s actual_fps=%.2f < %.1f", label, bp.ActualFPS, GateBoardMinFPS))
	}
	if !bp.RealtimePaced {
		summary.Failures = append(summary.Failures, fmt.Sprintf("%s replay must be real-time paced", label))
	}
	if bp.SustainedBacklog {
		summary.Failures = append(summary.Failures, fmt.Sprintf("%s reported sustained frame backlog", label))
	}
	if bp.ActiveFrameDrops != 0 {
		summary.Failures = append(summary.Failures, fmt.Sprintf("%s active_frame_drops=%d (must be 0)", label, bp.ActiveFrameDrops))
	}
	if !finiteFloat(bp.SteadyP95MS) || bp.SteadyP95MS <= 0 || bp.SteadyP95MS > GateMaxSteadyP95MS {
		summary.Failures = append(summary.Failures, fmt.Sprintf("%s steady_p95_ms=%.2f out of (0, %.1f]", label, bp.SteadyP95MS, GateMaxSteadyP95MS))
	}
	if !finiteFloat(bp.PeakRSSMB) || bp.PeakRSSMB <= 0 || bp.PeakRSSMB > GateMaxPeakRSSMB {
		summary.Failures = append(summary.Failures, fmt.Sprintf("%s peak_rss_mb=%.2f out of (0, %.1f]", label, bp.PeakRSSMB, GateMaxPeakRSSMB))
	}
}
