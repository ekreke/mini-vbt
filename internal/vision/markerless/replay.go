package markerless

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/ekreke/mini-vbt/internal/kinematics"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
)

const (
	// firstLockStreakFrames is the minimum consecutive confirmed hit frames required to
	// count initial lock acquisition as stable.
	firstLockStreakFrames = 5
	// recoveryStreakFrames is the minimum consecutive confirmed hit frames required to
	// count occlusion or mislock re-acquisition as stable (clamped to remaining frames at EOF).
	recoveryStreakFrames = 3
	// maxKeyFailureFrames caps per-clip key failure diagnostic entries.
	maxKeyFailureFrames = 20
)

// KeyFailureFrame summarizes one notable localization or state-machine failure frame for diagnostics.
type KeyFailureFrame struct {
	Frame   int     `json:"frame"`
	Seconds float64 `json:"seconds"`
	State   string  `json:"state"`
	Reason  string  `json:"reason"`
	ErrPx   float64 `json:"err_px,omitempty"`
	RefD    float64 `json:"ref_d,omitempty"`
	TrackID int     `json:"track_id,omitempty"`
}

// FrameScoreRecord captures per-frame tracker output for pure metric computation shared by tests and CLI.
type FrameScoreRecord struct {
	FrameIndex            int
	TimestampNS           int64
	State                 TrackingState
	VelocityValid         bool
	Measured              bool
	Confirmed             bool
	PredX                 float64
	PredY                 float64
	TrackID               int
	ConcentricFalseSwitch bool
}

func loadPTSFile(path string) ([]int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var out []int64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		sec, err := strconv.ParseFloat(line, 64)
		if err != nil {
			return nil, fmt.Errorf("parse pts %q: %w", line, err)
		}
		ts := int64(math.Round(sec * 1e9))
		if !finite(sec) || ts < 0 || (len(out) > 0 && ts <= out[len(out)-1]) {
			return nil, fmt.Errorf("invalid or non-monotonic timestamp at frame %d", len(out))
		}
		out = append(out, ts)
	}
	return out, sc.Err()
}

func loadRefFile(path string) ([]FrameReferenceGT, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var refs []FrameReferenceGT
	sc := bufio.NewScanner(f)
	idx := 0
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) != 3 {
			return nil, fmt.Errorf("invalid reference row %d", idx)
		}
		cx, err1 := strconv.ParseFloat(fields[0], 64)
		cy, err2 := strconv.ParseFloat(fields[1], 64)
		d, err3 := strconv.ParseFloat(fields[2], 64)
		if !finite(cx) || !finite(cy) || !finite(d) || d < 0 || err1 != nil || err2 != nil || err3 != nil {
			return nil, fmt.Errorf("invalid ref line %d: %q", idx, sc.Text())
		}
		refs = append(refs, FrameReferenceGT{
			FrameIndex: idx,
			CenterX:    cx,
			CenterY:    cy,
			DiameterPx: d,
			Visible:    d > 0,
			Readable:   d > 0,
		})
		idx++
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return refs, nil
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// boardPosePerson matches the flat JSON schema emitted by scripts/export_board_poses.py
// as well as the internal PersonCandidate schema.
type boardPosePerson struct {
	// Flat schema from export_board_poses.py.
	PersonID  *int             `json:"person_id,omitempty"`
	X1        *float64         `json:"x1,omitempty"`
	Y1        *float64         `json:"y1,omitempty"`
	X2        *float64         `json:"x2,omitempty"`
	Y2        *float64         `json:"y2,omitempty"`
	Keypoints []model.Keypoint `json:"keypoints,omitempty"`

	// Internal PersonCandidate schema.
	ID            int                 `json:"id"`
	Box           *model.DetectionBox `json:"box,omitempty"`
	Score         float64             `json:"score"`
	LeftShoulder  model.Keypoint      `json:"left_shoulder,omitempty"`
	RightShoulder model.Keypoint      `json:"right_shoulder,omitempty"`
	LeftWrist     model.Keypoint      `json:"left_wrist,omitempty"`
	RightWrist    model.Keypoint      `json:"right_wrist,omitempty"`
	Pose          *model.PoseResult   `json:"pose,omitempty"`
}

func (p boardPosePerson) toPersonCandidate(timestampNS int64) PersonCandidate {
	out := PersonCandidate{
		ID:            p.ID,
		Score:         p.Score,
		LeftShoulder:  p.LeftShoulder,
		RightShoulder: p.RightShoulder,
		LeftWrist:     p.LeftWrist,
		RightWrist:    p.RightWrist,
		Pose:          p.Pose,
	}
	if p.PersonID != nil {
		out.ID = *p.PersonID
	}
	if p.Box != nil {
		out.Box = *p.Box
	} else if p.X1 != nil && p.Y1 != nil && p.X2 != nil && p.Y2 != nil {
		out.Box = model.DetectionBox{
			Label:      "person",
			X1:         *p.X1,
			Y1:         *p.Y1,
			X2:         *p.X2,
			Y2:         *p.Y2,
			Confidence: p.Score,
		}
	}
	if len(p.Keypoints) > 0 {
		if out.Pose == nil {
			kps := make([]model.Keypoint, len(p.Keypoints))
			copy(kps, p.Keypoints)
			out.Pose = &model.PoseResult{
				TimestampNS: timestampNS,
				Topology:    model.PoseTopologyCOCO17,
				Keypoints:   kps,
				Score:       p.Score,
			}
		}
		for _, kp := range p.Keypoints {
			if kp.Confidence <= 0 {
				continue
			}
			switch kp.ID {
			case 5:
				if out.LeftShoulder.Confidence <= 0 {
					out.LeftShoulder = kp
				}
			case 6:
				if out.RightShoulder.Confidence <= 0 {
					out.RightShoulder = kp
				}
			case 9:
				if out.LeftWrist.Confidence <= 0 {
					out.LeftWrist = kp
				}
			case 10:
				if out.RightWrist.Confidence <= 0 {
					out.RightWrist = kp
				}
			}
		}
	}
	return out
}

type poseRow struct {
	Frame  int               `json:"frame_index"`
	Time   int64             `json:"timestamp_ns"`
	People []boardPosePerson `json:"people"`
	parsed []PersonCandidate
}

func (p *poseRow) prepare() {
	p.parsed = p.parsed[:0]
	for _, raw := range p.People {
		p.parsed = append(p.parsed, raw.toPersonCandidate(p.Time))
	}
}

func (p *poseRow) DetectPeople(_ *model.Frame) ([]PersonCandidate, error) {
	return p.parsed, nil
}

// ParseBoardPoseJSONLRow parses one JSONL line emitted by scripts/export_board_poses.py
// (or internal PersonCandidate JSON) into frame index, timestamp, and PersonCandidates.
func ParseBoardPoseJSONLRow(line []byte) (int, int64, []PersonCandidate, error) {
	row := poseRow{Frame: -1, Time: -1}
	if err := json.Unmarshal(line, &row); err != nil {
		return -1, -1, nil, err
	}
	row.prepare()
	out := make([]PersonCandidate, len(row.parsed))
	copy(out, row.parsed)
	return row.Frame, row.Time, out, nil
}

// findStableHitStart returns the starting frame index >= fromIdx of the first contiguous
// run of `need` hit frames (clamped if fewer than `need` frames remain and all remaining frames hit).
func findStableHitStart(hits []bool, fromIdx, need int) int {
	if fromIdx < 0 {
		fromIdx = 0
	}
	if fromIdx >= len(hits) {
		return -1
	}
	if need <= 1 {
		for i := fromIdx; i < len(hits); i++ {
			if hits[i] {
				return i
			}
		}
		return -1
	}
	streak := 0
	for i := fromIdx; i < len(hits); i++ {
		if hits[i] {
			streak++
			if streak >= need {
				return i - need + 1
			}
		} else {
			streak = 0
		}
	}
	// Allow a short tail right before EOF to count only if it starts at fromIdx and every remaining frame hits.
	rem := len(hits) - fromIdx
	if rem > 0 && rem < need && streak == rem {
		return fromIdx
	}
	return -1
}

// ScoreReplayFrames computes ClipEvalMetrics and key failure frames from recorded per-frame outputs,
// reference ground truth, and completed rep timestamps. Both unit tests and cmd/vbt-eval share this function.
func ScoreReplayFrames(
	c ClipEntry,
	pts []int64,
	refs []FrameReferenceGT,
	records []FrameScoreRecord,
	repCompletedNS []int64,
	scale vision.ScaleCalibration,
) (ClipEvalMetrics, []KeyFailureFrame, error) {
	m := ClipEvalMetrics{
		ClipID:                  c.ID,
		Split:                   c.Split,
		ExpectedReps:            c.ExpectedReps,
		AutoScaleTested:         true,
		AutoScalePassed:         scale.Valid && !scale.Manual && finite(scale.PixelsPerMeter) && scale.PixelsPerMeter > 0,
		AutoScalePixelsPerMeter: scale.PixelsPerMeter,
	}
	if len(pts) == 0 || len(records) != len(pts) {
		return m, nil, fmt.Errorf("%s: pts (%d) and frame records (%d) length mismatch", c.ID, len(pts), len(records))
	}
	if len(refs) > 0 && len(refs) != len(pts) {
		return m, nil, fmt.Errorf("%s: reference length %d != pts length %d", c.ID, len(refs), len(pts))
	}

	onset := -1
	if c.MotionFrame != nil {
		onset = *c.MotionFrame
		if onset < 0 || onset >= len(pts) {
			return m, nil, fmt.Errorf("%s: invalid motion_frame %d for %d frames", c.ID, onset, len(pts))
		}
	}

	hits := make([]bool, len(pts))
	var lockedErrs []float64
	var keyFails []KeyFailureFrame
	firstVisibleRefIdx := -1
	firstConfirmedLockIdx := -1

	for i, rec := range records {
		if rec.ConcentricFalseSwitch {
			m.ConcentricFalseSwitches++
		}
		if rec.Measured && rec.Confirmed && firstConfirmedLockIdx < 0 {
			firstConfirmedLockIdx = i
		}
		if len(refs) == 0 {
			continue
		}
		gt := refs[i]
		if !gt.Readable || !gt.Visible {
			continue
		}
		if firstVisibleRefIdx < 0 {
			firstVisibleRefIdx = i
		}
		if onset < 0 && math.Abs(gt.CenterY-refs[firstVisibleRefIdx].CenterY) >= math.Max(6.0, 0.12*gt.DiameterPx) {
			onset = i
		}
		m.ReadableVisibleFrames++
		if firstConfirmedLockIdx >= 0 {
			m.PostLockReadableFrames++
		}
		isHit := gt.IsHit(rec.PredX, rec.PredY, rec.Measured, rec.Confirmed)
		hits[i] = isHit
		var errPx float64
		if rec.Measured && rec.Confirmed {
			errPx = math.Hypot(rec.PredX-gt.CenterX, rec.PredY-gt.CenterY)
			lockedErrs = append(lockedErrs, errPx)
		} else {
			m.UnconfirmedOrPredictedCount++
		}
		if isHit {
			m.MeasuredConfirmedHits++
			if firstConfirmedLockIdx >= 0 {
				m.PostLockMeasuredHits++
			}
		} else if len(keyFails) < maxKeyFailureFrames {
			reason := "center_error"
			if !rec.Measured || !rec.Confirmed {
				reason = "not_locked_or_unconfirmed"
			}
			keyFails = append(keyFails, KeyFailureFrame{
				Frame:   i,
				Seconds: float64(pts[i]) / 1e9,
				State:   rec.State.String(),
				Reason:  reason,
				ErrPx:   errPx,
				RefD:    gt.DiameterPx,
				TrackID: rec.TrackID,
			})
		}
	}

	if m.ReadableVisibleFrames > 0 {
		m.VisibleHitRate = float64(m.MeasuredConfirmedHits) / float64(m.ReadableVisibleFrames)
	}
	if m.PostLockReadableFrames > 0 {
		m.PostLockHitRate = float64(m.PostLockMeasuredHits) / float64(m.PostLockReadableFrames)
	}
	if len(lockedErrs) > 0 {
		var sum float64
		for _, e := range lockedErrs {
			sum += e
		}
		m.MeanErrorPx = sum / float64(len(lockedErrs))
		sort.Float64s(lockedErrs)
		p95Idx := int(math.Ceil(0.95*float64(len(lockedErrs)))) - 1
		if p95Idx < 0 {
			p95Idx = 0
		}
		m.P95ErrorPx = lockedErrs[p95Idx]
	}

	// First obvious motion lock latency: anchored at onset so an early transient lock that
	// later dropped before motion started is never falsely credited with 0.0s latency.
	if len(refs) > 0 && onset >= 0 {
		lockAt := findStableHitStart(hits, onset, firstLockStreakFrames)
		if lockAt >= 0 {
			m.FirstMotionLockTested = true
			m.FirstMotionLockSec = math.Max(0, float64(pts[lockAt]-pts[onset])/1e9)
		}
	}

	// Injected mislock recovery check.
	if inj := c.Injection; inj != nil {
		if inj.Frame < 1 || inj.Frame >= len(pts) || len(refs) == 0 {
			return m, keyFails, fmt.Errorf("%s: bad mislock injection input", c.ID)
		}
		gt := refs[inj.Frame]
		if !gt.Visible || !gt.Readable || gt.IsHit(inj.Candidate.CX, inj.Candidate.CY, true, true) {
			return m, keyFails, fmt.Errorf("%s: injected mislock must be off target at readable visible frame %d", c.ID, inj.Frame)
		}
		recIdx := findStableHitStart(hits, inj.Frame, recoveryStreakFrames)
		if recIdx >= 0 {
			m.MislockInjectionTested = true
			m.MislockRecoverySec = float64(pts[recIdx]-pts[inj.Frame]) / 1e9
		} else {
			// Explicitly leave MislockInjectionTested false so strict gate fails with missing recovery.
			m.MislockInjectionTested = false
			m.MislockRecoverySec = 0
		}
	}

	// Rep counting and timestamp-matched rep windows.
	m.DetectedReps = len(repCompletedNS)
	if c.ExpectedReps == 0 {
		m.FalseReps = len(repCompletedNS)
	} else if len(c.RepWindows) > 0 {
		used := make([]bool, len(repCompletedNS))
		last := -1
		for _, win := range c.RepWindows {
			if win[0] <= last || win[1] < win[0] || win[1] >= len(pts) {
				return m, keyFails, fmt.Errorf("%s: invalid or overlapping rep window %v", c.ID, win)
			}
			last = win[1]
			matched := false
			for j, completedNS := range repCompletedNS {
				if completedNS >= pts[win[0]] && completedNS <= pts[win[1]] {
					used[j] = true
					if matched {
						m.DuplicateReps++
					}
					matched = true
				}
			}
			if !matched {
				m.MissedReps++
			}
		}
		for _, ok := range used {
			if !ok {
				m.FalseReps++
			}
		}
	}

	// Independent per-segment scoring.
	for _, seg := range c.Segments {
		if seg.StartFrame < 0 || seg.EndFrame >= len(pts) || seg.StartFrame > seg.EndFrame {
			return m, keyFails, fmt.Errorf("%s: invalid segment %v", c.ID, seg)
		}
		if len(refs) == 0 && c.ExpectedReps > 0 {
			return m, keyFails, fmt.Errorf("%s: segment %v requires reference GT", c.ID, seg)
		}
		e := SegmentScore{SceneSegment: seg}
		for i := seg.StartFrame; i <= seg.EndFrame; i++ {
			if i < len(refs) && refs[i].Readable && refs[i].Visible {
				e.Visible++
				if hits[i] {
					e.Hits++
				}
			}
		}
		if seg.Tag == SceneNaturalOcclusion {
			if seg.EndFrame+1 < len(pts) {
				recIdx := findStableHitStart(hits, seg.EndFrame+1, recoveryStreakFrames)
				if recIdx >= 0 {
					delay := float64(pts[recIdx]-pts[seg.EndFrame+1]) / 1e9
					e.RecoverySec = &delay
					if !m.OcclusionRecoveryTested || delay > m.OcclusionRecoverySec {
						m.OcclusionRecoverySec = delay
					}
					m.OcclusionRecoveryTested = true
				}
			}
		}
		m.Segments = append(m.Segments, e)
	}

	return m, keyFails, nil
}

// ReplayClip runs the real coordinator and engine. Reference labels are consumed only by scoring.
func ReplayClip(c ClipEntry, out io.Writer, perf *BoardPerfMetrics) (ClipEvalMetrics, error) {
	m, _, err := ReplayClipWithDiagnostics(c, out, perf)
	return m, err
}

// ReplayClipWithDiagnostics runs the real coordinator and engine and returns both ClipEvalMetrics
// and up to 20 key failure frames for diagnostic inspection.
func ReplayClipWithDiagnostics(c ClipEntry, out io.Writer, perf *BoardPerfMetrics) (ClipEvalMetrics, []KeyFailureFrame, error) {
	m := ClipEvalMetrics{ClipID: c.ID, Split: c.Split, ExpectedReps: c.ExpectedReps}
	pts, err := loadPTSFile(c.PTSPath)
	if err != nil {
		return m, nil, err
	}
	if len(pts) != c.FrameCount || len(pts) == 0 || c.Width <= 0 || c.Width > 4096 || c.Height <= 0 || c.Height > 4096 {
		return m, nil, fmt.Errorf("%s: invalid dimensions (%dx%d) or PTS count (%d != %d)", c.ID, c.Width, c.Height, len(pts), c.FrameCount)
	}
	var refs []FrameReferenceGT
	if c.ReferenceGTPath != "" {
		refs, err = loadRefFile(c.ReferenceGTPath)
		if err != nil {
			return m, nil, err
		}
		if len(refs) != len(pts) {
			return m, nil, fmt.Errorf("%s: reference length %d != pts length %d", c.ID, len(refs), len(pts))
		}
	} else if c.Split != SplitRegression && c.ExpectedReps > 0 {
		return m, nil, fmt.Errorf("%s: missing reference GT for unmarked clip", c.ID)
	}

	f, err := os.Open(c.VideoPath)
	if err != nil {
		return m, nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return m, nil, err
	}
	frameBytes := c.Width * c.Height * 3
	if info.Size() != int64(frameBytes)*int64(len(pts)) {
		return m, nil, fmt.Errorf("%s: RGB byte length %d != expected %d (%d frames)", c.ID, info.Size(), int64(frameBytes)*int64(len(pts)), len(pts))
	}

	var poses *json.Decoder
	var row poseRow
	var provider PersonProvider
	if c.PosePath != "" {
		p, err := os.Open(c.PosePath)
		if err != nil {
			return m, nil, err
		}
		defer p.Close()
		poses = json.NewDecoder(p)
		provider = &row
	}

	cfg := DefaultConfig()
	cfg.EnableMultiPerson = provider != nil
	coord, err := NewCoordinator(cfg, c.Width, c.Height, provider)
	if err != nil {
		return m, nil, err
	}
	defer coord.Close()
	if perf != nil {
		if err := coord.SetAsyncGlobalSearch(true); err != nil {
			return m, nil, err
		}
	}
	var scale vision.ScaleCalibration
	tilt := model.CameraTiltCalibration{}
	tracker := vision.NewVBTTracker(scale, tilt, vision.DefaultTrackerConfig())
	setCfg := model.DefaultTrainingSetConfig()
	if c.Exercise != "" {
		setCfg.Exercise = c.Exercise
	}
	engine := kinematics.NewVBTEngine(setCfg, kinematics.DefaultVBTEngineConfig())

	buf := make([]byte, frameBytes)
	records := make([]FrameScoreRecord, len(pts))
	frame := model.Frame{
		HasSourceIndex: true,
		Width:          c.Width,
		Height:         c.Height,
		Stride:         c.Width * 3,
		Format:         model.PixelFormatRGB24,
		Data:           buf,
	}

	if out == nil {
		out = io.Discard
	}
	w := bufio.NewWriter(out)
	fmt.Fprintln(w, "frame,seconds,state,velocity_valid,x,y,r,axis_ratio,track_id,ref_x,ref_y,ref_d,err_px,hit,lifter_id,phase,velocity,reps,ms,struct_score,motion_score,total_score,cand_count")

	paceFPS := c.FPS
	if !finite(paceFPS) || paceFPS <= 0 {
		paceFPS = 30.0
	}
	framePeriod := time.Duration(math.Round(float64(time.Second) / paceFPS))

	var prevID int
	var costs []float64
	lateStreak := 0
	start := time.Now()
	for i, ts := range pts {
		if perf != nil && i > 0 {
			if wait := time.Until(start.Add(time.Duration(i) * framePeriod)); wait > 0 {
				time.Sleep(wait)
			}
		}
		tick := time.Now()
		if _, err := io.ReadFull(f, buf); err != nil {
			return m, nil, fmt.Errorf("%s: read frame %d: %w", c.ID, i, err)
		}
		frame.Seq = uint64(i + 1)
		frame.TimestampNS = ts
		frame.SourceIndex = i
		if poses != nil {
			row = poseRow{Frame: -1, Time: -1}
			if e := poses.Decode(&row); e != nil || row.Frame != i || row.Time != ts {
				return m, nil, fmt.Errorf("%s: pose row %d missing or misaligned (got frame=%d ts=%d, want frame=%d ts=%d, err=%v)", c.ID, i, row.Frame, row.Time, i, ts, e)
			}
			row.prepare()
		}
		if inj := c.Injection; inj != nil && i == inj.Frame {
			if i < 1 || coord.InjectLock(inj.Candidate, pts[i-1], i-1) == 0 {
				return m, nil, fmt.Errorf("%s: mislock injection at frame %d failed", c.ID, i)
			}
		}

		dec, e := coord.ProcessFrame(&frame, engine.LastCommittedAtNS())
		if e != nil {
			return m, nil, e
		}
		diag := coord.LastDiagnostics()
		before := engine.State().Phase
		_, st := RunPipelineStep(tracker, engine, &scale, tilt, dec, ts)
		elapsedMS := time.Since(tick).Seconds() * 1000.0

		if perf != nil {
			perf.FramesProcessed++
			if i == 0 {
				perf.ColdStartMS = elapsedMS
			} else {
				costs = append(costs, elapsedMS)
			}
			if diag.ReevalTriggered || diag.GlobalSearchRan {
				if elapsedMS > perf.ReselectPeakMS {
					perf.ReselectPeakMS = elapsedMS
				}
			}
			if time.Since(start) > time.Duration(i+1)*framePeriod {
				lateStreak++
			} else {
				lateStreak = 0
			}
			if lateStreak >= 30 {
				perf.SustainedBacklog = true
			}
		}

		locked := dec.State == StateLocked && dec.VelocityValid && dec.RealtimeBox != nil
		var x, y, r, ar, errPx float64
		var gt FrameReferenceGT
		var hit bool
		falseSwitch := false
		if locked {
			b := dec.RealtimeBox
			p := b.Center()
			x, y, r, ar = p.X, p.Y, b.Height()/2, b.Width()/b.Height()
			if prevID != 0 && prevID != dec.ActiveTrackID && before == model.PhaseConcentric {
				falseSwitch = true
			}
			prevID = dec.ActiveTrackID
		}
		if len(refs) > 0 {
			gt = refs[i]
			if gt.Readable && gt.Visible {
				if locked {
					errPx = math.Hypot(x-gt.CenterX, y-gt.CenterY)
				}
				hit = gt.IsHit(x, y, locked, locked)
			}
		}

		records[i] = FrameScoreRecord{
			FrameIndex:            i,
			TimestampNS:           ts,
			State:                 dec.State,
			VelocityValid:         dec.VelocityValid,
			Measured:              locked,
			Confirmed:             locked,
			PredX:                 x,
			PredY:                 y,
			TrackID:               dec.ActiveTrackID,
			ConcentricFalseSwitch: falseSwitch,
		}

		lid := -1
		if dec.SelectedLifter != nil {
			lid = dec.SelectedLifter.ID
		}
		fmt.Fprintf(
			w,
			"%d,%.9f,%s,%t,%.3f,%.3f,%.3f,%.3f,%d,%.2f,%.2f,%.2f,%.3f,%t,%d,%s,%.4f,%d,%.3f,%.4f,%.4f,%.4f,%d\n",
			i, float64(ts)/1e9, dec.State.String(), dec.VelocityValid,
			x, y, r, ar, dec.ActiveTrackID,
			gt.CenterX, gt.CenterY, gt.DiameterPx, errPx, hit,
			lid, st.Phase, st.InstantVelocityMPS, st.CompletedReps, elapsedMS,
			diag.StructureBreakdown.Total, diag.MotionBreakdown.Total, dec.Confidence, diag.ActiveTracks,
		)
	}

	if perf != nil {
		if len(costs) < 30 {
			return m, nil, fmt.Errorf("%s: performance sample too short (%d steady frames)", c.ID, len(costs))
		}
		totalSec := time.Since(start).Seconds()
		if totalSec > 0 {
			perf.ActualFPS = float64(len(pts)) / totalSec
		}
		sort.Float64s(costs)
		perf.SteadyP95MS = costs[int(math.Ceil(0.95*float64(len(costs))))-1]
	}

	if err := w.Flush(); err != nil {
		return m, nil, err
	}
	if poses != nil && poses.Decode(&row) != io.EOF {
		return m, nil, fmt.Errorf("%s: extra trailing pose rows", c.ID)
	}

	engine.Flush()
	reps := engine.Reps()
	repTimes := make([]int64, len(reps))
	for i, r := range reps {
		repTimes[i] = r.CompletedAtNS
	}

	return ScoreReplayFrames(c, pts, refs, records, repTimes, scale)
}
