package hal

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

// ReplayAnnotationRecord mirrors one frame line in precomputed replay annotation JSONL files
// (such as testdata/fixtures/squat_sample_annotations.jsonl).
type ReplayAnnotationRecord struct {
	FrameIndex int                  `json:"frame_index"`
	Detections []model.DetectionBox `json:"detections"`
	Pose       *model.PoseResult    `json:"pose"`
}

// NewSyntheticSquatNPU returns a deterministic MockNPU that emits physically coherent 450mm barbell
// plate detections and synchronized Halpe-26 skeleton poses following periodic raised-cosine squat reps.
// This enables end-to-end VBT, ROM, calibration, and dashboard verification in mock mode without hardware.
func NewSyntheticSquatNPU(width, height int, fps float64) *MockNPU {
	if width <= 0 {
		width = 640
	}
	if height <= 0 {
		height = 480
	}
	if fps <= 0 {
		fps = 30.0
	}

	const (
		ampM      = 0.50
		restDur   = 0.40
		eccDur    = 1.00
		holdDur   = 0.55
		basePPM   = 400.0
		plateDiam = model.DefaultPlateDiameterM
	)
	conDurations := []float64{0.75, 0.85, 0.98}

	var (
		mu       sync.Mutex
		hasStart bool
		startNS  int64
	)

	evalSquatFraction := func(frame *model.Frame) (float64, int64) {
		var tsNS int64
		if frame != nil {
			tsNS = frame.TimestampNS
			if tsNS == 0 && frame.Seq > 0 {
				tsNS = int64(float64(frame.Seq) / fps * float64(time.Second))
			}
		}
		mu.Lock()
		if !hasStart {
			hasStart = true
			startNS = tsNS
		}
		relSec := float64(tsNS-startNS) / float64(time.Second)
		mu.Unlock()
		if relSec < 0 {
			relSec = 0
		}

		// Compute total macro-cycle across the 3 concentric speed variants so VL% progresses naturally.
		totalCycle := 0.0
		for _, cd := range conDurations {
			totalCycle += restDur + eccDur + cd + holdDur
		}
		t := math.Mod(relSec, totalCycle)
		for _, cd := range conDurations {
			repDur := restDur + eccDur + cd + holdDur
			if t < repDur {
				switch {
				case t < restDur:
					return 0.0, tsNS
				case t < restDur+eccDur:
					phase := (t - restDur) / eccDur
					return 0.5 * (1.0 - math.Cos(math.Pi*phase)), tsNS
				case t < restDur+eccDur+cd:
					phase := (t - restDur - eccDur) / cd
					return 0.5 * (1.0 + math.Cos(math.Pi*phase)), tsNS
				default:
					return 0.0, tsNS
				}
			}
			t -= repDur
		}
		return 0.0, tsNS
	}

	scaleFactor := float64(height) / 480.0
	ppm := basePPM * scaleFactor
	platePx := plateDiam * ppm
	cx := float64(width) * 0.55
	topBarY := 100.0 * scaleFactor
	ampPx := ampM * ppm

	npu := NewMockNPU()
	npu.DetectFn = func(frame *model.Frame) ([]model.DetectionBox, error) {
		u, _ := evalSquatFraction(frame)
		cy := topBarY + u*ampPx
		// Slight realistic horizontal bar path drift during descent/ascent.
		driftX := 6.0 * scaleFactor * math.Sin(math.Pi*u)
		half := platePx * 0.5
		return []model.DetectionBox{
			{
				ClassID:    0,
				Label:      "barbell_plate",
				X1:         cx + driftX - half,
				Y1:         cy - half,
				X2:         cx + driftX + half,
				Y2:         cy + half,
				Confidence: 0.96,
			},
		}, nil
	}

	npu.PoseFn = func(frame *model.Frame) (*model.PoseResult, error) {
		u, tsNS := evalSquatFraction(frame)
		lerp := func(a, b float64) float64 { return a + (b-a)*u }

		// Anchor feet near bottom of frame; flex knees and drop hips below parallel at u=1 (-0.06m).
		baseX := float64(width) * 0.45
		ankleY := 440.0 * scaleFactor
		toeX := baseX + 28.0*scaleFactor
		toeY := 446.0 * scaleFactor

		lKneeX := baseX + lerp(8.0, 54.0)*scaleFactor
		rKneeX := baseX + lerp(10.0, 56.0)*scaleFactor
		lKneeY := lerp(330.0, 345.0) * scaleFactor
		rKneeY := lerp(331.0, 346.0) * scaleFactor

		lHipX := baseX + lerp(-10.0, -45.0)*scaleFactor
		rHipX := baseX + lerp(-8.0, -43.0)*scaleFactor
		lHipY := lerp(220.0, 369.0) * scaleFactor
		rHipY := lerp(221.0, 370.0) * scaleFactor

		lShX := baseX + lerp(-8.0, -20.0)*scaleFactor
		rShX := baseX + lerp(-6.0, -18.0)*scaleFactor
		lShY := lerp(120.0, 235.0) * scaleFactor
		rShY := lerp(121.0, 236.0) * scaleFactor

		lElbX := lShX - 10.0*scaleFactor
		rElbX := rShX - 10.0*scaleFactor
		lElbY := lShY + 55.0*scaleFactor
		rElbY := rShY + 55.0*scaleFactor

		kps := make([]model.Keypoint, 26)
		for i := range kps {
			kps[i] = model.Keypoint{ID: i, X: baseX, Y: lShY - 25.0*scaleFactor, Confidence: 0.90}
		}
		setKP := func(id int, x, y float64) {
			kps[id] = model.Keypoint{ID: id, X: x, Y: y, Confidence: 0.94}
		}
		setKP(5, lShX, lShY)
		setKP(6, rShX, rShY)
		setKP(7, lElbX, lElbY)
		setKP(8, rElbX, rElbY)
		setKP(11, lHipX, lHipY)
		setKP(12, rHipX, rHipY)
		setKP(13, lKneeX, lKneeY)
		setKP(14, rKneeX, rKneeY)
		setKP(15, baseX, ankleY)
		setKP(16, baseX+2.0*scaleFactor, ankleY)
		setKP(20, toeX, toeY)
		setKP(21, toeX+2.0*scaleFactor, toeY)
		setKP(22, toeX-3.0*scaleFactor, toeY+1.0*scaleFactor)
		setKP(23, toeX-1.0*scaleFactor, toeY+1.0*scaleFactor)
		setKP(24, baseX-14.0*scaleFactor, toeY)
		setKP(25, baseX-12.0*scaleFactor, toeY)

		return &model.PoseResult{
			TimestampNS: tsNS,
			Topology:    model.PoseTopologyHalpe26,
			Score:       0.94,
			Keypoints:   kps,
		}, nil
	}

	return npu
}

// ResolveReplayAnnotationsPath finds the JSONL annotation file for replayDir.
// Explicit configuredPath takes precedence; otherwise conventional companion paths are probed.
func ResolveReplayAnnotationsPath(replayDir, configuredPath string) string {
	if trimmed := strings.TrimSpace(configuredPath); trimmed != "" {
		return trimmed
	}
	dir := strings.TrimSpace(replayDir)
	if dir == "" {
		return ""
	}
	base := filepath.Base(filepath.Clean(dir))
	candidates := []string{
		filepath.Join(dir, "annotations.jsonl"),
		filepath.Join(dir, base+"_annotations.jsonl"),
		filepath.Join("testdata", "fixtures", base+"_annotations.jsonl"),
		filepath.Join(filepath.Dir(filepath.Dir(filepath.Clean(dir))), "fixtures", base+"_annotations.jsonl"),
	}
	for _, cand := range candidates {
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			return cand
		}
	}
	return ""
}

// NewReplayAnnotationNPU loads precomputed per-frame detections and poses from a JSONL file
// and uses the source index when available, including after Seek. For older frames
// with only Seq, wrap at totalFrames (or max index + 1 when totalFrames is zero).
func NewReplayAnnotationNPU(annotationsPath string, totalFrames int) (*MockNPU, error) {
	if totalFrames < 0 {
		return nil, fmt.Errorf("hal: replay annotations totalFrames must be >= 0, got %d", totalFrames)
	}
	f, err := os.Open(annotationsPath)
	if err != nil {
		return nil, fmt.Errorf("hal: open replay annotations %q: %w", annotationsPath, err)
	}
	defer f.Close()

	byIndex := make(map[int]ReplayAnnotationRecord)
	maxFrameIndex := -1
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 2*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec ReplayAnnotationRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return nil, fmt.Errorf("hal: parse replay annotation %q line %d: %w", annotationsPath, lineNo, err)
		}
		if rec.FrameIndex < 0 {
			return nil, fmt.Errorf("hal: replay annotation %q line %d has negative frame_index %d", annotationsPath, lineNo, rec.FrameIndex)
		}
		if totalFrames > 0 && rec.FrameIndex >= totalFrames {
			return nil, fmt.Errorf("hal: replay annotation %q line %d frame_index %d out of range [0, %d)", annotationsPath, lineNo, rec.FrameIndex, totalFrames)
		}
		if _, dup := byIndex[rec.FrameIndex]; dup {
			return nil, fmt.Errorf("hal: replay annotation %q line %d duplicates frame_index %d", annotationsPath, lineNo, rec.FrameIndex)
		}
		byIndex[rec.FrameIndex] = rec
		if rec.FrameIndex > maxFrameIndex {
			maxFrameIndex = rec.FrameIndex
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("hal: read replay annotations %q: %w", annotationsPath, err)
	}
	if len(byIndex) == 0 {
		return nil, fmt.Errorf("hal: replay annotations %q contains no records", annotationsPath)
	}

	cycleFrames := totalFrames
	if cycleFrames <= 0 {
		cycleFrames = maxFrameIndex + 1
	}

	lookup := func(frame *model.Frame) (ReplayAnnotationRecord, bool) {
		idx := 0
		if frame != nil && frame.HasSourceIndex {
			idx = frame.SourceIndex
		} else if frame != nil {
			idx = int(frame.Seq % uint64(cycleFrames))
		}
		rec, ok := byIndex[idx]
		return rec, ok
	}

	npu := NewMockNPU()
	npu.DetectFn = func(frame *model.Frame) ([]model.DetectionBox, error) {
		rec, ok := lookup(frame)
		if !ok || len(rec.Detections) == 0 {
			return nil, nil
		}
		out := make([]model.DetectionBox, len(rec.Detections))
		copy(out, rec.Detections)
		return out, nil
	}
	npu.PoseFn = func(frame *model.Frame) (*model.PoseResult, error) {
		var ts int64
		if frame != nil {
			ts = frame.TimestampNS
		}
		rec, ok := lookup(frame)
		if !ok || rec.Pose == nil {
			return &model.PoseResult{TimestampNS: ts}, nil
		}
		cp := *rec.Pose
		if frame != nil {
			cp.TimestampNS = frame.TimestampNS
		}
		if len(rec.Pose.Keypoints) > 0 {
			cp.Keypoints = make([]model.Keypoint, len(rec.Pose.Keypoints))
			copy(cp.Keypoints, rec.Pose.Keypoints)
		}
		return &cp, nil
	}
	return npu, nil
}
