package assemble

import (
	"context"
	"math"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/hal"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/vision"
	"github.com/ekreke/mini-vbt/internal/vision/markerless"
)

const defaultPersonKeypointMinConf = 0.25

// NPUPersonProviderConfig configures NPU-backed person detection for markerless.Coordinator.
type NPUPersonProviderConfig struct {
	NPUPoseIntervalMS     int
	EnableAsyncPose       bool
	KeypointMinConfidence float64
}

// NPUPersonProvider adapts a HAL NPU (preferring hal.MultiPoseNPU and falling back to NPU.InferPose)
// into markerless.PersonProvider with optional interval throttling and asynchronous background inference.
type NPUPersonProvider struct {
	npuMu        *sync.Mutex
	getNPU       func() hal.NPU
	intervalNS   int64
	asyncEnabled bool
	kpMinConf    float64

	mu           sync.Mutex
	cached       []markerless.PersonCandidate
	hasLastInfer bool
	lastInferTS  int64
	gen          uint64

	workerCtx    context.Context
	workerCancel context.CancelFunc
	notifyCh     chan struct{}
	hasPending   bool
	pendingFrame model.Frame
	pendingData  []byte
	pendingGen   uint64
	wg           sync.WaitGroup
	closeOnce    sync.Once
}

// NewNPUPersonProvider constructs an NPUPersonProvider backed by getNPU and guarded by npuMu.
func NewNPUPersonProvider(npuMu *sync.Mutex, getNPU func() hal.NPU, cfg NPUPersonProviderConfig) *NPUPersonProvider {
	kpMinConf := cfg.KeypointMinConfidence
	if kpMinConf <= 0 {
		kpMinConf = defaultPersonKeypointMinConf
	}
	var intervalNS int64
	if cfg.NPUPoseIntervalMS > 0 {
		intervalNS = int64(cfg.NPUPoseIntervalMS) * int64(time.Millisecond)
	}

	p := &NPUPersonProvider{
		npuMu:        npuMu,
		getNPU:       getNPU,
		intervalNS:   intervalNS,
		asyncEnabled: cfg.EnableAsyncPose,
		kpMinConf:    kpMinConf,
	}
	if p.asyncEnabled {
		p.workerCtx, p.workerCancel = context.WithCancel(context.Background())
		p.notifyCh = make(chan struct{}, 1)
		p.wg.Add(1)
		go p.RunAsyncWorker()
	}
	return p
}

// RunAsyncWorker drains the latest queued frame clone in the background so high-FPS capture loops
// never stall on NPU pose inference.
func (p *NPUPersonProvider) RunAsyncWorker() {
	defer p.wg.Done()

	var workBuf []byte
	for {
		select {
		case <-p.workerCtx.Done():
			return
		case <-p.notifyCh:
		}

		p.mu.Lock()
		if !p.hasPending {
			p.mu.Unlock()
			continue
		}
		if p.pendingGen != p.gen {
			p.hasPending = false
			p.mu.Unlock()
			continue
		}
		if p.intervalNS > 0 && p.hasLastInfer &&
			p.pendingFrame.TimestampNS >= p.lastInferTS &&
			p.pendingFrame.TimestampNS-p.lastInferTS < p.intervalNS {
			p.hasPending = false
			p.mu.Unlock()
			continue
		}

		workFrame := p.pendingFrame
		jobGen := p.pendingGen
		if cap(workBuf) < len(p.pendingData) {
			workBuf = make([]byte, len(p.pendingData))
		} else {
			workBuf = workBuf[:len(p.pendingData)]
		}
		copy(workBuf, p.pendingData)
		workFrame.Data = workBuf
		p.hasPending = false
		p.mu.Unlock()

		people, err := p.InferPeople(p.workerCtx, &workFrame)
		if err != nil {
			continue
		}

		p.mu.Lock()
		if jobGen == p.gen {
			p.cached = ClonePersonCandidates(people)
			p.hasLastInfer = true
			p.lastInferTS = workFrame.TimestampNS
		}
		p.mu.Unlock()
	}
}

// DetectPeople implements markerless.PersonProvider. In async mode it enqueues a frame copy
// without blocking and returns the latest cached people; in sync mode it enforces NPUPoseIntervalMS
// throttling and caches results across intervals.
func (p *NPUPersonProvider) DetectPeople(frame *model.Frame) ([]markerless.PersonCandidate, error) {
	if frame == nil {
		return nil, nil
	}

	if p.asyncEnabled {
		p.mu.Lock()
		if cap(p.pendingData) < len(frame.Data) {
			p.pendingData = make([]byte, len(frame.Data))
		} else {
			p.pendingData = p.pendingData[:len(frame.Data)]
		}
		copy(p.pendingData, frame.Data)
		p.pendingFrame = *frame
		p.pendingFrame.Data = p.pendingData
		p.pendingGen = p.gen
		p.hasPending = true
		cached := ClonePersonCandidates(p.cached)
		p.mu.Unlock()

		select {
		case p.notifyCh <- struct{}{}:
		default:
		}
		return cached, nil
	}

	p.mu.Lock()
	if p.intervalNS > 0 && p.hasLastInfer &&
		frame.TimestampNS >= p.lastInferTS &&
		frame.TimestampNS-p.lastInferTS < p.intervalNS {
		cached := ClonePersonCandidates(p.cached)
		p.mu.Unlock()
		return cached, nil
	}
	genBefore := p.gen
	p.mu.Unlock()

	people, err := p.InferPeople(context.Background(), frame)
	if err != nil {
		return nil, err
	}

	p.mu.Lock()
	if p.gen == genBefore {
		p.cached = ClonePersonCandidates(people)
		p.hasLastInfer = true
		p.lastInferTS = frame.TimestampNS
	}
	p.mu.Unlock()

	return ClonePersonCandidates(people), nil
}

// InferPeople executes one guarded NPU inference pass, preferring MultiPoseNPU.InferMultiPose
// and falling back to NPU.InferPose when multi-person pose is unavailable.
func (p *NPUPersonProvider) InferPeople(ctx context.Context, frame *model.Frame) ([]markerless.PersonCandidate, error) {
	if p.npuMu != nil {
		p.npuMu.Lock()
		defer p.npuMu.Unlock()
	}
	if p.getNPU == nil {
		return nil, nil
	}
	npu := p.getNPU()
	if npu == nil {
		return nil, nil
	}

	if mp, ok := npu.(hal.MultiPoseNPU); ok {
		poses, err := mp.InferMultiPose(ctx, frame)
		if err != nil {
			return nil, err
		}
		if len(poses) == 0 {
			return nil, nil
		}
		out := make([]markerless.PersonCandidate, 0, len(poses))
		for i, pp := range poses {
			out = append(out, ConvertPersonPoseToCandidate(pp, i+1, frame.Width, frame.Height, p.kpMinConf))
		}
		return out, nil
	}

	pose, err := npu.InferPose(ctx, frame)
	if err != nil || pose == nil {
		return nil, err
	}
	cand, ok := ConvertSinglePoseToCandidate(pose, frame.Width, frame.Height, p.kpMinConf)
	if !ok {
		return nil, nil
	}
	return []markerless.PersonCandidate{cand}, nil
}

// Reset invalidates cached person detections and discards any in-flight async inference results
// from prior epochs or sets.
func (p *NPUPersonProvider) Reset() {
	p.mu.Lock()
	p.gen++
	p.cached = nil
	p.hasLastInfer = false
	p.lastInferTS = 0
	p.hasPending = false
	p.mu.Unlock()
}

// Close stops the background async pose worker (if enabled) and waits for it to exit cleanly.
func (p *NPUPersonProvider) Close() {
	p.closeOnce.Do(func() {
		if p.asyncEnabled && p.workerCancel != nil {
			p.workerCancel()
			p.wg.Wait()
		}
	})
}

// ConvertPersonPoseToCandidate converts one HAL PersonPose into a markerless.PersonCandidate
// while preserving the full PoseResult for single-pass ROM evaluation.
func ConvertPersonPoseToCandidate(
	pp hal.PersonPose,
	fallbackID int,
	frameW int,
	frameH int,
	kpMinConf float64,
) markerless.PersonCandidate {
	id := pp.PersonID
	if id <= 0 {
		id = fallbackID
	}
	score := pp.Score
	if score <= 0 && pp.Pose != nil {
		score = pp.Pose.Score
	}
	if score <= 0 {
		score = pp.Box.Confidence
	}
	box := pp.Box
	if box.Label == "" {
		box.Label = "person"
	}
	if box.Confidence <= 0 {
		box.Confidence = score
	}
	cand := markerless.PersonCandidate{
		ID:    id,
		Box:   box,
		Score: score,
		Pose:  pp.Pose,
	}
	if pp.Pose != nil {
		for _, kp := range pp.Pose.Keypoints {
			if kp.Confidence <= 0 {
				continue
			}
			switch kp.ID {
			case vision.KPLeftShoulder:
				cand.LeftShoulder = kp
			case vision.KPRightShoulder:
				cand.RightShoulder = kp
			case vision.KPLeftWrist:
				cand.LeftWrist = kp
			case vision.KPRightWrist:
				cand.RightWrist = kp
			}
		}
		if cand.Box.Width() <= 0 || cand.Box.Height() <= 0 {
			if computed, ok := ComputeKeypointBox(pp.Pose.Keypoints, frameW, frameH, kpMinConf); ok {
				computed.Confidence = score
				cand.Box = computed
			}
		}
	}
	return cand
}

// ConvertSinglePoseToCandidate converts a single-person PoseResult fallback into a
// markerless.PersonCandidate with a bounding box derived from valid keypoints.
func ConvertSinglePoseToCandidate(
	pose *model.PoseResult,
	frameW int,
	frameH int,
	kpMinConf float64,
) (markerless.PersonCandidate, bool) {
	if pose == nil || len(pose.Keypoints) == 0 {
		return markerless.PersonCandidate{}, false
	}
	box, ok := ComputeKeypointBox(pose.Keypoints, frameW, frameH, kpMinConf)
	if !ok {
		return markerless.PersonCandidate{}, false
	}
	score := pose.Score
	if score <= 0 {
		score = 0.8
	}
	box.Confidence = score
	return ConvertPersonPoseToCandidate(hal.PersonPose{
		PersonID: 1,
		Box:      box,
		Score:    score,
		Pose:     pose,
	}, 1, frameW, frameH, kpMinConf), true
}

// ComputeKeypointBox computes a padded person bounding box from valid keypoints in kps.
func ComputeKeypointBox(kps []model.Keypoint, frameW, frameH int, minConf float64) (model.DetectionBox, bool) {
	if minConf <= 0 {
		minConf = defaultPersonKeypointMinConf
	}
	minX := math.Inf(1)
	minY := math.Inf(1)
	maxX := math.Inf(-1)
	maxY := math.Inf(-1)
	count := 0
	for _, kp := range kps {
		if kp.Confidence < minConf || math.IsNaN(kp.X) || math.IsInf(kp.X, 0) || math.IsNaN(kp.Y) || math.IsInf(kp.Y, 0) {
			continue
		}
		if kp.X < minX {
			minX = kp.X
		}
		if kp.X > maxX {
			maxX = kp.X
		}
		if kp.Y < minY {
			minY = kp.Y
		}
		if kp.Y > maxY {
			maxY = kp.Y
		}
		count++
	}
	if count == 0 {
		return model.DetectionBox{}, false
	}
	if maxX <= 1.0 && maxY <= 1.0 && minX >= 0 && minY >= 0 && frameW > 1 && frameH > 1 {
		minX *= float64(frameW)
		maxX *= float64(frameW)
		minY *= float64(frameH)
		maxY *= float64(frameH)
	}
	padX := math.Max(16.0, 0.15*(maxX-minX))
	padY := math.Max(16.0, 0.15*(maxY-minY))
	x1 := minX - padX
	y1 := minY - padY
	x2 := maxX + padX
	y2 := maxY + padY
	if frameW > 0 {
		if x1 < 0 {
			x1 = 0
		}
		if x2 > float64(frameW) {
			x2 = float64(frameW)
		}
	}
	if frameH > 0 {
		if y1 < 0 {
			y1 = 0
		}
		if y2 > float64(frameH) {
			y2 = float64(frameH)
		}
	}
	if x2 <= x1 || y2 <= y1 {
		return model.DetectionBox{}, false
	}
	return model.DetectionBox{
		Label: "person",
		X1:    x1,
		Y1:    y1,
		X2:    x2,
		Y2:    y2,
	}, true
}

// ClonePersonCandidates returns a shallow copy of src so callers can read candidates safely
// without racing against cache updates.
func ClonePersonCandidates(src []markerless.PersonCandidate) []markerless.PersonCandidate {
	if len(src) == 0 {
		return nil
	}
	out := make([]markerless.PersonCandidate, len(src))
	copy(out, src)
	return out
}
