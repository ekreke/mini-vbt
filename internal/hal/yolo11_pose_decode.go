package hal

import (
	"bufio"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	yolo11RegMax       = 16
	yolo11BoxChannels  = yolo11RegMax * 4
	yolo11COCOKeypts   = 17
	yolo11KptStride    = yolo11COCOKeypts * 3
	yolo11NumFPNScales = 3
)

var yolo11FPNStrides = [yolo11NumFPNScales]int{8, 16, 32}

// ResolveAXModelPath resolves a MaixCAM2 .mud descriptor or direct .axmodel path to an .axmodel file path.
// For .mud INI descriptors, it reads [basic] model_vnpu / model_npu and resolves relative paths against the .mud directory.
func ResolveAXModelPath(path string, useVNPU bool) (string, error) {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return "", errors.New("hal: axmodel path must not be empty")
	}

	ext := strings.ToLower(filepath.Ext(trimmed))
	switch ext {
	case ".axmodel":
		return filepath.Clean(trimmed), nil
	case ".mud":
		return resolveMUDModelPath(trimmed, useVNPU)
	default:
		return "", fmt.Errorf("hal: unsupported model extension %q (expected .mud or .axmodel)", ext)
	}
}

func resolveMUDModelPath(mudPath string, useVNPU bool) (string, error) {
	f, err := os.Open(mudPath)
	if err != nil {
		return "", fmt.Errorf("hal: open mud descriptor %q: %w", mudPath, err)
	}
	defer func() { _ = f.Close() }()

	var (
		section   string
		modelNPU  string
		modelVNPU string
	)

	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, ";") {
			continue
		}
		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			section = strings.ToLower(strings.TrimSpace(line[1 : len(line)-1]))
			continue
		}
		if section != "basic" {
			continue
		}
		eq := strings.IndexByte(line, '=')
		if eq <= 0 {
			continue
		}
		key := strings.ToLower(strings.TrimSpace(line[:eq]))
		val := strings.TrimSpace(line[eq+1:])
		switch key {
		case "model_npu":
			modelNPU = val
		case "model_vnpu":
			modelVNPU = val
		}
	}
	if err := scanner.Err(); err != nil {
		return "", fmt.Errorf("hal: read mud descriptor %q: %w", mudPath, err)
	}

	var chosen string
	if useVNPU {
		chosen = modelVNPU
		if chosen == "" {
			chosen = modelNPU
		}
	} else {
		chosen = modelNPU
		if chosen == "" {
			chosen = modelVNPU
		}
	}
	if chosen == "" {
		return "", fmt.Errorf("hal: mud descriptor %q has neither model_npu nor model_vnpu under [basic]", mudPath)
	}
	if filepath.IsAbs(chosen) {
		return filepath.Clean(chosen), nil
	}
	return filepath.Join(filepath.Dir(mudPath), chosen), nil
}

type yolo11Candidate struct {
	x1         float64
	y1         float64
	x2         float64
	y2         float64
	score      float64
	classID    int
	anchorIdx  int
	anchorX    int
	anchorY    int
	stride     int
	suppressed bool
}

// DecodeYOLO11Pose decodes the 4 NHWC float32 output tensors produced by the Songguo/MaixCDK
// YOLO11-Pose .axmodel into rescaled multi-person detections and COCO-17 skeletons.
//
// Expected tensor shapes for 640x480 input (supports any 32-aligned inW x inH):
//   - Det head 0 (stride 8):  [1, inH/8,  inW/8,  64+C] (e.g. [1, 60, 80, 65])
//   - Det head 1 (stride 16): [1, inH/16, inW/16, 64+C] (e.g. [1, 30, 40, 65])
//   - Det head 2 (stride 32): [1, inH/32, inW/32, 64+C] (e.g. [1, 15, 20, 65])
//   - Keypoint head:          [1, totalAnchors, 51]     (e.g. [1, 6300, 51])
//
// Keypoint decoding matches MaixCDK components/nn/include/maix_nn_yolo11.hpp (_decode_keypoints):
//
//	score = sigmoid(kp[k*3 + 2])
//	x     = (kp[k*3 + 0] * 2.0 + anchor_x) * stride
//	y     = (kp[k*3 + 1] * 2.0 + anchor_y) * stride
func DecodeYOLO11Pose(
	outputs [][]float32,
	inW, inH int,
	scaleX, scaleY, padX, padY float64,
	confTh, iouTh, kptTh float64,
	tsNS int64,
) []PersonPose {
	if len(outputs) < 4 || inW <= 0 || inH <= 0 || inW%32 != 0 || inH%32 != 0 {
		return nil
	}
	if scaleX <= 0 {
		scaleX = 1.0
	}
	if scaleY <= 0 {
		scaleY = 1.0
	}
	if confTh <= 0 {
		confTh = 0.25
	}
	if iouTh <= 0 {
		iouTh = 0.45
	}

	var (
		gridW        [yolo11NumFPNScales]int
		gridH        [yolo11NumFPNScales]int
		scaleAnchors [yolo11NumFPNScales]int
		idxStart     [yolo11NumFPNScales]int
		totalAnchors int
	)
	for s := 0; s < yolo11NumFPNScales; s++ {
		gridW[s] = inW / yolo11FPNStrides[s]
		gridH[s] = inH / yolo11FPNStrides[s]
		scaleAnchors[s] = gridW[s] * gridH[s]
		idxStart[s] = totalAnchors
		totalAnchors += scaleAnchors[s]
	}

	detTensors, kptTensor, classNum, ok := bindYOLO11PoseTensors(outputs, scaleAnchors, totalAnchors)
	if !ok {
		return nil
	}

	channels := yolo11BoxChannels + classNum
	candidates := make([]yolo11Candidate, 0, 16)

	for s := 0; s < yolo11NumFPNScales; s++ {
		feat := detTensors[s]
		nw := gridW[s]
		stride := yolo11FPNStrides[s]
		nAnchors := scaleAnchors[s]
		baseAnchor := idxStart[s]

		for a := 0; a < nAnchors; a++ {
			off := a * channels

			// Find highest-scoring class logit across [64 .. 64+classNum-1].
			bestClass := 0
			bestLogit := feat[off+yolo11BoxChannels]
			for c := 1; c < classNum; c++ {
				v := feat[off+yolo11BoxChannels+c]
				if v > bestLogit {
					bestLogit = v
					bestClass = c
				}
			}

			score := sigmoid64(float64(bestLogit))
			if score <= confTh {
				continue
			}

			var dis [4]float64
			for side := 0; side < 4; side++ {
				dis[side] = dflExpectation(feat[off+side*yolo11RegMax : off+(side+1)*yolo11RegMax])
			}

			ax := a % nw
			ay := a / nw
			strideF := float64(stride)
			x1 := (float64(ax) + 0.5 - dis[0]) * strideF
			y1 := (float64(ay) + 0.5 - dis[1]) * strideF
			x2 := (float64(ax) + 0.5 + dis[2]) * strideF
			y2 := (float64(ay) + 0.5 + dis[3]) * strideF

			candidates = append(candidates, yolo11Candidate{
				x1:        x1,
				y1:        y1,
				x2:        x2,
				y2:        y2,
				score:     score,
				classID:   bestClass,
				anchorIdx: baseAnchor + a,
				anchorX:   ax,
				anchorY:   ay,
				stride:    stride,
			})
		}
	}

	if len(candidates) == 0 {
		return nil
	}

	// Sort by confidence descending for greedy NMS.
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].score > candidates[j].score
	})

	for i := range candidates {
		if candidates[i].suppressed {
			continue
		}
		for j := i + 1; j < len(candidates); j++ {
			if candidates[j].suppressed || candidates[i].classID != candidates[j].classID {
				continue
			}
			if boxIOU(candidates[i], candidates[j]) > iouTh {
				candidates[j].suppressed = true
			}
		}
	}

	// Recover original frame bounds from model input geometry and letterbox transform.
	frameW := (float64(inW) - 2.0*padX) / scaleX
	frameH := (float64(inH) - 2.0*padY) / scaleY
	if frameW <= 0 {
		frameW = float64(inW) / scaleX
	}
	if frameH <= 0 {
		frameH = float64(inH) / scaleY
	}
	modelW := float64(inW)
	modelH := float64(inH)

	people := make([]PersonPose, 0, len(candidates))
	for _, cand := range candidates {
		if cand.suppressed {
			continue
		}

		// Clamp box to model input bounds before un-letterboxing.
		mx1 := clampFloat64(cand.x1, 0, modelW)
		my1 := clampFloat64(cand.y1, 0, modelH)
		mx2 := clampFloat64(cand.x2, 0, modelW)
		my2 := clampFloat64(cand.y2, 0, modelH)

		fx1 := clampFloat64((mx1-padX)/scaleX, 0, frameW)
		fy1 := clampFloat64((my1-padY)/scaleY, 0, frameH)
		fx2 := clampFloat64((mx2-padX)/scaleX, 0, frameW)
		fy2 := clampFloat64((my2-padY)/scaleY, 0, frameH)

		kpts := make([]model.Keypoint, yolo11COCOKeypts)
		kpBase := cand.anchorIdx * yolo11KptStride
		strideF := float64(cand.stride)
		axF := float64(cand.anchorX)
		ayF := float64(cand.anchorY)

		for k := 0; k < yolo11COCOKeypts; k++ {
			base := kpBase + k*3
			kConf := sigmoid64(float64(kptTensor[base+2]))
			if kConf < kptTh {
				kpts[k] = model.Keypoint{ID: k}
				continue
			}
			// Exact MaixCDK YOLO11-Pose NHWC formula: (raw * 2.0 + anchor) * stride.
			kxModel := (float64(kptTensor[base])*2.0 + axF) * strideF
			kyModel := (float64(kptTensor[base+1])*2.0 + ayF) * strideF
			kpts[k] = model.Keypoint{
				ID:         k,
				X:          clampFloat64((kxModel-padX)/scaleX, 0, frameW),
				Y:          clampFloat64((kyModel-padY)/scaleY, 0, frameH),
				Confidence: kConf,
			}
		}

		personID := len(people)
		people = append(people, PersonPose{
			PersonID: personID,
			Box: model.DetectionBox{
				ClassID:    cand.classID,
				Label:      "person",
				X1:         fx1,
				Y1:         fy1,
				X2:         fx2,
				Y2:         fy2,
				Confidence: cand.score,
			},
			Score: cand.score,
			Pose: &model.PoseResult{
				TimestampNS: tsNS,
				Topology:    model.PoseTopologyCOCO17,
				Keypoints:   kpts,
				Score:       cand.score,
			},
		})
	}

	return people
}

func bindYOLO11PoseTensors(
	outputs [][]float32,
	scaleAnchors [yolo11NumFPNScales]int,
	totalAnchors int,
) (dets [yolo11NumFPNScales][]float32, kpts []float32, classNum int, ok bool) {
	expectedKptLen := totalAnchors * yolo11KptStride
	kptIdx := -1
	for i, out := range outputs {
		if len(out) == expectedKptLen {
			kptIdx = i
			kpts = out
			break
		}
	}
	if kptIdx < 0 {
		return dets, nil, 0, false
	}

	var matched [yolo11NumFPNScales]bool
	for i, out := range outputs {
		if i == kptIdx || len(out) == 0 {
			continue
		}
		for s := 0; s < yolo11NumFPNScales; s++ {
			if matched[s] {
				continue
			}
			if len(out)%scaleAnchors[s] != 0 {
				continue
			}
			ch := len(out) / scaleAnchors[s]
			if ch <= yolo11BoxChannels {
				continue
			}
			cNum := ch - yolo11BoxChannels
			if classNum == 0 {
				classNum = cNum
			} else if classNum != cNum {
				continue
			}
			dets[s] = out
			matched[s] = true
			break
		}
	}

	for s := 0; s < yolo11NumFPNScales; s++ {
		if !matched[s] {
			return dets, nil, 0, false
		}
	}
	return dets, kpts, classNum, classNum > 0
}

func sigmoid64(x float64) float64 {
	if x >= 0 {
		z := math.Exp(-x)
		return 1.0 / (1.0 + z)
	}
	z := math.Exp(x)
	return z / (1.0 + z)
}

func dflExpectation(bins []float32) float64 {
	maxVal := float64(bins[0])
	for i := 1; i < len(bins); i++ {
		if float64(bins[i]) > maxVal {
			maxVal = float64(bins[i])
		}
	}
	var sumExp, weighted float64
	for i, v := range bins {
		e := math.Exp(float64(v) - maxVal)
		sumExp += e
		weighted += e * float64(i)
	}
	if sumExp == 0 {
		return 0
	}
	return weighted / sumExp
}

func boxIOU(a, b yolo11Candidate) float64 {
	ix1 := math.Max(a.x1, b.x1)
	iy1 := math.Max(a.y1, b.y1)
	ix2 := math.Min(a.x2, b.x2)
	iy2 := math.Min(a.y2, b.y2)
	iw := ix2 - ix1
	ih := iy2 - iy1
	if iw <= 0 || ih <= 0 {
		return 0
	}
	inter := iw * ih
	areaA := math.Max(0, a.x2-a.x1) * math.Max(0, a.y2-a.y1)
	areaB := math.Max(0, b.x2-b.x1) * math.Max(0, b.y2-b.y1)
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

func clampFloat64(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
