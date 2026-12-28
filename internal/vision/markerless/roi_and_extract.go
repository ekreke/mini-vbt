package markerless

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	perimeterSamples = 48
	sectorCount      = 12
	samplesPerSector = perimeterSamples / sectorCount

	// Oblique ellipse voting ratio chosen to cover foreshortened ratios [0.58, 0.85] on a 4px vote grid.
	obliqueVoteAxisRatio = 0.70

	// Minimum squared luma gradient magnitude for Hough edge pixels.
	minEdgeGradMagSq = 700

	// Minimum coarse screening score and post-refinement score thresholds.
	minCoarseEdgeScore  = 0.18
	minGlobalEdgeScore  = 0.30
	minLocalRefineScore = 0.25
)

// ActiveROIDetector detects and trims near-black letterbox margins on RGB24 and NV12 frames.
type ActiveROIDetector struct {
	MaxBarMeanLuma float64
	MaxBarVariance float64
	MaxBarPeakLuma uint8
	SampleStep     int
	ConfirmRun     int
}

// NewActiveROIDetector constructs an ActiveROIDetector with production letterbox thresholds.
func NewActiveROIDetector() *ActiveROIDetector {
	return &ActiveROIDetector{
		MaxBarMeanLuma: 16.0,
		MaxBarVariance: 25.0,
		MaxBarPeakLuma: 36,
		SampleStep:     4,
		ConfirmRun:     2,
	}
}

// Detect inspects a raw RGB24 or NV12 frame without allocating and returns the active non-letterbox ROI.
// For NV12 frames, the Y plane is read zero-copy directly from frame.Data.
func (d *ActiveROIDetector) Detect(frame *model.Frame) (ActiveROI, error) {
	if err := validateFrame(frame); err != nil {
		return ActiveROI{}, err
	}
	stride := frameStride(frame)
	switch frame.Format {
	case model.PixelFormatNV12:
		return d.detectFromLuma(frame.Data, frame.Width, frame.Height, stride), nil
	case model.PixelFormatRGB24:
		return d.detectFromRGB24(frame.Data, frame.Width, frame.Height, stride), nil
	default:
		return ActiveROI{}, fmt.Errorf("markerless: unsupported pixel format %q", frame.Format)
	}
}

func (d *ActiveROIDetector) step() int {
	if d.SampleStep > 0 {
		return d.SampleStep
	}
	return 4
}

func (d *ActiveROIDetector) confirmRun() int {
	if d.ConfirmRun > 0 {
		return d.ConfirmRun
	}
	return 2
}

func (d *ActiveROIDetector) isBarStats(sum, sumSq float64, count int, peak uint8) bool {
	if count == 0 {
		return true
	}
	mean := sum / float64(count)
	variance := sumSq/float64(count) - mean*mean
	if variance < 0 {
		variance = 0
	}
	return mean <= d.MaxBarMeanLuma && variance <= d.MaxBarVariance && peak <= d.MaxBarPeakLuma
}

func (d *ActiveROIDetector) detectFromLuma(yPlane []uint8, width, height, stride int) ActiveROI {
	step := d.step()
	confirm := d.confirmRun()
	maxYTrim := height / 2
	maxXTrim := width / 2

	rowIsBar := func(y int) bool {
		row := y * stride
		var sum, sumSq float64
		var peak uint8
		count := 0
		for x := 0; x < width; x += step {
			v := yPlane[row+x]
			fv := float64(v)
			sum += fv
			sumSq += fv * fv
			if v > peak {
				peak = v
			}
			count++
		}
		return d.isBarStats(sum, sumSq, count, peak)
	}

	y0 := scanForwardBoundary(0, maxYTrim, confirm, rowIsBar)
	y1 := scanBackwardBoundary(height-1, height-1-maxYTrim, confirm, rowIsBar)
	if y1-y0 < height/4 {
		return invalidROI(width, height)
	}

	colIsBar := func(x int) bool {
		var sum, sumSq float64
		var peak uint8
		count := 0
		for y := y0; y < y1; y += step {
			v := yPlane[y*stride+x]
			fv := float64(v)
			sum += fv
			sumSq += fv * fv
			if v > peak {
				peak = v
			}
			count++
		}
		return d.isBarStats(sum, sumSq, count, peak)
	}

	x0 := scanForwardBoundary(0, maxXTrim, confirm, colIsBar)
	x1 := scanBackwardBoundary(width-1, width-1-maxXTrim, confirm, colIsBar)
	if x1-x0 < width/4 {
		return invalidROI(width, height)
	}

	// Verify the inner region is not a solid blackout frame.
	if !hasVisibleContentLuma(yPlane, stride, x0, y0, x1, y1) {
		return invalidROI(width, height)
	}

	return ActiveROI{
		X0:      x0,
		Y0:      y0,
		X1:      x1,
		Y1:      y1,
		CenterX: float64(x0+x1) * 0.5,
		CenterY: float64(y0+y1) * 0.5,
		Valid:   true,
	}
}

func (d *ActiveROIDetector) detectFromRGB24(rgb []uint8, width, height, stride int) ActiveROI {
	step := d.step()
	confirm := d.confirmRun()
	maxYTrim := height / 2
	maxXTrim := width / 2

	rowIsBar := func(y int) bool {
		row := y * stride
		var sum, sumSq float64
		var peak uint8
		count := 0
		for x := 0; x < width; x += step {
			off := row + x*3
			v := uint8((int(rgb[off]) + 2*int(rgb[off+1]) + int(rgb[off+2])) >> 2)
			fv := float64(v)
			sum += fv
			sumSq += fv * fv
			if v > peak {
				peak = v
			}
			count++
		}
		return d.isBarStats(sum, sumSq, count, peak)
	}

	y0 := scanForwardBoundary(0, maxYTrim, confirm, rowIsBar)
	y1 := scanBackwardBoundary(height-1, height-1-maxYTrim, confirm, rowIsBar)
	if y1-y0 < height/4 {
		return invalidROI(width, height)
	}

	colIsBar := func(x int) bool {
		xOff := x * 3
		var sum, sumSq float64
		var peak uint8
		count := 0
		for y := y0; y < y1; y += step {
			off := y*stride + xOff
			v := uint8((int(rgb[off]) + 2*int(rgb[off+1]) + int(rgb[off+2])) >> 2)
			fv := float64(v)
			sum += fv
			sumSq += fv * fv
			if v > peak {
				peak = v
			}
			count++
		}
		return d.isBarStats(sum, sumSq, count, peak)
	}

	x0 := scanForwardBoundary(0, maxXTrim, confirm, colIsBar)
	x1 := scanBackwardBoundary(width-1, width-1-maxXTrim, confirm, colIsBar)
	if x1-x0 < width/4 {
		return invalidROI(width, height)
	}

	if !hasVisibleContentRGB24(rgb, stride, x0, y0, x1, y1) {
		return invalidROI(width, height)
	}

	return ActiveROI{
		X0:      x0,
		Y0:      y0,
		X1:      x1,
		Y1:      y1,
		CenterX: float64(x0+x1) * 0.5,
		CenterY: float64(y0+y1) * 0.5,
		Valid:   true,
	}
}

func scanForwardBoundary(start, limit, confirm int, isBar func(int) bool) int {
	nonBarRun := 0
	for i := start; i < limit; i++ {
		if isBar(i) {
			nonBarRun = 0
			continue
		}
		nonBarRun++
		if nonBarRun >= confirm {
			return i - confirm + 1
		}
	}
	return limit
}

func scanBackwardBoundary(start, limit, confirm int, isBar func(int) bool) int {
	nonBarRun := 0
	for i := start; i > limit; i-- {
		if isBar(i) {
			nonBarRun = 0
			continue
		}
		nonBarRun++
		if nonBarRun >= confirm {
			return i + confirm
		}
	}
	return limit + 1
}

func hasVisibleContentLuma(yPlane []uint8, stride, x0, y0, x1, y1 int) bool {
	stepX := maxInt((x1-x0)/16, 1)
	stepY := maxInt((y1-y0)/12, 1)
	var maxV uint8
	for y := y0 + stepY/2; y < y1; y += stepY {
		row := y * stride
		for x := x0 + stepX/2; x < x1; x += stepX {
			if v := yPlane[row+x]; v > maxV {
				maxV = v
				if maxV >= 12 {
					return true
				}
			}
		}
	}
	return maxV >= 12
}

func hasVisibleContentRGB24(rgb []uint8, stride, x0, y0, x1, y1 int) bool {
	stepX := maxInt((x1-x0)/16, 1)
	stepY := maxInt((y1-y0)/12, 1)
	var maxV uint8
	for y := y0 + stepY/2; y < y1; y += stepY {
		row := y * stride
		for x := x0 + stepX/2; x < x1; x += stepX {
			off := row + x*3
			v := uint8((int(rgb[off]) + 2*int(rgb[off+1]) + int(rgb[off+2])) >> 2)
			if v > maxV {
				maxV = v
				if maxV >= 12 {
					return true
				}
			}
		}
	}
	return maxV >= 12
}

func invalidROI(width, height int) ActiveROI {
	return ActiveROI{
		X0:      0,
		Y0:      0,
		X1:      width,
		Y1:      height,
		CenterX: float64(width) * 0.5,
		CenterY: float64(height) * 0.5,
		Valid:   false,
	}
}

type edgePixel struct {
	x4  float32
	y4  float32
	nx4 float32
	ny4 float32
	ex4 float32
	ey4 float32
}

type votePeak struct {
	cx    int
	cy    int
	votes uint16
}

// ellipseNormalTable stores precomputed perimeter unit normal pixel offsets for a given axis ratio.
type ellipseNormalTable struct {
	ox1 [perimeterSamples]int8
	oy1 [perimeterSamples]int8
	ox3 [perimeterSamples]int8
	oy3 [perimeterSamples]int8
}

// CandidateExtractor performs reusable-buffer global, sliced-global, and local elliptical plate extraction.
type CandidateExtractor struct {
	cfg         Config
	roiDetector *ActiveROIDetector

	width      int
	height     int
	voteW      int
	voteH      int
	gray       []uint8
	luma       []uint8
	lumaStride int
	vote       []uint16

	cosTab [perimeterSamples]float64
	sinTab [perimeterSamples]float64

	radii         []int
	circleRatios  []float64
	obliqueRatios []float64
	useOblique    bool

	edges         []edgePixel
	edgesReady    bool
	peaks         []votePeak
	coarseScratch []RawCandidate
	coarsePicked  []bool
	candScratch   []RawCandidate
	nmsScratch    []RawCandidate
	nmsSelected   []bool

	currentROI  ActiveROI
	frameRef    *model.Frame
	preparedSeq uint64
	preparedTS  int64
	prepared    bool
}

// NewCandidateExtractor constructs a CandidateExtractor with precomputed trig LUTs and validated config.
func NewCandidateExtractor(cfg Config) (*CandidateExtractor, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	ratios := make([]float64, len(cfg.AxisRatios))
	copy(ratios, cfg.AxisRatios)
	sort.Float64s(ratios)
	cfg.AxisRatios = ratios

	e := &CandidateExtractor{
		cfg:           cfg,
		roiDetector:   NewActiveROIDetector(),
		peaks:         make([]votePeak, 0, 32),
		coarseScratch: make([]RawCandidate, 0, 256),
		coarsePicked:  make([]bool, 0, 256),
		candScratch:   make([]RawCandidate, 0, 64),
		nmsScratch:    make([]RawCandidate, 0, 64),
		nmsSelected:   make([]bool, 0, 64),
	}

	for i := 0; i < perimeterSamples; i++ {
		ang := 2.0 * math.Pi * float64(i) / float64(perimeterSamples)
		e.cosTab[i] = math.Cos(ang)
		e.sinTab[i] = math.Sin(ang)
	}

	for r := cfg.MinRadiusPx; r <= cfg.MaxRadiusPx; r += cfg.RadiusStepPx {
		e.radii = append(e.radii, r)
	}
	for _, a := range cfg.AxisRatios {
		if a >= 0.80 {
			e.circleRatios = append(e.circleRatios, a)
		}
		if a <= 0.86 {
			e.obliqueRatios = append(e.obliqueRatios, a)
		}
		if a < 0.85 {
			e.useOblique = true
		}
	}
	if len(e.circleRatios) == 0 {
		e.circleRatios = append(e.circleRatios, cfg.AxisRatios[len(cfg.AxisRatios)-1])
	}
	if len(e.obliqueRatios) == 0 {
		e.obliqueRatios = append(e.obliqueRatios, cfg.AxisRatios[0])
	}
	return e, nil
}

// ActiveROI returns the most recently computed active ROI.
func (e *CandidateExtractor) ActiveROI() ActiveROI {
	return e.currentROI
}

// PrepareFrame populates the reusable grayscale buffer (or zero-copy NV12 Y view),
// retains a reference to frame for color edge scoring, and updates the ActiveROI.
func (e *CandidateExtractor) PrepareFrame(frame *model.Frame) (ActiveROI, error) {
	if err := validateFrame(frame); err != nil {
		return ActiveROI{}, err
	}

	w, h := frame.Width, frame.Height
	e.ensureBuffers(w, h)

	stride := frameStride(frame)
	switch frame.Format {
	case model.PixelFormatRGB24:
		gray := e.gray[:w*h]
		if stride == w*3 {
			data := frame.Data[:w*h*3]
			convertRows := func(yStart, yEnd int) {
				i := yStart * w
				p := i * 3
				end := yEnd * w
				for i < end {
					gray[i] = uint8((int(data[p]) + 2*int(data[p+1]) + int(data[p+2])) >> 2)
					i++
					p += 3
				}
			}
			if h >= 120 && runtime.GOMAXPROCS(0) >= 2 {
				mid := h / 2
				var wg sync.WaitGroup
				wg.Add(1)
				go func() {
					defer wg.Done()
					convertRows(mid, h)
				}()
				convertRows(0, mid)
				wg.Wait()
			} else {
				convertRows(0, h)
			}
		} else {
			for y := 0; y < h; y++ {
				src := frame.Data[y*stride : y*stride+w*3]
				dst := gray[y*w : (y+1)*w]
				for x, p := 0, 0; x < w; x, p = x+1, p+3 {
					dst[x] = uint8((int(src[p]) + 2*int(src[p+1]) + int(src[p+2])) >> 2)
				}
			}
		}
		e.luma = e.gray[:w*h]
		e.lumaStride = w
	case model.PixelFormatNV12:
		if stride == w {
			// Zero-copy read of the contiguous NV12 Y plane.
			e.luma = frame.Data[:w*h]
			e.lumaStride = w
		} else {
			gray := e.gray[:w*h]
			for y := 0; y < h; y++ {
				copy(gray[y*w:(y+1)*w], frame.Data[y*stride:y*stride+w])
			}
			e.luma = gray
			e.lumaStride = w
		}
	default:
		return ActiveROI{}, fmt.Errorf("markerless: unsupported pixel format %q", frame.Format)
	}

	e.frameRef = frame
	e.currentROI = e.roiDetector.detectFromLuma(e.luma, w, h, e.lumaStride)
	e.edgesReady = false
	e.preparedSeq = frame.Seq
	e.preparedTS = frame.TimestampNS
	e.prepared = true
	return e.currentROI, nil
}

func (e *CandidateExtractor) ensureBuffers(w, h int) {
	if e.width == w && e.height == h && len(e.gray) >= w*h {
		return
	}
	e.width = w
	e.height = h
	e.voteW = w / 4
	e.voteH = h / 4

	if cap(e.gray) < w*h {
		e.gray = make([]uint8, w*h)
	} else {
		e.gray = e.gray[:w*h]
	}
	voteSize := e.voteW * e.voteH
	if cap(e.vote) < voteSize {
		e.vote = make([]uint16, voteSize)
	} else {
		e.vote = e.vote[:voteSize]
	}
	edgeCap := ((w / 2) * (h / 2)) / 4
	if cap(e.edges) < edgeCap {
		e.edges = make([]edgePixel, 0, edgeCap)
	}
}

func (e *CandidateExtractor) ensurePrepared(frame *model.Frame) error {
	if frame == nil {
		return errors.New("markerless: nil frame")
	}
	if e.prepared && e.frameRef == frame && e.preparedSeq == frame.Seq && e.preparedTS == frame.TimestampNS && e.width == frame.Width && e.height == frame.Height {
		return nil
	}
	_, err := e.PrepareFrame(frame)
	return err
}

func (e *CandidateExtractor) buildNormalTable(axisRatio float64) ellipseNormalTable {
	var tab ellipseNormalTable
	invA := 1.0 / axisRatio
	for i := 0; i < perimeterSamples; i++ {
		nx := e.cosTab[i] * invA
		ny := e.sinTab[i]
		invLen := 1.0 / math.Sqrt(nx*nx+ny*ny)
		ux := nx * invLen
		uy := ny * invLen
		tab.ox1[i] = int8(math.Round(ux))
		tab.oy1[i] = int8(math.Round(uy))
		tab.ox3[i] = int8(math.Round(3.0 * ux))
		tab.oy3[i] = int8(math.Round(3.0 * uy))
	}
	return tab
}

// ExtractGlobal scans all configured radii across the active ROI, refines elliptical candidates,
// applies scale-aware spatial NMS, and returns up to maxCandidates highest-scoring candidates.
func (e *CandidateExtractor) ExtractGlobal(frame *model.Frame, maxCandidates int) []RawCandidate {
	if err := e.ensurePrepared(frame); err != nil || !e.currentROI.Valid {
		return nil
	}
	if maxCandidates <= 0 {
		maxCandidates = e.cfg.MaxCandidates
	}
	return e.extractRadiiRange(frame, 0, 1, maxCandidates)
}

// ExtractGlobalSlice amortizes the global radius scan across totalSlices frames for steady-state re-evaluation.
// Slice assignment is strided across radii so every slice samples small, medium, and large radii evenly.
func (e *CandidateExtractor) ExtractGlobalSlice(frame *model.Frame, sliceIdx, totalSlices int) []RawCandidate {
	if err := e.ensurePrepared(frame); err != nil || !e.currentROI.Valid {
		return nil
	}
	if totalSlices <= 0 {
		totalSlices = e.cfg.GlobalSearchSlices
	}
	sliceIdx = ((sliceIdx % totalSlices) + totalSlices) % totalSlices
	return e.extractRadiiRange(frame, sliceIdx, totalSlices, e.cfg.MaxCandidates)
}

func (e *CandidateExtractor) extractRadiiRange(frame *model.Frame, sliceIdx, totalSlices, maxCandidates int) []RawCandidate {
	if !e.edgesReady {
		e.buildEdges()
		e.edgesReady = true
	}
	if len(e.edges) == 0 {
		return nil
	}

	e.coarseScratch = e.coarseScratch[:0]

	if totalSlices == 1 && len(e.radii) >= 8 && runtime.GOMAXPROCS(0) >= 2 {
		// Split full-frame Hough voting across 2 read-only workers with atomic work-stealing
		// and deterministic per-radius merge before sorting.
		voteSize := e.voteW * e.voteH
		perRad := make([][]RawCandidate, len(e.radii))
		var nextRad atomic.Int64
		scanWorker := func() {
			vbuf := make([]uint16, voteSize)
			pbuf := make([]votePeak, 0, 32)
			for {
				idx := int(nextRad.Add(1)) - 1
				if idx >= len(e.radii) {
					return
				}
				r := e.radii[idx]
				cbuf := make([]RawCandidate, 0, 16)
				e.scanRadiusModeInto(frame, r, false, e.circleRatios, false, vbuf, &pbuf, &cbuf)
				if e.useOblique {
					e.scanRadiusModeInto(frame, r, true, e.obliqueRatios, false, vbuf, &pbuf, &cbuf)
				}
				perRad[idx] = cbuf
			}
		}
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			scanWorker()
		}()
		scanWorker()
		wg.Wait()
		for idx := range perRad {
			e.coarseScratch = append(e.coarseScratch, perRad[idx]...)
		}
	} else {
		for idx := sliceIdx; idx < len(e.radii); idx += totalSlices {
			r := e.radii[idx]
			e.scanRadiusModeInto(frame, r, false, e.circleRatios, totalSlices > 1, e.vote, &e.peaks, &e.coarseScratch)
			if e.useOblique {
				e.scanRadiusModeInto(frame, r, true, e.obliqueRatios, totalSlices > 1, e.vote, &e.peaks, &e.coarseScratch)
			}
		}
	}

	if len(e.coarseScratch) == 0 {
		return nil
	}

	// Deduplicate near-identical coarse peaks and select a spatially balanced subset for 1px fine refinement.
	sort.Slice(e.coarseScratch, func(i, j int) bool {
		return rankScore(e.coarseScratch[i]) > rankScore(e.coarseScratch[j])
	})

	e.candScratch = e.candScratch[:0]
	refineBudget := maxInt(maxCandidates*2, 48)
	if totalSlices > 1 {
		refineBudget = maxInt((maxCandidates*2+totalSlices-1)/totalSlices, 6)
	}
	if cap(e.coarsePicked) < len(e.coarseScratch) {
		e.coarsePicked = make([]bool, len(e.coarseScratch))
	} else {
		e.coarsePicked = e.coarsePicked[:len(e.coarseScratch)]
		clear(e.coarsePicked)
	}

	const gridCols, gridRows = 3, 2
	const gridCells = gridCols * gridRows
	roi := e.currentROI
	roiW := math.Max(float64(roi.Width()), 1.0)
	roiH := math.Max(float64(roi.Height()), 1.0)
	cellOf := func(c RawCandidate) int {
		gx := int(((c.CX - float64(roi.X0)) / roiW) * gridCols)
		gy := int(((c.CY - float64(roi.Y0)) / roiH) * gridRows)
		if gx < 0 {
			gx = 0
		} else if gx >= gridCols {
			gx = gridCols - 1
		}
		if gy < 0 {
			gy = 0
		} else if gy >= gridRows {
			gy = gridRows - 1
		}
		return gy*gridCols + gx
	}

	// Select up to refineBudget spatially balanced non-duplicate coarse seeds first,
	// then refine them (2-way parallel on full global scans) for identical deterministic output.
	seeds := make([]RawCandidate, 0, refineBudget)
	tryPick := func(idx int) bool {
		cand := e.coarseScratch[idx]
		e.coarsePicked[idx] = true
		for j := range seeds {
			if isCoarseDuplicate(seeds[j], cand) {
				return false
			}
		}
		seeds = append(seeds, cand)
		return true
	}

	// First guarantee up to 4 refined candidates per spatial cell across ActiveROI.
	var cellRefined [gridCells]int
	for round := 0; round < 4 && len(seeds) < refineBudget; round++ {
		for cell := 0; cell < gridCells && len(seeds) < refineBudget; cell++ {
			if cellRefined[cell] > round {
				continue
			}
			for i := range e.coarseScratch {
				if e.coarsePicked[i] || cellOf(e.coarseScratch[i]) != cell {
					continue
				}
				if tryPick(i) {
					cellRefined[cell]++
					break
				}
			}
		}
	}

	// Fill remaining refinement budget by global rankScore.
	for i := range e.coarseScratch {
		if len(seeds) >= refineBudget {
			break
		}
		if e.coarsePicked[i] {
			continue
		}
		tryPick(i)
	}

	fastRefine := totalSlices > 1
	minR := float64(e.cfg.MinRadiusPx)
	maxR := float64(e.cfg.MaxRadiusPx)
	if totalSlices == 1 && len(seeds) >= 8 && runtime.GOMAXPROCS(0) >= 2 {
		refinedAll := make([]RawCandidate, len(seeds))
		okAll := make([]bool, len(seeds))
		var nextSeed atomic.Int64
		runWorker := func() {
			for {
				i := int(nextSeed.Add(1)) - 1
				if i >= len(seeds) {
					return
				}
				r := e.refineAxisAndFine(frame, seeds[i], 1, 2, 1, fastRefine)
				if r.EdgeScore < minGlobalEdgeScore || r.MajorRadiusPx < minR || r.MajorRadiusPx > maxR {
					continue
				}
				e.populateCandidateDetails(frame, &r)
				refinedAll[i] = r
				okAll[i] = true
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
		for i := range refinedAll {
			if okAll[i] {
				e.candScratch = append(e.candScratch, refinedAll[i])
			}
		}
	} else {
		for i := range seeds {
			refined := e.refineAxisAndFine(frame, seeds[i], 1, 2, 1, fastRefine)
			if refined.EdgeScore < minGlobalEdgeScore || refined.MajorRadiusPx < minR || refined.MajorRadiusPx > maxR {
				continue
			}
			e.populateCandidateDetails(frame, &refined)
			e.candScratch = append(e.candScratch, refined)
		}
	}

	return e.finalizeCandidates(maxCandidates)
}

func (e *CandidateExtractor) buildEdges() {
	e.edges = e.edges[:0]
	roi := e.currentROI
	x0 := maxInt(roi.X0+4, 4)
	x1 := minInt(roi.X1-4, e.width-4)
	y0 := maxInt(roi.Y0+4, 4)
	y1 := minInt(roi.Y1-4, e.height-4)
	if x0 >= x1 || y0 >= y1 {
		return
	}

	luma := e.luma
	stride := e.lumaStride
	stride2 := stride * 2
	const a2 = float64(obliqueVoteAxisRatio * obliqueVoteAxisRatio)

	scanEdgeRows := func(ys, ye int, dst []edgePixel) []edgePixel {
		for y := ys; y < ye; y += 2 {
			row := y * stride
			rowUp := row - stride2
			rowDn := row + stride2
			for x := x0; x < x1; x += 2 {
				dx := int(luma[row+x+2]) - int(luma[row+x-2])
				dy := int(luma[rowDn+x]) - int(luma[rowUp+x])
				mag2 := dx*dx + dy*dy
				if mag2 < minEdgeGradMagSq {
					continue
				}
				invMag := 1.0 / math.Sqrt(float64(mag2))
				nx := float64(dx) * invMag
				ny := float64(dy) * invMag
				invDenom := 0.25 / math.Sqrt(a2*nx*nx+ny*ny)
				dst = append(dst, edgePixel{
					x4:  float32(x) * 0.25,
					y4:  float32(y) * 0.25,
					nx4: float32(nx * 0.25),
					ny4: float32(ny * 0.25),
					ex4: float32(a2 * nx * invDenom),
					ey4: float32(ny * invDenom),
				})
			}
		}
		return dst
	}

	if y1-y0 >= 120 && runtime.GOMAXPROCS(0) >= 2 {
		// Align split boundary to the same y0+2*k parity as the single-threaded loop.
		midY := y0 + (((y1 - y0) / 2) &^ 1)
		var right []edgePixel
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			right = scanEdgeRows(midY, y1, make([]edgePixel, 0, 4096))
		}()
		e.edges = scanEdgeRows(y0, midY, e.edges)
		wg.Wait()
		e.edges = append(e.edges, right...)
	} else {
		e.edges = scanEdgeRows(y0, y1, e.edges)
	}
}

func (e *CandidateExtractor) scanRadiusModeInto(
	frame *model.Frame,
	r int,
	oblique bool,
	ratios []float64,
	sliced bool,
	vote []uint16,
	peaks *[]votePeak,
	coarseDst *[]RawCandidate,
) {
	clear(vote)

	vw := e.voteW
	vh := e.voteH
	minVX := maxInt(e.currentROI.X0/4+1, 1)
	maxVX := minInt(e.currentROI.X1/4-1, vw-2)
	minVY := maxInt(e.currentROI.Y0/4+1, 1)
	maxVY := minInt(e.currentROI.Y1/4-1, vh-2)
	if minVX >= maxVX || minVY >= maxVY {
		return
	}

	rf := float32(r)
	if !oblique {
		for i := range e.edges {
			ep := e.edges[i]
			ox := ep.nx4 * rf
			oy := ep.ny4 * rf

			vx1 := int(ep.x4 + ox)
			vy1 := int(ep.y4 + oy)
			if vx1 >= minVX && vx1 <= maxVX && vy1 >= minVY && vy1 <= maxVY {
				vote[vy1*vw+vx1]++
			}
			vx2 := int(ep.x4 - ox)
			vy2 := int(ep.y4 - oy)
			if vx2 >= minVX && vx2 <= maxVX && vy2 >= minVY && vy2 <= maxVY {
				vote[vy2*vw+vx2]++
			}
		}
	} else {
		for i := range e.edges {
			ep := e.edges[i]
			ox := ep.ex4 * rf
			oy := ep.ey4 * rf

			vx1 := int(ep.x4 + ox)
			vy1 := int(ep.y4 + oy)
			if vx1 >= minVX && vx1 <= maxVX && vy1 >= minVY && vy1 <= maxVY {
				vote[vy1*vw+vx1]++
			}
			vx2 := int(ep.x4 - ox)
			vy2 := int(ep.y4 - oy)
			if vx2 >= minVX && vx2 <= maxVX && vy2 >= minVY && vy2 <= maxVY {
				vote[vy2*vw+vx2]++
			}
		}
	}

	maxPeaksPerRadius := 16
	if sliced {
		maxPeaksPerRadius = 6
	}
	e.extractVotePeaksFrom(vote, peaks, minVX, maxVX, minVY, maxVY, maxPeaksPerRadius)

	// Precompute normal tables and perimeter offsets once per ratio for this radius scan.
	var normTabs [4]ellipseNormalTable
	var ratioOffX, ratioOffY [4][perimeterSamples]float64
	nRatios := len(ratios)
	if nRatios > len(normTabs) {
		nRatios = len(normTabs)
	}
	fr := float64(r)
	for i := 0; i < nRatios; i++ {
		normTabs[i] = e.buildNormalTable(ratios[i])
		rx := ratios[i] * fr
		for p := 0; p < perimeterSamples; p += 2 {
			ratioOffX[i][p] = e.cosTab[p] * rx
			ratioOffY[i][p] = e.sinTab[p] * fr
		}
	}

	for _, pk := range *peaks {
		cx := float64(pk.cx*4 + 2)
		cy := float64(pk.cy*4 + 2)

		bestRatioIdx := 0
		bestCoarse := -1.0
		for i := 0; i < nRatios; i++ {
			sc := e.scoreEllipseWithOffsets(frame, cx, cy, ratios[i]*fr, fr, &ratioOffX[i], &ratioOffY[i], &normTabs[i], 2, false, math.Max(bestCoarse, minCoarseEdgeScore))
			if sc > bestCoarse {
				bestCoarse = sc
				bestRatioIdx = i
			}
		}
		if bestCoarse < minCoarseEdgeScore {
			continue
		}

		// Fast 24-point coarse grid search around the Hough peak.
		cand := e.refineGridWithTable(frame, cx, cy, float64(r), ratios[bestRatioIdx], &normTabs[bestRatioIdx], 2, 4, 2, 2, false)
		if cand.EdgeScore < minGlobalEdgeScore*0.85 {
			continue
		}
		*coarseDst = append(*coarseDst, cand)
	}
}

func (e *CandidateExtractor) extractVotePeaksFrom(vote []uint16, peaksPtr *[]votePeak, minVX, maxVX, minVY, maxVY, maxPeaks int) {
	peaks := (*peaksPtr)[:0]
	vw := e.voteW
	// Pool votes over a 3x3 cell neighborhood to prevent bin-boundary splitting
	// and gather slightly spread votes from oblique ellipses whose ratio differs from obliqueVoteAxisRatio.
	const minPooledVotes = 12
	const suppressDistSq = 9 // 3 vote cells = 12px spatial suppression in Hough space

	for vy := minVY; vy <= maxVY; vy++ {
		row := vy * vw
		rowUp := row - vw
		rowDn := row + vw
		for vx := minVX; vx <= maxVX; vx++ {
			center := vote[row+vx]
			if center < 2 {
				continue
			}
			// Fast 3x3 pooled vote sum centered at (vx, vy).
			pooled := uint16(int(vote[rowUp+vx-1]) + int(vote[rowUp+vx]) + int(vote[rowUp+vx+1]) +
				int(vote[row+vx-1]) + int(center)*2 + int(vote[row+vx+1]) +
				int(vote[rowDn+vx-1]) + int(vote[rowDn+vx]) + int(vote[rowDn+vx+1]))
			if pooled < minPooledVotes {
				continue
			}

			// Suppress or replace any existing peak within suppressDistSq.
			replaced := false
			suppressed := false
			for i := range peaks {
				dx := vx - peaks[i].cx
				dy := vy - peaks[i].cy
				if dx*dx+dy*dy <= suppressDistSq {
					if pooled > peaks[i].votes {
						peaks[i] = votePeak{cx: vx, cy: vy, votes: pooled}
						replaced = true
					} else {
						suppressed = true
					}
					break
				}
			}
			if suppressed {
				continue
			}
			if !replaced {
				if len(peaks) < maxPeaks {
					peaks = append(peaks, votePeak{cx: vx, cy: vy, votes: pooled})
				} else {
					minIdx := 0
					for i := 1; i < len(peaks); i++ {
						if peaks[i].votes < peaks[minIdx].votes {
							minIdx = i
						}
					}
					if pooled > peaks[minIdx].votes {
						peaks[minIdx] = votePeak{cx: vx, cy: vy, votes: pooled}
					}
				}
			}
		}
	}

	sort.Slice(peaks, func(i, j int) bool {
		return peaks[i].votes > peaks[j].votes
	})
	*peaksPtr = peaks
}

// RefineCandidate performs coarse-to-fine coordinate, radius, and axis-ratio refinement around init.
func (e *CandidateExtractor) RefineCandidate(frame *model.Frame, init RawCandidate) RawCandidate {
	if err := e.ensurePrepared(frame); err != nil || !e.currentROI.Valid {
		return init
	}
	a := clampFloat(init.AxisRatio, 0.45, 1.0)
	if a == 0 {
		a = 1.0
	}
	r := clampFloat(init.MajorRadiusPx, float64(e.cfg.MinRadiusPx), float64(e.cfg.MaxRadiusPx))
	tab := e.buildNormalTable(a)
	cand := e.refineGridWithTable(frame, init.CX, init.CY, r, a, &tab, 2, 4, 2, 2, false)
	cand = e.refineAxisAndFine(frame, cand, 1, 2, 1, false)
	e.populateCandidateDetails(frame, &cand)
	return cand
}

// RefineLocal performs low-latency local refinement around a predicted prior candidate position.
// It avoids global edge extraction and Hough voting to keep steady-state frame latency minimal.
func (e *CandidateExtractor) RefineLocal(frame *model.Frame, prior RawCandidate, predVX, predVY float64) (RawCandidate, bool) {
	if err := e.ensurePrepared(frame); err != nil || !e.currentROI.Valid {
		return RawCandidate{}, false
	}
	if prior.MajorRadiusPx <= 0 {
		return RawCandidate{}, false
	}

	roi := e.currentROI
	predX := clampFloat(prior.CX+predVX, float64(roi.X0+4), float64(roi.X1-5))
	predY := clampFloat(prior.CY+predVY, float64(roi.Y0+4), float64(roi.Y1-5))
	priorA := clampFloat(prior.AxisRatio, 0.45, 1.0)
	priorR := clampFloat(prior.MajorRadiusPx, float64(e.cfg.MinRadiusPx), float64(e.cfg.MaxRadiusPx))

	// Coarse search over predicted neighborhood using fast 24-point scoring.
	tab := e.buildNormalTable(priorA)
	best := e.refineGridWithTable(frame, predX, predY, priorR, priorA, &tab, 3, 9, 3, 2, false)

	// Fine 1px refinement with multi-scale normal contrast (±1px and ±3px) for sub-2px localization.
	best = e.refineAxisAndFine(frame, best, 1, 2, 1, false)
	e.populateCandidateDetails(frame, &best)

	minR := float64(maxInt(e.cfg.MinRadiusPx-4, 8))
	maxR := float64(e.cfg.MaxRadiusPx + 14)
	if best.EdgeScore < minLocalRefineScore || best.MajorRadiusPx < minR || best.MajorRadiusPx > maxR {
		return RawCandidate{}, false
	}
	if !roi.Contains(best.CX, best.CY) {
		return RawCandidate{}, false
	}
	return best, true
}

func (e *CandidateExtractor) refineGridWithTable(
	frame *model.Frame,
	cx, cy, r, axisRatio float64,
	tab *ellipseNormalTable,
	step, searchRange, dr, idxStep int,
	useTightBlend bool,
) RawCandidate {
	best := RawCandidate{
		CX:            cx,
		CY:            cy,
		MajorRadiusPx: r,
		AxisRatio:     axisRatio,
		EdgeScore:     -1.0,
	}
	bestObjective := -1.0

	minR := float64(maxInt(e.cfg.MinRadiusPx-4, 8))
	maxR := float64(e.cfg.MaxRadiusPx + 10)

	// Build radius probe order starting with kr=0 so branch-and-bound gets a tight bound immediately.
	var krs [9]int
	nk := 0
	if dr >= 0 && r >= minR && r <= maxR {
		krs[nk] = 0
		nk++
	}
	for kr := -dr; kr <= dr; kr += step {
		if kr == 0 {
			continue
		}
		nr := r + float64(kr)
		if nr < minR || nr > maxR {
			continue
		}
		if nk < len(krs) {
			krs[nk] = kr
			nk++
		}
	}

	roi := e.currentROI
	minX := maxInt(roi.X0+4, 4)
	maxX := minInt(roi.X1-5, e.width-5)
	minY := maxInt(roi.Y0+4, 4)
	maxY := minInt(roi.Y1-5, e.height-5)
	luma := e.luma
	lumaStride := e.lumaStride
	rgb := frame.Data
	rgbContig := frame.Format == model.PixelFormatRGB24 && frameStride(frame) == lumaStride*3
	totalSamples := perimeterSamples / idxStep
	perSecDenom := float64(samplesPerSector / idxStep)
	const inv190 = 1.0 / 190.0
	const inv160 = 1.0 / 160.0

	var offX, offY [perimeterSamples]float64
	var baseOffOut, baseOffIn [perimeterSamples]int
	var basePOut, basePIn, baseP1Out, baseP1In [perimeterSamples]int
	var secIdx [perimeterSamples]int

	for ki := 0; ki < nk; ki++ {
		kr := krs[ki]
		nr := r + float64(kr)
		rx := axisRatio * nr
		minBX, maxBX := e.width, -1
		minBY, maxBY := e.height, -1
		nPts := 0
		validBase := true
		for i := 0; i < perimeterSamples; i += idxStep {
			ox := e.cosTab[i] * rx
			oy := e.sinTab[i] * nr
			offX[i] = ox
			offY[i] = oy
			fx := cx + ox
			fy := cy + oy
			if fx < 0 || fy < 0 {
				validBase = false
			}
			bx := int(fx + 0.5)
			by := int(fy + 0.5)
			if bx < minBX {
				minBX = bx
			}
			if bx > maxBX {
				maxBX = bx
			}
			if by < minBY {
				minBY = by
			}
			if by > maxBY {
				maxBY = by
			}
			ox3 := int(tab.ox3[i])
			oy3 := int(tab.oy3[i])
			oo := (by+oy3)*lumaStride + (bx + ox3)
			oi := (by-oy3)*lumaStride + (bx - ox3)
			baseOffOut[nPts] = oo
			baseOffIn[nPts] = oi
			basePOut[nPts] = oo * 3
			basePIn[nPts] = oi * 3
			if useTightBlend {
				ox1 := int(tab.ox1[i])
				oy1 := int(tab.oy1[i])
				baseP1Out[nPts] = ((by+oy1)*lumaStride + (bx + ox1)) * 3
				baseP1In[nPts] = ((by-oy1)*lumaStride + (bx - ox1)) * 3
			}
			secIdx[nPts] = i / samplesPerSector
			nPts++
		}

		scoreDelta := func(dx, dy int, minRawNeeded float64) float64 {
			if rgbContig && validBase &&
				minBX+dx >= minX && maxBX+dx <= maxX &&
				minBY+dy >= minY && maxBY+dy <= maxY {
				delta := dy*lumaStride + dx
				delta3 := delta * 3
				minTotalNeeded := -1.0
				if minRawNeeded > 0 {
					minTotalNeeded = minRawNeeded*float64(totalSamples) - 1e-9
				}
				var sectorSums [sectorCount]float64
				var total, posWeight, negWeight float64
				if !useTightBlend {
					for p := 0; p < nPts; p++ {
						d := int(luma[baseOffOut[p]+delta]) - int(luma[baseOffIn[p]+delta])
						pOut := basePOut[p] + delta3
						pIn := basePIn[p] + delta3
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
						sectorSums[secIdx[p]] += ptScore
						if d > 4 {
							posWeight += ptScore
						} else if d < -4 {
							negWeight += ptScore
						}
						samples := p + 1
						if minTotalNeeded > 0 && samples >= 8 && samples&3 == 0 && total+float64(totalSamples-samples) <= minTotalNeeded {
							return -1.0
						}
					}
				} else {
					for p := 0; p < nPts; p++ {
						d := int(luma[baseOffOut[p]+delta]) - int(luma[baseOffIn[p]+delta])
						pOut := basePOut[p] + delta3
						pIn := basePIn[p] + delta3
						o := rgb[pOut : pOut+3 : pOut+3]
						in := rgb[pIn : pIn+3 : pIn+3]
						c3 := absInt(int(o[0])-int(in[0])) +
							absInt(int(o[1])-int(in[1])) +
							absInt(int(o[2])-int(in[2]))
						f3 := float64(c3) * inv190
						if f3 > 1.0 {
							f3 = 1.0
						}
						p1Out := baseP1Out[p] + delta3
						p1In := baseP1In[p] + delta3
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
						sectorSums[secIdx[p]] += ptScore
						if d > 4 {
							posWeight += ptScore
						} else if d < -4 {
							negWeight += ptScore
						}
						samples := p + 1
						if minTotalNeeded > 0 && samples >= 8 && samples&3 == 0 && total+float64(totalSamples-samples) <= minTotalNeeded {
							return -1.0
						}
					}
				}
				meanScore := total / float64(nPts)
				activeSectors := 0
				for s := 0; s < sectorCount; s++ {
					if sectorSums[s]/perSecDenom >= 0.20 {
						activeSectors++
					}
				}
				if activeSectors < 7 {
					meanScore *= 0.55 + 0.45*(float64(activeSectors)/7.0)
				}
				polSum := posWeight + negWeight
				if polSum > 1e-6 {
					coherence := math.Abs(posWeight-negWeight) / polSum
					meanScore *= 0.68 + 0.32*coherence
				}
				return meanScore
			}
			return e.scoreEllipseWithOffsets(frame, cx+float64(dx), cy+float64(dy), rx, nr, &offX, &offY, tab, idxStep, useTightBlend, minRawNeeded)
		}

		rPen := 0.012 * float64(absInt(kr))
		// Probe center (0,0) first on kr=0 to tighten the branch-and-bound lower bound immediately.
		if kr == 0 {
			rawScore := scoreDelta(0, 0, bestObjective+rPen)
			obj := rawScore - rPen
			if obj > bestObjective {
				bestObjective = obj
				best.CX = cx
				best.CY = cy
				best.MajorRadiusPx = nr
				best.AxisRatio = axisRatio
				best.EdgeScore = rawScore
			}
		}
		for dy := -searchRange; dy <= searchRange; dy += step {
			ny := cy + float64(dy)
			yPen := rPen + 0.0015*float64(absInt(dy))
			for dx := -searchRange; dx <= searchRange; dx += step {
				if kr == 0 && dx == 0 && dy == 0 {
					continue
				}
				nx := cx + float64(dx)
				pen := yPen + 0.0015*float64(absInt(dx))
				rawScore := scoreDelta(dx, dy, bestObjective+pen)
				obj := rawScore - pen
				if obj > bestObjective {
					bestObjective = obj
					best.CX = nx
					best.CY = ny
					best.MajorRadiusPx = nr
					best.AxisRatio = axisRatio
					best.EdgeScore = rawScore
				}
			}
		}
	}
	return best
}

// scoreEllipseWithOffsets evaluates the exact same perimeter objective as scoreEllipseWithTable
// using precomputed radius offsets and exact mathematical branch-and-bound pruning (since every
// remaining sample contributes at most 1.0 and final coverage/coherence multipliers are <= 1.0).
func (e *CandidateExtractor) scoreEllipseWithOffsets(
	frame *model.Frame,
	cx, cy, rx, r float64,
	offX, offY *[perimeterSamples]float64,
	tab *ellipseNormalTable,
	idxStep int,
	useTightBlend bool,
	minRawNeeded float64,
) float64 {
	roi := e.currentROI
	minX := maxInt(roi.X0+4, 4)
	maxX := minInt(roi.X1-5, e.width-5)
	minY := maxInt(roi.Y0+4, 4)
	maxY := minInt(roi.Y1-5, e.height-5)

	luma := e.luma
	lumaStride := e.lumaStride
	isRGB24 := frame.Format == model.PixelFormatRGB24
	rgb := frame.Data
	rgbStride := frameStride(frame)
	rgbContig := isRGB24 && rgbStride == lumaStride*3

	totalSamples := perimeterSamples / idxStep
	minTotalNeeded := -1.0
	if minRawNeeded > 0 {
		minTotalNeeded = minRawNeeded*float64(totalSamples) - 1e-9
	}

	const inv190 = 1.0 / 190.0
	const inv160 = 1.0 / 160.0

	var sectorSums [sectorCount]float64
	var total float64
	var posWeight, negWeight float64
	samples := 0

	// Fast interior RGB24 path avoids per-sample ROI clipping and pixel-format branches.
	if rgbContig && cx-rx >= float64(minX)+1.0 && cx+rx <= float64(maxX)-1.0 && cy-r >= float64(minY)+1.0 && cy+r <= float64(maxY)-1.0 {
		if !useTightBlend {
			for i := 0; i < perimeterSamples; i += idxStep {
				x := int(cx + offX[i] + 0.5)
				y := int(cy + offY[i] + 0.5)
				samples++
				ox3 := int(tab.ox3[i])
				oy3 := int(tab.oy3[i])
				offOut := (y+oy3)*lumaStride + (x + ox3)
				offIn := (y-oy3)*lumaStride + (x - ox3)
				d := int(luma[offOut]) - int(luma[offIn])
				pOut := offOut * 3
				pIn := offIn * 3
				c3 := absInt(int(rgb[pOut])-int(rgb[pIn])) +
					absInt(int(rgb[pOut+1])-int(rgb[pIn+1])) +
					absInt(int(rgb[pOut+2])-int(rgb[pIn+2]))
				f3 := float64(c3) * inv190
				if f3 > 1.0 {
					f3 = 1.0
				}
				ptScore := f3
				if d <= 0 {
					ptScore = f3 * 0.88
				}
				total += ptScore
				sectorSums[i/samplesPerSector] += ptScore
				if d > 4 {
					posWeight += ptScore
				} else if d < -4 {
					negWeight += ptScore
				}
				if minTotalNeeded > 0 && samples >= 8 && samples&3 == 0 && total+float64(totalSamples-samples) <= minTotalNeeded {
					return -1.0
				}
			}
		} else {
			for i := 0; i < perimeterSamples; i += idxStep {
				x := int(cx + offX[i] + 0.5)
				y := int(cy + offY[i] + 0.5)
				samples++
				ox3 := int(tab.ox3[i])
				oy3 := int(tab.oy3[i])
				offOut := (y+oy3)*lumaStride + (x + ox3)
				offIn := (y-oy3)*lumaStride + (x - ox3)
				d := int(luma[offOut]) - int(luma[offIn])
				pOut := offOut * 3
				pIn := offIn * 3
				c3 := absInt(int(rgb[pOut])-int(rgb[pIn])) +
					absInt(int(rgb[pOut+1])-int(rgb[pIn+1])) +
					absInt(int(rgb[pOut+2])-int(rgb[pIn+2]))
				f3 := float64(c3) * inv190
				if f3 > 1.0 {
					f3 = 1.0
				}
				ox1 := int(tab.ox1[i])
				oy1 := int(tab.oy1[i])
				p1Out := ((y+oy1)*lumaStride + (x + ox1)) * 3
				p1In := ((y-oy1)*lumaStride + (x - ox1)) * 3
				c1 := absInt(int(rgb[p1Out])-int(rgb[p1In])) +
					absInt(int(rgb[p1Out+1])-int(rgb[p1In+1])) +
					absInt(int(rgb[p1Out+2])-int(rgb[p1In+2]))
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
				sectorSums[i/samplesPerSector] += ptScore
				if d > 4 {
					posWeight += ptScore
				} else if d < -4 {
					negWeight += ptScore
				}
				if minTotalNeeded > 0 && samples >= 8 && samples&3 == 0 && total+float64(totalSamples-samples) <= minTotalNeeded {
					return -1.0
				}
			}
		}
	} else {
		// General fallback for non-RGB24, strided buffers, or ROI-border ellipses.
		return e.scoreEllipseWithTable(frame, cx, cy, r, rx/r, tab, idxStep, useTightBlend, nil)
	}

	if samples == 0 {
		return 0
	}
	meanScore := total / float64(samples)
	perSecDenom := float64(samplesPerSector / idxStep)
	activeSectors := 0
	for s := 0; s < sectorCount; s++ {
		if sectorSums[s]/perSecDenom >= 0.20 {
			activeSectors++
		}
	}
	if activeSectors < 7 {
		meanScore *= 0.55 + 0.45*(float64(activeSectors)/7.0)
	}
	polSum := posWeight + negWeight
	if polSum > 1e-6 {
		coherence := math.Abs(posWeight-negWeight) / polSum
		meanScore *= 0.68 + 0.32*coherence
	}
	return meanScore
}

func (e *CandidateExtractor) refineAxisAndFine(frame *model.Frame, base RawCandidate, step, searchRange, dr int, fast bool) RawCandidate {
	idxStep := 1
	if fast {
		idxStep = 2
	}
	ratios := [3]float64{
		base.AxisRatio,
		clampFloat(base.AxisRatio-0.06, 0.50, 1.0),
		clampFloat(base.AxisRatio+0.06, 0.50, 1.0),
	}
	bestRatio := base.AxisRatio
	bestTab := e.buildNormalTable(bestRatio)
	bestRatioScore := e.scoreEllipseWithTable(frame, base.CX, base.CY, base.MajorRadiusPx, bestRatio, &bestTab, idxStep, true, nil)
	for i := 1; i < len(ratios); i++ {
		if math.Abs(ratios[i]-base.AxisRatio) < 0.01 {
			continue
		}
		tab := e.buildNormalTable(ratios[i])
		sc := e.scoreEllipseWithTable(frame, base.CX, base.CY, base.MajorRadiusPx, ratios[i], &tab, idxStep, true, nil)
		if sc > bestRatioScore+0.005 {
			bestRatioScore = sc
			bestRatio = ratios[i]
			bestTab = tab
		}
	}
	return e.refineGridWithTable(frame, base.CX, base.CY, base.MajorRadiusPx, bestRatio, &bestTab, step, searchRange, dr, idxStep, true)
}

func (e *CandidateExtractor) scoreEllipseWithTable(
	frame *model.Frame,
	cx, cy, r, axisRatio float64,
	tab *ellipseNormalTable,
	idxStep int,
	useTightBlend bool,
	sectors *[sectorCount]float64,
) float64 {
	roi := e.currentROI
	minX := maxInt(roi.X0+4, 4)
	maxX := minInt(roi.X1-5, e.width-5)
	minY := maxInt(roi.Y0+4, 4)
	maxY := minInt(roi.Y1-5, e.height-5)

	luma := e.luma
	lumaStride := e.lumaStride
	isRGB24 := frame.Format == model.PixelFormatRGB24
	rgb := frame.Data
	rgbStride := frameStride(frame)
	rgbContig := isRGB24 && rgbStride == lumaStride*3
	isNV12 := frame.Format == model.PixelFormatNV12
	uvPlaneOffset := e.width * e.height
	if isNV12 && rgbStride != e.width {
		uvPlaneOffset = rgbStride * e.height
	}
	const inv190 = 1.0 / 190.0
	const inv160 = 1.0 / 160.0

	rx := axisRatio * r
	var sectorSums [sectorCount]float64
	var total float64
	var posWeight, negWeight float64
	samples := 0

	for i := 0; i < perimeterSamples; i += idxStep {
		fx := cx + e.cosTab[i]*rx
		fy := cy + e.sinTab[i]*r
		x := int(fx + 0.5)
		y := int(fy + 0.5)
		samples++
		if fx < 0 || fy < 0 || x < minX || x > maxX || y < minY || y > maxY {
			continue
		}

		ox3 := int(tab.ox3[i])
		oy3 := int(tab.oy3[i])
		offOut := (y+oy3)*lumaStride + (x + ox3)
		offIn := (y-oy3)*lumaStride + (x - ox3)
		d := int(luma[offOut]) - int(luma[offIn])

		var contrast float64
		if isRGB24 {
			var pOut, pIn int
			if rgbContig {
				pOut = offOut * 3
				pIn = offIn * 3
			} else {
				pOut = (y+oy3)*rgbStride + (x+ox3)*3
				pIn = (y-oy3)*rgbStride + (x-ox3)*3
			}
			c3 := absInt(int(rgb[pOut])-int(rgb[pIn])) +
				absInt(int(rgb[pOut+1])-int(rgb[pIn+1])) +
				absInt(int(rgb[pOut+2])-int(rgb[pIn+2]))
			f3 := float64(c3) * inv190
			if f3 > 1.0 {
				f3 = 1.0
			}
			if useTightBlend {
				ox1 := int(tab.ox1[i])
				oy1 := int(tab.oy1[i])
				var p1Out, p1In int
				if rgbContig {
					p1Out = ((y+oy1)*lumaStride + (x + ox1)) * 3
					p1In = ((y-oy1)*lumaStride + (x - ox1)) * 3
				} else {
					p1Out = (y+oy1)*rgbStride + (x+ox1)*3
					p1In = (y-oy1)*rgbStride + (x-ox1)*3
				}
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
		} else if isNV12 {
			uvOut := uvPlaneOffset + ((y+oy3)>>1)*rgbStride + ((x + ox3) &^ 1)
			uvIn := uvPlaneOffset + ((y-oy3)>>1)*rgbStride + ((x - ox3) &^ 1)
			chromaDiff := 0
			if uvOut+1 < len(rgb) && uvIn+1 < len(rgb) && uvOut >= uvPlaneOffset && uvIn >= uvPlaneOffset {
				chromaDiff = absInt(int(rgb[uvOut])-int(rgb[uvIn])) + absInt(int(rgb[uvOut+1])-int(rgb[uvIn+1]))
			}
			f3 := float64(absInt(d)*3+chromaDiff) * inv190
			if f3 > 1.0 {
				f3 = 1.0
			}
			if useTightBlend {
				ox1 := int(tab.ox1[i])
				oy1 := int(tab.oy1[i])
				d1 := absInt(int(luma[(y+oy1)*lumaStride+(x+ox1)]) - int(luma[(y-oy1)*lumaStride+(x-ox1)]))
				f1 := float64(d1*3) * inv160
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

		polarity := 0.88
		if d > 0 {
			polarity = 1.0
		}
		ptScore := contrast * polarity
		total += ptScore
		sectorSums[i/samplesPerSector] += ptScore
		if d > 4 {
			posWeight += ptScore
		} else if d < -4 {
			negWeight += ptScore
		}
	}

	if samples == 0 {
		return 0
	}

	meanScore := total / float64(samples)
	perSecDenom := float64(samplesPerSector / idxStep)
	activeSectors := 0
	for s := 0; s < sectorCount; s++ {
		secAvg := sectorSums[s] / perSecDenom
		if sectors != nil {
			sectors[s] = secAvg
		}
		if secAvg >= 0.20 {
			activeSectors++
		}
	}

	// Suppress sparse straight-line / window-grid artifacts while leaving partially occluded plates intact.
	if activeSectors < 7 {
		coverageFactor := 0.55 + 0.45*(float64(activeSectors)/7.0)
		meanScore *= coverageFactor
	}

	// Reward radially consistent dark-or-bright closed rims over chaotic mixed-polarity clutter.
	polSum := posWeight + negWeight
	if polSum > 1e-6 {
		coherence := math.Abs(posWeight-negWeight) / polSum
		meanScore *= 0.68 + 0.32*coherence
	}
	return meanScore
}

// measureRimPolarity determines whether the plate rim is predominantly dark-inside/bright-outside (+1),
// bright-inside/dark-outside (-1), or mixed/ambiguous (0).
func (e *CandidateExtractor) measureRimPolarity(frame *model.Frame, cx, cy, r, axisRatio float64) int {
	if frame == nil || r < 8.0 {
		return 0
	}
	tab := e.buildNormalTable(axisRatio)
	roi := e.currentROI
	minX := maxInt(roi.X0+4, 4)
	maxX := minInt(roi.X1-5, e.width-5)
	minY := maxInt(roi.Y0+4, 4)
	maxY := minInt(roi.Y1-5, e.height-5)
	luma := e.luma
	lumaStride := e.lumaStride
	rx := axisRatio * r
	var posSum, negSum float64
	for i := 0; i < perimeterSamples; i += 2 {
		x := int(math.Round(cx + e.cosTab[i]*rx))
		y := int(math.Round(cy + e.sinTab[i]*r))
		if x < minX || x > maxX || y < minY || y > maxY {
			continue
		}
		ox3 := int(tab.ox3[i])
		oy3 := int(tab.oy3[i])
		d := int(luma[(y+oy3)*lumaStride+(x+ox3)]) - int(luma[(y-oy3)*lumaStride+(x-ox3)])
		if d > 6 {
			posSum += float64(d)
		} else if d < -6 {
			negSum += float64(-d)
		}
	}
	total := posSum + negSum
	if total < 120.0 {
		return 0
	}
	if posSum/total >= 0.65 {
		return 1
	}
	if negSum/total >= 0.65 {
		return -1
	}
	return 0
}

// scoreSignedRimGradient computes the normalized radial gradient matching expectedPolarity (+1 or -1)
// along 24 perimeter points, providing a polarity tie-breaker that suppresses outer shadow halos
// without altering the base EdgeScore scale.
func (e *CandidateExtractor) scoreSignedRimGradient(
	cx, cy, r, axisRatio float64,
	tab *ellipseNormalTable,
	expectedPolarity int,
) float64 {
	if expectedPolarity == 0 || r < 8.0 {
		return 0
	}
	roi := e.currentROI
	minX := maxInt(roi.X0+4, 4)
	maxX := minInt(roi.X1-5, e.width-5)
	minY := maxInt(roi.Y0+4, 4)
	maxY := minInt(roi.Y1-5, e.height-5)
	luma := e.luma
	lumaStride := e.lumaStride
	rx := axisRatio * r
	var sum float64
	count := 0
	for i := 0; i < perimeterSamples; i += 2 {
		x := int(math.Round(cx + e.cosTab[i]*rx))
		y := int(math.Round(cy + e.sinTab[i]*r))
		if x < minX || x > maxX || y < minY || y > maxY {
			continue
		}
		ox3 := int(tab.ox3[i])
		oy3 := int(tab.oy3[i])
		d := float64(int(luma[(y+oy3)*lumaStride+(x+ox3)])-int(luma[(y-oy3)*lumaStride+(x-ox3)])) * float64(expectedPolarity)
		if d > 0 {
			sum += math.Min(1.0, d/50.0)
		}
		count++
	}
	if count == 0 {
		return 0
	}
	return sum / float64(count)
}

func (e *CandidateExtractor) populateCandidateDetails(frame *model.Frame, cand *RawCandidate) {
	var sectors [sectorCount]float64
	tab := e.buildNormalTable(cand.AxisRatio)
	cand.EdgeScore = e.scoreEllipseWithTable(frame, cand.CX, cand.CY, cand.MajorRadiusPx, cand.AxisRatio, &tab, 1, true, &sectors)
	cand.SectorSupport = sectors
	cand.HubScore, cand.HubVisibility = e.scoreHub(frame, cand.CX, cand.CY, cand.MajorRadiusPx, cand.AxisRatio)

	rx := cand.MajorRadiusPx * cand.AxisRatio
	ry := cand.MajorRadiusPx
	cand.Box = model.DetectionBox{
		ClassID:    0,
		Label:      "barbell_plate",
		X1:         cand.CX - rx,
		Y1:         cand.CY - ry,
		X2:         cand.CX + rx,
		Y2:         cand.CY + ry,
		Confidence: cand.EdgeScore,
	}
}

func (e *CandidateExtractor) scoreHub(frame *model.Frame, cx, cy, r, axisRatio float64) (hubScore, hubVis float64) {
	roi := e.currentROI
	minX := maxInt(roi.X0+2, 2)
	maxX := minInt(roi.X1-3, e.width-3)
	minY := maxInt(roi.Y0+2, 2)
	maxY := minInt(roi.Y1-3, e.height-3)

	rInner := clampFloat(0.14*r, 3.0, 0.28*r)
	rOuter := clampFloat(0.32*r, rInner+3.0, 0.52*r)

	luma := e.luma
	stride := e.lumaStride

	const hubSamples = 16
	const step = perimeterSamples / hubSamples
	valid := 0
	var contrastSum float64
	var activeDirs int
	var minLuma uint8 = 255
	var maxLuma uint8 = 0

	for i := 0; i < perimeterSamples; i += step {
		u := e.cosTab[i]
		v := e.sinTab[i]
		xIn := int(math.Round(cx + u*axisRatio*rInner))
		yIn := int(math.Round(cy + v*rInner))
		xOut := int(math.Round(cx + u*axisRatio*rOuter))
		yOut := int(math.Round(cy + v*rOuter))
		if xIn < minX || xIn > maxX || yIn < minY || yIn > maxY ||
			xOut < minX || xOut > maxX || yOut < minY || yOut > maxY {
			continue
		}
		vIn := luma[yIn*stride+xIn]
		vOut := luma[yOut*stride+xOut]
		if vIn < minLuma {
			minLuma = vIn
		}
		if vOut < minLuma {
			minLuma = vOut
		}
		if vIn > maxLuma {
			maxLuma = vIn
		}
		if vOut > maxLuma {
			maxLuma = vOut
		}
		diff := absInt(int(vOut) - int(vIn))
		normDiff := math.Min(1.0, float64(diff)/55.0)
		contrastSum += normDiff
		if normDiff >= 0.20 {
			activeDirs++
		}
		valid++
	}

	if valid == 0 {
		return 0, 0
	}

	hubVis = float64(valid) / float64(hubSamples)
	if maxLuma < 8 || minLuma > 250 {
		hubVis *= 0.1
	}

	meanContrast := contrastSum / float64(valid)
	ringCoverage := float64(activeDirs) / float64(valid)
	hubScore = clampFloat(meanContrast*(0.65+0.35*ringCoverage), 0, 1)
	return hubScore, hubVis
}

// rankScore applies a mild scale-aware tie-breaker so tiny textured circles (r < 24px)
// do not crowd out genuine medium/large barbell plates in Top-K truncation.
func rankScore(c RawCandidate) float64 {
	return c.EdgeScore + 0.0025*math.Min(c.MajorRadiusPx, 64.0)
}

func (e *CandidateExtractor) finalizeCandidates(maxCandidates int) []RawCandidate {
	if len(e.candScratch) == 0 {
		return nil
	}

	sort.Slice(e.candScratch, func(i, j int) bool {
		si := rankScore(e.candScratch[i])
		sj := rankScore(e.candScratch[j])
		if si != sj {
			return si > sj
		}
		return e.candScratch[i].EdgeScore > e.candScratch[j].EdgeScore
	})

	limit := maxCandidates
	if limit <= 0 || limit > len(e.candScratch) {
		limit = len(e.candScratch)
	}

	// First pass: scale-aware spatial NMS across all refined candidates using reusable scratch slice.
	e.nmsScratch = e.nmsScratch[:0]
	for i := range e.candScratch {
		cand := e.candScratch[i]
		suppressed := false
		for j := range e.nmsScratch {
			if isNMSSuppressed(e.nmsScratch[j], cand) {
				suppressed = true
				break
			}
		}
		if !suppressed {
			e.nmsScratch = append(e.nmsScratch, cand)
		}
	}
	nmsPool := e.nmsScratch

	if len(nmsPool) <= limit {
		out := make([]RawCandidate, len(nmsPool))
		copy(out, nmsPool)
		return out
	}

	// Second pass: spatial-balanced Top-K selection over a 3x2 grid on ActiveROI so a single
	// high-contrast background clutter cluster (e.g. window frames or racks) cannot starve
	// genuine barbell plates in other parts of the frame.
	roi := e.currentROI
	roiW := math.Max(float64(roi.Width()), 1.0)
	roiH := math.Max(float64(roi.Height()), 1.0)
	const gridCols, gridRows = 3, 2
	const gridCells = gridCols * gridRows

	cellIndex := func(c RawCandidate) int {
		gx := int(((c.CX - float64(roi.X0)) / roiW) * gridCols)
		gy := int(((c.CY - float64(roi.Y0)) / roiH) * gridRows)
		if gx < 0 {
			gx = 0
		} else if gx >= gridCols {
			gx = gridCols - 1
		}
		if gy < 0 {
			gy = 0
		} else if gy >= gridRows {
			gy = gridRows - 1
		}
		return gy*gridCols + gx
	}

	if cap(e.nmsSelected) < len(nmsPool) {
		e.nmsSelected = make([]bool, len(nmsPool))
	} else {
		e.nmsSelected = e.nmsSelected[:len(nmsPool)]
		clear(e.nmsSelected)
	}
	selected := e.nmsSelected
	kept := make([]RawCandidate, 0, limit)
	var cellCounts [gridCells]int

	// Guarantee up to 3 best candidates per spatial cell first (if limit permits) so
	// cluttered background cells cannot crowd out lower-contrast plates in other regions.
	perCellQuota := 3
	if limit < gridCells*3 {
		perCellQuota = maxInt(limit/gridCells, 1)
	}
	for round := 0; round < perCellQuota && len(kept) < limit; round++ {
		for cell := 0; cell < gridCells && len(kept) < limit; cell++ {
			if cellCounts[cell] > round {
				continue
			}
			for i, c := range nmsPool {
				if selected[i] || cellIndex(c) != cell {
					continue
				}
				selected[i] = true
				cellCounts[cell]++
				kept = append(kept, c)
				break
			}
		}
	}

	// Fill remaining slots up to limit by highest global rankScore.
	for i, c := range nmsPool {
		if len(kept) >= limit {
			break
		}
		if selected[i] {
			continue
		}
		selected[i] = true
		kept = append(kept, c)
	}

	sort.Slice(kept, func(i, j int) bool {
		si := rankScore(kept[i])
		sj := rankScore(kept[j])
		if si != sj {
			return si > sj
		}
		return kept[i].EdgeScore > kept[j].EdgeScore
	})
	return kept
}

// isCoarseDuplicate merges near-identical coarse Hough peaks before fine 1px refinement
// while preserving concentric or distinct-scale candidates.
func isCoarseDuplicate(a, b RawCandidate) bool {
	dist := math.Hypot(a.CX-b.CX, a.CY-b.CY)
	rDiff := math.Abs(a.MajorRadiusPx - b.MajorRadiusPx)
	return dist < 10.0 && rDiff <= 6.0
}

// isNMSSuppressed reports whether lower-scoring candidate b overlaps higher-scoring candidate a
// closely enough in both position and scale to be considered the same ellipse.
func isNMSSuppressed(a, b RawCandidate) bool {
	dist := math.Hypot(a.CX-b.CX, a.CY-b.CY)
	minRx := math.Min(a.MajorRadiusPx*a.AxisRatio, b.MajorRadiusPx*b.AxisRatio)
	maxR := math.Max(a.MajorRadiusPx, b.MajorRadiusPx)
	rDiff := math.Abs(a.MajorRadiusPx - b.MajorRadiusPx)

	if dist < math.Max(10.0, 0.38*minRx) && rDiff <= math.Max(10.0, 0.35*maxR) {
		return true
	}
	if dist < 8.0 && rDiff <= 0.45*maxR {
		return true
	}
	return false
}

func validateFrame(frame *model.Frame) error {
	if frame == nil {
		return errors.New("markerless: frame is nil")
	}
	expectedBytes, err := frame.Format.FrameBytes(frame.Width, frame.Height)
	if err != nil {
		return fmt.Errorf("markerless: invalid frame: %w", err)
	}
	stride := frameStride(frame)
	minStride := frame.Format.StrideBytes(frame.Width)
	if stride < minStride {
		return fmt.Errorf("markerless: frame stride %d < minimum %d", stride, minStride)
	}
	minBytes := expectedBytes
	switch frame.Format {
	case model.PixelFormatRGB24:
		minBytes = stride * frame.Height
	case model.PixelFormatNV12:
		minBytes = (stride * frame.Height * 3) / 2
	}
	if len(frame.Data) < minBytes {
		return fmt.Errorf("markerless: frame data length %d < required %d", len(frame.Data), minBytes)
	}
	return nil
}

func frameStride(frame *model.Frame) int {
	if frame.Stride > 0 {
		return frame.Stride
	}
	return frame.Format.StrideBytes(frame.Width)
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func clampFloat(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
