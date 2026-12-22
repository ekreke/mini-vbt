package vision

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// DefaultCalibratorMinConfidence is the minimum box confidence accepted during plate calibration.
	DefaultCalibratorMinConfidence = 0.5
	// DefaultCalibratorTargetSamples is the default number of plate detections collected before Ready returns true.
	DefaultCalibratorTargetSamples = 15
	// DefaultCalibratorMinHeightPx rejects degenerate tiny boxes during scale calibration.
	DefaultCalibratorMinHeightPx = 10.0
)

// ScaleCalibration stores pixel-to-meter conversion derived from a known 450mm barbell plate diameter.
type ScaleCalibration struct {
	PixelsPerMeter float64 `json:"pixels_per_meter"`
	PlateDiameterM float64 `json:"plate_diameter_m"`
	SampleCount    int     `json:"sample_count"`
	CalibratedAtNS int64   `json:"calibrated_at_ns"`
	Manual         bool    `json:"manual"`
	Valid          bool    `json:"valid"`
}

// NewManualScaleCalibration constructs a validated manual pixel-to-meter calibration fallback.
func NewManualScaleCalibration(pixelsPerMeter float64, calibratedAtNS int64) (ScaleCalibration, error) {
	if pixelsPerMeter <= 0 || math.IsNaN(pixelsPerMeter) || math.IsInf(pixelsPerMeter, 0) {
		return ScaleCalibration{}, fmt.Errorf("vision: manual pixels_per_meter must be positive finite, got %v", pixelsPerMeter)
	}
	return ScaleCalibration{
		PixelsPerMeter: pixelsPerMeter,
		PlateDiameterM: model.DefaultPlateDiameterM,
		SampleCount:    1,
		CalibratedAtNS: calibratedAtNS,
		Manual:         true,
		Valid:          true,
	}, nil
}

// PixelsToMeters converts a pixel distance to meters. Returns 0 if calibration is invalid.
func (c ScaleCalibration) PixelsToMeters(px float64) float64 {
	if !c.Valid || c.PixelsPerMeter <= 0 {
		return 0
	}
	return px / c.PixelsPerMeter
}

// MetersToPixels converts a meter distance to pixels. Returns 0 if calibration is invalid.
func (c ScaleCalibration) MetersToPixels(m float64) float64 {
	if !c.Valid || c.PixelsPerMeter <= 0 {
		return 0
	}
	return m * c.PixelsPerMeter
}

// ImageDeltaToWorldMeters projects an image-plane displacement (dxPx right, dyPxDown downward)
// into world coordinates (dxM horizontal right, dzM vertically up along +Z),
// applying pixel-to-meter scaling and optional IMU static gravity tilt correction.
func (c ScaleCalibration) ImageDeltaToWorldMeters(dxPx, dyPxDown float64, tilt model.CameraTiltCalibration) (dxM, dzM float64) {
	if !c.Valid || c.PixelsPerMeter <= 0 {
		return 0, 0
	}
	dxImgM := dxPx / c.PixelsPerMeter
	dyImgUpM := -dyPxDown / c.PixelsPerMeter

	if !tilt.Valid {
		return dxImgM, dyImgUpM
	}
	dxWorldM := dxImgM*math.Cos(tilt.RollRad) - dyImgUpM*math.Sin(tilt.RollRad)
	dzWorldM := tilt.CorrectVerticalDisplacement(dxImgM, dyImgUpM)
	return dxWorldM, dzWorldM
}

// CalibratorOption configures ScaleCalibrator behavior.
type CalibratorOption func(*ScaleCalibrator)

// WithCalibratorMinConfidence sets the minimum detection confidence required for calibration samples.
func WithCalibratorMinConfidence(minConf float64) CalibratorOption {
	return func(c *ScaleCalibrator) {
		if minConf >= 0 && minConf <= 1 {
			c.minConfidence = minConf
		}
	}
}

// WithCalibratorTargetSamples sets how many valid samples mark the calibrator as Ready.
func WithCalibratorTargetSamples(n int) CalibratorOption {
	return func(c *ScaleCalibrator) {
		if n > 0 {
			c.targetSamples = n
		}
	}
}

// WithCalibratorMinHeightPx sets the minimum bounding box height in pixels accepted as a plate.
func WithCalibratorMinHeightPx(minH float64) CalibratorOption {
	return func(c *ScaleCalibrator) {
		if minH > 0 {
			c.minHeightPx = minH
		}
	}
}

// WithCalibratorTargetLabels restricts accepted detections to the specified class labels.
func WithCalibratorTargetLabels(labels ...string) CalibratorOption {
	return func(c *ScaleCalibrator) {
		if len(labels) == 0 {
			c.targetLabels = nil
			return
		}
		c.targetLabels = make(map[string]struct{}, len(labels))
		for _, l := range labels {
			if l != "" {
				c.targetLabels[l] = struct{}{}
			}
		}
	}
}

// ScaleCalibrator estimates pixels-per-meter from multi-frame bounding box heights of a standard barbell plate.
// Using box height minimizes yaw-induced perspective foreshortening when filming from a side/angled view.
type ScaleCalibrator struct {
	plateDiameterM  float64
	minConfidence   float64
	targetSamples   int
	minHeightPx     float64
	targetLabels    map[string]struct{}
	heightsPx       []float64
	lastTimestampNS int64
}

// NewScaleCalibrator creates a ScaleCalibrator for a plate of known diameter in meters (defaults to 0.450m).
func NewScaleCalibrator(plateDiameterM float64, opts ...CalibratorOption) *ScaleCalibrator {
	if plateDiameterM <= 0 || math.IsNaN(plateDiameterM) || math.IsInf(plateDiameterM, 0) {
		plateDiameterM = model.DefaultPlateDiameterM
	}
	c := &ScaleCalibrator{
		plateDiameterM: plateDiameterM,
		minConfidence:  DefaultCalibratorMinConfidence,
		targetSamples:  DefaultCalibratorTargetSamples,
		minHeightPx:    DefaultCalibratorMinHeightPx,
	}
	for _, opt := range opts {
		opt(c)
	}
	c.heightsPx = make([]float64, 0, c.targetSamples)
	return c
}

// AddDetection validates a single plate bounding box and records its pixel height.
// Returns true once at least targetSamples valid measurements have been collected.
func (c *ScaleCalibrator) AddDetection(box model.DetectionBox, timestampNS int64) bool {
	if !c.isValidBox(box) {
		return c.Ready()
	}
	c.heightsPx = append(c.heightsPx, box.Height())
	c.lastTimestampNS = timestampNS
	return c.Ready()
}

// AddDetections selects the highest-confidence valid plate box in a frame and records its height.
// Returns true once Ready.
func (c *ScaleCalibrator) AddDetections(boxes []model.DetectionBox, timestampNS int64) bool {
	bestIdx := -1
	bestConf := -1.0
	for i := range boxes {
		if !c.isValidBox(boxes[i]) {
			continue
		}
		if boxes[i].Confidence > bestConf {
			bestConf = boxes[i].Confidence
			bestIdx = i
		}
	}
	if bestIdx >= 0 {
		c.heightsPx = append(c.heightsPx, boxes[bestIdx].Height())
		c.lastTimestampNS = timestampNS
	}
	return c.Ready()
}

func (c *ScaleCalibrator) isValidBox(box model.DetectionBox) bool {
	if box.Confidence < c.minConfidence || math.IsNaN(box.Confidence) {
		return false
	}
	if len(c.targetLabels) > 0 {
		if _, ok := c.targetLabels[box.Label]; !ok {
			return false
		}
	}
	w := box.Width()
	h := box.Height()
	if w <= 0 || h < c.minHeightPx || math.IsNaN(w) || math.IsNaN(h) || math.IsInf(w, 0) || math.IsInf(h, 0) {
		return false
	}
	return true
}

// SampleCount returns the number of accepted plate height samples.
func (c *ScaleCalibrator) SampleCount() int {
	return len(c.heightsPx)
}

// Ready reports whether at least targetSamples valid detections have been collected.
func (c *ScaleCalibrator) Ready() bool {
	return len(c.heightsPx) >= c.targetSamples
}

// Reset clears all accumulated calibration samples.
func (c *ScaleCalibrator) Reset() {
	c.heightsPx = c.heightsPx[:0]
	c.lastTimestampNS = 0
}

// Finalize computes a robust IQR-filtered median pixels-per-meter calibration from collected samples.
func (c *ScaleCalibrator) Finalize(calibratedAtNS int64) (ScaleCalibration, error) {
	if len(c.heightsPx) == 0 {
		return ScaleCalibration{}, errors.New("vision: no valid plate detections collected for calibration")
	}

	sorted := make([]float64, len(c.heightsPx))
	copy(sorted, c.heightsPx)
	sort.Float64s(sorted)

	filtered := sorted
	if len(sorted) >= 4 {
		q1 := percentileSorted(sorted, 0.25)
		q3 := percentileSorted(sorted, 0.75)
		iqr := q3 - q1
		low := q1 - 1.5*iqr
		high := q3 + 1.5*iqr

		inliers := make([]float64, 0, len(sorted))
		for _, v := range sorted {
			if v >= low && v <= high {
				inliers = append(inliers, v)
			}
		}
		if len(inliers) > 0 {
			filtered = inliers
		}
	}

	medianPx := percentileSorted(filtered, 0.5)
	if medianPx <= 0 {
		return ScaleCalibration{}, errors.New("vision: median plate height must be positive")
	}

	ts := calibratedAtNS
	if ts == 0 {
		ts = c.lastTimestampNS
	}

	return ScaleCalibration{
		PixelsPerMeter: medianPx / c.plateDiameterM,
		PlateDiameterM: c.plateDiameterM,
		SampleCount:    len(filtered),
		CalibratedAtNS: ts,
		Manual:         false,
		Valid:          true,
	}, nil
}

// percentileSorted computes the linear-interpolated percentile p in [0, 1] of a non-empty sorted slice.
func percentileSorted(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 || p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[n-1]
	}
	pos := p * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}
