package ui

import (
	"math"
	"strconv"
	"strings"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// DefaultHUDWidth and DefaultHUDHeight match the 2.4-inch PineaCAM landscape LCD.
	DefaultHUDWidth  = 640
	DefaultHUDHeight = 480
)

// ButtonID identifies an interactive touchscreen target on the LCD HUD.
type ButtonID int

const (
	ButtonNone ButtonID = iota
	ButtonStartStop
	ButtonExercise
	ButtonQR
	ButtonExit
)

// String returns a human-readable button identifier.
func (b ButtonID) String() string {
	switch b {
	case ButtonStartStop:
		return "start_stop"
	case ButtonExercise:
		return "exercise"
	case ButtonQR:
		return "qr"
	case ButtonExit:
		return "exit"
	default:
		return "none"
	}
}

// Rect defines an axis-aligned pixel rectangle with half-open bounds [X, X+W) x [Y, Y+H).
type Rect struct {
	X int
	Y int
	W int
	H int
}

// Contains reports whether pixel coordinate (x, y) lies inside the rectangle.
func (r Rect) Contains(x, y int) bool {
	return x >= r.X && x < r.X+r.W && y >= r.Y && y < r.Y+r.H
}

// OverlayBox describes a detected or tracked barbell plate bounding box in source frame coordinates.
type OverlayBox struct {
	X1     float64
	Y1     float64
	X2     float64
	Y2     float64
	Valid  bool
	Locked bool
}

// HUDState holds all live telemetry and UI state needed to render a single HUD frame.
type HUDState struct {
	Title            string
	Exercise         model.ExerciseType
	LoadKg           float64
	SetActive        bool
	Phase            model.RepPhase
	CompletedReps    int
	LatestMeanVelMPS float64
	InstantVelMPS    float64
	VelocityLossPct  float64
	VLThresholdPct   float64
	StopRecommended  bool
	CameraFPS        float64
	ScaleValid       bool
	PixelsPerMeter   float64
	DashboardURL     string
	ShowQR           bool
	RealtimeActive   bool
	CoachToast       string
	CoachToastUrgent bool
	PlateBox         OverlayBox
	Trail            []model.Vec2
}

// HUDRenderer renders a 640x480 RGB24 HUD frame using a single reusable frame buffer
// to avoid per-frame garbage collection on embedded ARM64 hardware.
type HUDRenderer struct {
	w   int
	h   int
	buf []byte

	// Precomputed interactive rectangles matching the rendered button geometry.
	exitRect      Rect
	startStopRect Rect
	exerciseRect  Rect
	qrRect        Rect
	qrModalRect   Rect

	// Cached QR state to avoid re-encoding the same URL on every frame.
	cachedQRURL    string
	cachedQRMatrix [][]bool
	cachedQRErr    bool

	// Tracks whether the most recent rendered frame displayed the QR modal overlay.
	lastShowQR bool

	// Monotonic frame counter driving subtle non-allocating HUD animations (e.g. AI LIVE dot pulse).
	frameCount uint64

	// Reusable formatting scratch buffer for zero-allocation numeric rendering.
	scratch [64]byte
}

// NewHUDRenderer constructs a reusable HUD renderer (defaulting to 640x480).
func NewHUDRenderer(width, height int) *HUDRenderer {
	if width <= 0 {
		width = DefaultHUDWidth
	}
	if height <= 0 {
		height = DefaultHUDHeight
	}

	r := &HUDRenderer{
		w:   width,
		h:   height,
		buf: make([]byte, width*height*3),
	}
	r.initLayoutRects()
	return r
}

func (r *HUDRenderer) initLayoutRects() {
	sx := func(v int) int { return (v * r.w) / DefaultHUDWidth }
	sy := func(v int) int { return (v * r.h) / DefaultHUDHeight }

	r.exitRect = Rect{X: sx(544), Y: sy(8), W: sx(632) - sx(544), H: sy(58) - sy(8)}
	r.startStopRect = Rect{X: sx(12), Y: sy(404), W: sx(220) - sx(12), H: sy(470) - sy(404)}
	r.exerciseRect = Rect{X: sx(234), Y: sy(404), W: sx(468) - sx(234), H: sy(470) - sy(404)}
	r.qrRect = Rect{X: sx(482), Y: sy(404), W: sx(628) - sx(482), H: sy(470) - sy(404)}
	r.qrModalRect = Rect{X: sx(110), Y: sy(68), W: sx(530) - sx(110), H: sy(394) - sy(68)}
}

// Width returns the configured HUD output width in pixels.
func (r *HUDRenderer) Width() int { return r.w }

// Height returns the configured HUD output height in pixels.
func (r *HUDRenderer) Height() int { return r.h }

// ButtonRect returns the exact pixel bounding rectangle for a button.
func (r *HUDRenderer) ButtonRect(id ButtonID) Rect {
	switch id {
	case ButtonExit:
		return r.exitRect
	case ButtonStartStop:
		return r.startStopRect
	case ButtonExercise:
		return r.exerciseRect
	case ButtonQR:
		return r.qrRect
	default:
		return Rect{}
	}
}

// HitTest maps touch coordinates (x, y) to the corresponding HUD button.
// When the QR overlay is active, tapping inside the QR modal card also returns ButtonQR to close it.
func (r *HUDRenderer) HitTest(x, y int) ButtonID {
	if r.exitRect.Contains(x, y) {
		return ButtonExit
	}
	if r.qrRect.Contains(x, y) {
		return ButtonQR
	}
	if r.lastShowQR && r.qrModalRect.Contains(x, y) {
		return ButtonQR
	}
	if r.startStopRect.Contains(x, y) {
		return ButtonStartStop
	}
	if r.exerciseRect.Contains(x, y) {
		return ButtonExercise
	}
	return ButtonNone
}

// Render composites the live camera frame (if present) and all VBT HUD overlays
// into the renderer's internal RGB24 buffer and returns a slice referencing that buffer.
func (r *HUDRenderer) Render(srcW, srcH int, srcRGB []byte, state HUDState) []byte {
	r.lastShowQR = state.ShowQR

	// Step 1: Blit or letterbox source RGB24 frame into internal buffer.
	dstOffX, dstOffY, dstW, dstH := r.blitSourceFrame(srcW, srcH, srcRGB)

	// Step 2: Draw barbell trajectory trail and plate lock overlay over live video.
	if srcW > 0 && srcH > 0 {
		r.drawTrail(srcW, srcH, dstOffX, dstOffY, dstW, dstH, state.Trail)
		if state.PlateBox.Valid {
			r.drawPlateBox(srcW, srcH, dstOffX, dstOffY, dstW, dstH, state.PlateBox)
		}
	}

	// Step 3: Draw semi-transparent top status bar + EXIT button.
	r.drawTopBar(state)

	// Step 4: Draw CoachToast banner below the top bar when QR modal is hidden.
	if !state.ShowQR && state.CoachToast != "" {
		r.drawCoachToast(state.CoachToast, state.CoachToastUrgent)
	}

	// Step 5: Draw semi-transparent bottom telemetry strip.
	r.drawTelemetryStrip(state)

	// Step 6: Draw solid bottom touch control bar with START/STOP, EXERCISE, QR buttons.
	r.drawControlBar(state)

	// Step 7: Draw QR code modal overlay if requested, keeping EXIT and bottom buttons accessible.
	if state.ShowQR {
		r.drawQRModal(state)
	}

	r.frameCount++
	return r.buf
}

// blitSourceFrame copies or nearest-neighbor letterboxes srcRGB into r.buf.
// Returns the destination viewport rectangle inside the HUD frame.
func (r *HUDRenderer) blitSourceFrame(srcW, srcH int, srcRGB []byte) (offX, offY, dstW, dstH int) {
	expectedSrc := srcW * srcH * 3
	if srcW <= 0 || srcH <= 0 || len(srcRGB) < expectedSrc {
		fillSolidRGB(r.buf, r.w, r.h, 0x10, 0x15, 0x1F)
		return 0, 0, r.w, r.h
	}

	if srcW == r.w && srcH == r.h {
		copy(r.buf, srcRGB[:expectedSrc])
		return 0, 0, r.w, r.h
	}

	// Compute aspect-preserving letterbox viewport.
	if srcW*r.h >= r.w*srcH {
		dstW = r.w
		dstH = (srcH * r.w) / srcW
		if dstH < 1 {
			dstH = 1
		}
		offX = 0
		offY = (r.h - dstH) / 2
	} else {
		dstH = r.h
		dstW = (srcW * r.h) / srcH
		if dstW < 1 {
			dstW = 1
		}
		offX = (r.w - dstW) / 2
		offY = 0
	}

	// Fill letterbox bars only (avoid writing pixels that will be overwritten).
	if offY > 0 {
		fillRect(r.buf, r.w, r.h, 0, 0, r.w, offY, 0x10, 0x15, 0x1F)
		fillRect(r.buf, r.w, r.h, 0, offY+dstH, r.w, r.h-(offY+dstH), 0x10, 0x15, 0x1F)
	}
	if offX > 0 {
		fillRect(r.buf, r.w, r.h, 0, offY, offX, dstH, 0x10, 0x15, 0x1F)
		fillRect(r.buf, r.w, r.h, offX+dstW, offY, r.w-(offX+dstW), dstH, 0x10, 0x15, 0x1F)
	}

	// Fast integer nearest-neighbor blit using 16.16 fixed-point stepping.
	xStep := (srcW << 16) / dstW
	yStep := (srcH << 16) / dstH
	srcStride := srcW * 3
	dstStride := r.w * 3

	syFP := 0
	for dy := 0; dy < dstH; dy++ {
		sy := syFP >> 16
		if sy >= srcH {
			sy = srcH - 1
		}
		srcRow := srcRGB[sy*srcStride:]
		dstIdx := (offY+dy)*dstStride + offX*3
		sxFP := 0
		for dx := 0; dx < dstW; dx++ {
			sx := (sxFP >> 16) * 3
			r.buf[dstIdx] = srcRow[sx]
			r.buf[dstIdx+1] = srcRow[sx+1]
			r.buf[dstIdx+2] = srcRow[sx+2]
			dstIdx += 3
			sxFP += xStep
		}
		syFP += yStep
	}
	return offX, offY, dstW, dstH
}

func mapPoint(px, py float64, srcW, srcH, offX, offY, dstW, dstH int) (int, int) {
	x := offX + int(math.Round(px*float64(dstW)/float64(srcW)))
	y := offY + int(math.Round(py*float64(dstH)/float64(srcH)))
	return x, y
}

func (r *HUDRenderer) drawTrail(srcW, srcH, offX, offY, dstW, dstH int, trail []model.Vec2) {
	n := len(trail)
	if n == 0 {
		return
	}
	// Cap to most recent 30 points for visual clarity.
	start := 0
	if n > 30 {
		start = n - 30
	}
	pts := trail[start:]
	count := len(pts)

	prevX, prevY := mapPoint(pts[0].X, pts[0].Y, srcW, srcH, offX, offY, dstW, dstH)
	for i := 1; i < count; i++ {
		curX, curY := mapPoint(pts[i].X, pts[i].Y, srcW, srcH, offX, offY, dstW, dstH)
		// Brighten cyan gradient from oldest to newest point.
		frac := (i * 255) / count
		cr := uint8((frac * 40) / 255)
		cg := uint8(110 + (frac*125)/255)
		cb := uint8(150 + (frac*105)/255)
		drawThickLine(r.buf, r.w, r.h, prevX, prevY, curX, curY, 3, cr, cg, cb)
		prevX, prevY = curX, curY
	}

	// Draw glowing dots along trajectory with bright head marker.
	for i := 0; i < count; i++ {
		px, py := mapPoint(pts[i].X, pts[i].Y, srcW, srcH, offX, offY, dstW, dstH)
		radius := 2
		if i == count-1 {
			radius = 5
			fillCircle(r.buf, r.w, r.h, px, py, radius+2, 0, 180, 210)
			fillCircle(r.buf, r.w, r.h, px, py, radius, 160, 255, 255)
		} else if i%2 == 0 {
			fillCircle(r.buf, r.w, r.h, px, py, radius, 0, 229, 255)
		}
	}
}

func (r *HUDRenderer) drawPlateBox(srcW, srcH, offX, offY, dstW, dstH int, box OverlayBox) {
	x1, y1 := mapPoint(box.X1, box.Y1, srcW, srcH, offX, offY, dstW, dstH)
	x2, y2 := mapPoint(box.X2, box.Y2, srcW, srcH, offX, offY, dstW, dstH)
	if x2 < x1 {
		x1, x2 = x2, x1
	}
	if y2 < y1 {
		y1, y2 = y2, y1
	}
	bw := x2 - x1
	bh := y2 - y1
	if bw < 4 || bh < 4 {
		return
	}

	// Neon green when locked, amber when searching.
	var cr, cg, cb uint8
	if box.Locked {
		cr, cg, cb = 0x39, 0xFF, 0x14
	} else {
		cr, cg, cb = 0xFF, 0xB3, 0x00
	}

	// Subtle outer box + bold tactical corner brackets.
	strokeRect(r.buf, r.w, r.h, x1, y1, bw, bh, 1, cr/2, cg/2, cb/2)
	corner := bw / 4
	if bh/4 < corner {
		corner = bh / 4
	}
	if corner < 10 {
		corner = 10
	}
	if corner > 24 {
		corner = 24
	}
	// Top-left corner
	fillRect(r.buf, r.w, r.h, x1, y1, corner, 3, cr, cg, cb)
	fillRect(r.buf, r.w, r.h, x1, y1, 3, corner, cr, cg, cb)
	// Top-right corner
	fillRect(r.buf, r.w, r.h, x2-corner, y1, corner, 3, cr, cg, cb)
	fillRect(r.buf, r.w, r.h, x2-3, y1, 3, corner, cr, cg, cb)
	// Bottom-left corner
	fillRect(r.buf, r.w, r.h, x1, y2-3, corner, 3, cr, cg, cb)
	fillRect(r.buf, r.w, r.h, x1, y2-corner, 3, corner, cr, cg, cb)
	// Bottom-right corner
	fillRect(r.buf, r.w, r.h, x2-corner, y2-3, corner, 3, cr, cg, cb)
	fillRect(r.buf, r.w, r.h, x2-3, y2-corner, 3, corner, cr, cg, cb)

	// Draw inscribed plate circle and center crosshair.
	cx := (x1 + x2) / 2
	cy := (y1 + y2) / 2
	rad := bw / 2
	if bh/2 < rad {
		rad = bh / 2
	}
	if rad >= 8 {
		drawCircleOutline(r.buf, r.w, r.h, cx, cy, rad, cr, cg, cb)
		drawCircleOutline(r.buf, r.w, r.h, cx, cy, rad-1, cr, cg, cb)
	}
	fillRect(r.buf, r.w, r.h, cx-7, cy-1, 15, 3, cr, cg, cb)
	fillRect(r.buf, r.w, r.h, cx-1, cy-7, 3, 15, cr, cg, cb)
}

func (r *HUDRenderer) drawTopBar(state HUDState) {
	barH := 64
	blendRect(r.buf, r.w, r.h, 0, 0, r.w, barH, 10, 16, 26, 174)
	fillRect(r.buf, r.w, r.h, 0, barH-1, r.w, 1, 38, 56, 78)

	// Title on top-left.
	title := state.Title
	if title == "" {
		title = "MINI VBT"
	}
	DrawTextShadow(r.buf, r.w, r.h, 12, 10, 2, title, 255, 255, 255)
	titleW, _ := MeasureText(title, 2)

	// FPS badge right after title.
	badgeX := 12 + titleW + 12
	if badgeX < 118 {
		badgeX = 118
	}
	fpsBytes := r.formatFPS(state.CameraFPS)
	fpsW, _ := measureTextBytes(fpsBytes, 2)
	fpsPillW := fpsW + 14
	fillRoundedRect(r.buf, r.w, r.h, badgeX, 7, fpsPillW, 22, 24, 36, 52)
	strokeRect(r.buf, r.w, r.h, badgeX, 7, fpsPillW, 22, 1, 0, 172, 193)
	drawTextBytes(r.buf, r.w, r.h, badgeX+7, 11, 2, fpsBytes, 128, 222, 234)

	// Reserve space on the top row for the live AI indicator badge just left of EXIT.
	topRowRightLimit := r.exitRect.X - 8
	var aiPillX, aiPillW int
	drawAILive := false
	if state.RealtimeActive {
		const aiLabel = "AI LIVE"
		aiTextW, _ := MeasureText(aiLabel, 2)
		// Layout: 6px left pad + 7px dot + 5px gap + text + 6px right pad.
		aiPillW = 6 + 7 + 5 + aiTextW + 6
		aiPillX = r.exitRect.X - 6 - aiPillW
		if aiPillX > badgeX+fpsPillW+8 {
			drawAILive = true
			topRowRightLimit = aiPillX - 6
		}
	}

	// Calibration badge ("AUTO 450MM" or "SCANNING").
	calX := badgeX + fpsPillW + 8
	var calText string
	var calBgR, calBgG, calBgB uint8
	var calFgR, calFgG, calFgB uint8
	if state.ScaleValid {
		calText = "AUTO 450MM"
		calBgR, calBgG, calBgB = 14, 52, 32
		calFgR, calFgG, calFgB = 57, 255, 20
	} else {
		calText = "SCANNING"
		calBgR, calBgG, calBgB = 58, 38, 10
		calFgR, calFgG, calFgB = 255, 193, 7
	}
	calW, _ := MeasureText(calText, 2)
	calPillW := calW + 14
	if calX+calPillW < topRowRightLimit {
		fillRoundedRect(r.buf, r.w, r.h, calX, 7, calPillW, 22, calBgR, calBgG, calBgB)
		strokeRect(r.buf, r.w, r.h, calX, 7, calPillW, 22, 1, calFgR, calFgG, calFgB)
		DrawText(r.buf, r.w, r.h, calX+7, 11, 2, calText, calFgR, calFgG, calFgB)
	}

	// Optional load badge if space permits before AI LIVE / EXIT button.
	loadX := calX + calPillW + 8
	if state.LoadKg > 0 {
		loadBytes := r.formatLoad(state.LoadKg)
		loadW, _ := measureTextBytes(loadBytes, 2)
		loadPillW := loadW + 14
		if loadX+loadPillW < topRowRightLimit {
			fillRoundedRect(r.buf, r.w, r.h, loadX, 7, loadPillW, 22, 28, 38, 54)
			strokeRect(r.buf, r.w, r.h, loadX, 7, loadPillW, 22, 1, 120, 144, 156)
			drawTextBytes(r.buf, r.w, r.h, loadX+7, 11, 2, loadBytes, 236, 239, 241)
		}
	}

	// Full-duplex AI LIVE pill badge just left of EXIT.
	if drawAILive {
		fillRoundedRect(r.buf, r.w, r.h, aiPillX, 7, aiPillW, 22, 8, 44, 38)
		strokeRect(r.buf, r.w, r.h, aiPillX, 7, aiPillW, 22, 1, 0x00, 0xE6, 0x76)
		dotCX := aiPillX + 9
		dotCY := 18
		if (r.frameCount/15)%2 == 0 {
			fillCircle(r.buf, r.w, r.h, dotCX, dotCY, 4, 0x00, 0xE5, 0xFF)
			fillCircle(r.buf, r.w, r.h, dotCX, dotCY, 3, 0x39, 0xFF, 0x14)
		} else {
			fillCircle(r.buf, r.w, r.h, dotCX, dotCY, 3, 0x00, 0xE6, 0x76)
		}
		DrawText(r.buf, r.w, r.h, aiPillX+18, 11, 2, "AI LIVE", 0x69, 0xF0, 0xAE)
	}

	// Second row inside top bar: compact dashboard URL.
	if state.DashboardURL != "" {
		urlText := trimURLScheme(state.DashboardURL)
		urlScale := 2
		urlW, _ := MeasureText(urlText, urlScale)
		if 12+urlW > r.exitRect.X-12 {
			urlScale = 1
		}
		DrawTextShadow(r.buf, r.w, r.h, 12, 38, urlScale, urlText, 100, 255, 218)
	}

	// Top-right EXIT button (#E53935).
	ex := r.exitRect
	fillRoundedRect(r.buf, r.w, r.h, ex.X, ex.Y, ex.W, ex.H, 0xE5, 0x39, 0x35)
	strokeRect(r.buf, r.w, r.h, ex.X, ex.Y, ex.W, ex.H, 2, 0xFF, 0x8A, 0x80)
	drawCenteredTextShadow(r.buf, r.w, r.h, ex, 2, "X EXIT", 255, 255, 255)
}

// drawCoachToast renders a zero-allocation coach alert/guidance banner just below the top bar.
func (r *HUDRenderer) drawCoachToast(toast string, urgent bool) {
	msg := strings.TrimSpace(toast)
	if msg == "" {
		return
	}

	const (
		marginX   = 12
		toastY    = 66
		toastH    = 30
		accentW   = 5
		padLeft   = 10
		padRight  = 12
		textScale = 2
	)

	innerChrome := 1 + accentW + padLeft + padRight + 1
	maxCardW := r.w - 2*marginX
	if maxCardW <= innerChrome+fontWidth*textScale {
		return
	}
	maxTextW := maxCardW - innerChrome
	// MeasureText(n chars, scale) = (n*fontAdvance - 1) * scale <= maxTextW.
	maxChars := (maxTextW/textScale + 1) / fontAdvance
	if maxChars <= 0 {
		return
	}

	truncated := false
	displayLen := len(msg)
	if len(msg) > maxChars {
		if maxChars > 3 {
			msg = msg[:maxChars-3]
			truncated = true
			displayLen = maxChars
		} else {
			msg = msg[:maxChars]
			displayLen = maxChars
		}
	}

	textW := (displayLen*fontAdvance - 1) * textScale
	textH := fontHeight * textScale
	cardW := innerChrome + textW
	if cardW > maxCardW {
		cardW = maxCardW
	}
	cardX := (r.w - cardW) / 2

	var bgR, bgG, bgB uint8
	var bgAlpha int
	var accentR, accentG, accentB uint8
	var borderR, borderG, borderB uint8
	var textR, textG, textB uint8

	if urgent {
		bgR, bgG, bgB, bgAlpha = 36, 10, 14, 214
		accentR, accentG, accentB = 0xFF, 0x17, 0x44
		borderR, borderG, borderB = 0xFF, 0x91, 0x00
		textR, textG, textB = 0xFF, 0xF3, 0xE0
	} else {
		bgR, bgG, bgB, bgAlpha = 10, 24, 34, 206
		accentR, accentG, accentB = 0x00, 0xE6, 0x76
		borderR, borderG, borderB = 0x00, 0xE5, 0xFF
		textR, textG, textB = 0xE0, 0xFF, 0xFA
	}

	blendRect(r.buf, r.w, r.h, cardX, toastY, cardW, toastH, bgR, bgG, bgB, bgAlpha)
	strokeRect(r.buf, r.w, r.h, cardX, toastY, cardW, toastH, 1, borderR, borderG, borderB)
	fillRect(r.buf, r.w, r.h, cardX+1, toastY+1, accentW, toastH-2, accentR, accentG, accentB)

	textX := cardX + 1 + accentW + padLeft
	textY := toastY + (toastH-textH)/2
	DrawTextShadow(r.buf, r.w, r.h, textX, textY, textScale, msg, textR, textG, textB)
	if truncated {
		ellipsisX := textX + len(msg)*fontAdvance*textScale
		DrawTextShadow(r.buf, r.w, r.h, ellipsisX, textY, textScale, "...", textR, textG, textB)
	}
}

func (r *HUDRenderer) drawTelemetryStrip(state HUDState) {
	stripY := 300
	stripH := 96
	blendRect(r.buf, r.w, r.h, 0, stripY, r.w, stripH, 10, 15, 24, 188)

	// Top accent line (vivid red alert when StopRecommended).
	if state.StopRecommended {
		fillRect(r.buf, r.w, r.h, 0, stripY, r.w, 3, 0xFF, 0x17, 0x44)
	} else {
		fillRect(r.buf, r.w, r.h, 0, stripY, r.w, 2, 0x26, 0x38, 0x4E)
	}

	// Subtle vertical zone dividers.
	fillRect(r.buf, r.w, r.h, 256, stripY+10, 1, stripH-20, 42, 58, 78)
	fillRect(r.buf, r.w, r.h, 434, stripY+10, 1, stripH-20, 42, 58, 78)

	// Compute velocity-loss severity color.
	vlThresh := state.VLThresholdPct
	if vlThresh <= 0 {
		vlThresh = 20.0
	}
	vlRatio := state.VelocityLossPct / vlThresh
	if vlRatio < 0 {
		vlRatio = 0
	}
	var metricR, metricG, metricB uint8
	switch {
	case state.StopRecommended || vlRatio >= 1.0:
		metricR, metricG, metricB = 0xFF, 0x52, 0x52
	case vlRatio >= 0.75:
		metricR, metricG, metricB = 0xFF, 0xD7, 0x40
	default:
		metricR, metricG, metricB = 0x00, 0xE6, 0x76
	}

	// Left Zone (X: 12..250): Huge Mean Velocity + "m/s".
	DrawText(r.buf, r.w, r.h, 14, stripY+8, 2, "MEAN VEL", 144, 164, 174)
	velBytes := r.formatFloat2(state.LatestMeanVelMPS)
	velScale := 5
	velW, velH := measureTextBytes(velBytes, velScale)
	if velW > 175 {
		velScale = 4
		velW, velH = measureTextBytes(velBytes, velScale)
	}
	velY := stripY + 34
	drawTextBytesShadow(r.buf, r.w, r.h, 14, velY, velScale, velBytes, metricR, metricG, metricB)
	DrawTextShadow(r.buf, r.w, r.h, 14+velW+10, velY+velH-21, 3, "m/s", 176, 190, 197)

	// Center Zone (X: 266..428): Phase pill + Huge Rep Count + "REPS".
	phaseLabel, pBgR, pBgG, pBgB, pFgR, pFgG, pFgB := phaseStyle(state.Phase)
	pW, _ := MeasureText(phaseLabel, 2)
	pPillW := pW + 18
	fillRoundedRect(r.buf, r.w, r.h, 270, stripY+8, pPillW, 22, pBgR, pBgG, pBgB)
	strokeRect(r.buf, r.w, r.h, 270, stripY+8, pPillW, 22, 1, pFgR, pFgG, pFgB)
	DrawText(r.buf, r.w, r.h, 279, stripY+12, 2, phaseLabel, pFgR, pFgG, pFgB)

	repBytes := r.formatInt(state.CompletedReps)
	repScale := 5
	repW, repH := measureTextBytes(repBytes, repScale)
	if repW > 95 {
		repScale = 4
		repW, repH = measureTextBytes(repBytes, repScale)
	}
	drawTextBytesShadow(r.buf, r.w, r.h, 270, velY, repScale, repBytes, 255, 255, 255)
	DrawTextShadow(r.buf, r.w, r.h, 270+repW+10, velY+repH-14, 2, "REPS", 176, 190, 197)

	// Right Zone (X: 446..626): VL% + STOP! badge + color progress bar.
	DrawText(r.buf, r.w, r.h, 446, stripY+8, 2, "VL%", 144, 164, 174)
	if state.StopRecommended {
		fillRoundedRect(r.buf, r.w, r.h, 540, stripY+6, 86, 24, 0xFF, 0x17, 0x44)
		DrawTextShadow(r.buf, r.w, r.h, 554, stripY+11, 2, "STOP!", 255, 255, 255)
	} else {
		threshBytes := r.formatMaxVL(vlThresh)
		tw, _ := measureTextBytes(threshBytes, 2)
		drawTextBytes(r.buf, r.w, r.h, 626-tw, stripY+8, 2, threshBytes, 120, 144, 156)
	}

	vlBytes := r.formatVL(state.VelocityLossPct)
	drawTextBytesShadow(r.buf, r.w, r.h, 446, stripY+32, 3, vlBytes, metricR, metricG, metricB)

	// Progress bar for VL% / VLThresholdPct.
	barX, barY, barW, barH := 446, stripY+66, 180, 18
	fillRoundedRect(r.buf, r.w, r.h, barX, barY, barW, barH, 24, 34, 48)
	clamped := vlRatio
	if clamped > 1.0 {
		clamped = 1.0
	}
	fillW := int(math.Round(clamped * float64(barW-4)))
	if fillW > 0 {
		fillRect(r.buf, r.w, r.h, barX+2, barY+2, fillW, barH-4, metricR, metricG, metricB)
	}
	strokeRect(r.buf, r.w, r.h, barX, barY, barW, barH, 1, 84, 110, 122)
}

func (r *HUDRenderer) drawControlBar(state HUDState) {
	barY := 396
	fillRect(r.buf, r.w, r.h, 0, barY, r.w, r.h-barY, 0x0F, 0x14, 0x1E)
	fillRect(r.buf, r.w, r.h, 0, barY, r.w, 1, 0x26, 0x32, 0x38)

	// Bottom-left START / STOP button.
	ss := r.startStopRect
	if state.SetActive {
		fillRoundedRect(r.buf, r.w, r.h, ss.X, ss.Y, ss.W, ss.H, 0xFF, 0x52, 0x52)
		strokeRect(r.buf, r.w, r.h, ss.X, ss.Y, ss.W, ss.H, 2, 0xFF, 0xAB, 0x91)
		drawCenteredTextShadow(r.buf, r.w, r.h, ss, 3, "STOP", 255, 255, 255)
	} else {
		fillRoundedRect(r.buf, r.w, r.h, ss.X, ss.Y, ss.W, ss.H, 0x00, 0xC8, 0x53)
		strokeRect(r.buf, r.w, r.h, ss.X, ss.Y, ss.W, ss.H, 2, 0x69, 0xF0, 0xAE)
		drawCenteredTextShadow(r.buf, r.w, r.h, ss, 3, "START", 255, 255, 255)
	}

	// Bottom-center EXERCISE selector button.
	ex := r.exerciseRect
	fillRoundedRect(r.buf, r.w, r.h, ex.X, ex.Y, ex.W, ex.H, 0x26, 0x32, 0x38)
	strokeRect(r.buf, r.w, r.h, ex.X, ex.Y, ex.W, ex.H, 2, 0x00, 0xE5, 0xFF)
	exLabel := exerciseLabel(state.Exercise)
	exScale := 3
	if tw, _ := MeasureText(exLabel, exScale); tw > ex.W-16 {
		exScale = 2
	}
	drawCenteredTextShadow(r.buf, r.w, r.h, ex, exScale, exLabel, 255, 255, 255)

	// Bottom-right QR toggle button.
	qr := r.qrRect
	if state.ShowQR {
		fillRoundedRect(r.buf, r.w, r.h, qr.X, qr.Y, qr.W, qr.H, 0x00, 0x83, 0x8F)
		strokeRect(r.buf, r.w, r.h, qr.X, qr.Y, qr.W, qr.H, 2, 0x84, 0xFF, 0xFF)
		drawCenteredTextShadow(r.buf, r.w, r.h, qr, 3, "CLOSE", 255, 255, 255)
	} else {
		fillRoundedRect(r.buf, r.w, r.h, qr.X, qr.Y, qr.W, qr.H, 0x00, 0xAC, 0xC1)
		strokeRect(r.buf, r.w, r.h, qr.X, qr.Y, qr.W, qr.H, 2, 0x80, 0xDE, 0xEA)
		drawCenteredTextShadow(r.buf, r.w, r.h, qr, 3, "QR", 255, 255, 255)
	}
}

func (r *HUDRenderer) drawQRModal(state HUDState) {
	// Dim the middle viewport while leaving top bar EXIT and bottom control bar clearly visible.
	blendRect(r.buf, r.w, r.h, 0, 64, r.w, 332, 5, 8, 14, 196)

	m := r.qrModalRect
	fillRoundedRect(r.buf, r.w, r.h, m.X, m.Y, m.W, m.H, 0x15, 0x1D, 0x2B)
	strokeRect(r.buf, r.w, r.h, m.X, m.Y, m.W, m.H, 2, 0x00, 0xE5, 0xFF)

	// Title at top of modal.
	titleRect := Rect{X: m.X, Y: m.Y + 8, W: m.W, H: 22}
	drawCenteredTextShadow(r.buf, r.w, r.h, titleRect, 2, "SCAN FOR WEB DASHBOARD", 255, 255, 255)

	url := strings.TrimSpace(state.DashboardURL)
	if url == "" {
		msgRect := Rect{X: m.X, Y: m.Y + 120, W: m.W, H: 40}
		drawCenteredTextShadow(r.buf, r.w, r.h, msgRect, 2, "NO DASHBOARD URL", 255, 193, 7)
		return
	}

	// Cache QR encoding per URL to keep steady-state rendering allocation-free.
	if url != r.cachedQRURL {
		mat, err := EncodeQR(url)
		r.cachedQRURL = url
		if err != nil {
			r.cachedQRMatrix = nil
			r.cachedQRErr = true
		} else {
			r.cachedQRMatrix = mat
			r.cachedQRErr = false
		}
	}

	if r.cachedQRErr || len(r.cachedQRMatrix) == 0 {
		msgRect := Rect{X: m.X, Y: m.Y + 120, W: m.W, H: 40}
		drawCenteredTextShadow(r.buf, r.w, r.h, msgRect, 2, "QR ENCODE ERROR", 255, 82, 82)
	} else {
		n := len(r.cachedQRMatrix)
		quiet := 4
		maxQRPx := 236
		modulePx := maxQRPx / (n + 2*quiet)
		if modulePx < 2 {
			quiet = 2
			modulePx = maxQRPx / (n + 2*quiet)
		}
		if modulePx < 1 {
			modulePx = 1
		}
		totalPx := (n + 2*quiet) * modulePx
		qrX := m.X + (m.W-totalPx)/2
		qrY := m.Y + 34 + (maxQRPx-totalPx)/2
		DrawQR(r.buf, r.w, r.h, qrX, qrY, modulePx, quiet, r.cachedQRMatrix)
	}

	// Render URL below the QR code.
	urlScale := 2
	if tw, _ := MeasureText(url, urlScale); tw > m.W-20 {
		urlScale = 1
	}
	urlRect := Rect{X: m.X, Y: m.Y + m.H - 48, W: m.W, H: 20}
	drawCenteredTextShadow(r.buf, r.w, r.h, urlRect, urlScale, url, 100, 255, 218)

	hintRect := Rect{X: m.X, Y: m.Y + m.H - 22, W: m.W, H: 14}
	drawCenteredText(r.buf, r.w, r.h, hintRect, 1, "TAP CARD OR CLOSE TO RETURN", 144, 164, 174)
}

func exerciseLabel(ex model.ExerciseType) string {
	switch ex {
	case model.ExerciseSquat:
		return "SQUAT"
	case model.ExerciseDeadlift:
		return "DEADLIFT"
	case model.ExerciseBenchPress:
		return "BENCH"
	case model.ExerciseOverheadPress:
		return "OHP"
	case model.ExerciseCustom:
		return "CUSTOM"
	default:
		if ex == "" {
			return "SQUAT"
		}
		return strings.ToUpper(string(ex))
	}
}

func phaseStyle(phase model.RepPhase) (label string, bgR, bgG, bgB, fgR, fgG, fgB uint8) {
	switch phase {
	case model.PhaseEccentric:
		return "ECC", 18, 48, 92, 64, 196, 255
	case model.PhaseConcentric:
		return "CON", 14, 64, 38, 0, 230, 118
	case model.PhaseLockout:
		return "LOCK", 16, 60, 64, 100, 255, 218
	default:
		return "IDLE", 36, 46, 58, 176, 190, 197
	}
}

func trimURLScheme(u string) string {
	u = strings.TrimPrefix(u, "https://")
	u = strings.TrimPrefix(u, "http://")
	u = strings.TrimSuffix(u, "/")
	return u
}

// Zero-allocation scratch formatters used during Render.

func (r *HUDRenderer) formatFPS(fps float64) []byte {
	if math.IsNaN(fps) || math.IsInf(fps, 0) || fps < 0 {
		fps = 0
	}
	b := r.scratch[:0]
	b = strconv.AppendInt(b, int64(math.Round(fps)), 10)
	b = append(b, ' ', 'F', 'P', 'S')
	return b
}

func (r *HUDRenderer) formatLoad(kg float64) []byte {
	if math.IsNaN(kg) || math.IsInf(kg, 0) || kg < 0 {
		kg = 0
	}
	b := r.scratch[:0]
	if math.Abs(kg-math.Round(kg)) < 0.05 {
		b = strconv.AppendInt(b, int64(math.Round(kg)), 10)
	} else {
		b = strconv.AppendFloat(b, kg, 'f', 1, 64)
	}
	b = append(b, 'K', 'G')
	return b
}

func (r *HUDRenderer) formatFloat2(v float64) []byte {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		v = 0
	}
	b := r.scratch[:0]
	b = strconv.AppendFloat(b, v, 'f', 2, 64)
	return b
}

func (r *HUDRenderer) formatInt(v int) []byte {
	if v < 0 {
		v = 0
	}
	b := r.scratch[:0]
	b = strconv.AppendInt(b, int64(v), 10)
	return b
}

func (r *HUDRenderer) formatVL(vl float64) []byte {
	if math.IsNaN(vl) || math.IsInf(vl, 0) || vl < 0 {
		vl = 0
	}
	b := r.scratch[:0]
	b = strconv.AppendFloat(b, vl, 'f', 1, 64)
	b = append(b, '%')
	return b
}

func (r *HUDRenderer) formatMaxVL(vl float64) []byte {
	if math.IsNaN(vl) || math.IsInf(vl, 0) || vl <= 0 {
		vl = 20
	}
	b := r.scratch[:0]
	b = append(b, 'M', 'A', 'X', ' ')
	b = strconv.AppendInt(b, int64(math.Round(vl)), 10)
	b = append(b, '%')
	return b
}

// Low-level RGB24 drawing primitives (bounds-safe and allocation-free).

func fillSolidRGB(buf []byte, w, h int, cr, cg, cb uint8) {
	if w <= 0 || h <= 0 || len(buf) < w*h*3 {
		return
	}
	stride := w * 3
	// Fill first row once, then copy it across remaining rows for maximum throughput.
	for x := 0; x < stride; x += 3 {
		buf[x] = cr
		buf[x+1] = cg
		buf[x+2] = cb
	}
	row0 := buf[:stride]
	for y := 1; y < h; y++ {
		copy(buf[y*stride:y*stride+stride], row0)
	}
}

func fillRect(buf []byte, w, h, x, y, rw, rh int, cr, cg, cb uint8) {
	if rw <= 0 || rh <= 0 || w <= 0 || h <= 0 || len(buf) < w*h*3 {
		return
	}
	x0, y0 := x, y
	x1, y1 := x+rw, y+rh
	if x0 < 0 {
		x0 = 0
	}
	if y0 < 0 {
		y0 = 0
	}
	if x1 > w {
		x1 = w
	}
	if y1 > h {
		y1 = h
	}
	if x0 >= x1 || y0 >= y1 {
		return
	}
	stride := w * 3
	spanBytes := (x1 - x0) * 3
	firstOff := y0*stride + x0*3
	for idx := firstOff; idx < firstOff+spanBytes; idx += 3 {
		buf[idx] = cr
		buf[idx+1] = cg
		buf[idx+2] = cb
	}
	firstRow := buf[firstOff : firstOff+spanBytes]
	for py := y0 + 1; py < y1; py++ {
		off := py*stride + x0*3
		copy(buf[off:off+spanBytes], firstRow)
	}
}

// fillRoundedRect draws a crisp button/card background with 2px chamfered corners.
func fillRoundedRect(buf []byte, w, h, x, y, rw, rh int, cr, cg, cb uint8) {
	if rw < 6 || rh < 6 {
		fillRect(buf, w, h, x, y, rw, rh, cr, cg, cb)
		return
	}
	fillRect(buf, w, h, x+2, y, rw-4, 1, cr, cg, cb)
	fillRect(buf, w, h, x+1, y+1, rw-2, 1, cr, cg, cb)
	fillRect(buf, w, h, x, y+2, rw, rh-4, cr, cg, cb)
	fillRect(buf, w, h, x+1, y+rh-2, rw-2, 1, cr, cg, cb)
	fillRect(buf, w, h, x+2, y+rh-1, rw-4, 1, cr, cg, cb)
}

func strokeRect(buf []byte, w, h, x, y, rw, rh, thickness int, cr, cg, cb uint8) {
	if rw <= 0 || rh <= 0 || thickness <= 0 {
		return
	}
	fillRect(buf, w, h, x, y, rw, thickness, cr, cg, cb)
	fillRect(buf, w, h, x, y+rh-thickness, rw, thickness, cr, cg, cb)
	fillRect(buf, w, h, x, y, thickness, rh, cr, cg, cb)
	fillRect(buf, w, h, x+rw-thickness, y, thickness, rh, cr, cg, cb)
}

// blendRect alpha-blends a solid color over a rectangular region using integer fixed-point math.
// alpha is in [0, 256], where 256 is fully opaque.
func blendRect(buf []byte, w, h, x, y, rw, rh int, cr, cg, cb uint8, alpha int) {
	if rw <= 0 || rh <= 0 || alpha <= 0 || w <= 0 || h <= 0 || len(buf) < w*h*3 {
		return
	}
	if alpha >= 256 {
		fillRect(buf, w, h, x, y, rw, rh, cr, cg, cb)
		return
	}
	x0, y0 := x, y
	x1, y1 := x+rw, y+rh
	if x0 < 0 {
		x0 = 0
	}
	if y0 < 0 {
		y0 = 0
	}
	if x1 > w {
		x1 = w
	}
	if y1 > h {
		y1 = h
	}
	if x0 >= x1 || y0 >= y1 {
		return
	}
	inv := 256 - alpha
	ar := int(cr) * alpha
	ag := int(cg) * alpha
	ab := int(cb) * alpha
	stride := w * 3
	for py := y0; py < y1; py++ {
		idx := py*stride + x0*3
		end := py*stride + x1*3
		for ; idx < end; idx += 3 {
			buf[idx] = uint8((int(buf[idx])*inv + ar) >> 8)
			buf[idx+1] = uint8((int(buf[idx+1])*inv + ag) >> 8)
			buf[idx+2] = uint8((int(buf[idx+2])*inv + ab) >> 8)
		}
	}
}

func setPixel(buf []byte, w, h, x, y int, cr, cg, cb uint8) {
	if x < 0 || x >= w || y < 0 || y >= h {
		return
	}
	idx := (y*w + x) * 3
	buf[idx] = cr
	buf[idx+1] = cg
	buf[idx+2] = cb
}

func fillCircle(buf []byte, w, h, cx, cy, radius int, cr, cg, cb uint8) {
	if radius <= 0 {
		setPixel(buf, w, h, cx, cy, cr, cg, cb)
		return
	}
	r2 := radius * radius
	for dy := -radius; dy <= radius; dy++ {
		py := cy + dy
		if py < 0 || py >= h {
			continue
		}
		dxMax := int(math.Sqrt(float64(r2 - dy*dy)))
		x0 := cx - dxMax
		x1 := cx + dxMax + 1
		if x0 < 0 {
			x0 = 0
		}
		if x1 > w {
			x1 = w
		}
		if x0 >= x1 {
			continue
		}
		idx := (py*w + x0) * 3
		for px := x0; px < x1; px++ {
			buf[idx] = cr
			buf[idx+1] = cg
			buf[idx+2] = cb
			idx += 3
		}
	}
}

func drawCircleOutline(buf []byte, w, h, cx, cy, radius int, cr, cg, cb uint8) {
	if radius <= 0 {
		return
	}
	x := radius
	y := 0
	err := 1 - radius
	for x >= y {
		setPixel(buf, w, h, cx+x, cy+y, cr, cg, cb)
		setPixel(buf, w, h, cx+y, cy+x, cr, cg, cb)
		setPixel(buf, w, h, cx-y, cy+x, cr, cg, cb)
		setPixel(buf, w, h, cx-x, cy+y, cr, cg, cb)
		setPixel(buf, w, h, cx-x, cy-y, cr, cg, cb)
		setPixel(buf, w, h, cx-y, cy-x, cr, cg, cb)
		setPixel(buf, w, h, cx+y, cy-x, cr, cg, cb)
		setPixel(buf, w, h, cx+x, cy-y, cr, cg, cb)
		y++
		if err < 0 {
			err += 2*y + 1
		} else {
			x--
			err += 2*(y-x) + 1
		}
	}
}

func drawThickLine(buf []byte, w, h, x0, y0, x1, y1, thickness int, cr, cg, cb uint8) {
	dx := absInt(x1 - x0)
	dy := -absInt(y1 - y0)
	sx := -1
	if x0 < x1 {
		sx = 1
	}
	sy := -1
	if y0 < y1 {
		sy = 1
	}
	err := dx + dy
	half := thickness / 2

	for {
		fillRect(buf, w, h, x0-half, y0-half, thickness, thickness, cr, cg, cb)
		if x0 == x1 && y0 == y1 {
			break
		}
		e2 := 2 * err
		if e2 >= dy {
			err += dy
			x0 += sx
		}
		if e2 <= dx {
			err += dx
			y0 += sy
		}
	}
}

func drawCenteredText(buf []byte, w, h int, rect Rect, scale int, text string, cr, cg, cb uint8) {
	tw, th := MeasureText(text, scale)
	x := rect.X + (rect.W-tw)/2
	y := rect.Y + (rect.H-th)/2
	DrawText(buf, w, h, x, y, scale, text, cr, cg, cb)
}

func drawCenteredTextShadow(buf []byte, w, h int, rect Rect, scale int, text string, cr, cg, cb uint8) {
	tw, th := MeasureText(text, scale)
	x := rect.X + (rect.W-tw)/2
	y := rect.Y + (rect.H-th)/2
	DrawTextShadow(buf, w, h, x, y, scale, text, cr, cg, cb)
}
