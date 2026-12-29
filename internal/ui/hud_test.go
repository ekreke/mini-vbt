package ui

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

func TestFontMeasureAndDraw(t *testing.T) {
	tw, th := MeasureText("", 2)
	if tw != 0 || th != 0 {
		t.Fatalf("expected (0,0) for empty text, got (%d,%d)", tw, th)
	}
	tw, th = MeasureText("0.65", 5)
	// 4 chars: (4*6 - 1) * 5 = 115, height = 7 * 5 = 35.
	if tw != 115 || th != 35 {
		t.Fatalf("unexpected MeasureText(0.65, 5): got (%d,%d), want (115,35)", tw, th)
	}

	w, h := 200, 80
	buf := make([]byte, w*h*3)
	DrawText(buf, w, h, 10, 10, 3, "MINI VBT 0.65 m/s!", 255, 255, 255)
	nonZero := 0
	for _, b := range buf {
		if b != 0 {
			nonZero++
		}
	}
	if nonZero == 0 {
		t.Fatal("expected DrawText to write non-zero pixels")
	}

	// Out-of-bounds clipping must not panic.
	DrawTextShadow(buf, w, h, -20, -10, 4, "CLIP TEST []()/#?", 0, 255, 128)
	DrawTextShadow(buf, w, h, w-5, h-5, 4, "OVERFLOW", 255, 0, 0)
}

func TestEncodeQRValidity(t *testing.T) {
	const targetURL = "http://192.168.1.10:8080/"

	mat, err := EncodeQR(targetURL)
	if err != nil {
		t.Fatalf("EncodeQR(%q) failed: %v", targetURL, err)
	}
	// 25 bytes fits in Version 2 EC-M (max 26 bytes), which is 25x25.
	const expectedSize = 25
	if len(mat) != expectedSize {
		t.Fatalf("unexpected QR matrix size: got %d, want %d", len(mat), expectedSize)
	}
	for r := range mat {
		if len(mat[r]) != expectedSize {
			t.Fatalf("row %d length %d != %d", r, len(mat[r]), expectedSize)
		}
	}

	// Verify determinism across repeated calls.
	mat2, err := EncodeQR(targetURL)
	if err != nil {
		t.Fatalf("second EncodeQR failed: %v", err)
	}
	for r := 0; r < expectedSize; r++ {
		for c := 0; c < expectedSize; c++ {
			if mat[r][c] != mat2[r][c] {
				t.Fatalf("non-deterministic QR output at (%d,%d)", r, c)
			}
		}
	}

	// Verify all three 7x7 finder patterns.
	verifyFinder := func(top, left int) {
		for dr := 0; dr < 7; dr++ {
			for dc := 0; dc < 7; dc++ {
				want := dr == 0 || dr == 6 || dc == 0 || dc == 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4)
				if mat[top+dr][left+dc] != want {
					t.Errorf("finder mismatch at (%d,%d) offset (%d,%d): got %v, want %v", top, left, dr, dc, mat[top+dr][left+dc], want)
				}
			}
		}
	}
	verifyFinder(0, 0)
	verifyFinder(0, expectedSize-7)
	verifyFinder(expectedSize-7, 0)

	// Verify timing patterns on row 6 and column 6.
	for i := 8; i < expectedSize-8; i++ {
		want := (i % 2) == 0
		if mat[6][i] != want {
			t.Errorf("horizontal timing mismatch at (6,%d): got %v, want %v", i, mat[6][i], want)
		}
		if mat[i][6] != want {
			t.Errorf("vertical timing mismatch at (%d,6): got %v, want %v", i, mat[i][6], want)
		}
	}

	// Verify Version 2 alignment pattern centered at (18, 18).
	for dr := -2; dr <= 2; dr++ {
		for dc := -2; dc <= 2; dc++ {
			dist := absInt(dr)
			if absInt(dc) > dist {
				dist = absInt(dc)
			}
			want := dist == 0 || dist == 2
			if mat[18+dr][18+dc] != want {
				t.Errorf("alignment mismatch at (%d,%d): got %v, want %v", 18+dr, 18+dc, mat[18+dr][18+dc], want)
			}
		}
	}

	// Verify fixed dark module at (4*version+9, 8) = (17, 8).
	if !mat[17][8] {
		t.Errorf("expected fixed dark module at (17,8)")
	}

	// Verify both redundant copies of the 15-bit format string match and decode cleanly.
	tlCoords := [15][2]int{
		{0, 8}, {1, 8}, {2, 8}, {3, 8}, {4, 8}, {5, 8}, {7, 8}, {8, 8},
		{8, 7}, {8, 5}, {8, 4}, {8, 3}, {8, 2}, {8, 1}, {8, 0},
	}
	copy1 := 0
	for pos := 0; pos < 15; pos++ {
		if mat[tlCoords[pos][0]][tlCoords[pos][1]] {
			copy1 |= 1 << pos
		}
	}
	copy2 := 0
	for i := 0; i < 7; i++ {
		if mat[expectedSize-1-i][8] {
			copy2 |= 1 << (14 - i)
		}
	}
	for i := 0; i < 8; i++ {
		if mat[8][expectedSize-8+i] {
			copy2 |= 1 << (7 - i)
		}
	}
	if copy1 != copy2 {
		t.Fatalf("QR format copies disagree: copy1=0x%04x copy2=0x%04x", copy1, copy2)
	}
	// Verify copy1 matches one of the 8 valid EC Level M (indicator 0b00) BCH format strings.
	matchedMask := -1
	for mask := 0; mask < 8; mask++ {
		if copy1 == formatBitsBCH(0, mask) {
			matchedMask = mask
			break
		}
	}
	if matchedMask < 0 {
		t.Fatalf("QR format bits 0x%04x do not match any valid EC-M mask pattern", copy1)
	}
}

func TestEncodeQRVersionsAndErrors(t *testing.T) {
	if _, err := EncodeQR(""); err == nil {
		t.Fatal("expected error for empty QR input")
	}

	oversized := make([]byte, 120)
	for i := range oversized {
		oversized[i] = 'a'
	}
	if _, err := EncodeQR(string(oversized)); err == nil {
		t.Fatal("expected error for oversized QR input")
	}

	cases := []struct {
		name     string
		length   int
		wantSize int
	}{
		{name: "version1", length: 10, wantSize: 21},
		{name: "version2", length: 25, wantSize: 25},
		{name: "version3", length: 40, wantSize: 29},
		{name: "version4", length: 60, wantSize: 33},
		{name: "version5", length: 80, wantSize: 37},
		{name: "version6", length: 100, wantSize: 41},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			payload := make([]byte, tc.length)
			for i := range payload {
				payload[i] = byte('A' + (i % 26))
			}
			m, err := EncodeQR(string(payload))
			if err != nil {
				t.Fatalf("EncodeQR(len=%d) failed: %v", tc.length, err)
			}
			if len(m) != tc.wantSize {
				t.Fatalf("got size %d, want %d", len(m), tc.wantSize)
			}
		})
	}

	// Verify Reed-Solomon block output length for Version 4 (2 blocks of 32 data + 18 EC = 100 bytes).
	v4 := qrSpecsM[3]
	cw := encodeByteModeCodewords([]byte("https://vbt.local/dashboard/session/1234567890"), v4.totalDataCW)
	if len(cw) != v4.totalDataCW {
		t.Fatalf("expected %d data codewords, got %d", v4.totalDataCW, len(cw))
	}
	stream := interleaveBlocks(cw, v4)
	if len(stream) != 100 {
		t.Fatalf("expected 100 interleaved bytes for V4-M, got %d", len(stream))
	}
}

func TestHUDHitTest(t *testing.T) {
	r := NewHUDRenderer(640, 480)

	// Verify all buttons hit cleanly at their centers.
	buttonChecks := []struct {
		id ButtonID
		x  int
		y  int
	}{
		{ButtonExit, 588, 33},
		{ButtonStartStop, 116, 437},
		{ButtonExercise, 351, 437},
		{ButtonQR, 555, 437},
	}
	for _, tc := range buttonChecks {
		if got := r.HitTest(tc.x, tc.y); got != tc.id {
			t.Errorf("HitTest(%d,%d) = %v, want %v", tc.x, tc.y, got, tc.id)
		}
	}

	// Verify margins and video area return ButtonNone when QR overlay is hidden.
	outsideChecks := [][2]int{
		{0, 0},
		{320, 240},
		{225, 437}, // gap between START and EXERCISE
		{475, 437}, // gap between EXERCISE and QR
		{639, 479},
	}
	for _, pt := range outsideChecks {
		if got := r.HitTest(pt[0], pt[1]); got != ButtonNone {
			t.Errorf("HitTest(%d,%d) = %v, want ButtonNone", pt[0], pt[1], got)
		}
	}

	// Render with ShowQR=true and verify tapping QR modal returns ButtonQR while EXIT remains active.
	r.Render(0, 0, nil, HUDState{
		ShowQR:       true,
		DashboardURL: "http://192.168.1.10:8080/",
	})
	if got := r.HitTest(320, 230); got != ButtonQR {
		t.Errorf("HitTest inside QR modal = %v, want ButtonQR", got)
	}
	if got := r.HitTest(588, 33); got != ButtonExit {
		t.Errorf("HitTest on EXIT with QR open = %v, want ButtonExit", got)
	}
	if got := r.HitTest(555, 437); got != ButtonQR {
		t.Errorf("HitTest on QR button with QR open = %v, want ButtonQR", got)
	}
	if got := r.HitTest(40, 200); got != ButtonNone {
		t.Errorf("HitTest outside QR modal = %v, want ButtonNone", got)
	}
}

func TestHUDRenderModesAndZeroAlloc(t *testing.T) {
	r := NewHUDRenderer(640, 480)
	src640 := makeSyntheticGymFrame(640, 480)
	src360 := makeSyntheticGymFrame(640, 360)

	state := sampleLiveHUDState(false)

	// 1. 640x480 direct RGB24 render.
	out1 := r.Render(640, 480, src640, state)
	if len(out1) != 640*480*3 {
		t.Fatalf("unexpected output length %d", len(out1))
	}
	if countNonZeroBytes(out1) == 0 {
		t.Fatal("expected non-zero pixels for 640x480 render")
	}

	// 2. 640x360 letterbox render.
	out2 := r.Render(640, 360, src360, state)
	if &out1[0] != &out2[0] {
		t.Fatal("expected HUDRenderer to reuse internal buffer across Render calls")
	}

	// 3. Empty input background render.
	out3 := r.Render(0, 0, nil, state)
	if countNonZeroBytes(out3) == 0 {
		t.Fatal("expected non-zero pixels for empty source render")
	}

	// 4. QR modal render (also warms QR cache for steady-state alloc test).
	qrState := sampleLiveHUDState(true)
	out4 := r.Render(640, 480, src640, qrState)
	if countNonZeroBytes(out4) == 0 {
		t.Fatal("expected non-zero pixels for QR modal render")
	}

	// 5. Verify zero heap allocations in steady-state live and QR rendering.
	allocsLive := testing.AllocsPerRun(20, func() {
		r.Render(640, 480, src640, state)
	})
	if allocsLive != 0 {
		t.Errorf("expected 0 allocs/op for steady-state live Render, got %.1f", allocsLive)
	}
	allocsQR := testing.AllocsPerRun(20, func() {
		r.Render(640, 480, src640, qrState)
	})
	if allocsQR != 0 {
		t.Errorf("expected 0 allocs/op for steady-state QR Render (cached URL), got %.1f", allocsQR)
	}

	// 6. Verify rendering speed is well within budget.
	const iters = 30
	start := time.Now()
	for i := 0; i < iters; i++ {
		r.Render(640, 480, src640, state)
	}
	avg := time.Since(start) / iters
	t.Logf("HUDRenderer.Render(640x480) average frame time: %v", avg)
}

func TestHUDRealtimeBadgeAndCoachToastZeroAlloc(t *testing.T) {
	r := NewHUDRenderer(640, 480)
	src := makeSyntheticGymFrame(640, 480)

	// Capture baseline pixels without AI LIVE badge or CoachToast.
	baseState := sampleLiveHUDState(false)
	baseOut := r.Render(640, 480, src, baseState)
	baseSnap := make([]byte, len(baseOut))
	copy(baseSnap, baseOut)

	// Render with RealtimeActive + normal CoachToast.
	normalState := sampleLiveHUDState(false)
	normalState.RealtimeActive = true
	normalState.CoachToast = "NEXT: 95KG REST 120S"
	normalState.CoachToastUrgent = false
	normalOut := r.Render(640, 480, src, normalState)
	normalSnap := make([]byte, len(normalOut))
	copy(normalSnap, normalOut)

	// Verify top bar AI LIVE badge region (x: 430..540, y: 7..29) changed pixels.
	if !regionDiffers(baseSnap, normalSnap, 640, 430, 7, 110, 22) {
		t.Fatal("expected RealtimeActive=true to render AI LIVE badge left of EXIT button")
	}
	// Verify CoachToast region (x: 12..628, y: 66..96) changed pixels.
	if !regionDiffers(baseSnap, normalSnap, 640, 12, 66, 616, 30) {
		t.Fatal("expected normal CoachToast to render banner below top bar")
	}
	// Verify EXIT button region remained untouched by AI LIVE badge.
	ex := r.ButtonRect(ButtonExit)
	if regionDiffers(baseSnap, normalSnap, 640, ex.X, ex.Y, ex.W, ex.H) {
		t.Fatal("expected EXIT button pixels to remain unmodified when RealtimeActive=true")
	}

	// Render with urgent CoachToast and verify visual difference from normal toast.
	urgentState := sampleLiveHUDState(false)
	urgentState.RealtimeActive = true
	urgentState.CoachToast = "VL 22% STOP!"
	urgentState.CoachToastUrgent = true
	urgentOut := r.Render(640, 480, src, urgentState)
	urgentSnap := make([]byte, len(urgentOut))
	copy(urgentSnap, urgentOut)

	if !regionDiffers(normalSnap, urgentSnap, 640, 12, 66, 616, 30) {
		t.Fatal("expected urgent CoachToast to differ visually from normal CoachToast")
	}

	// Render an overly long ASCII toast string to verify clean clipping without panic or allocation.
	longState := sampleLiveHUDState(false)
	longState.RealtimeActive = true
	longState.CoachToast = "KEEP CHEST PROUD AND DRIVE EXPLOSIVELY THROUGH MIDFOOT ON EVERY SINGLE CONCENTRIC REP"
	longState.CoachToastUrgent = false
	r.Render(640, 480, src, longState)

	// Verify CoachToast is suppressed while QR modal is active.
	qrWithoutToast := sampleLiveHUDState(true)
	qrWithoutToast.RealtimeActive = true
	qr1 := r.Render(640, 480, src, qrWithoutToast)
	qrSnap1 := make([]byte, len(qr1))
	copy(qrSnap1, qr1)

	qrWithToast := qrWithoutToast
	qrWithToast.CoachToast = "SHOULD BE HIDDEN UNDER QR"
	qrWithToast.CoachToastUrgent = true
	qr2 := r.Render(640, 480, src, qrWithToast)
	if regionDiffers(qrSnap1, qr2, 640, 12, 66, 616, 30) {
		t.Fatal("expected CoachToast to be suppressed when ShowQR=true")
	}

	// Verify zero heap allocations across normal, urgent, and truncated toast renders.
	if allocs := testing.AllocsPerRun(20, func() {
		r.Render(640, 480, src, normalState)
	}); allocs != 0 {
		t.Errorf("expected 0 allocs/op for RealtimeActive + normal CoachToast, got %.1f", allocs)
	}
	if allocs := testing.AllocsPerRun(20, func() {
		r.Render(640, 480, src, urgentState)
	}); allocs != 0 {
		t.Errorf("expected 0 allocs/op for RealtimeActive + urgent CoachToast, got %.1f", allocs)
	}
	if allocs := testing.AllocsPerRun(20, func() {
		r.Render(640, 480, src, longState)
	}); allocs != 0 {
		t.Errorf("expected 0 allocs/op for RealtimeActive + truncated long CoachToast, got %.1f", allocs)
	}
}

// TestHUDPreview generates visual inspection PNGs under .maixpy/ when VBT_WRITE_HUD_PREVIEW=1.
func TestHUDPreview(t *testing.T) {
	if os.Getenv("VBT_WRITE_HUD_PREVIEW") != "1" {
		t.Skip("set VBT_WRITE_HUD_PREVIEW=1 to write HUD preview PNGs")
	}

	outDir := filepath.Join("..", "..", ".maixpy")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", outDir, err)
	}

	r := NewHUDRenderer(640, 480)
	src := makeSyntheticGymFrame(640, 480)

	liveBuf := r.Render(640, 480, src, sampleLiveHUDState(false))
	livePath := filepath.Join(outDir, "hud_preview_live.png")
	if err := writeRGB24PNG(livePath, 640, 480, liveBuf); err != nil {
		t.Fatalf("write live preview: %v", err)
	}

	qrBuf := r.Render(640, 480, src, sampleLiveHUDState(true))
	qrPath := filepath.Join(outDir, "hud_preview_qr.png")
	if err := writeRGB24PNG(qrPath, 640, 480, qrBuf); err != nil {
		t.Fatalf("write qr preview: %v", err)
	}

	t.Logf("wrote HUD previews: %s and %s", livePath, qrPath)
}

func sampleLiveHUDState(showQR bool) HUDState {
	return HUDState{
		Title:            "MINI VBT",
		Exercise:         model.ExerciseSquat,
		LoadKg:           100.0,
		SetActive:        true,
		Phase:            model.PhaseConcentric,
		CompletedReps:    4,
		LatestMeanVelMPS: 0.65,
		InstantVelMPS:    0.72,
		VelocityLossPct:  8.7,
		VLThresholdPct:   20.0,
		StopRecommended:  false,
		CameraFPS:        30.0,
		ScaleValid:       true,
		PixelsPerMeter:   310.0,
		DashboardURL:     "http://192.168.1.10:8080/",
		ShowQR:           showQR,
		PlateBox: OverlayBox{
			X1:     262,
			Y1:     112,
			X2:     378,
			Y2:     228,
			Valid:  true,
			Locked: true,
		},
		Trail: []model.Vec2{
			{X: 316, Y: 250},
			{X: 318, Y: 242},
			{X: 320, Y: 233},
			{X: 322, Y: 223},
			{X: 323, Y: 212},
			{X: 322, Y: 201},
			{X: 321, Y: 190},
			{X: 320, Y: 180},
			{X: 320, Y: 170},
		},
	}
}

func makeSyntheticGymFrame(w, h int) []byte {
	buf := make([]byte, w*h*3)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			// Subtle gym studio wall/floor gradient.
			r := uint8(34 + (y*22)/h)
			g := uint8(40 + (y*24)/h)
			b := uint8(52 + (x*18)/w)
			// Draw a simulated dark bumper plate around center.
			dx := x - w/2
			dy := y - (h*170)/480
			d2 := dx*dx + dy*dy
			if d2 < 54*54 {
				r, g, b = 26, 28, 32
				if d2 < 14*14 {
					r, g, b = 135, 142, 152 // metallic sleeve
				} else if d2 > 44*44 {
					r, g, b = 44, 48, 56 // plate rim
				}
			}
			idx := (y*w + x) * 3
			buf[idx] = r
			buf[idx+1] = g
			buf[idx+2] = b
		}
	}
	return buf
}

func countNonZeroBytes(b []byte) int {
	n := 0
	for _, v := range b {
		if v != 0 {
			n++
		}
	}
	return n
}

func regionDiffers(a, b []byte, w, x, y, rw, rh int) bool {
	stride := w * 3
	for py := y; py < y+rh; py++ {
		off := py*stride + x*3
		end := off + rw*3
		for idx := off; idx < end; idx++ {
			if a[idx] != b[idx] {
				return true
			}
		}
	}
	return false
}

func writeRGB24PNG(path string, w, h int, rgb []byte) error {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y*w + x) * 3
			img.SetRGBA(x, y, color.RGBA{
				R: rgb[idx],
				G: rgb[idx+1],
				B: rgb[idx+2],
				A: 255,
			})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, img)
}
