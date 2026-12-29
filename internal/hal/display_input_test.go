package hal

import (
	"bytes"
	"context"
	"encoding/binary"
	"testing"
	"time"
)

func encodeEvdevEvent(sec, usec int64, typ, code uint16, value int32) []byte {
	var buf [evdevEventSize]byte
	binary.LittleEndian.PutUint64(buf[0:8], uint64(sec))
	binary.LittleEndian.PutUint64(buf[8:16], uint64(usec))
	binary.LittleEndian.PutUint16(buf[16:18], typ)
	binary.LittleEndian.PutUint16(buf[18:20], code)
	binary.LittleEndian.PutUint32(buf[20:24], uint32(value))
	return buf[:]
}

func TestTransformTouchPoint(t *testing.T) {
	tests := []struct {
		name             string
		rawX, rawY       int
		rawMaxX, rawMaxY int
		screenW, screenH int
		wantX, wantY     int
	}{
		{
			name:    "top-left raw maps to bottom-left landscape",
			rawX:    0,
			rawY:    0,
			rawMaxX: 480,
			rawMaxY: 640,
			screenW: 640,
			screenH: 480,
			wantX:   0,
			wantY:   479,
		},
		{
			name:    "bottom-right raw maps to top-right landscape",
			rawX:    479,
			rawY:    639,
			rawMaxX: 480,
			rawMaxY: 640,
			screenW: 640,
			screenH: 480,
			wantX:   639,
			wantY:   0,
		},
		{
			name:    "center point",
			rawX:    240,
			rawY:    320,
			rawMaxX: 480,
			rawMaxY: 640,
			screenW: 640,
			screenH: 480,
			wantX:   320,
			wantY:   239,
		},
		{
			name:    "top-right raw maps to bottom-right landscape",
			rawX:    0,
			rawY:    639,
			rawMaxX: 480,
			rawMaxY: 640,
			screenW: 640,
			screenH: 480,
			wantX:   639,
			wantY:   479,
		},
		{
			name:    "bottom-left raw maps to top-left landscape",
			rawX:    479,
			rawY:    0,
			rawMaxX: 480,
			rawMaxY: 640,
			screenW: 640,
			screenH: 480,
			wantX:   0,
			wantY:   0,
		},
		{
			name:    "out-of-range raw coordinates clamp cleanly",
			rawX:    -50,
			rawY:    999,
			rawMaxX: 480,
			rawMaxY: 640,
			screenW: 640,
			screenH: 480,
			wantX:   639,
			wantY:   479,
		},
		{
			name:    "scaled sensor resolution",
			rawX:    0,
			rawY:    1279,
			rawMaxX: 960,
			rawMaxY: 1280,
			screenW: 640,
			screenH: 480,
			wantX:   639,
			wantY:   479,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotX, gotY := TransformTouchPoint(tc.rawX, tc.rawY, tc.rawMaxX, tc.rawMaxY, tc.screenW, tc.screenH)
			if gotX != tc.wantX || gotY != tc.wantY {
				t.Fatalf("TransformTouchPoint(%d,%d) = (%d,%d), want (%d,%d)",
					tc.rawX, tc.rawY, gotX, gotY, tc.wantX, tc.wantY)
			}
		})
	}
}

func TestParseTouchStream(t *testing.T) {
	var stream bytes.Buffer
	// Frame 1: touch down at raw (240, 320) -> landscape (320, 239).
	stream.Write(encodeEvdevEvent(10, 100000, evAbs, absMTPositionX, 240))
	stream.Write(encodeEvdevEvent(10, 100000, evAbs, absMTPositionY, 320))
	stream.Write(encodeEvdevEvent(10, 100000, evKey, btnTouch, 1))
	stream.Write(encodeEvdevEvent(10, 100000, evSyn, synReport, 0))

	// Frame 2: finger move while held (must NOT emit duplicate TouchDown).
	stream.Write(encodeEvdevEvent(10, 120000, evAbs, absMTPositionX, 100))
	stream.Write(encodeEvdevEvent(10, 120000, evAbs, absMTPositionY, 500))
	stream.Write(encodeEvdevEvent(10, 120000, evSyn, synReport, 0))

	// Frame 3: touch up at raw (100, 500) -> landscape (500, 379).
	stream.Write(encodeEvdevEvent(10, 150000, evKey, btnTouch, 0))
	stream.Write(encodeEvdevEvent(10, 150000, evSyn, synReport, 0))

	cfg := InputConfig{
		ScreenWidth:  640,
		ScreenHeight: 480,
		RawMaxX:      480,
		RawMaxY:      640,
	}

	var got []InputEvent
	if err := ParseTouchStream(context.Background(), &stream, cfg, func(ev InputEvent) {
		got = append(got, ev)
	}); err != nil {
		t.Fatalf("ParseTouchStream returned unexpected error: %v", err)
	}

	if len(got) != 2 {
		t.Fatalf("got %d touch events (%+v), want 2", len(got), got)
	}
	if got[0].Kind != InputEventTouchDown || got[0].X != 320 || got[0].Y != 239 {
		t.Fatalf("event[0] = %+v, want TouchDown at (320, 239)", got[0])
	}
	if got[0].TimestampNS != 10*int64(time.Second)+100000*int64(time.Microsecond) {
		t.Fatalf("event[0].TimestampNS = %d, unexpected", got[0].TimestampNS)
	}
	if got[1].Kind != InputEventTouchUp || got[1].X != 500 || got[1].Y != 379 {
		t.Fatalf("event[1] = %+v, want TouchUp at (500, 379)", got[1])
	}
}

func TestParseTouchStreamDebounce(t *testing.T) {
	var stream bytes.Buffer
	// Tap 1 at t = 1.000s.
	stream.Write(encodeEvdevEvent(1, 0, evAbs, absX, 0))
	stream.Write(encodeEvdevEvent(1, 0, evAbs, absY, 0))
	stream.Write(encodeEvdevEvent(1, 0, evKey, btnTouch, 1))
	stream.Write(encodeEvdevEvent(1, 0, evSyn, synReport, 0))
	stream.Write(encodeEvdevEvent(1, 20000, evKey, btnTouch, 0))
	stream.Write(encodeEvdevEvent(1, 20000, evSyn, synReport, 0))

	// Contact bounce at t = 1.040s (< 80ms debounce window): should be suppressed.
	stream.Write(encodeEvdevEvent(1, 40000, evKey, btnTouch, 1))
	stream.Write(encodeEvdevEvent(1, 40000, evSyn, synReport, 0))
	stream.Write(encodeEvdevEvent(1, 50000, evKey, btnTouch, 0))
	stream.Write(encodeEvdevEvent(1, 50000, evSyn, synReport, 0))

	// Tap 2 at t = 1.120s (>= 80ms after Tap 1): should emit normally.
	stream.Write(encodeEvdevEvent(1, 120000, evAbs, absX, 479))
	stream.Write(encodeEvdevEvent(1, 120000, evAbs, absY, 639))
	stream.Write(encodeEvdevEvent(1, 120000, evKey, btnTouch, 1))
	stream.Write(encodeEvdevEvent(1, 120000, evSyn, synReport, 0))
	stream.Write(encodeEvdevEvent(1, 140000, evKey, btnTouch, 0))
	stream.Write(encodeEvdevEvent(1, 140000, evSyn, synReport, 0))

	var got []InputEvent
	if err := ParseTouchStream(context.Background(), &stream, InputConfig{}, func(ev InputEvent) {
		got = append(got, ev)
	}); err != nil {
		t.Fatalf("ParseTouchStream returned error: %v", err)
	}
	if len(got) != 4 {
		t.Fatalf("got %d events (%+v), want 4 (2 taps after bounce suppression)", len(got), got)
	}
	if got[2].Kind != InputEventTouchDown || got[2].X != 639 || got[2].Y != 0 {
		t.Fatalf("event[2] = %+v, want TouchDown at (639, 0)", got[2])
	}
}

func TestParseKeyStream(t *testing.T) {
	var stream bytes.Buffer
	// KEY_DISPLAYTOGGLE (431) press (value=1), repeat (value=2), release (value=0).
	stream.Write(encodeEvdevEvent(20, 500000, evKey, keyDisplayToggle, 1))
	stream.Write(encodeEvdevEvent(20, 500000, evSyn, synReport, 0))
	stream.Write(encodeEvdevEvent(20, 600000, evKey, keyDisplayToggle, 2))
	stream.Write(encodeEvdevEvent(20, 700000, evKey, keyDisplayToggle, 0))
	stream.Write(encodeEvdevEvent(20, 700000, evSyn, synReport, 0))
	// Unrelated key press should be ignored.
	stream.Write(encodeEvdevEvent(20, 800000, evKey, 30, 1))

	var got []InputEvent
	if err := ParseKeyStream(context.Background(), &stream, func(ev InputEvent) {
		got = append(got, ev)
	}); err != nil {
		t.Fatalf("ParseKeyStream returned unexpected error: %v", err)
	}

	if len(got) != 1 {
		t.Fatalf("got %d key events (%+v), want 1", len(got), got)
	}
	if got[0].Kind != InputEventKeyExit {
		t.Fatalf("event[0].Kind = %v, want InputEventKeyExit", got[0].Kind)
	}
	if got[0].TimestampNS != 20*int64(time.Second)+500000*int64(time.Microsecond) {
		t.Fatalf("event[0].TimestampNS = %d, unexpected", got[0].TimestampNS)
	}
}

func TestLinuxInputReaderOpenCloseMissingDevices(t *testing.T) {
	reader := NewLinuxInputReader(InputConfig{
		TouchDevicePath: "/nonexistent/vbt-touch-dev",
		KeyDevicePath:   "/nonexistent/vbt-key-dev",
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	if err := reader.Open(ctx); err != nil {
		t.Fatalf("Open with missing devices should succeed gracefully, got: %v", err)
	}
	if reader.Events() == nil {
		t.Fatal("Events() must be non-nil after Open")
	}
	if err := reader.Close(); err != nil {
		t.Fatalf("Close returned error: %v", err)
	}
	// Events channel should be closed after Close returns.
	select {
	case _, ok := <-reader.Events():
		if ok {
			t.Fatal("expected Events channel to be closed after Close")
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("timed out waiting for Events channel to close")
	}
}

func TestNewAX620EDisplayStub(t *testing.T) {
	disp, err := NewAX620EDisplay(DisplayConfig{})
	if err == nil {
		t.Fatalf("expected stub error on non-AX620E build, got display=%v", disp)
	}
	if disp != nil {
		t.Fatalf("expected nil Display on stub error, got %v", disp)
	}
}
