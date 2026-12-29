//go:build ax620e && cgo

package hal

/*
#cgo CXXFLAGS: -std=c++17 -O2
#cgo LDFLAGS: -lmaixcam_lib -lax_engine -lax_sys -lstdc++ -lpthread -lm
#include "ax_bridge.h"
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/ekreke/mini-vbt/internal/model"
)

// AX620EDisplay outputs 640x480 landscape RGB24 frames to the Songguo / MaixCAM2 LCD panel via VO.
type AX620EDisplay struct {
	mu     sync.Mutex
	handle *C.vbt_vo_t
	info   DisplayInfo
	fps    int
	flip   bool
	mirror bool
	rotate int
}

var _ Display = (*AX620EDisplay)(nil)

// NewAX620EDisplay constructs a native AX620E VO display handle (not yet opened).
func NewAX620EDisplay(cfg DisplayConfig) (Display, error) {
	defaultFlip := !cfg.Flip && !cfg.Mirror && cfg.Rotate == 0
	w := cfg.Width
	if w <= 0 {
		w = 640
	}
	h := cfg.Height
	if h <= 0 {
		h = 480
	}
	fps := cfg.FPS
	if fps <= 0 {
		fps = 60
	}
	rotate := cfg.Rotate
	if rotate == 0 {
		rotate = 90
	}
	flip := cfg.Flip
	if defaultFlip {
		flip = true
	}

	return &AX620EDisplay{
		info: DisplayInfo{
			Name:   "ax620e-vo",
			Width:  w,
			Height: h,
			Format: model.PixelFormatRGB24,
		},
		fps:    fps,
		flip:   flip,
		mirror: cfg.Mirror,
		rotate: rotate,
	}, nil
}

// Open initializes the MaixCAM2 VO output channel and AX_POOL backing buffer.
func (d *AX620EDisplay) Open(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	d.mu.Lock()
	defer d.mu.Unlock()
	if d.handle != nil {
		return nil
	}

	var errBuf [axErrBufLen]C.char
	handle := C.vbt_vo_open(
		C.int(d.info.Width),
		C.int(d.info.Height),
		C.int(d.fps),
		boolToCInt(d.flip),
		boolToCInt(d.mirror),
		C.int(d.rotate),
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if handle == nil {
		return fmt.Errorf("hal: ax620e vo display open failed: %s", cErrString(&errBuf[0]))
	}

	d.handle = handle
	return nil
}

// ShowRGB24 pushes one RGB24 frame (width*height*3 bytes) to the AX620E VO channel.
// Transient pool exhaustion (VBT_ERR_TIMEOUT) drops the display frame without failing the caller.
func (d *AX620EDisplay) ShowRGB24(width, height int, rgb []byte) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.handle == nil {
		return errors.New("hal: ax620e vo display is not open")
	}
	if width != d.info.Width || height != d.info.Height {
		return fmt.Errorf("hal: ax620e vo frame geometry mismatch: got %dx%d want %dx%d",
			width, height, d.info.Width, d.info.Height)
	}
	expected := width * height * 3
	if len(rgb) != expected {
		return fmt.Errorf("hal: ax620e vo RGB24 byte length mismatch: got %d want %d", len(rgb), expected)
	}

	var errBuf [axErrBufLen]C.char
	rc := C.vbt_vo_push_rgb24(
		d.handle,
		(*C.uint8_t)(unsafe.Pointer(&rgb[0])),
		C.size_t(len(rgb)),
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if rc == C.VBT_ERR_TIMEOUT {
		return nil
	}
	if rc != C.VBT_OK {
		return fmt.Errorf("hal: ax620e vo push failed (rc=%d): %s", int(rc), cErrString(&errBuf[0]))
	}
	return nil
}

// Info returns the configured display surface geometry and pixel format.
func (d *AX620EDisplay) Info() DisplayInfo {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.info
}

// Close releases the VO channel, destroys the AX_POOL, and decrements the SYS reference count.
func (d *AX620EDisplay) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.handle != nil {
		C.vbt_vo_close(d.handle)
		d.handle = nil
	}
	return nil
}
