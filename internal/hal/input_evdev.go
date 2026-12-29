package hal

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	evdevEventSize = 24

	// Linux input_event types.
	evSyn uint16 = 0x00
	evKey uint16 = 0x01
	evAbs uint16 = 0x03

	// Linux EV_SYN codes.
	synReport uint16 = 0x00

	// Linux EV_KEY codes.
	keyEsc           uint16 = 1
	btnTouch         uint16 = 330
	keyOK            uint16 = 352
	keyDisplayToggle uint16 = 431

	// Linux EV_ABS codes.
	absX            uint16 = 0x00
	absY            uint16 = 0x01
	absMTPositionX  uint16 = 0x35
	absMTPositionY  uint16 = 0x36
	absMTTrackingID uint16 = 0x39

	defaultTouchScreenW = 640
	defaultTouchScreenH = 480
	defaultTouchRawMaxX = 480
	defaultTouchRawMaxY = 640

	defaultTouchDevicePath = "/dev/input/event1"
	defaultKeyDevicePath   = "/dev/input/event0"

	touchTapDebounceNS = int64(80 * time.Millisecond)
	evdevPollInterval  = 20 * time.Millisecond
)

type rawInputEvent struct {
	Sec   int64
	Usec  int64
	Type  uint16
	Code  uint16
	Value int32
}

// LinuxInputReader streams normalized touch and hardware key events from Linux /dev/input/event* devices.
type LinuxInputReader struct {
	mu      sync.Mutex
	cfg     InputConfig
	events  chan InputEvent
	cancel  context.CancelFunc
	done    chan struct{}
	files   []*os.File
	started bool
}

var _ InputReader = (*LinuxInputReader)(nil)

// NewLinuxInputReader constructs a LinuxInputReader with cfg.
func NewLinuxInputReader(cfg InputConfig) *LinuxInputReader {
	return &LinuxInputReader{
		cfg: normalizeInputConfig(cfg),
	}
}

// Open starts reading the configured or auto-discovered touch and side-key evdev devices.
// Devices that do not exist on the host are skipped gracefully so the reader never fails on non-board hosts.
func (r *LinuxInputReader) Open(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.started {
		return nil
	}

	touchPath := strings.TrimSpace(r.cfg.TouchDevicePath)
	if touchPath == "" {
		touchPath = discoverEvdevDevice("hyn_ts", defaultTouchDevicePath)
	}
	keyPath := strings.TrimSpace(r.cfg.KeyDevicePath)
	if keyPath == "" {
		keyPath = discoverEvdevDevice("gpio_keys", defaultKeyDevicePath)
	}

	var touchFile *os.File
	if touchPath != "" {
		if f, err := openEvdevNonBlocking(touchPath); err == nil {
			touchFile = f
		}
	}

	var keyFile *os.File
	if keyPath != "" && keyPath != touchPath {
		if f, err := openEvdevNonBlocking(keyPath); err == nil {
			keyFile = f
		}
	}

	runCtx, cancel := context.WithCancel(ctx)
	events := make(chan InputEvent, 32)
	done := make(chan struct{})

	var files []*os.File
	if touchFile != nil {
		files = append(files, touchFile)
	}
	if keyFile != nil {
		files = append(files, keyFile)
	}

	r.events = events
	r.cancel = cancel
	r.done = done
	r.files = files
	r.started = true

	emit := func(ev InputEvent) {
		select {
		case events <- ev:
		case <-runCtx.Done():
		default:
			// Drop newest event if consumer is stalled so input readers never block Close.
		}
	}

	cfg := r.cfg
	var wg sync.WaitGroup
	if touchFile != nil {
		wg.Add(1)
		go func(f *os.File) {
			defer wg.Done()
			_ = ParseTouchStream(runCtx, f, cfg, emit)
		}(touchFile)
	}
	if keyFile != nil {
		wg.Add(1)
		go func(f *os.File) {
			defer wg.Done()
			_ = ParseKeyStream(runCtx, f, emit)
		}(keyFile)
	}

	go func() {
		<-runCtx.Done()
		// Interrupt any netpoller-blocked os.File.Read calls BEFORE waiting on reader goroutines.
		for _, f := range files {
			_ = f.SetReadDeadline(time.Now())
			_ = f.Close()
		}
		wg.Wait()
		close(events)
		close(done)
	}()

	return nil
}

// Events returns a read-only channel of normalized input events.
func (r *LinuxInputReader) Events() <-chan InputEvent {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.events
}

// Close stops all background input readers and closes opened device descriptors without blocking.
func (r *LinuxInputReader) Close() error {
	r.mu.Lock()
	if !r.started {
		r.mu.Unlock()
		return nil
	}
	cancel := r.cancel
	done := r.done
	r.started = false
	r.cancel = nil
	r.files = nil
	r.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	if done != nil {
		<-done
	}
	return nil
}

// TransformTouchPoint maps raw portrait capacitive touch coordinates (rawX, rawY) onto
// landscape screen pixel coordinates (x, y) using the Songguo / MaixCAM2 90-degree CCW layout.
func TransformTouchPoint(rawX, rawY, rawMaxX, rawMaxY, screenW, screenH int) (x, y int) {
	if screenW <= 0 {
		screenW = defaultTouchScreenW
	}
	if screenH <= 0 {
		screenH = defaultTouchScreenH
	}
	if rawMaxX <= 0 {
		rawMaxX = screenH
	}
	if rawMaxY <= 0 {
		rawMaxY = screenW
	}

	if rawMaxY == screenW {
		x = rawY
	} else if rawMaxY > 1 {
		x = int(math.Round(float64(rawY) * float64(screenW-1) / float64(rawMaxY-1)))
	}

	invX := rawMaxX - rawX - 1
	if rawMaxX == screenH {
		y = invX
	} else if rawMaxX > 1 {
		y = int(math.Round(float64(invX) * float64(screenH-1) / float64(rawMaxX-1)))
	}

	x = clampInt(x, 0, screenW-1)
	y = clampInt(y, 0, screenH-1)
	return x, y
}

// ParseTouchStream parses 24-byte Linux input_event records from r and emits normalized
// InputEventTouchDown and InputEventTouchUp transitions on EV_SYN / SYN_REPORT boundaries.
func ParseTouchStream(ctx context.Context, r io.Reader, cfg InputConfig, emit func(InputEvent)) error {
	if r == nil {
		return errors.New("hal: touch reader must not be nil")
	}
	cfg = normalizeInputConfig(cfg)

	var (
		rawX        int
		rawY        int
		pendingDown bool
		wasDown     bool
		lastDownNS  int64
		buf         [evdevEventSize]byte
	)

	for {
		ev, ok, err := readEvdevEvent(ctx, r, buf[:])
		if err != nil {
			return err
		}
		if !ok {
			return nil
		}

		switch ev.Type {
		case evAbs:
			switch ev.Code {
			case absMTPositionX, absX:
				rawX = int(ev.Value)
			case absMTPositionY, absY:
				rawY = int(ev.Value)
			case absMTTrackingID:
				pendingDown = ev.Value >= 0
			}
		case evKey:
			if ev.Code == btnTouch {
				pendingDown = ev.Value != 0
			}
		case evSyn:
			if ev.Code != synReport {
				continue
			}
			tsNS := eventTimestampNS(ev)
			if !wasDown && pendingDown {
				if lastDownNS == 0 || tsNS < lastDownNS || tsNS-lastDownNS >= touchTapDebounceNS {
					x, y := TransformTouchPoint(rawX, rawY, cfg.RawMaxX, cfg.RawMaxY, cfg.ScreenWidth, cfg.ScreenHeight)
					if emit != nil {
						emit(InputEvent{
							Kind:        InputEventTouchDown,
							X:           x,
							Y:           y,
							TimestampNS: tsNS,
						})
					}
					lastDownNS = tsNS
					wasDown = true
				}
			} else if wasDown && !pendingDown {
				x, y := TransformTouchPoint(rawX, rawY, cfg.RawMaxX, cfg.RawMaxY, cfg.ScreenWidth, cfg.ScreenHeight)
				if emit != nil {
					emit(InputEvent{
						Kind:        InputEventTouchUp,
						X:           x,
						Y:           y,
						TimestampNS: tsNS,
					})
				}
				wasDown = false
			}
		}
	}
}

// ParseKeyStream parses 24-byte Linux input_event records from r and emits InputEventKeyExit
// when KEY_DISPLAYTOGGLE (431), KEY_OK (352), or KEY_ESC (1) is pressed (value == 1).
func ParseKeyStream(ctx context.Context, r io.Reader, emit func(InputEvent)) error {
	if r == nil {
		return errors.New("hal: key reader must not be nil")
	}

	var buf [evdevEventSize]byte
	for {
		ev, ok, err := readEvdevEvent(ctx, r, buf[:])
		if err != nil {
			return err
		}
		if !ok {
			return nil
		}

		if ev.Type == evKey && ev.Value == 1 {
			switch ev.Code {
			case keyDisplayToggle, keyOK, keyEsc:
				if emit != nil {
					emit(InputEvent{
						Kind:        InputEventKeyExit,
						TimestampNS: eventTimestampNS(ev),
					})
				}
			}
		}
	}
}

func normalizeInputConfig(cfg InputConfig) InputConfig {
	if cfg.ScreenWidth <= 0 {
		cfg.ScreenWidth = defaultTouchScreenW
	}
	if cfg.ScreenHeight <= 0 {
		cfg.ScreenHeight = defaultTouchScreenH
	}
	if cfg.RawMaxX <= 0 {
		cfg.RawMaxX = defaultTouchRawMaxX
	}
	if cfg.RawMaxY <= 0 {
		cfg.RawMaxY = defaultTouchRawMaxY
	}
	return cfg
}

func readEvdevEvent(ctx context.Context, r io.Reader, buf []byte) (rawInputEvent, bool, error) {
	readN := 0
	for readN < len(buf) {
		if err := ctx.Err(); err != nil {
			return rawInputEvent{}, false, err
		}
		n, err := r.Read(buf[readN:])
		if n > 0 {
			readN += n
			if readN == len(buf) {
				break
			}
		}
		if err == nil {
			continue
		}
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return rawInputEvent{}, false, nil
		}
		if isWouldBlockErr(err) {
			timer := time.NewTimer(evdevPollInterval)
			select {
			case <-ctx.Done():
				timer.Stop()
				return rawInputEvent{}, false, ctx.Err()
			case <-timer.C:
				continue
			}
		}
		return rawInputEvent{}, false, err
	}

	ev := rawInputEvent{
		Sec:   int64(binary.LittleEndian.Uint64(buf[0:8])),
		Usec:  int64(binary.LittleEndian.Uint64(buf[8:16])),
		Type:  binary.LittleEndian.Uint16(buf[16:18]),
		Code:  binary.LittleEndian.Uint16(buf[18:20]),
		Value: int32(binary.LittleEndian.Uint32(buf[20:24])),
	}
	return ev, true, nil
}

func isWouldBlockErr(err error) bool {
	return errors.Is(err, syscall.EAGAIN) || errors.Is(err, syscall.EWOULDBLOCK)
}

func eventTimestampNS(ev rawInputEvent) int64 {
	if ev.Sec == 0 && ev.Usec == 0 {
		return time.Now().UnixNano()
	}
	return ev.Sec*int64(time.Second) + ev.Usec*int64(time.Microsecond)
}

func discoverEvdevDevice(nameMatch, fallbackPath string) string {
	matches, err := filepath.Glob("/sys/class/input/event*/device/name")
	if err != nil || len(matches) == 0 {
		return fallbackPath
	}
	sort.Strings(matches)
	target := strings.ToLower(strings.TrimSpace(nameMatch))
	for _, p := range matches {
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		name := strings.ToLower(strings.TrimSpace(string(data)))
		if name == target || strings.Contains(name, target) {
			// Path layout: /sys/class/input/eventN/device/name
			eventDir := filepath.Base(filepath.Dir(filepath.Dir(p)))
			if strings.HasPrefix(eventDir, "event") {
				return filepath.Join("/dev/input", eventDir)
			}
		}
	}
	return fallbackPath
}

func openEvdevNonBlocking(path string) (*os.File, error) {
	fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_NONBLOCK|syscall.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(fd), path), nil
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
