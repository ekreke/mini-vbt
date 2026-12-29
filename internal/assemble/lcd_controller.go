package assemble

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/hal"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/session"
	"github.com/ekreke/mini-vbt/internal/ui"
)

const (
	// lcdMinRenderInterval throttles LCD frame pushes to ~18 Hz so VO display blits
	// never slow down 30/60/120 FPS barbell tracking.
	lcdMinRenderInterval = 55 * time.Millisecond
	// lcdRefreshTickerInterval ensures HUD status and touch feedback refresh promptly
	// even if camera frames arrive slowly.
	lcdRefreshTickerInterval = 250 * time.Millisecond
	// lcdDefaultTouchDebounce suppresses accidental capacitive touch double-taps.
	lcdDefaultTouchDebounce = 250 * time.Millisecond
	// lcdMaxTrailPoints bounds the rendered barbell trajectory tail length.
	lcdMaxTrailPoints = 24
	// lcdTrailClearMisses clears the trajectory tail after consecutive invalid frames.
	lcdTrailClearMisses = 5
)

// LCDController coordinates the on-device 640x480 HUD renderer, AX620E VO display,
// Linux evdev touch/key input reader, and live session telemetry.
type LCDController struct {
	disp     hal.Display
	input    hal.InputReader
	renderer *ui.HUDRenderer
	mgr      *session.Manager
	onExit   func()

	renderMu sync.Mutex

	mu               sync.Mutex
	dashboardURL     string
	touchDebounce    time.Duration
	latestW          int
	latestH          int
	latestRGB        []byte
	plateBox         ui.OverlayBox
	scaleValid       bool
	ppm              float64
	fps              float64
	trail            []model.Vec2
	invalidFrames    int
	hasSetKey        bool
	lastSessionID    string
	lastSetIndex     int
	lastSetActive    bool
	lastPushTime     time.Time
	showQR           bool
	lastTouchTime    time.Time
	realtimeActive   bool
	coachToast       string
	coachToastUrgent bool
	coachToastUntil  time.Time

	// Reusable render-loop scratch slices to keep steady-state rendering allocation-free.
	renderCopy []byte
	trailCopy  []model.Vec2

	lifecycleMu sync.Mutex
	started     bool
	closed      bool
	dispOpened  bool
	inputOpened bool
	cancel      context.CancelFunc
	wg          sync.WaitGroup
	notifyCh    chan struct{}
}

// NewLCDController constructs an LCDController wired to disp, input, mgr, and an exit callback.
func NewLCDController(disp hal.Display, input hal.InputReader, mgr *session.Manager, dashboardURL string, onExit func()) *LCDController {
	w := ui.DefaultHUDWidth
	h := ui.DefaultHUDHeight
	if disp != nil {
		info := disp.Info()
		if info.Width > 0 && info.Height > 0 {
			w = info.Width
			h = info.Height
		}
	}
	return &LCDController{
		disp:          disp,
		input:         input,
		renderer:      ui.NewHUDRenderer(w, h),
		mgr:           mgr,
		onExit:        onExit,
		dashboardURL:  strings.TrimSpace(dashboardURL),
		touchDebounce: lcdDefaultTouchDebounce,
		trail:         make([]model.Vec2, 0, lcdMaxTrailPoints),
		trailCopy:     make([]model.Vec2, 0, lcdMaxTrailPoints),
		notifyCh:      make(chan struct{}, 1),
	}
}

// DetectLocalDashboardURL discovers the best local IPv4 address for the web dashboard
// (preferring LAN Wi-Fi subnets over USB point-to-point links) and formats http://<ip>:<port>/.
func DetectLocalDashboardURL(httpAddr string) string {
	port := DetectPortFromAddr(httpAddr)
	bestIP := "127.0.0.1"
	bestScore := 100

	addrs, err := net.InterfaceAddrs()
	if err == nil {
		for _, addr := range addrs {
			ipNet, ok := addr.(*net.IPNet)
			if !ok || ipNet == nil {
				continue
			}
			ip4 := ipNet.IP.To4()
			if ip4 == nil || ip4.IsLoopback() || ip4.IsUnspecified() {
				continue
			}
			score := ScoreIPv4Address(ip4)
			if score < bestScore {
				bestScore = score
				bestIP = ip4.String()
			}
		}
	}
	return fmt.Sprintf("http://%s:%s/", bestIP, port)
}

// DetectPortFromAddr extracts a numeric TCP port from httpAddr, defaulting to "8080".
func DetectPortFromAddr(httpAddr string) string {
	trimmed := strings.TrimSpace(httpAddr)
	if trimmed == "" {
		return "8080"
	}
	if _, port, err := net.SplitHostPort(trimmed); err == nil {
		if n, convErr := strconv.Atoi(port); convErr == nil && n > 0 {
			return port
		}
		return "8080"
	}
	if n, err := strconv.Atoi(trimmed); err == nil && n > 0 {
		return trimmed
	}
	return "8080"
}

// ScoreIPv4Address ranks candidate interface IPv4 addresses (lower is preferred),
// preferring common LAN Wi-Fi subnets (10.66.*, 192.168.*, 172.16-31.*) over USB (10.43.*).
func ScoreIPv4Address(ip net.IP) int {
	ip4 := ip.To4()
	if ip4 == nil || ip4.IsLoopback() || ip4.IsUnspecified() {
		return 100
	}
	if (ip4[0] == 10 && ip4[1] == 66) ||
		(ip4[0] == 192 && ip4[1] == 168) ||
		(ip4[0] == 172 && ip4[1] >= 16 && ip4[1] <= 31) {
		return 1
	}
	if ip4[0] == 10 && ip4[1] != 43 {
		return 2
	}
	if ip4[0] == 10 && ip4[1] == 43 {
		return 3
	}
	if !ip4.IsLinkLocalUnicast() {
		return 4
	}
	return 5
}

// NextExerciseType cycles through standard resistance exercises for the on-device selector.
func NextExerciseType(cur model.ExerciseType) model.ExerciseType {
	switch cur {
	case model.ExerciseSquat:
		return model.ExerciseDeadlift
	case model.ExerciseDeadlift:
		return model.ExerciseBenchPress
	case model.ExerciseBenchPress:
		return model.ExerciseOverheadPress
	case model.ExerciseOverheadPress:
		return model.ExerciseSquat
	default:
		return model.ExerciseSquat
	}
}

// SetDashboardURL updates the URL rendered in the top bar and QR code modal.
func (c *LCDController) SetDashboardURL(url string) {
	c.mu.Lock()
	c.dashboardURL = strings.TrimSpace(url)
	c.mu.Unlock()
	c.SignalRender()
}

// SetTouchDebounce configures the minimum interval between accepted touch-down events.
func (c *LCDController) SetTouchDebounce(d time.Duration) {
	c.mu.Lock()
	c.touchDebounce = d
	c.mu.Unlock()
}

// Renderer returns the underlying HUDRenderer instance (primarily for layout inspection in tests).
func (c *LCDController) Renderer() *ui.HUDRenderer {
	return c.renderer
}

// ShowQR reports whether the QR code dashboard modal is currently active.
func (c *LCDController) ShowQR() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.showQR
}

// UpdateFrame copies the latest RGB24 frame and barbell overlay into reusable buffers at a throttled
// ~18 Hz cadence and signals the background render loop without blocking the vision pipeline.
func (c *LCDController) UpdateFrame(srcW, srcH int, srcRGB []byte, box ui.OverlayBox, scaleValid bool, ppm float64, fps float64) {
	now := time.Now()

	var (
		hasLive   bool
		sessionID string
		setIndex  int
		setActive bool
	)
	if c.mgr != nil {
		live := c.mgr.LiveStatus()
		hasLive = true
		sessionID = live.SessionID
		setIndex = live.SetIndex
		setActive = live.SetActive
	}

	c.mu.Lock()
	if !c.lastPushTime.IsZero() && now.Sub(c.lastPushTime) < lcdMinRenderInterval {
		c.mu.Unlock()
		return
	}

	if hasLive {
		if !c.hasSetKey || sessionID != c.lastSessionID || setIndex != c.lastSetIndex || setActive != c.lastSetActive {
			c.trail = c.trail[:0]
			c.invalidFrames = 0
			c.hasSetKey = true
			c.lastSessionID = sessionID
			c.lastSetIndex = setIndex
			c.lastSetActive = setActive
		}
	}

	if box.Valid {
		c.invalidFrames = 0
		pt := model.Vec2{
			X: (box.X1 + box.X2) * 0.5,
			Y: (box.Y1 + box.Y2) * 0.5,
		}
		if len(c.trail) >= lcdMaxTrailPoints {
			copy(c.trail, c.trail[len(c.trail)-lcdMaxTrailPoints+1:])
			c.trail = c.trail[:lcdMaxTrailPoints-1]
		}
		c.trail = append(c.trail, pt)
	} else {
		c.invalidFrames++
		if c.invalidFrames >= lcdTrailClearMisses {
			c.trail = c.trail[:0]
		}
	}

	expected := srcW * srcH * 3
	if srcW > 0 && srcH > 0 && len(srcRGB) >= expected {
		if cap(c.latestRGB) < expected {
			c.latestRGB = make([]byte, expected)
		} else {
			c.latestRGB = c.latestRGB[:expected]
		}
		copy(c.latestRGB, srcRGB[:expected])
		c.latestW = srcW
		c.latestH = srcH
	}

	c.plateBox = box
	c.scaleValid = scaleValid
	c.ppm = ppm
	c.fps = fps
	c.lastPushTime = now
	c.mu.Unlock()

	c.SignalRender()
}

// UpdatePreviewFrame copies the latest live camera RGB24 frame and smoothed FPS directly from
// the hardware capture goroutine at a throttled ~18 Hz cadence so LCD viewfinder playback stays
// fluid even while vision search runs asynchronously.
func (c *LCDController) UpdatePreviewFrame(srcW, srcH int, srcRGB []byte, fps float64) {
	now := time.Now()
	c.mu.Lock()
	if !c.lastPushTime.IsZero() && now.Sub(c.lastPushTime) < lcdMinRenderInterval {
		c.fps = fps
		c.mu.Unlock()
		return
	}
	expected := srcW * srcH * 3
	if srcW > 0 && srcH > 0 && len(srcRGB) >= expected {
		if cap(c.latestRGB) < expected {
			c.latestRGB = make([]byte, expected)
		} else {
			c.latestRGB = c.latestRGB[:expected]
		}
		copy(c.latestRGB, srcRGB[:expected])
		c.latestW = srcW
		c.latestH = srcH
	}
	c.fps = fps
	c.lastPushTime = now
	c.mu.Unlock()

	c.SignalRender()
}

// UpdateOverlay refreshes barbell tracking box, trajectory trail, and auto-calibration state
// without copying pixel buffers, pairing with UpdatePreviewFrame in decoupled live capture mode.
func (c *LCDController) UpdateOverlay(box ui.OverlayBox, scaleValid bool, ppm float64) {
	var (
		hasLive   bool
		sessionID string
		setIndex  int
		setActive bool
	)
	if c.mgr != nil {
		live := c.mgr.LiveStatus()
		hasLive = true
		sessionID = live.SessionID
		setIndex = live.SetIndex
		setActive = live.SetActive
	}

	c.mu.Lock()
	if hasLive {
		if !c.hasSetKey || sessionID != c.lastSessionID || setIndex != c.lastSetIndex || setActive != c.lastSetActive {
			c.trail = c.trail[:0]
			c.invalidFrames = 0
			c.hasSetKey = true
			c.lastSessionID = sessionID
			c.lastSetIndex = setIndex
			c.lastSetActive = setActive
		}
	}
	if box.Valid {
		c.invalidFrames = 0
		pt := model.Vec2{
			X: (box.X1 + box.X2) * 0.5,
			Y: (box.Y1 + box.Y2) * 0.5,
		}
		if len(c.trail) >= lcdMaxTrailPoints {
			copy(c.trail, c.trail[len(c.trail)-lcdMaxTrailPoints+1:])
			c.trail = c.trail[:lcdMaxTrailPoints-1]
		}
		c.trail = append(c.trail, pt)
	} else {
		c.invalidFrames++
		if c.invalidFrames >= lcdTrailClearMisses {
			c.trail = c.trail[:0]
		}
	}
	c.plateBox = box
	c.scaleValid = scaleValid
	c.ppm = ppm
	c.mu.Unlock()
}

// SignalRender wakes the background HUD render loop without blocking.
func (c *LCDController) SignalRender() {
	select {
	case c.notifyCh <- struct{}{}:
	default:
	}
}

// Start opens the display and optional input reader and spawns background render and input goroutines.
func (c *LCDController) Start(ctx context.Context) error {
	c.lifecycleMu.Lock()
	defer c.lifecycleMu.Unlock()
	if c.closed {
		return errors.New("assemble: lcd controller already closed")
	}
	if c.started {
		return errors.New("assemble: lcd controller already started")
	}
	if c.disp == nil {
		return errors.New("assemble: lcd display must not be nil")
	}

	if err := c.disp.Open(ctx); err != nil {
		return fmt.Errorf("assemble: open lcd display: %w", err)
	}
	c.dispOpened = true

	runCtx, cancel := context.WithCancel(ctx)
	inputReady := false
	if c.input != nil {
		if err := c.input.Open(runCtx); err != nil {
			log.Printf("assemble: lcd input reader unavailable (continuing display-only): %v", err)
		} else {
			c.inputOpened = true
			inputReady = true
		}
	}

	c.cancel = cancel
	c.started = true

	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		c.RunRenderLoop(runCtx)
	}()

	if inputReady {
		c.wg.Add(1)
		go func() {
			defer c.wg.Done()
			c.RunInputLoop(runCtx)
		}()
	}

	c.SignalRender()
	return nil
}

// RunRenderLoop composites HUD frames on camera signals or periodic status ticks.
func (c *LCDController) RunRenderLoop(ctx context.Context) {
	ticker := time.NewTicker(lcdRefreshTickerInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-c.notifyCh:
			c.RenderOnce()
		case <-ticker.C:
			c.RenderOnce()
		}
	}
}

// RenderOnce renders a single HUD frame from the latest camera buffer and session state to Display.
func (c *LCDController) RenderOnce() {
	c.renderMu.Lock()
	defer c.renderMu.Unlock()

	c.mu.Lock()
	srcW := c.latestW
	srcH := c.latestH
	plateBox := c.plateBox
	scaleValid := c.scaleValid
	ppm := c.ppm
	fps := c.fps
	showQR := c.showQR
	dashboardURL := c.dashboardURL
	realtimeActive := c.realtimeActive
	coachToast := ""
	coachToastUrgent := false
	if c.coachToast != "" && (c.coachToastUntil.IsZero() || time.Now().Before(c.coachToastUntil)) {
		coachToast = c.coachToast
		coachToastUrgent = c.coachToastUrgent
	}

	nRGB := len(c.latestRGB)
	if nRGB > 0 {
		if cap(c.renderCopy) < nRGB {
			c.renderCopy = make([]byte, nRGB)
		} else {
			c.renderCopy = c.renderCopy[:nRGB]
		}
		copy(c.renderCopy, c.latestRGB)
	} else {
		c.renderCopy = c.renderCopy[:0]
	}

	nTrail := len(c.trail)
	if cap(c.trailCopy) < nTrail {
		c.trailCopy = make([]model.Vec2, nTrail)
	} else {
		c.trailCopy = c.trailCopy[:nTrail]
	}
	copy(c.trailCopy, c.trail)
	c.mu.Unlock()

	var (
		live model.LiveTelemetry
		cfg  model.TrainingSetConfig
	)
	if c.mgr != nil {
		live = c.mgr.LiveStatus()
		cfg = c.mgr.Config()
		if activeCfg, hasActive := c.mgr.ActiveSetConfig(); hasActive {
			cfg = activeCfg
		}
	} else {
		cfg = model.DefaultTrainingSetConfig()
		live.Phase = model.PhaseIdle
	}
	if fps <= 0 {
		fps = live.CameraFPS
	}

	state := ui.HUDState{
		Title:            "MINI VBT",
		Exercise:         cfg.Exercise,
		LoadKg:           cfg.LoadKg,
		SetActive:        live.SetActive,
		Phase:            live.Phase,
		CompletedReps:    live.CompletedReps,
		LatestMeanVelMPS: live.LatestMeanVelocityMPS,
		InstantVelMPS:    live.InstantVelocityMPS,
		VelocityLossPct:  live.VelocityLossPct,
		VLThresholdPct:   cfg.VelocityLossThresholdPct,
		StopRecommended:  live.StopRecommended,
		CameraFPS:        fps,
		ScaleValid:       scaleValid,
		PixelsPerMeter:   ppm,
		DashboardURL:     dashboardURL,
		ShowQR:           showQR,
		PlateBox:         plateBox,
		Trail:            c.trailCopy,
		RealtimeActive:   realtimeActive,
		CoachToast:       coachToast,
		CoachToastUrgent: coachToastUrgent,
	}

	buf := c.renderer.Render(srcW, srcH, c.renderCopy, state)
	outW := c.renderer.Width()
	outH := c.renderer.Height()
	err := c.disp.ShowRGB24(outW, outH, buf)
	if err != nil && !errors.Is(err, context.Canceled) {
		log.Printf("assemble: lcd ShowRGB24 failed: %v", err)
	}
}

// RunInputLoop consumes touch and hardware key events and dispatches HUD button actions.
func (c *LCDController) RunInputLoop(ctx context.Context) {
	if c.input == nil {
		return
	}
	events := c.input.Events()
	if events == nil {
		return
	}

	for {
		select {
		case <-ctx.Done():
			return
		case ev, ok := <-events:
			if !ok {
				return
			}
			switch ev.Kind {
			case hal.InputEventKeyExit:
				c.TriggerExit()
				return
			case hal.InputEventTouchDown:
				now := time.Now()
				c.mu.Lock()
				debounce := c.touchDebounce
				if debounce > 0 && !c.lastTouchTime.IsZero() && now.Sub(c.lastTouchTime) < debounce {
					c.mu.Unlock()
					continue
				}
				c.lastTouchTime = now
				c.mu.Unlock()

				c.renderMu.Lock()
				btn := c.renderer.HitTest(ev.X, ev.Y)
				c.renderMu.Unlock()
				if btn != ui.ButtonNone {
					c.HandleButton(ctx, btn)
				}
			}
		}
	}
}

// HandleButton executes the interactive action associated with a tapped HUD button.
func (c *LCDController) HandleButton(ctx context.Context, btn ui.ButtonID) {
	switch btn {
	case ui.ButtonExit:
		c.TriggerExit()
	case ui.ButtonQR:
		c.mu.Lock()
		c.showQR = !c.showQR
		c.mu.Unlock()
		c.SignalRender()
	case ui.ButtonStartStop:
		if c.mgr == nil {
			return
		}
		if c.mgr.LiveStatus().SetActive {
			if _, err := c.mgr.StopSet(ctx); err != nil {
				log.Printf("assemble: lcd stop set failed: %v", err)
			}
		} else {
			if _, _, _, err := c.mgr.StartSet(ctx, "", nil); err != nil {
				log.Printf("assemble: lcd start set failed: %v", err)
			}
		}
		c.SignalRender()
	case ui.ButtonExercise:
		if c.mgr == nil {
			return
		}
		if c.mgr.LiveStatus().SetActive {
			return
		}
		next := NextExerciseType(c.mgr.Config().Exercise)
		if _, err := c.mgr.PatchConfig(model.TrainingSetConfigPatch{Exercise: &next}); err != nil {
			log.Printf("assemble: lcd cycle exercise failed: %v", err)
		}
		c.SignalRender()
	}
}

// TriggerExit invokes the configured graceful shutdown callback if present.
func (c *LCDController) TriggerExit() {
	if c.onExit != nil {
		c.onExit()
	}
}

// SetCoachToast displays a temporary coaching toast banner on the LCD HUD.
func (c *LCDController) SetCoachToast(text string, urgent bool, ttl time.Duration) {
	if c == nil {
		return
	}
	if ttl <= 0 {
		ttl = 6 * time.Second
	}
	c.mu.Lock()
	c.coachToast = strings.TrimSpace(text)
	c.coachToastUrgent = urgent
	if c.coachToast == "" {
		c.coachToastUntil = time.Time{}
	} else {
		c.coachToastUntil = time.Now().Add(ttl)
	}
	c.mu.Unlock()
	c.SignalRender()
}

// SetRealtimeActive updates whether the full-duplex AI coach indicator badge is shown on the LCD HUD.
func (c *LCDController) SetRealtimeActive(active bool) {
	if c == nil {
		return
	}
	c.mu.Lock()
	changed := c.realtimeActive != active
	c.realtimeActive = active
	c.mu.Unlock()
	if changed {
		c.SignalRender()
	}
}

// Close stops the render and input loops and cleanly closes input and display hardware.
// It is safe to call Close multiple times.
func (c *LCDController) Close() error {
	c.lifecycleMu.Lock()
	if c.closed {
		c.lifecycleMu.Unlock()
		return nil
	}
	c.closed = true
	cancel := c.cancel
	started := c.started
	inputOpened := c.inputOpened
	dispOpened := c.dispOpened
	c.lifecycleMu.Unlock()

	if cancel != nil {
		cancel()
	}
	if started {
		c.wg.Wait()
	}

	var errs []error
	if c.input != nil && inputOpened {
		if err := c.input.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if c.disp != nil && dispOpened {
		if err := c.disp.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
