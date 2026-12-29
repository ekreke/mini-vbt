package audio

import (
	"bytes"
	"context"
	"errors"
	"log"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
)

// Player defines the asynchronous local audio playback sink (e.g. board ALSA speaker).
type Player interface {
	// Enqueue schedules a WAV clip for non-blocking playback. When urgent is true,
	// any in-flight normal clip is preempted and any pending clip is replaced.
	Enqueue(wav []byte, urgent bool) bool
	// Close stops background playback and waits for the worker goroutine to exit.
	Close() error
}

// CommandFactory constructs an exec.Cmd bound to ctx. Tests inject a fake factory
// to verify playback behavior without requiring ALSA hardware.
type CommandFactory func(ctx context.Context, name string, args ...string) *exec.Cmd

type alsaQueueItem struct {
	wav    []byte
	urgent bool
}

// ALSAPlayer streams WAV audio directly to `aplay` via stdin using a single background worker.
// It uses zero temporary files and degrades gracefully when ALSA is missing or held busy.
type ALSAPlayer struct {
	device     string
	cmdFactory CommandFactory

	baseCtx    context.Context
	baseCancel context.CancelFunc

	mu            sync.Mutex
	closed        bool
	pending       *alsaQueueItem
	playCancel    context.CancelFunc
	playingUrgent bool

	notifyCh chan struct{}
	doneCh   chan struct{}

	aplayMissing atomic.Bool
	missingOnce  sync.Once
	busyOnce     sync.Once
	errOnce      sync.Once
}

// NewALSAPlayer creates an ALSAPlayer targeting the given ALSA device (defaulting to "default").
func NewALSAPlayer(device string) *ALSAPlayer {
	return NewALSAPlayerWithFactory(device, exec.CommandContext)
}

// NewALSAPlayerWithFactory creates an ALSAPlayer with a custom command factory for testing.
func NewALSAPlayerWithFactory(device string, factory CommandFactory) *ALSAPlayer {
	dev := strings.TrimSpace(device)
	if dev == "" {
		dev = "default"
	}
	if factory == nil {
		factory = exec.CommandContext
	}
	baseCtx, baseCancel := context.WithCancel(context.Background())
	p := &ALSAPlayer{
		device:     dev,
		cmdFactory: factory,
		baseCtx:    baseCtx,
		baseCancel: baseCancel,
		notifyCh:   make(chan struct{}, 1),
		doneCh:     make(chan struct{}),
	}
	go p.worker()
	return p
}

// Enqueue schedules wav for asynchronous playback via `aplay` stdin.
// Returns true if queued, or false if the player is closed, unavailable, wav is empty,
// or a normal clip was dropped because an urgent clip is already pending.
func (p *ALSAPlayer) Enqueue(wav []byte, urgent bool) bool {
	if len(wav) == 0 || p.aplayMissing.Load() {
		return false
	}
	buf := make([]byte, len(wav))
	copy(buf, wav)

	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return false
	}
	if !urgent && p.pending != nil && p.pending.urgent {
		p.mu.Unlock()
		return false
	}
	p.pending = &alsaQueueItem{
		wav:    buf,
		urgent: urgent,
	}
	var cancelToCall context.CancelFunc
	if urgent && p.playCancel != nil && !p.playingUrgent {
		cancelToCall = p.playCancel
	}
	p.mu.Unlock()

	if cancelToCall != nil {
		cancelToCall()
	}

	select {
	case p.notifyCh <- struct{}{}:
	default:
	}
	return true
}

// Close cancels any in-flight playback and waits for the worker goroutine to terminate.
func (p *ALSAPlayer) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		<-p.doneCh
		return nil
	}
	p.closed = true
	p.pending = nil
	cancelPlay := p.playCancel
	p.mu.Unlock()

	if cancelPlay != nil {
		cancelPlay()
	}
	p.baseCancel()
	<-p.doneCh
	return nil
}

func (p *ALSAPlayer) worker() {
	defer close(p.doneCh)
	for {
		item, playCtx, playCancel := p.takeNext()
		if item == nil {
			select {
			case <-p.baseCtx.Done():
				return
			case <-p.notifyCh:
				continue
			}
		}
		p.play(playCtx, item)
		p.finishPlay(playCancel)
	}
}

func (p *ALSAPlayer) takeNext() (*alsaQueueItem, context.Context, context.CancelFunc) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.pending == nil {
		return nil, nil, nil
	}
	item := p.pending
	p.pending = nil
	playCtx, playCancel := context.WithCancel(p.baseCtx)
	p.playCancel = playCancel
	p.playingUrgent = item.urgent
	return item, playCtx, playCancel
}

func (p *ALSAPlayer) finishPlay(playCancel context.CancelFunc) {
	p.mu.Lock()
	p.playCancel = nil
	p.playingUrgent = false
	p.mu.Unlock()
	if playCancel != nil {
		playCancel()
	}
}

func (p *ALSAPlayer) play(playCtx context.Context, item *alsaQueueItem) {
	cmd := p.cmdFactory(playCtx, "aplay", "-q", "-D", p.device, "-")
	cmd.Stdin = bytes.NewReader(item.wav)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr

	err := cmd.Run()
	if err == nil {
		return
	}
	// Context cancellation indicates intentional preemption or player shutdown.
	if playCtx.Err() != nil {
		return
	}
	if errors.Is(err, exec.ErrNotFound) {
		p.aplayMissing.Store(true)
		p.missingOnce.Do(func() {
			log.Printf("audio/alsa: aplay binary not found; disabling board ALSA playback: %v", err)
		})
		return
	}
	errText := strings.TrimSpace(stderr.String())
	if isALSADeviceBusy(errText) {
		p.busyOnce.Do(func() {
			log.Printf("audio/alsa: device %q busy or unavailable; degrading gracefully: %s (%v)", p.device, errText, err)
		})
		return
	}
	p.errOnce.Do(func() {
		if errText != "" {
			log.Printf("audio/alsa: playback on device %q failed: %s (%v)", p.device, errText, err)
		} else {
			log.Printf("audio/alsa: playback on device %q failed: %v", p.device, err)
		}
	})
}

func isALSADeviceBusy(stderrText string) bool {
	lower := strings.ToLower(stderrText)
	return strings.Contains(lower, "device or resource busy") ||
		strings.Contains(lower, "audio open error") ||
		strings.Contains(lower, "ebusy")
}
