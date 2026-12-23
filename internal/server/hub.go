package server

import (
	"errors"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// DefaultHubBufferSize caps per-subscriber buffered frames to stay within the 45 MB RAM budget.
	DefaultHubBufferSize = 8
	// DefaultMaxHubSubscribers bounds concurrent streaming clients to protect edge RAM and CPU.
	DefaultMaxHubSubscribers = 32
	// DefaultStreamMaxHz is the default dashboard telemetry push rate.
	DefaultStreamMaxHz = 30
	// MaxStreamHz caps streaming telemetry frequency per client.
	MaxStreamHz = 60
)

// ErrTooManySubscribers indicates the TelemetryHub has reached its concurrent subscriber limit.
var ErrTooManySubscribers = errors.New("server: maximum telemetry subscribers reached")

type hubSubscriber struct {
	id                uint64
	sessionFilter     string
	minIntervalNS     int64
	lastFrameTSNS     int64
	lastWallSentNS    int64
	hasSent           bool
	lastSessionID     string
	lastSetIndex      int
	lastSetActive     bool
	lastCompletedReps int
	lastStopRec       bool
	ch                chan model.LiveTelemetry
}

// TelemetryHub fans out live VBT/ROM telemetry snapshots to concurrent gRPC and HTTP stream
// subscribers without ever blocking the upstream 120 FPS vision capture loop.
type TelemetryHub struct {
	mu             sync.RWMutex
	bufferSize     int
	maxSubscribers int
	nextID         uint64
	subs           map[uint64]*hubSubscriber
	latest         model.LiveTelemetry
	hasLatest      bool
	closed         bool
}

// NewTelemetryHub creates a TelemetryHub with a bounded per-subscriber queue.
func NewTelemetryHub(bufferSize int) *TelemetryHub {
	if bufferSize <= 0 {
		bufferSize = DefaultHubBufferSize
	}
	return &TelemetryHub{
		bufferSize:     bufferSize,
		maxSubscribers: DefaultMaxHubSubscribers,
		subs:           make(map[uint64]*hubSubscriber),
	}
}

// SetMaxSubscribers overrides the concurrent subscriber limit (values <= 0 restore the default).
func (h *TelemetryHub) SetMaxSubscribers(maxSubs int) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if maxSubs <= 0 {
		maxSubs = DefaultMaxHubSubscribers
	}
	h.maxSubscribers = maxSubs
}

// Publish stores tel as the latest snapshot and dispatches it non-blockingly to matching subscribers.
// State transitions (session, set active/index, completed reps, VL stop recommendation) bypass
// frame-rate throttling so dashboards never miss lifecycle changes.
func (h *TelemetryHub) Publish(tel model.LiveTelemetry) {
	snapshot := cloneLiveTelemetry(tel)
	nowWallNS := time.Now().UnixNano()

	h.mu.Lock()
	// Zero is reserved for standalone, unversioned publishers. Once a Manager
	// has published, only strictly newer snapshots may enter subscriber queues.
	if h.closed || (h.latest.Revision != 0 && snapshot.Revision <= h.latest.Revision) {
		h.mu.Unlock()
		return
	}
	h.latest = snapshot
	h.hasLatest = true

	for _, sub := range h.subs {
		if sub.sessionFilter != "" && snapshot.SessionID != "" && sub.sessionFilter != snapshot.SessionID {
			continue
		}

		stateChanged := !sub.hasSent ||
			snapshot.SessionID != sub.lastSessionID ||
			snapshot.SetIndex != sub.lastSetIndex ||
			snapshot.SetActive != sub.lastSetActive ||
			snapshot.CompletedReps != sub.lastCompletedReps ||
			snapshot.StopRecommended != sub.lastStopRec

		if !stateChanged && sub.minIntervalNS > 0 {
			// Use monotonic frame timestamps strictly within the same advancing clock domain;
			// fall back to wall clock whenever frame timestamps are zero, equal, or non-monotonic.
			var elapsed int64
			if snapshot.TimestampNS > 0 && sub.lastFrameTSNS > 0 && snapshot.TimestampNS > sub.lastFrameTSNS {
				elapsed = snapshot.TimestampNS - sub.lastFrameTSNS
			} else {
				elapsed = nowWallNS - sub.lastWallSentNS
			}
			if elapsed >= 0 && elapsed < sub.minIntervalNS {
				continue
			}
		}

		deliverCopy := cloneLiveTelemetry(snapshot)
		select {
		case sub.ch <- deliverCopy:
		default:
			// Drop oldest queued frame so the subscriber always receives the freshest telemetry.
			select {
			case <-sub.ch:
			default:
			}
			select {
			case sub.ch <- deliverCopy:
			default:
			}
		}
		recordSubscriberDelivery(sub, snapshot, nowWallNS)
	}
	h.mu.Unlock()
}

// TrySubscribe registers a live telemetry stream consumer filtered by optional sessionID and capped
// at maxHz, returning ErrTooManySubscribers if the subscriber cap has been reached.
func (h *TelemetryHub) TrySubscribe(sessionID string, maxHz int) (<-chan model.LiveTelemetry, func(), error) {
	if maxHz <= 0 {
		maxHz = DefaultStreamMaxHz
	}
	if maxHz > MaxStreamHz {
		maxHz = MaxStreamHz
	}
	minIntervalNS := int64(time.Second) / int64(maxHz)

	h.mu.Lock()
	if h.closed {
		h.mu.Unlock()
		ch := make(chan model.LiveTelemetry)
		close(ch)
		return ch, func() {}, nil
	}
	if h.maxSubscribers > 0 && len(h.subs) >= h.maxSubscribers {
		h.mu.Unlock()
		return nil, nil, ErrTooManySubscribers
	}
	h.nextID++
	id := h.nextID
	sub := &hubSubscriber{
		id:            id,
		sessionFilter: sessionID,
		minIntervalNS: minIntervalNS,
		ch:            make(chan model.LiveTelemetry, h.bufferSize),
	}
	if h.hasLatest && (sessionID == "" || h.latest.SessionID == "" || h.latest.SessionID == sessionID) {
		sub.ch <- cloneLiveTelemetry(h.latest)
		recordSubscriberDelivery(sub, h.latest, time.Now().UnixNano())
	}
	h.subs[id] = sub
	h.mu.Unlock()

	var once sync.Once
	unsubscribe := func() {
		once.Do(func() {
			h.mu.Lock()
			if s, ok := h.subs[id]; ok {
				delete(h.subs, id)
				close(s.ch)
			}
			h.mu.Unlock()
		})
	}
	return sub.ch, unsubscribe, nil
}

// Subscribe registers a live telemetry stream consumer, returning an already-closed channel if the hub is full or closed.
func (h *TelemetryHub) Subscribe(sessionID string, maxHz int) (<-chan model.LiveTelemetry, func()) {
	ch, unsub, err := h.TrySubscribe(sessionID, maxHz)
	if err != nil {
		closedCh := make(chan model.LiveTelemetry)
		close(closedCh)
		return closedCh, func() {}
	}
	return ch, unsub
}

// Latest returns the most recently published LiveTelemetry snapshot.
func (h *TelemetryHub) Latest() (model.LiveTelemetry, bool) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if !h.hasLatest {
		return model.LiveTelemetry{}, false
	}
	return cloneLiveTelemetry(h.latest), true
}

// SubscriberCount returns the current number of active telemetry subscribers.
func (h *TelemetryHub) SubscriberCount() int {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return len(h.subs)
}

// Close terminates all active telemetry subscribers so streaming HTTP/gRPC handlers exit immediately on shutdown.
func (h *TelemetryHub) Close() {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return
	}
	h.closed = true
	for id, sub := range h.subs {
		delete(h.subs, id)
		close(sub.ch)
	}
}

func recordSubscriberDelivery(sub *hubSubscriber, snap model.LiveTelemetry, wallNS int64) {
	sub.lastFrameTSNS = snap.TimestampNS
	sub.lastWallSentNS = wallNS
	sub.hasSent = true
	sub.lastSessionID = snap.SessionID
	sub.lastSetIndex = snap.SetIndex
	sub.lastSetActive = snap.SetActive
	sub.lastCompletedReps = snap.CompletedReps
	sub.lastStopRec = snap.StopRecommended
}

func cloneLiveTelemetry(t model.LiveTelemetry) model.LiveTelemetry {
	if t.LatestROM != nil {
		cp := *t.LatestROM
		t.LatestROM = &cp
	}
	return t
}
