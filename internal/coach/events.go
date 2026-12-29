package coach

import (
	"fmt"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultEventSubscriberBuffer is the bounded channel capacity per subscriber.
	DefaultEventSubscriberBuffer = 16
	// DefaultRecentEventCapacity is the bounded ring buffer capacity kept for late-joining clients.
	DefaultRecentEventCapacity = 24
)

type eventSubscriber struct {
	id uint64
	ch chan CoachEvent
}

// EventBus provides non-blocking thread-safe fan-out pub/sub for CoachEvent messages,
// retains a bounded ring of recent events for late-joining clients, and supports an optional fast toast sink.
type EventBus struct {
	mu        sync.Mutex
	subBuf    int
	recentCap int
	seq       uint64
	nextSubID uint64
	subs      map[uint64]*eventSubscriber
	recent    []CoachEvent
	recentIdx int
	recentLen int
	toastSink func(CoachEvent)
	closed    bool
}

// NewEventBus constructs an EventBus with default subscriber buffer (16) and recent ring capacity (24).
func NewEventBus() *EventBus {
	return NewEventBusWithConfig(DefaultRecentEventCapacity, DefaultEventSubscriberBuffer)
}

// NewEventBusWithConfig constructs an EventBus with explicit ring and subscriber buffer capacities.
func NewEventBusWithConfig(recentCap, subBuf int) *EventBus {
	if recentCap <= 0 {
		recentCap = DefaultRecentEventCapacity
	}
	if subBuf <= 0 {
		subBuf = DefaultEventSubscriberBuffer
	}
	return &EventBus{
		subBuf:    subBuf,
		recentCap: recentCap,
		subs:      make(map[uint64]*eventSubscriber),
		recent:    make([]CoachEvent, recentCap),
	}
}

// SetToastSink registers (or clears when nil) a fast callback invoked outside the bus lock
// whenever a published event carries a non-empty Toast message.
func (b *EventBus) SetToastSink(fn func(CoachEvent)) {
	b.mu.Lock()
	b.toastSink = fn
	b.mu.Unlock()
}

// Subscribe registers a new subscriber and returns its bounded receive-only channel along with
// an idempotent unsubscribe function that detaches the subscriber and closes the channel.
func (b *EventBus) Subscribe() (<-chan CoachEvent, func()) {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		ch := make(chan CoachEvent)
		close(ch)
		return ch, func() {}
	}
	b.nextSubID++
	id := b.nextSubID
	sub := &eventSubscriber{
		id: id,
		ch: make(chan CoachEvent, b.subBuf),
	}
	b.subs[id] = sub
	b.mu.Unlock()

	var once sync.Once
	unsubscribe := func() {
		once.Do(func() {
			b.mu.Lock()
			if existing, ok := b.subs[id]; ok {
				delete(b.subs, id)
				close(existing.ch)
			}
			b.mu.Unlock()
		})
	}
	return sub.ch, unsubscribe
}

// Close terminates all active subscriber channels so SSE and bridge listeners unblock immediately on shutdown.
func (b *EventBus) Close() {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return
	}
	b.closed = true
	for id, sub := range b.subs {
		delete(b.subs, id)
		close(sub.ch)
	}
	b.mu.Unlock()
}

// Publish records ev in the recent ring and fans it out to all subscribers without ever blocking.
// When a subscriber channel is full, the oldest queued event is dropped in favor of the latest event.
func (b *EventBus) Publish(ev CoachEvent) CoachEvent {
	now := time.Now().UTC()
	if ev.TimestampNS <= 0 && ev.TimestampUnixSec <= 0 {
		ev.TimestampNS = now.UnixNano()
		ev.TimestampUnixSec = now.Unix()
	} else if ev.TimestampNS > 0 && ev.TimestampUnixSec <= 0 {
		ev.TimestampUnixSec = ev.TimestampNS / int64(time.Second)
	} else if ev.TimestampUnixSec > 0 && ev.TimestampNS <= 0 {
		ev.TimestampNS = ev.TimestampUnixSec * int64(time.Second)
	}

	b.mu.Lock()
	b.seq++
	if ev.ID == "" {
		ev.ID = fmt.Sprintf("evt-%d", b.seq)
	}

	stored := cloneCoachEvent(ev)
	b.recent[b.recentIdx] = stored
	b.recentIdx = (b.recentIdx + 1) % b.recentCap
	if b.recentLen < b.recentCap {
		b.recentLen++
	}

	for _, sub := range b.subs {
		msg := cloneCoachEvent(stored)
		select {
		case sub.ch <- msg:
		default:
			// Drop oldest unread event so slow subscribers never stall vision or session goroutines.
			select {
			case <-sub.ch:
			default:
			}
			select {
			case sub.ch <- msg:
			default:
			}
		}
	}

	sink := b.toastSink
	b.mu.Unlock()

	if sink != nil && strings.TrimSpace(stored.Toast) != "" {
		sink(cloneCoachEvent(stored))
	}

	return cloneCoachEvent(stored)
}

// Recent returns up to limit most recent events in chronological order (oldest to newest).
// Passing limit <= 0 returns all retained recent events.
func (b *EventBus) Recent(limit int) []CoachEvent {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.recentLen == 0 {
		return nil
	}

	n := b.recentLen
	if limit > 0 && limit < n {
		n = limit
	}

	out := make([]CoachEvent, n)
	start := (b.recentIdx - n + b.recentCap) % b.recentCap
	for i := 0; i < n; i++ {
		out[i] = cloneCoachEvent(b.recent[(start+i)%b.recentCap])
	}
	return out
}

func cloneCoachEvent(ev CoachEvent) CoachEvent {
	out := ev
	if ev.KeyframeIDs != nil {
		out.KeyframeIDs = make([]string, len(ev.KeyframeIDs))
		copy(out.KeyframeIDs, ev.KeyframeIDs)
	}
	if ev.Prescription != nil {
		p := *ev.Prescription
		out.Prescription = &p
	}
	if ev.ExecutedTools != nil {
		out.ExecutedTools = make([]ToolExecutionTrace, len(ev.ExecutedTools))
		copy(out.ExecutedTools, ev.ExecutedTools)
	}
	if ev.Meta != nil {
		out.Meta = make(map[string]any, len(ev.Meta))
		for k, v := range ev.Meta {
			out.Meta[k] = v
		}
	}
	return out
}
