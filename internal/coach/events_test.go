package coach

import (
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestEventBus_FanOutAndToastSink(t *testing.T) {
	bus := NewEventBus()

	var toastCount atomic.Int32
	var lastToastMu sync.Mutex
	var lastToast string
	bus.SetToastSink(func(ev CoachEvent) {
		toastCount.Add(1)
		lastToastMu.Lock()
		lastToast = ev.Toast
		lastToastMu.Unlock()
		// Verify toast sink executes outside bus lock by calling Recent().
		_ = bus.Recent(5)
	})

	ch1, unsub1 := bus.Subscribe()
	defer unsub1()
	ch2, unsub2 := bus.Subscribe()
	defer unsub2()

	pub1 := bus.Publish(CoachEvent{
		Kind:      EventRepCompleted,
		SessionID: "sess-1",
		SetIndex:  1,
		RepIndex:  1,
		Text:      "Rep 1 0.72 m/s",
		Toast:     "R1 0.72m/s",
		Meta:      map[string]any{"vel": 0.72},
	})
	if pub1.ID == "" || pub1.TimestampNS <= 0 || pub1.TimestampUnixSec <= 0 {
		t.Fatalf("expected auto-assigned ID and timestamps, got %+v", pub1)
	}

	// Event without toast should still fan out but not trigger toastSink.
	pub2 := bus.Publish(CoachEvent{
		Kind:      EventRealtimeState,
		SessionID: "sess-1",
		Text:      "connected",
	})

	for idx, ch := range []<-chan CoachEvent{ch1, ch2} {
		select {
		case got := <-ch:
			if got.ID != pub1.ID || got.Toast != "R1 0.72m/s" {
				t.Fatalf("sub %d first event = %+v, want %+v", idx, got, pub1)
			}
			// Mutating subscriber's Meta map must not race with other subscribers or recent ring.
			got.Meta["vel"] = 999.0
		case <-time.After(time.Second):
			t.Fatalf("sub %d timed out waiting for pub1", idx)
		}

		select {
		case got := <-ch:
			if got.ID != pub2.ID || got.Kind != EventRealtimeState {
				t.Fatalf("sub %d second event = %+v, want %+v", idx, got, pub2)
			}
		case <-time.After(time.Second):
			t.Fatalf("sub %d timed out waiting for pub2", idx)
		}
	}

	if got := toastCount.Load(); got != 1 {
		t.Fatalf("toastCount = %d, want 1", got)
	}
	lastToastMu.Lock()
	if lastToast != "R1 0.72m/s" {
		t.Fatalf("lastToast = %q, want %q", lastToast, "R1 0.72m/s")
	}
	lastToastMu.Unlock()

	// Unsubscribe must be idempotent and close the subscriber channel.
	unsub1()
	unsub1()
	if _, ok := <-ch1; ok {
		t.Fatal("expected ch1 to be closed after unsubscribe")
	}
}

func TestEventBus_SlowSubscriberNonBlockingDropOldest(t *testing.T) {
	bus := NewEventBus()
	slowCh, unsub := bus.Subscribe()
	defer unsub()

	const total = 40
	start := time.Now()
	for i := 1; i <= total; i++ {
		bus.Publish(CoachEvent{
			Kind:     EventRepCompleted,
			RepIndex: i,
			Text:     fmt.Sprintf("rep-%d", i),
		})
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("Publish blocked on slow subscriber: took %v", elapsed)
	}

	// Drain channel: should contain exactly the newest 16 events (25..40).
	drained := make([]CoachEvent, 0, DefaultEventSubscriberBuffer)
	for {
		select {
		case ev := <-slowCh:
			drained = append(drained, ev)
		default:
			goto done
		}
	}
done:
	if len(drained) != DefaultEventSubscriberBuffer {
		t.Fatalf("drained %d events, want %d", len(drained), DefaultEventSubscriberBuffer)
	}
	firstExpected := total - DefaultEventSubscriberBuffer + 1
	for i, ev := range drained {
		wantRep := firstExpected + i
		if ev.RepIndex != wantRep {
			t.Fatalf("drained[%d].RepIndex = %d, want %d", i, ev.RepIndex, wantRep)
		}
	}
}

func TestEventBus_RecentRing(t *testing.T) {
	bus := NewEventBus()
	if got := bus.Recent(10); len(got) != 0 {
		t.Fatalf("expected empty recent slice initially, got %d", len(got))
	}

	const total = 30
	for i := 1; i <= total; i++ {
		bus.Publish(CoachEvent{
			Kind:     EventRepCompleted,
			RepIndex: i,
		})
	}

	all := bus.Recent(0)
	if len(all) != DefaultRecentEventCapacity {
		t.Fatalf("len(Recent(0)) = %d, want %d", len(all), DefaultRecentEventCapacity)
	}
	// Ring should hold reps 7..30 in chronological order.
	firstExpected := total - DefaultRecentEventCapacity + 1
	for i, ev := range all {
		if ev.RepIndex != firstExpected+i {
			t.Fatalf("all[%d].RepIndex = %d, want %d", i, ev.RepIndex, firstExpected+i)
		}
	}

	last5 := bus.Recent(5)
	if len(last5) != 5 {
		t.Fatalf("len(Recent(5)) = %d, want 5", len(last5))
	}
	for i, ev := range last5 {
		if ev.RepIndex != 26+i {
			t.Fatalf("last5[%d].RepIndex = %d, want %d", i, ev.RepIndex, 26+i)
		}
	}
}

func TestEventBus_ConcurrentPublishSubscribeUnsubscribe(t *testing.T) {
	bus := NewEventBus()
	bus.SetToastSink(func(ev CoachEvent) {
		_ = ev.Toast
	})

	var wg sync.WaitGroup
	// Concurrent publishers.
	for p := 0; p < 4; p++ {
		wg.Add(1)
		go func(pid int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				bus.Publish(CoachEvent{
					Kind:     EventRepCompleted,
					SetIndex: pid,
					RepIndex: i,
					Toast:    "ok",
					Meta:     map[string]any{"p": pid, "i": i},
				})
			}
		}(p)
	}

	// Concurrent subscribers that subscribe, drain briefly, and unsubscribe.
	for s := 0; s < 4; s++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for round := 0; round < 10; round++ {
				ch, unsub := bus.Subscribe()
				for k := 0; k < 5; k++ {
					select {
					case <-ch:
					default:
					}
				}
				_ = bus.Recent(8)
				unsub()
			}
		}()
	}

	wg.Wait()
	if got := len(bus.Recent(0)); got != DefaultRecentEventCapacity {
		t.Fatalf("len(Recent(0)) = %d, want %d", got, DefaultRecentEventCapacity)
	}
}
