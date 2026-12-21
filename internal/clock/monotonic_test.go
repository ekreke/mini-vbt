package clock

import (
	"sync"
	"testing"
	"time"
)

func TestMonotonicClock_NonDecreasingAndSince(t *testing.T) {
	clk := NewMonotonicClock()
	t1 := clk.NowNS()
	clk.Sleep(2 * time.Millisecond)
	t2 := clk.NowNS()

	if t2 <= t1 {
		t.Fatalf("expected t2 > t1, got t1=%d t2=%d", t1, t2)
	}
	elapsed := clk.SinceNS(t1)
	if elapsed < int64(2*time.Millisecond) {
		t.Fatalf("expected elapsed >= 2ms, got %dns", elapsed)
	}
}

func TestFakeClock_DeterministicAndConcurrent(t *testing.T) {
	fc := NewFakeClock(1_000)
	if got := fc.NowNS(); got != 1_000 {
		t.Fatalf("expected initial now=1000, got %d", got)
	}

	fc.Sleep(10 * time.Millisecond)
	fc.Advance(5 * time.Millisecond)
	fc.Sleep(0) // Non-positive sleep should be ignored.

	want := int64(1_000) + int64(15*time.Millisecond)
	if got := fc.NowNS(); got != want {
		t.Fatalf("expected now=%d, got %d", want, got)
	}
	if got := fc.SinceNS(1_000); got != int64(15*time.Millisecond) {
		t.Fatalf("expected since=15ms, got %dns", got)
	}

	hist := fc.SleepHistory()
	if len(hist) != 1 || hist[0] != 10*time.Millisecond {
		t.Fatalf("unexpected sleep history: %v", hist)
	}

	// Verify concurrent safety under -race.
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				fc.Advance(time.Microsecond)
				_ = fc.NowNS()
				_ = fc.SinceNS(0)
			}
		}()
	}
	wg.Wait()
}
