package clock

import (
	"sync"
	"time"
)

// Clock provides monotonic nanosecond timestamps and sleep control.
type Clock interface {
	// NowNS returns monotonic nanoseconds elapsed since the clock origin.
	NowNS() int64
	// SinceNS returns elapsed nanoseconds since startNS.
	SinceNS(startNS int64) int64
	// Sleep blocks for duration d (or advances virtual time in test doubles).
	Sleep(d time.Duration)
}

// MonotonicClock implements Clock using Go's monotonic clock via time.Since.
// Because time.Since reads the OS monotonic clock (CLOCK_MONOTONIC on Linux
// and mach_absolute_time on macOS), timestamps never jump backward on NTP updates.
type MonotonicClock struct {
	origin time.Time
}

// NewMonotonicClock creates a MonotonicClock anchored at the current instant.
func NewMonotonicClock() *MonotonicClock {
	return &MonotonicClock{
		origin: time.Now(),
	}
}

// NowNS returns monotonic nanoseconds elapsed since the clock was created.
func (c *MonotonicClock) NowNS() int64 {
	return time.Since(c.origin).Nanoseconds()
}

// SinceNS returns monotonic nanoseconds elapsed since startNS.
func (c *MonotonicClock) SinceNS(startNS int64) int64 {
	return c.NowNS() - startNS
}

// Sleep pauses the current goroutine for at least duration d.
func (c *MonotonicClock) Sleep(d time.Duration) {
	if d <= 0 {
		return
	}
	time.Sleep(d)
}

// FakeClock is a concurrency-safe deterministic Clock for unit tests and offline replay pacing tests.
type FakeClock struct {
	mu           sync.Mutex
	nowNS        int64
	sleepHistory []time.Duration
}

// NewFakeClock creates a FakeClock initialized at startNS.
func NewFakeClock(startNS int64) *FakeClock {
	return &FakeClock{
		nowNS: startNS,
	}
}

// NowNS returns the current virtual timestamp in nanoseconds.
func (f *FakeClock) NowNS() int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.nowNS
}

// SinceNS returns virtual nanoseconds elapsed since startNS.
func (f *FakeClock) SinceNS(startNS int64) int64 {
	return f.NowNS() - startNS
}

// Sleep advances virtual time by d without blocking the OS thread.
func (f *FakeClock) Sleep(d time.Duration) {
	if d <= 0 {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.nowNS += d.Nanoseconds()
	f.sleepHistory = append(f.sleepHistory, d)
}

// Advance moves virtual time forward by d.
func (f *FakeClock) Advance(d time.Duration) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.nowNS += d.Nanoseconds()
}

// SetNS sets virtual time directly to ns.
func (f *FakeClock) SetNS(ns int64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.nowNS = ns
}

// SleepHistory returns a copy of all durations passed to Sleep.
func (f *FakeClock) SleepHistory() []time.Duration {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]time.Duration, len(f.sleepHistory))
	copy(out, f.sleepHistory)
	return out
}
