package audio

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
)

type recordingPlayer struct {
	mu      sync.Mutex
	calls   []recordedEnqueue
	closed  int
	enqueue func(wav []byte, urgent bool) bool
}

type recordedEnqueue struct {
	wav    []byte
	urgent bool
}

func (p *recordingPlayer) Enqueue(wav []byte, urgent bool) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	cp := make([]byte, len(wav))
	copy(cp, wav)
	p.calls = append(p.calls, recordedEnqueue{wav: cp, urgent: urgent})
	if p.enqueue != nil {
		return p.enqueue(cp, urgent)
	}
	return true
}

func (p *recordingPlayer) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closed++
	return nil
}

func makeSizedWAV(totalSize int) []byte {
	base := llm.MinimalSilenceWAV()
	if totalSize <= len(base) {
		return base
	}
	out := make([]byte, totalSize)
	copy(out, base)
	return out
}

func TestAudioStoreCountAndByteEviction(t *testing.T) {
	t.Run("count eviction", func(t *testing.T) {
		store := NewAudioStore(3, 1024*1024)
		wav := llm.MinimalSilenceWAV()

		for i := 1; i <= 4; i++ {
			id := fmt.Sprintf("id-%d", i)
			key := fmt.Sprintf("key-%d", i)
			if !store.PutWithCacheKey(id, key, wav) {
				t.Fatalf("expected PutWithCacheKey(%s) to succeed", id)
			}
		}

		if got := store.Len(); got != 3 {
			t.Fatalf("Len() = %d, want 3", got)
		}
		if _, ok := store.Get("id-1"); ok {
			t.Fatal("expected oldest entry id-1 to be evicted")
		}
		if _, _, ok := store.GetByCacheKey("key-1"); ok {
			t.Fatal("expected oldest cache key key-1 to be evicted")
		}
		for i := 2; i <= 4; i++ {
			id := fmt.Sprintf("id-%d", i)
			gotWAV, ok := store.Get(id)
			if !ok || !bytes.Equal(gotWAV, wav) {
				t.Fatalf("expected %s to remain stored", id)
			}
		}
	})

	t.Run("byte cap eviction and oversize rejection", func(t *testing.T) {
		store := NewAudioStore(16, 250)
		clipA := makeSizedWAV(100)
		clipB := makeSizedWAV(100)
		clipC := makeSizedWAV(100)

		store.Put("a", clipA)
		store.Put("b", clipB)
		if store.TotalBytes() != 200 {
			t.Fatalf("TotalBytes() = %d, want 200", store.TotalBytes())
		}

		// Adding 100 bytes exceeds 250-byte cap, so "a" must be evicted.
		store.Put("c", clipC)
		if store.TotalBytes() != 200 {
			t.Fatalf("TotalBytes() = %d, want 200 after eviction", store.TotalBytes())
		}
		if _, ok := store.Get("a"); ok {
			t.Fatal("expected clip a to be evicted by byte limit")
		}
		if _, ok := store.Get("b"); !ok {
			t.Fatal("expected clip b to remain")
		}
		if _, ok := store.Get("c"); !ok {
			t.Fatal("expected clip c to be stored")
		}

		// Oversized blob (> maxBytes) must be rejected without evicting valid entries.
		oversized := makeSizedWAV(300)
		store.Put("too-big", oversized)
		if _, ok := store.Get("too-big"); ok {
			t.Fatal("expected oversized clip to be rejected")
		}
		if store.Len() != 2 || store.TotalBytes() != 200 {
			t.Fatalf("store modified on oversized put: len=%d bytes=%d", store.Len(), store.TotalBytes())
		}
	})

	t.Run("default limits hold up to 16 items and 4MiB", func(t *testing.T) {
		store := NewAudioStore(0, 0)
		wav := makeSizedWAV(1024)
		for i := 0; i < 20; i++ {
			store.Put(fmt.Sprintf("item-%d", i), wav)
		}
		if store.Len() != DefaultStoreMaxItems {
			t.Fatalf("Len() = %d, want %d", store.Len(), DefaultStoreMaxItems)
		}
		if store.TotalBytes() != DefaultStoreMaxItems*1024 {
			t.Fatalf("TotalBytes() = %d, want %d", store.TotalBytes(), DefaultStoreMaxItems*1024)
		}
	})
}

func TestFormatStyledInput(t *testing.T) {
	cases := []struct {
		name     string
		styleTag string
		text     string
		want     string
	}{
		{
			name:     "standard style tag",
			styleTag: "干脆、有力量感",
			text:     "第3次",
			want:     "(干脆、有力量感)第3次",
		},
		{
			name:     "empty style tag",
			styleTag: "",
			text:     "速度0.62米每秒",
			want:     "速度0.62米每秒",
		},
		{
			name:     "already parenthesized style tag",
			styleTag: "(急促、果断)",
			text:     "速度衰减超限，停止本组",
			want:     "(急促、果断)速度衰减超限，停止本组",
		},
		{
			name:     "trimmed whitespace",
			styleTag: "  沉稳鼓励  ",
			text:     "  稳住核心  ",
			want:     "(沉稳鼓励)稳住核心",
		},
		{
			name:     "empty text",
			styleTag: "干脆",
			text:     "   ",
			want:     "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := formatStyledInput(tc.styleTag, tc.text); got != tc.want {
				t.Fatalf("formatStyledInput(%q, %q) = %q, want %q", tc.styleTag, tc.text, got, tc.want)
			}
		})
	}
}

func TestDispatcherStyleTagAndPhraseCacheHit(t *testing.T) {
	mockLLM := llm.NewMockClient()
	var ttsCalls atomic.Int32
	var gotInput string
	var gotVoice string
	var gotFormat string

	mockLLM.SpeechFn = func(ctx context.Context, req llm.SpeechRequest) (llm.SpeechResponse, error) {
		ttsCalls.Add(1)
		gotInput = req.Input
		gotVoice = req.Voice
		gotFormat = req.ResponseFormat
		return llm.SpeechResponse{
			AudioWAV: llm.MinimalSilenceWAV(),
			Format:   "wav",
			Model:    "VoxCPM2",
		}, nil
	}

	player := &recordingPlayer{}
	cfg := model.AudioConfig{
		Mode:        model.AudioModeBoth,
		UseCloudTTS: true,
	}
	d := NewDispatcher(cfg, mockLLM, player)
	defer d.Close()

	req := CueRequest{
		Text:     "第3次，0.65米每秒",
		StyleTag: "干脆、有力量感",
		Priority: PriorityNormal,
		CacheKey: "rep-3-065",
		Voice:    "coach_zh",
	}

	first := d.Speak(context.Background(), req)
	if !first.HasWAV || first.Cached || !first.BoardQueued || first.AudioID == "" || first.Error != "" {
		t.Fatalf("unexpected first Speak result: %+v", first)
	}
	if gotInput != "(干脆、有力量感)第3次，0.65米每秒" {
		t.Fatalf("SpeechRequest.Input = %q, want styled VoxCPM2 input", gotInput)
	}
	if gotVoice != "coach_zh" || gotFormat != "wav" {
		t.Fatalf("SpeechRequest voice=%q format=%q, want coach_zh / wav", gotVoice, gotFormat)
	}

	wav, ok := d.GetWAV(first.AudioID)
	if !ok || llm.ValidateWAVHeader(wav) != nil {
		t.Fatalf("GetWAV(%q) failed or invalid WAV", first.AudioID)
	}

	// Second call with the same cache key must reuse cached WAV without invoking TTS again.
	second := d.Speak(context.Background(), req)
	if !second.HasWAV || !second.Cached || !second.BoardQueued {
		t.Fatalf("unexpected second Speak result: %+v", second)
	}
	if second.AudioID != first.AudioID {
		t.Fatalf("second.AudioID = %q, want %q", second.AudioID, first.AudioID)
	}
	if gotCalls := ttsCalls.Load(); gotCalls != 1 {
		t.Fatalf("TTS called %d times, want 1", gotCalls)
	}

	// Normalized text hash cache hit when CacheKey is omitted.
	noKeyReq := CueRequest{
		Text:     "  速度衰减超过20%  请停止 ",
		StyleTag: "急促",
		Priority: PriorityUrgent,
	}
	r1 := d.Speak(context.Background(), noKeyReq)
	r2 := d.Speak(context.Background(), CueRequest{
		Text:     "速度衰减超过20% 请停止",
		StyleTag: "急促",
		Priority: PriorityUrgent,
	})
	if r1.Cached || !r2.Cached || r1.AudioID != r2.AudioID {
		t.Fatalf("expected normalized text cache hit: r1=%+v r2=%+v", r1, r2)
	}
	if gotCalls := ttsCalls.Load(); gotCalls != 2 {
		t.Fatalf("TTS called %d times, want 2", gotCalls)
	}
}

func TestDispatcherGracefulFallbackOnTTSFailure(t *testing.T) {
	t.Run("provider error", func(t *testing.T) {
		mockLLM := llm.NewMockClient()
		mockLLM.SpeechFn = func(ctx context.Context, req llm.SpeechRequest) (llm.SpeechResponse, error) {
			return llm.SpeechResponse{}, errors.New("upstream 503 unavailable")
		}
		player := &recordingPlayer{}
		d := NewDispatcher(model.AudioConfig{
			Mode:        model.AudioModeBoth,
			UseCloudTTS: true,
		}, mockLLM, player)
		defer d.Close()

		res := d.Speak(context.Background(), CueRequest{Text: "保持爆发速度"})
		if res.HasWAV || res.BoardQueued || res.AudioID != "" {
			t.Fatalf("expected degraded result without WAV, got %+v", res)
		}
		if res.Text != "保持爆发速度" {
			t.Fatalf("res.Text = %q, want original phrase for Web Speech fallback", res.Text)
		}
		if !strings.Contains(res.Error, "503") {
			t.Fatalf("res.Error = %q, want upstream error detail", res.Error)
		}
	})

	t.Run("invalid wav header", func(t *testing.T) {
		mockLLM := llm.NewMockClient()
		mockLLM.SpeechFn = func(ctx context.Context, req llm.SpeechRequest) (llm.SpeechResponse, error) {
			return llm.SpeechResponse{AudioWAV: []byte("not-a-wav")}, nil
		}
		d := NewDispatcher(model.AudioConfig{
			Mode:        model.AudioModeWeb,
			UseCloudTTS: true,
		}, mockLLM, nil)
		defer d.Close()

		res := d.Speak(context.Background(), CueRequest{Text: "继续下一组"})
		if res.HasWAV || res.AudioID != "" || res.Error == "" {
			t.Fatalf("expected invalid WAV to degrade gracefully, got %+v", res)
		}
		if res.Text != "继续下一组" {
			t.Fatalf("res.Text = %q, want fallback text", res.Text)
		}
	})

	t.Run("cloud tts disabled", func(t *testing.T) {
		mockLLM := llm.NewMockClient()
		var called atomic.Int32
		mockLLM.SpeechFn = func(ctx context.Context, req llm.SpeechRequest) (llm.SpeechResponse, error) {
			called.Add(1)
			return llm.SpeechResponse{AudioWAV: llm.MinimalSilenceWAV()}, nil
		}
		d := NewDispatcher(model.AudioConfig{
			Mode:        model.AudioModeWeb,
			UseCloudTTS: false,
		}, mockLLM, nil)
		defer d.Close()

		res := d.Speak(context.Background(), CueRequest{Text: "本地语音播报"})
		if res.HasWAV || res.Error != "" || res.Text != "本地语音播报" {
			t.Fatalf("unexpected result when cloud TTS disabled: %+v", res)
		}
		if called.Load() != 0 {
			t.Fatal("expected TTS not to be called when UseCloudTTS is false")
		}
	})
}

func TestDispatcherAudioModeOffNoOp(t *testing.T) {
	mockLLM := llm.NewMockClient()
	var called atomic.Int32
	mockLLM.SpeechFn = func(ctx context.Context, req llm.SpeechRequest) (llm.SpeechResponse, error) {
		called.Add(1)
		return llm.SpeechResponse{AudioWAV: llm.MinimalSilenceWAV()}, nil
	}
	player := &recordingPlayer{}
	d := NewDispatcher(model.AudioConfig{
		Mode:        model.AudioModeOff,
		UseCloudTTS: true,
	}, mockLLM, player)

	res := d.Speak(context.Background(), CueRequest{Text: "静音模式"})
	if res.HasWAV || res.BoardQueued || res.AudioID != "" || res.Error != "" {
		t.Fatalf("AudioModeOff should be a no-op, got %+v", res)
	}
	if called.Load() != 0 {
		t.Fatalf("expected 0 TTS calls in AudioModeOff, got %d", called.Load())
	}
	if err := d.Close(); err != nil {
		t.Fatalf("Close() returned error: %v", err)
	}
	if err := d.Close(); err != nil {
		t.Fatalf("second Close() returned error: %v", err)
	}
	if player.closed != 1 {
		t.Fatalf("player.Close() called %d times, want 1", player.closed)
	}
}

// TestALSAHelperProcess acts as a fake `aplay` binary when invoked via CommandFactory in tests.
func TestALSAHelperProcess(t *testing.T) {
	if os.Getenv("GO_WANT_ALSA_HELPER") != "1" {
		return
	}
	mode := os.Getenv("ALSA_HELPER_MODE")
	data, err := io.ReadAll(os.Stdin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "stdin read error: %v\n", err)
		os.Exit(2)
	}

	switch mode {
	case "block":
		// Block long enough to prove context cancellation preempts normal playback.
		time.Sleep(10 * time.Second)
		os.Exit(0)
	case "busy":
		fmt.Fprintln(os.Stderr, "aplay: main:831: audio open error: Device or resource busy")
		os.Exit(1)
	case "ok":
		if err := llm.ValidateWAVHeader(data); err != nil {
			fmt.Fprintf(os.Stderr, "invalid wav on stdin: %v\n", err)
			os.Exit(3)
		}
		os.Exit(0)
	default:
		os.Exit(0)
	}
}

func TestALSAPlayerUrgentPreemptionAndClose(t *testing.T) {
	startedNormal := make(chan struct{}, 1)
	normalCtxDone := make(chan error, 1)
	startedUrgent := make(chan struct{}, 1)
	finishedUrgent := make(chan struct{}, 1)
	var cmdIndex atomic.Int32
	var mu sync.Mutex
	var capturedArgs [][]string

	factory := func(ctx context.Context, name string, args ...string) *exec.Cmd {
		idx := cmdIndex.Add(1)
		mu.Lock()
		copied := append([]string{name}, args...)
		capturedArgs = append(capturedArgs, copied)
		mu.Unlock()

		cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=TestALSAHelperProcess")
		env := append(os.Environ(), "GO_WANT_ALSA_HELPER=1")
		if idx == 1 {
			env = append(env, "ALSA_HELPER_MODE=block")
			select {
			case startedNormal <- struct{}{}:
			default:
			}
			go func() {
				<-ctx.Done()
				normalCtxDone <- ctx.Err()
			}()
		} else {
			env = append(env, "ALSA_HELPER_MODE=ok")
			select {
			case startedUrgent <- struct{}{}:
			default:
			}
			go func() {
				<-ctx.Done()
				select {
				case finishedUrgent <- struct{}{}:
				default:
				}
			}()
		}
		cmd.Env = env
		return cmd
	}

	player := NewALSAPlayerWithFactory("hw:0,0", factory)
	normalWAV := llm.MinimalSilenceWAV()
	urgentWAV := makeSizedWAV(96)

	start := time.Now()
	if !player.Enqueue(normalWAV, false) {
		t.Fatal("expected normal clip enqueue to succeed")
	}

	select {
	case <-startedNormal:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for normal playback to start")
	}

	// Give the blocking helper process a brief moment to launch before preempting.
	time.Sleep(50 * time.Millisecond)

	if !player.Enqueue(urgentWAV, true) {
		t.Fatal("expected urgent clip enqueue to succeed")
	}

	select {
	case err := <-normalCtxDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("normal playback ctx err = %v, want context.Canceled", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for normal playback context cancellation")
	}

	select {
	case <-startedUrgent:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for urgent clip to preempt normal playback")
	}

	select {
	case <-finishedUrgent:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for urgent clip to finish")
	}

	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("preemption took too long (%v); normal clip was not preempted promptly", elapsed)
	}

	mu.Lock()
	if len(capturedArgs) < 2 {
		mu.Unlock()
		t.Fatalf("expected at least 2 aplay invocations, got %d", len(capturedArgs))
	}
	wantArgs := []string{"aplay", "-q", "-D", "hw:0,0", "-"}
	if strings.Join(capturedArgs[0], " ") != strings.Join(wantArgs, " ") {
		got := capturedArgs[0]
		mu.Unlock()
		t.Fatalf("aplay args = %v, want %v", got, wantArgs)
	}
	mu.Unlock()

	if err := player.Close(); err != nil {
		t.Fatalf("Close() failed: %v", err)
	}
	// Enqueue after Close must cleanly return false.
	if player.Enqueue(normalWAV, false) {
		t.Fatal("expected Enqueue after Close to return false")
	}
}

func TestALSAPlayerMissingBinaryAndBusyDegradation(t *testing.T) {
	t.Run("missing binary degrades gracefully", func(t *testing.T) {
		done := make(chan struct{}, 1)
		factory := func(ctx context.Context, name string, args ...string) *exec.Cmd {
			defer func() {
				select {
				case done <- struct{}{}:
				default:
				}
			}()
			return exec.CommandContext(ctx, "definitely-nonexistent-aplay-binary-mini-vbt")
		}
		player := NewALSAPlayerWithFactory("default", factory)
		defer player.Close()

		if !player.Enqueue(llm.MinimalSilenceWAV(), false) {
			t.Fatal("initial enqueue should succeed before binary probe fails")
		}
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for missing-binary command attempt")
		}

		// Wait briefly for worker to record missing binary state.
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			if player.aplayMissing.Load() {
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		if !player.aplayMissing.Load() {
			t.Fatal("expected aplayMissing flag to be set after exec.ErrNotFound")
		}
		if player.Enqueue(llm.MinimalSilenceWAV(), false) {
			t.Fatal("expected subsequent enqueue to fast-fail after aplay missing")
		}
	})

	t.Run("device busy logs once and stays non-blocking", func(t *testing.T) {
		var attempts atomic.Int32
		done := make(chan struct{}, 4)
		factory := func(ctx context.Context, name string, args ...string) *exec.Cmd {
			attempts.Add(1)
			cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=TestALSAHelperProcess")
			cmd.Env = append(os.Environ(), "GO_WANT_ALSA_HELPER=1", "ALSA_HELPER_MODE=busy")
			go func() {
				<-ctx.Done()
				done <- struct{}{}
			}()
			return cmd
		}

		player := NewALSAPlayerWithFactory("default", factory)
		defer player.Close()

		if !player.Enqueue(llm.MinimalSilenceWAV(), false) {
			t.Fatal("expected first enqueue to succeed")
		}
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for busy command to finish")
		}

		// Subsequent clip should still be accepted because busy is transient.
		if !player.Enqueue(llm.MinimalSilenceWAV(), true) {
			t.Fatal("expected second enqueue to succeed after transient busy error")
		}
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for second busy command to finish")
		}

		if got := attempts.Load(); got != 2 {
			t.Fatalf("attempts = %d, want 2", got)
		}
	})
}

func TestDispatcherConcurrentSpeakAndClose(t *testing.T) {
	mockLLM := llm.NewMockClient()
	player := &recordingPlayer{}
	d := NewDispatcher(model.AudioConfig{
		Mode:        model.AudioModeBoth,
		UseCloudTTS: true,
	}, mockLLM, player)

	var wg sync.WaitGroup
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			res := d.Speak(context.Background(), CueRequest{
				Text:     fmt.Sprintf("第%d次", idx%4),
				StyleTag: "干脆",
				Priority: CuePriority(idx % 2),
			})
			if res.HasWAV && res.AudioID != "" {
				_, _ = d.GetWAV(res.AudioID)
			}
		}(i)
	}
	wg.Wait()

	if err := d.Close(); err != nil {
		t.Fatalf("Close() returned error: %v", err)
	}
}
