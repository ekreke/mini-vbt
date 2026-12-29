package audio

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// DefaultStoreMaxItems caps the number of retained synthesized WAV clips in AudioStore.
	DefaultStoreMaxItems = 16
	// DefaultStoreMaxBytes caps cumulative WAV payload memory in AudioStore to 4 MiB.
	DefaultStoreMaxBytes = 4 * 1024 * 1024
)

// CuePriority controls playback preemption behavior for coaching audio cues.
type CuePriority int

const (
	// PriorityNormal represents standard coaching cues such as rep velocity readouts.
	PriorityNormal CuePriority = iota
	// PriorityUrgent represents safety or velocity-loss stop alarms that preempt normal playback.
	PriorityUrgent
)

// String returns a human-readable representation of CuePriority.
func (p CuePriority) String() string {
	switch p {
	case PriorityUrgent:
		return "urgent"
	default:
		return "normal"
	}
}

// CueRequest describes a coaching phrase to synthesize and dispatch across configured audio channels.
type CueRequest struct {
	Text     string
	StyleTag string
	Priority CuePriority
	CacheKey string
	Voice    string
}

// CueResult reports the outcome of dispatching a coaching cue.
type CueResult struct {
	AudioID     string `json:"audio_id,omitempty"`
	Text        string `json:"text"`
	HasWAV      bool   `json:"has_wav"`
	Cached      bool   `json:"cached,omitempty"`
	BoardQueued bool   `json:"board_queued,omitempty"`
	Error       string `json:"error,omitempty"`
}

type storeEntry struct {
	id       string
	cacheKey string
	wav      []byte
}

// AudioStore is a thread-safe bounded FIFO ring store for synthesized WAV clips.
type AudioStore struct {
	mu         sync.RWMutex
	maxItems   int
	maxBytes   int
	totalBytes int
	order      []string
	byID       map[string]*storeEntry
	byCacheKey map[string]string
}

// NewAudioStore constructs a bounded AudioStore. Non-positive limits fall back to defaults.
func NewAudioStore(maxItems, maxBytes int) *AudioStore {
	if maxItems <= 0 {
		maxItems = DefaultStoreMaxItems
	}
	if maxBytes <= 0 {
		maxBytes = DefaultStoreMaxBytes
	}
	return &AudioStore{
		maxItems:   maxItems,
		maxBytes:   maxBytes,
		byID:       make(map[string]*storeEntry, maxItems),
		byCacheKey: make(map[string]string, maxItems),
	}
}

// Put stores a copy of wav under id, evicting oldest entries to satisfy item and byte bounds.
func (s *AudioStore) Put(id string, wav []byte) {
	s.putEntry(id, "", wav)
}

// PutWithCacheKey stores a copy of wav under id and indexes it by cacheKey for reuse.
func (s *AudioStore) PutWithCacheKey(id, cacheKey string, wav []byte) bool {
	return s.putEntry(id, cacheKey, wav)
}

func (s *AudioStore) putEntry(id, cacheKey string, wav []byte) bool {
	if id == "" || len(wav) == 0 {
		return false
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if len(wav) > s.maxBytes {
		return false
	}

	// Replace existing entry with the same ID before computing eviction headroom.
	if existing, ok := s.byID[id]; ok {
		s.removeLocked(existing)
	}

	for len(s.order) >= s.maxItems || s.totalBytes+len(wav) > s.maxBytes {
		if len(s.order) == 0 {
			break
		}
		oldestID := s.order[0]
		if oldest, ok := s.byID[oldestID]; ok {
			s.removeLocked(oldest)
		} else {
			s.order = s.order[1:]
		}
	}

	if len(s.order) >= s.maxItems || s.totalBytes+len(wav) > s.maxBytes {
		return false
	}

	wavCopy := make([]byte, len(wav))
	copy(wavCopy, wav)
	entry := &storeEntry{
		id:       id,
		cacheKey: cacheKey,
		wav:      wavCopy,
	}
	s.byID[id] = entry
	s.order = append(s.order, id)
	s.totalBytes += len(wavCopy)
	if cacheKey != "" {
		s.byCacheKey[cacheKey] = id
	}
	return true
}

func (s *AudioStore) removeLocked(entry *storeEntry) {
	delete(s.byID, entry.id)
	s.totalBytes -= len(entry.wav)
	if s.totalBytes < 0 {
		s.totalBytes = 0
	}
	if entry.cacheKey != "" && s.byCacheKey[entry.cacheKey] == entry.id {
		delete(s.byCacheKey, entry.cacheKey)
	}
	for i, existingID := range s.order {
		if existingID == entry.id {
			s.order = append(s.order[:i], s.order[i+1:]...)
			break
		}
	}
}

// Get returns a defensive copy of the WAV bytes stored under id.
func (s *AudioStore) Get(id string) ([]byte, bool) {
	if id == "" {
		return nil, false
	}
	s.mu.RLock()
	entry, ok := s.byID[id]
	if !ok {
		s.mu.RUnlock()
		return nil, false
	}
	out := make([]byte, len(entry.wav))
	copy(out, entry.wav)
	s.mu.RUnlock()
	return out, true
}

// GetByCacheKey looks up a cached WAV clip by cacheKey and returns its AudioID and a copy of the WAV bytes.
func (s *AudioStore) GetByCacheKey(key string) (id string, wav []byte, ok bool) {
	if key == "" {
		return "", nil, false
	}
	s.mu.RLock()
	entryID, exists := s.byCacheKey[key]
	if !exists {
		s.mu.RUnlock()
		return "", nil, false
	}
	entry, found := s.byID[entryID]
	if !found {
		s.mu.RUnlock()
		return "", nil, false
	}
	out := make([]byte, len(entry.wav))
	copy(out, entry.wav)
	s.mu.RUnlock()
	return entry.id, out, true
}

// Len returns the number of WAV blobs currently held in the store.
func (s *AudioStore) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.order)
}

// TotalBytes returns the total byte size of all WAV blobs currently held in the store.
func (s *AudioStore) TotalBytes() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.totalBytes
}

// Dispatcher coordinates cloud TTS synthesis, bounded WAV caching, Web audio serving,
// and optional board ALSA speaker playback.
type Dispatcher struct {
	cfg     model.AudioConfig
	llmProv llm.Provider
	player  Player
	store   *AudioStore

	seq       atomic.Uint64
	closeOnce sync.Once
	closeErr  error
}

// NewDispatcher constructs a dual-channel coaching audio Dispatcher.
// When cfg.Mode includes board ALSA output and player is nil, a default ALSAPlayer is created.
func NewDispatcher(cfg model.AudioConfig, llmProv llm.Provider, player Player) *Dispatcher {
	if cfg.Mode == "" {
		cfg.Mode = model.AudioModeWeb
	}
	if player == nil && usesBoardALSA(cfg.Mode) {
		player = NewALSAPlayer(cfg.ALSADevice)
	}
	return &Dispatcher{
		cfg:     cfg,
		llmProv: llmProv,
		player:  player,
		store:   NewAudioStore(DefaultStoreMaxItems, DefaultStoreMaxBytes),
	}
}

// Speak synthesizes (or retrieves from cache) a coaching cue and dispatches it according to AudioConfig.
// Synthesis failures degrade gracefully so callers can still fall back to browser Web Speech.
func (d *Dispatcher) Speak(ctx context.Context, req CueRequest) CueResult {
	text := strings.TrimSpace(req.Text)
	res := CueResult{Text: text}

	if d.cfg.Mode == model.AudioModeOff || text == "" {
		return res
	}

	cacheKey := normalizeCacheKey(req)
	urgent := req.Priority == PriorityUrgent

	if id, wav, ok := d.store.GetByCacheKey(cacheKey); ok {
		res.AudioID = id
		res.HasWAV = true
		res.Cached = true
		res.BoardQueued = d.enqueueBoard(wav, urgent)
		return res
	}

	if !d.cfg.UseCloudTTS || d.llmProv == nil || !d.llmProv.Capabilities().AudioSpeech {
		return res
	}

	speechReq := llm.SpeechRequest{
		Input:          formatStyledInput(req.StyleTag, text),
		Voice:          strings.TrimSpace(req.Voice),
		ResponseFormat: "wav",
	}
	resp, err := d.llmProv.SynthesizeSpeech(ctx, speechReq)
	if err != nil {
		res.Error = err.Error()
		return res
	}
	if err := llm.ValidateWAVHeader(resp.AudioWAV); err != nil {
		res.Error = err.Error()
		return res
	}

	audioID := d.nextAudioID(resp.AudioWAV)
	if stored := d.store.PutWithCacheKey(audioID, cacheKey, resp.AudioWAV); stored {
		res.AudioID = audioID
	}
	res.HasWAV = true
	res.BoardQueued = d.enqueueBoard(resp.AudioWAV, urgent)
	return res
}

// GetWAV retrieves a cached WAV payload by AudioID for HTTP serving (e.g. /v1/agent/audio/{id}).
func (d *Dispatcher) GetWAV(id string) ([]byte, bool) {
	return d.store.Get(id)
}

// Close cleanly stops any background playback worker associated with the Dispatcher.
func (d *Dispatcher) Close() error {
	d.closeOnce.Do(func() {
		if d.player != nil {
			d.closeErr = d.player.Close()
		}
	})
	return d.closeErr
}

func (d *Dispatcher) enqueueBoard(wav []byte, urgent bool) bool {
	if !usesBoardALSA(d.cfg.Mode) || d.player == nil || len(wav) == 0 {
		return false
	}
	return d.player.Enqueue(wav, urgent)
}

func (d *Dispatcher) nextAudioID(wav []byte) string {
	n := d.seq.Add(1)
	sum := sha256.Sum256(wav)
	return fmt.Sprintf("cue-%d-%s", n, hex.EncodeToString(sum[:4]))
}

func usesBoardALSA(mode model.AudioMode) bool {
	return mode == model.AudioModeBoardALSA || mode == model.AudioModeBoth
}

// formatStyledInput applies the VoxCPM2 parenthesized style-tag prefix convention.
func formatStyledInput(styleTag, text string) string {
	text = strings.TrimSpace(text)
	if text == "" {
		return ""
	}
	tag := strings.TrimSpace(styleTag)
	if tag == "" {
		return text
	}
	if strings.HasPrefix(tag, "(") && strings.HasSuffix(tag, ")") {
		return tag + text
	}
	return "(" + tag + ")" + text
}

func normalizeCacheKey(req CueRequest) string {
	if key := strings.TrimSpace(req.CacheKey); key != "" {
		return key
	}
	normText := strings.Join(strings.Fields(strings.TrimSpace(req.Text)), " ")
	normTag := strings.TrimSpace(req.StyleTag)
	normVoice := strings.TrimSpace(req.Voice)
	sum := sha256.Sum256([]byte(normVoice + "\x00" + normTag + "\x00" + normText))
	return "txt-" + hex.EncodeToString(sum[:8])
}
