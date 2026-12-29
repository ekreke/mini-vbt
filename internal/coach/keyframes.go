package coach

import (
	"bytes"
	"fmt"
	"image"
	"image/jpeg"
	"sync"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// DefaultMaxKeyframes is the global bounded ring capacity for stored JPEG keyframes.
	DefaultMaxKeyframes = 12

	// DefaultKeyframeJPEGQuality is the default JPEG encoder quality for captured keyframes.
	DefaultKeyframeJPEGQuality = 72
	// MinKeyframeJPEGQuality and MaxKeyframeJPEGQuality bound the JPEG encoder quality range.
	MinKeyframeJPEGQuality = 40
	MaxKeyframeJPEGQuality = 85
)

// KeyframeStore maintains a thread-safe bounded ring buffer of JPEG-encoded training keyframes.
type KeyframeStore struct {
	mu          sync.RWMutex
	maxFrames   int
	jpegQuality int
	seq         uint64
	ring        []KeyframeRecord
	next        int
	count       int
}

// NewKeyframeStore creates a bounded KeyframeStore with sanitized capacity and JPEG quality bounds.
func NewKeyframeStore(maxFrames, jpegQuality int) *KeyframeStore {
	if maxFrames <= 0 {
		maxFrames = DefaultMaxKeyframes
	}
	if jpegQuality <= 0 {
		jpegQuality = DefaultKeyframeJPEGQuality
	} else if jpegQuality < MinKeyframeJPEGQuality {
		jpegQuality = MinKeyframeJPEGQuality
	} else if jpegQuality > MaxKeyframeJPEGQuality {
		jpegQuality = MaxKeyframeJPEGQuality
	}
	return &KeyframeStore{
		maxFrames:   maxFrames,
		jpegQuality: jpegQuality,
		ring:        make([]KeyframeRecord, maxFrames),
	}
}

// StoreRGB24 converts raw row-major RGB24 pixels into an RGBA image, encodes it as JPEG,
// assigns a monotonic keyframe ID, and inserts it into the bounded ring buffer.
func (s *KeyframeStore) StoreRGB24(meta KeyframeRecord, w, h int, rgb []byte) (KeyframeRecord, error) {
	if w <= 0 || h <= 0 {
		return KeyframeRecord{}, fmt.Errorf("invalid keyframe dimensions %dx%d", w, h)
	}
	if w > model.MaxFrameWidth || h > model.MaxFrameHeight {
		return KeyframeRecord{}, fmt.Errorf("keyframe dimensions %dx%d exceed limit %dx%d", w, h, model.MaxFrameWidth, model.MaxFrameHeight)
	}
	expectedBytes, err := model.PixelFormatRGB24.FrameBytes(w, h)
	if err != nil {
		return KeyframeRecord{}, err
	}
	if len(rgb) < expectedBytes {
		return KeyframeRecord{}, fmt.Errorf("rgb24 buffer too short: got %d bytes, want at least %d", len(rgb), expectedBytes)
	}

	rgba := image.NewRGBA(image.Rect(0, 0, w, h))
	totalPixels := w * h
	srcIdx := 0
	dstIdx := 0
	for i := 0; i < totalPixels; i++ {
		rgba.Pix[dstIdx] = rgb[srcIdx]
		rgba.Pix[dstIdx+1] = rgb[srcIdx+1]
		rgba.Pix[dstIdx+2] = rgb[srcIdx+2]
		rgba.Pix[dstIdx+3] = 0xff
		srcIdx += 3
		dstIdx += 4
	}

	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, rgba, &jpeg.Options{Quality: s.jpegQuality}); err != nil {
		return KeyframeRecord{}, fmt.Errorf("encode keyframe jpeg: %w", err)
	}

	meta.Width = w
	meta.Height = h
	return s.StoreJPEG(meta, buf.Bytes()), nil
}

// StoreJPEG assigns a monotonic keyframe ID, copies jpegBytes safely, stores the record
// in the bounded ring (evicting the oldest frame when full), and returns a copy of the stored record.
func (s *KeyframeStore) StoreJPEG(meta KeyframeRecord, jpegBytes []byte) KeyframeRecord {
	now := time.Now().UTC()
	if meta.CapturedAtNS <= 0 && meta.CapturedAtUnixSec <= 0 {
		meta.CapturedAtNS = now.UnixNano()
		meta.CapturedAtUnixSec = now.Unix()
	} else if meta.CapturedAtNS > 0 && meta.CapturedAtUnixSec <= 0 {
		meta.CapturedAtUnixSec = meta.CapturedAtNS / int64(time.Second)
	} else if meta.CapturedAtUnixSec > 0 && meta.CapturedAtNS <= 0 {
		meta.CapturedAtNS = meta.CapturedAtUnixSec * int64(time.Second)
	}
	if meta.Tag == "" {
		meta.Tag = KeyframeTagLive
	}

	copied := make([]byte, len(jpegBytes))
	copy(copied, jpegBytes)
	meta.JPEG = copied

	s.mu.Lock()
	s.seq++
	meta.ID = fmt.Sprintf("kf-%d", s.seq)
	s.ring[s.next] = meta
	s.next = (s.next + 1) % s.maxFrames
	if s.count < s.maxFrames {
		s.count++
	}
	s.mu.Unlock()

	return cloneKeyframeRecord(meta)
}

// Get returns a defensive copy of the keyframe with the given ID, or false if not present or evicted.
func (s *KeyframeStore) Get(id string) (KeyframeRecord, bool) {
	if id == "" {
		return KeyframeRecord{}, false
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.count == 0 {
		return KeyframeRecord{}, false
	}
	start := (s.next - s.count + s.maxFrames) % s.maxFrames
	for i := 0; i < s.count; i++ {
		rec := s.ring[(start+i)%s.maxFrames]
		if rec.ID == id {
			return cloneKeyframeRecord(rec), true
		}
	}
	return KeyframeRecord{}, false
}

// Latest returns a defensive copy of the most recently stored keyframe, or false if the store is empty.
func (s *KeyframeStore) Latest() (KeyframeRecord, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.count == 0 {
		return KeyframeRecord{}, false
	}
	latestIdx := (s.next - 1 + s.maxFrames) % s.maxFrames
	return cloneKeyframeRecord(s.ring[latestIdx]), true
}

// ForSet returns matching keyframes in chronological order (oldest to newest).
// If sessionID is non-empty, only records matching sessionID are returned.
// If setIndex >= 0, only records matching setIndex are returned.
// If limit > 0 and more than limit records match, only the most recent limit records are returned.
func (s *KeyframeStore) ForSet(sessionID string, setIndex int, limit int) []KeyframeRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.count == 0 {
		return nil
	}

	matches := make([]KeyframeRecord, 0, s.count)
	start := (s.next - s.count + s.maxFrames) % s.maxFrames
	for i := 0; i < s.count; i++ {
		rec := s.ring[(start+i)%s.maxFrames]
		if sessionID != "" && rec.SessionID != sessionID {
			continue
		}
		if setIndex >= 0 && rec.SetIndex != setIndex {
			continue
		}
		matches = append(matches, cloneKeyframeRecord(rec))
	}

	if limit > 0 && len(matches) > limit {
		matches = matches[len(matches)-limit:]
	}
	return matches
}

// Len returns the current number of stored keyframes.
func (s *KeyframeStore) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.count
}

func cloneKeyframeRecord(rec KeyframeRecord) KeyframeRecord {
	out := rec
	if rec.JPEG != nil {
		out.JPEG = make([]byte, len(rec.JPEG))
		copy(out.JPEG, rec.JPEG)
	}
	return out
}
