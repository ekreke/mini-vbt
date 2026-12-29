package coach

import (
	"bytes"
	"fmt"
	"image/jpeg"
	"sync"
	"testing"
)

func makeGradientRGB24(w, h int) []byte {
	rgb := make([]byte, w*h*3)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y*w + x) * 3
			rgb[idx] = byte((x * 255) / maxInt(1, w-1))
			rgb[idx+1] = byte((y * 255) / maxInt(1, h-1))
			rgb[idx+2] = 128
		}
	}
	return rgb
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func TestKeyframeStore_StoreRGB24ValidJPEG(t *testing.T) {
	store := NewKeyframeStore(12, 72)
	const w, h = 64, 48
	rgb := makeGradientRGB24(w, h)

	rec, err := store.StoreRGB24(KeyframeRecord{
		SessionID: "sess-1",
		SetIndex:  1,
		RepIndex:  2,
		Tag:       KeyframeTagRepBottom,
	}, w, h, rgb)
	if err != nil {
		t.Fatalf("StoreRGB24 failed: %v", err)
	}
	if rec.ID != "kf-1" {
		t.Fatalf("ID = %q, want kf-1", rec.ID)
	}
	if rec.Width != w || rec.Height != h {
		t.Fatalf("dims = %dx%d, want %dx%d", rec.Width, rec.Height, w, h)
	}
	if rec.CapturedAtNS <= 0 || rec.CapturedAtUnixSec <= 0 {
		t.Fatalf("expected non-zero capture timestamps, got ns=%d unix=%d", rec.CapturedAtNS, rec.CapturedAtUnixSec)
	}
	if len(rec.JPEG) == 0 {
		t.Fatal("expected non-empty JPEG payload")
	}

	// Verify JPEG bytes decode cleanly with expected dimensions.
	img, err := jpeg.Decode(bytes.NewReader(rec.JPEG))
	if err != nil {
		t.Fatalf("jpeg.Decode failed: %v", err)
	}
	if b := img.Bounds(); b.Dx() != w || b.Dy() != h {
		t.Fatalf("decoded JPEG dims = %dx%d, want %dx%d", b.Dx(), b.Dy(), w, h)
	}

	// Verify Get and Latest return matching immutable copies.
	got, ok := store.Get(rec.ID)
	if !ok {
		t.Fatalf("Get(%q) returned false", rec.ID)
	}
	if !bytes.Equal(got.JPEG, rec.JPEG) {
		t.Fatal("Get JPEG bytes do not match stored bytes")
	}
	got.JPEG[0] ^= 0xff
	gotAgain, ok := store.Get(rec.ID)
	if !ok || !bytes.Equal(gotAgain.JPEG, rec.JPEG) {
		t.Fatal("mutating returned KeyframeRecord.JPEG corrupted store contents")
	}

	latest, ok := store.Latest()
	if !ok || latest.ID != rec.ID {
		t.Fatalf("Latest() = (%q, %v), want (%q, true)", latest.ID, ok, rec.ID)
	}
}

func TestKeyframeStore_StoreRGB24ValidationErrors(t *testing.T) {
	store := NewKeyframeStore(0, 0)

	if _, err := store.StoreRGB24(KeyframeRecord{}, 0, 10, make([]byte, 30)); err == nil {
		t.Fatal("expected error for zero width")
	}
	if _, err := store.StoreRGB24(KeyframeRecord{}, 10, 10, make([]byte, 100)); err == nil {
		t.Fatal("expected error for short rgb buffer")
	}
}

func TestKeyframeStore_RingEvictionAndForSet(t *testing.T) {
	store := NewKeyframeStore(4, 99) // quality clamped to 85

	ids := make([]string, 0, 6)
	for i := 1; i <= 6; i++ {
		sessionID := "sess-a"
		setIdx := 1
		if i == 3 {
			sessionID = "sess-b"
			setIdx = 1
		}
		if i == 5 {
			sessionID = "sess-a"
			setIdx = 2
		}
		rec := store.StoreJPEG(KeyframeRecord{
			SessionID: sessionID,
			SetIndex:  setIdx,
			RepIndex:  i,
			Tag:       KeyframeTagRepPeak,
		}, []byte(fmt.Sprintf("jpeg-%d", i)))
		ids = append(ids, rec.ID)
	}

	if store.Len() != 4 {
		t.Fatalf("Len() = %d, want 4", store.Len())
	}

	// Oldest two frames (kf-1, kf-2) must be evicted.
	for _, evicted := range ids[:2] {
		if _, ok := store.Get(evicted); ok {
			t.Fatalf("expected %q to be evicted", evicted)
		}
	}
	// Remaining four (kf-3..kf-6) must still be retrievable.
	for _, kept := range ids[2:] {
		if _, ok := store.Get(kept); !ok {
			t.Fatalf("expected %q to remain in ring", kept)
		}
	}

	// Active frames in ring: kf-3(sess-b,set1), kf-4(sess-a,set1), kf-5(sess-a,set2), kf-6(sess-a,set1).
	set1 := store.ForSet("sess-a", 1, 0)
	if len(set1) != 2 || set1[0].ID != "kf-4" || set1[1].ID != "kf-6" {
		t.Fatalf("ForSet(sess-a, 1, 0) = %+v, want [kf-4, kf-6]", set1)
	}

	limited := store.ForSet("sess-a", 1, 1)
	if len(limited) != 1 || limited[0].ID != "kf-6" {
		t.Fatalf("ForSet(sess-a, 1, 1) = %+v, want [kf-6]", limited)
	}

	set2 := store.ForSet("sess-a", 2, 10)
	if len(set2) != 1 || set2[0].ID != "kf-5" {
		t.Fatalf("ForSet(sess-a, 2, 10) = %+v, want [kf-5]", set2)
	}
}

func TestKeyframeStore_ConcurrentAccess(t *testing.T) {
	store := NewKeyframeStore(12, 72)
	rgb := makeGradientRGB24(16, 16)

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 15; i++ {
				rec, err := store.StoreRGB24(KeyframeRecord{
					SessionID: "sess-race",
					SetIndex:  worker + 1,
					RepIndex:  i + 1,
					Tag:       KeyframeTagLive,
				}, 16, 16, rgb)
				if err != nil {
					t.Errorf("StoreRGB24 failed: %v", err)
					return
				}
				_, _ = store.Get(rec.ID)
				_, _ = store.Latest()
				_ = store.ForSet("sess-race", worker+1, 3)
			}
		}(g)
	}
	wg.Wait()

	if store.Len() != 12 {
		t.Fatalf("Len() = %d, want 12", store.Len())
	}
}
