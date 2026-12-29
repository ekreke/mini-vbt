package health

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

const defaultMaxOutboxItems = 64

// PersistedState is the on-disk JSON schema stored atomically with 0600 permissions.
type PersistedState struct {
	Token            OAuthToken        `json:"token"`
	Readiness        ReadinessSnapshot `json:"readiness"`
	Outbox           []OutboxItem      `json:"outbox,omitempty"`
	UpdatedAtUnixSec int64             `json:"updated_at_unix_sec,omitempty"`
}

// Clone returns a deep copy of PersistedState.
func (s PersistedState) Clone() PersistedState {
	out := s
	out.Readiness = s.Readiness.Clone()
	if len(s.Outbox) > 0 {
		out.Outbox = append([]OutboxItem(nil), s.Outbox...)
	} else {
		out.Outbox = nil
	}
	return out
}

// StateStore provides thread-safe, atomic 0600 JSON file persistence for OAuth tokens,
// cached readiness snapshots, and the bounded workout outbox. When stateFile is empty,
// StateStore operates purely in memory.
type StateStore struct {
	mu             sync.RWMutex
	stateFile      string
	maxOutboxItems int
	state          PersistedState
}

// NewStateStore loads existing persisted state (if stateFile exists) or initializes empty state.
func NewStateStore(stateFile string, maxOutboxItems int) (*StateStore, error) {
	if maxOutboxItems <= 0 {
		maxOutboxItems = defaultMaxOutboxItems
	}
	store := &StateStore{
		stateFile:      stateFile,
		maxOutboxItems: maxOutboxItems,
	}
	if stateFile != "" {
		if err := store.load(); err != nil {
			return nil, err
		}
	}
	return store, nil
}

func (s *StateStore) load() error {
	raw, err := os.ReadFile(s.stateFile)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("health state_store: read %s: %w", s.stateFile, err)
	}
	if len(raw) == 0 {
		return nil
	}
	var loaded PersistedState
	if err := json.Unmarshal(raw, &loaded); err != nil {
		return fmt.Errorf("health state_store: parse %s: %w", s.stateFile, err)
	}
	loaded.Outbox = trimOutbox(loaded.Outbox, s.maxOutboxItems)
	s.state = loaded
	return nil
}

// Snapshot returns a deep copy of the entire persisted state.
func (s *StateStore) Snapshot() PersistedState {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.state.Clone()
}

// Token returns the currently stored OAuth token.
func (s *StateStore) Token() OAuthToken {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.state.Token
}

// SetToken saves the OAuth token atomically.
func (s *StateStore) SetToken(tok OAuthToken) error {
	return s.Update(func(st *PersistedState) {
		st.Token = tok
	})
}

// ClearToken removes persisted OAuth credentials while retaining cached outbox and readiness data.
func (s *StateStore) ClearToken() error {
	return s.Update(func(st *PersistedState) {
		st.Token = OAuthToken{}
	})
}

// Readiness returns a deep copy of the cached readiness snapshot.
func (s *StateStore) Readiness() ReadinessSnapshot {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.state.Readiness.Clone()
}

// SetReadiness persists a new readiness snapshot atomically.
func (s *StateStore) SetReadiness(snap ReadinessSnapshot) error {
	cloned := snap.Clone()
	return s.Update(func(st *PersistedState) {
		st.Readiness = cloned
	})
}

// Outbox returns a copy of all stored outbox items.
func (s *StateStore) Outbox() []OutboxItem {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if len(s.state.Outbox) == 0 {
		return nil
	}
	return append([]OutboxItem(nil), s.state.Outbox...)
}

// GetOutboxItem returns the outbox item matching sessionID if present.
func (s *StateStore) GetOutboxItem(sessionID string) (OutboxItem, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, item := range s.state.Outbox {
		if item.SessionID == sessionID {
			return item, true
		}
	}
	return OutboxItem{}, false
}

// UpsertOutboxItem inserts or updates an outbox item by SessionID while enforcing MaxOutboxItems.
func (s *StateStore) UpsertOutboxItem(item OutboxItem) (OutboxItem, error) {
	var saved OutboxItem
	err := s.Update(func(st *PersistedState) {
		updated := false
		for i := range st.Outbox {
			if st.Outbox[i].SessionID == item.SessionID {
				st.Outbox[i] = item
				saved = item
				updated = true
				break
			}
		}
		if !updated {
			st.Outbox = append(st.Outbox, item)
			saved = item
		}
		st.Outbox = trimOutbox(st.Outbox, s.maxOutboxItems)
	})
	return saved, err
}

// Update applies a mutation function under an exclusive lock and atomically persists the result.
func (s *StateStore) Update(fn func(st *PersistedState)) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	next := s.state.Clone()
	fn(&next)
	next.Outbox = trimOutbox(next.Outbox, s.maxOutboxItems)
	next.UpdatedAtUnixSec = time.Now().UTC().Unix()

	if s.stateFile != "" {
		if err := atomicWriteJSON0600(s.stateFile, next); err != nil {
			return err
		}
	}
	s.state = next
	return nil
}

// trimOutbox bounds the outbox slice to maxItems, evicting oldest synced items first,
// then oldest failed_permanent items, and only evicting oldest pending items as a last resort.
func trimOutbox(items []OutboxItem, maxItems int) []OutboxItem {
	if maxItems <= 0 || len(items) <= maxItems {
		return items
	}
	out := append([]OutboxItem(nil), items...)
	evictByStatus := func(target OutboxStatus) {
		for len(out) > maxItems {
			idx := -1
			for i, item := range out {
				if item.Status == target {
					idx = i
					break
				}
			}
			if idx < 0 {
				return
			}
			out = append(out[:idx], out[idx+1:]...)
		}
	}
	evictByStatus(OutboxStatusSynced)
	evictByStatus(OutboxStatusFailedPermanent)
	if len(out) > maxItems {
		out = out[len(out)-maxItems:]
	}
	return out
}

// atomicWriteJSON0600 writes v as indented JSON using temp file -> chmod 0600 -> fsync -> rename.
func atomicWriteJSON0600(targetPath string, v any) error {
	dir := filepath.Dir(targetPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("health state_store: create dir %s: %w", dir, err)
	}

	payload, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("health state_store: marshal state: %w", err)
	}
	payload = append(payload, '\n')

	tmp, err := os.CreateTemp(dir, ".google-health-state-*.tmp")
	if err != nil {
		return fmt.Errorf("health state_store: create temp file: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
	}

	if err := tmp.Chmod(0o600); err != nil {
		cleanup()
		return fmt.Errorf("health state_store: chmod temp file: %w", err)
	}
	if _, err := tmp.Write(payload); err != nil {
		cleanup()
		return fmt.Errorf("health state_store: write temp file: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return fmt.Errorf("health state_store: fsync temp file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("health state_store: close temp file: %w", err)
	}
	if err := os.Rename(tmpPath, targetPath); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("health state_store: rename temp file: %w", err)
	}

	// Best-effort directory fsync to make rename durable across power loss.
	if df, err := os.Open(dir); err == nil {
		_ = df.Sync()
		_ = df.Close()
	}
	return nil
}
