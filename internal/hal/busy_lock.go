package hal

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"

	"github.com/ekreke/mini-vbt/internal/model"
)

// BusyLock coordinates exclusive board hardware access (camera and NPU) via a PID marker file,
// matching the PineaCAM convention at /maixapp/modelbest/run/busy.
// Cross-process check/takeover/release operations are serialized via flock on a companion
// "<path>.flock" file while keeping the PID marker file protocol unchanged.
type BusyLock struct {
	mu             sync.Mutex
	path           string
	selfPID        int
	isProcessAlive func(pid int) bool
}

// BusyLockOption configures BusyLock for testing or custom runtime paths.
type BusyLockOption func(*BusyLock)

// WithBusyLockPID overrides the PID written into the lock file (primarily for unit tests).
func WithBusyLockPID(pid int) BusyLockOption {
	return func(l *BusyLock) {
		l.selfPID = pid
	}
}

// WithProcessAliveFunc overrides OS process liveness probing (primarily for unit tests).
func WithProcessAliveFunc(fn func(pid int) bool) BusyLockOption {
	return func(l *BusyLock) {
		if fn != nil {
			l.isProcessAlive = fn
		}
	}
}

// NewBusyLock creates a BusyLock targeting path (defaults to /maixapp/modelbest/run/busy when empty).
func NewBusyLock(path string, opts ...BusyLockOption) *BusyLock {
	if path == "" {
		path = model.DefaultBusyLockPath
	}
	l := &BusyLock{
		path:           path,
		selfPID:        os.Getpid(),
		isProcessAlive: defaultProcessAlive,
	}
	for _, opt := range opts {
		opt(l)
	}
	return l
}

// Acquire claims the PID busy lock under a cross-process flock critical section.
// If an existing lock belongs to a live foreign PID, it returns ErrDeviceBusy.
// If no lock exists or the existing lock belongs to a dead (stale) PID, it atomically publishes
// the complete PID payload via temp file + rename so readers never observe an empty file window.
func (l *BusyLock) Acquire() error {
	l.mu.Lock()
	defer l.mu.Unlock()

	return l.withFileLock(func() error {
		holderPID, readErr := l.readPIDLocked()
		if readErr == nil {
			if holderPID == l.selfPID {
				return nil
			}
			if holderPID > 0 && l.isProcessAlive(holderPID) {
				return fmt.Errorf("%w: held by pid %d at %s", ErrDeviceBusy, holderPID, l.path)
			}
		} else if !errors.Is(readErr, os.ErrNotExist) && !errors.Is(readErr, errInvalidPID) {
			return fmt.Errorf("hal: read busy lock before acquire: %w", readErr)
		}

		return l.writePIDAtomicallyLocked()
	})
}

// Release removes the busy lock ONLY if the file still contains this process's own PID.
func (l *BusyLock) Release() error {
	l.mu.Lock()
	defer l.mu.Unlock()

	return l.withFileLock(func() error {
		holderPID, err := l.readPIDLocked()
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return nil
			}
			return fmt.Errorf("hal: read busy lock before release: %w", err)
		}
		if holderPID != l.selfPID {
			// Never delete a busy marker owned by another process.
			return nil
		}
		if err := os.Remove(l.path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("hal: remove busy lock: %w", err)
		}
		return nil
	})
}

// HeldBySelf reports whether the lock file currently exists and records this process's PID.
func (l *BusyLock) HeldBySelf() bool {
	l.mu.Lock()
	defer l.mu.Unlock()

	held := false
	_ = l.withFileLock(func() error {
		pid, err := l.readPIDLocked()
		held = (err == nil && pid == l.selfPID)
		return nil
	})
	return held
}

// Path returns the configured lock file path.
func (l *BusyLock) Path() string {
	return l.path
}

func (l *BusyLock) flockPath() string {
	return l.path + ".flock"
}

func (l *BusyLock) withFileLock(fn func() error) error {
	if err := os.MkdirAll(filepath.Dir(l.path), 0o755); err != nil {
		return fmt.Errorf("hal: create busy lock dir: %w", err)
	}

	lockFile, err := os.OpenFile(l.flockPath(), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return fmt.Errorf("hal: open companion flock file: %w", err)
	}
	defer func() {
		_ = syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN)
		_ = lockFile.Close()
	}()

	for {
		err = syscall.Flock(int(lockFile.Fd()), syscall.LOCK_EX)
		if err == nil {
			break
		}
		if errors.Is(err, syscall.EINTR) {
			continue
		}
		return fmt.Errorf("hal: acquire flock: %w", err)
	}

	return fn()
}

func (l *BusyLock) writePIDAtomicallyLocked() error {
	payload := []byte(strconv.Itoa(l.selfPID) + "\n")
	tmpFile, err := os.CreateTemp(filepath.Dir(l.path), ".busy-*.tmp")
	if err != nil {
		return fmt.Errorf("hal: create temp busy lock: %w", err)
	}
	tmpPath := tmpFile.Name()
	if _, err := tmpFile.Write(payload); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return fmt.Errorf("hal: write temp busy lock: %w", err)
	}
	if err := tmpFile.Sync(); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return fmt.Errorf("hal: sync temp busy lock: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("hal: close temp busy lock: %w", err)
	}
	if err := os.Rename(tmpPath, l.path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("hal: publish busy lock: %w", err)
	}
	return nil
}

var errInvalidPID = errors.New("invalid busy lock PID")

func (l *BusyLock) readPIDLocked() (int, error) {
	raw, err := os.ReadFile(l.path)
	if err != nil {
		return 0, err
	}
	trimmed := strings.TrimSpace(string(raw))
	pid, err := strconv.Atoi(trimmed)
	if err != nil {
		return 0, fmt.Errorf("%w: %q", errInvalidPID, trimmed)
	}
	return pid, nil
}

func defaultProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}
