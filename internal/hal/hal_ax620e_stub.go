//go:build !ax620e || !cgo

package hal

import (
	"context"
	"errors"

	"github.com/ekreke/mini-vbt/internal/clock"
)

// NewAX620EBundle returns an error on non-AX620E or non-CGo builds.
func NewAX620EBundle(_ context.Context, _ AX620EConfig, _ clock.Clock) (*Bundle, error) {
	return nil, errors.New("hal: ax620e hardware backend requires linux/arm64 build with -tags ax620e and CGO_ENABLED=1")
}

// NewAX620ENPUOnly returns an error on non-AX620E or non-CGo builds.
func NewAX620ENPUOnly(_ context.Context, _ AX620EConfig) (NPU, error) {
	return nil, errors.New("hal: ax620e npu requires linux/arm64 build with -tags ax620e and CGO_ENABLED=1")
}
