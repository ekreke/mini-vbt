//go:build !ax620e || !cgo

package hal

import "errors"

// NewAX620EDisplay returns an error on non-AX620E or non-CGo builds.
func NewAX620EDisplay(_ DisplayConfig) (Display, error) {
	return nil, errors.New("hal: ax620e VO display requires linux/arm64 build with -tags ax620e and CGO_ENABLED=1")
}
