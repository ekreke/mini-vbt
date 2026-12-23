package web

import (
	"embed"
	"io/fs"
)

//go:embed dist/*
var embeddedDist embed.FS

// DistFS returns the embedded static filesystem rooted at web/dist for serving the LAN dashboard.
func DistFS() (fs.FS, error) {
	return fs.Sub(embeddedDist, "dist")
}
