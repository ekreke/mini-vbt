// Command vbt-eval replays raw clips using the same scorer and gate checks as regression tests.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/ekreke/mini-vbt/internal/hal"
	ml "github.com/ekreke/mini-vbt/internal/vision/markerless"
)

type evalSummary struct {
	GeneratedAt    string                          `json:"generated_at"`
	Mode           string                          `json:"mode"`
	ManifestPath   string                          `json:"manifest_path"`
	ManifestSHA256 string                          `json:"manifest_sha256"`
	GoVersion      string                          `json:"go_version"`
	Platform       string                          `json:"platform"`
	ReproCommand   string                          `json:"repro_command"`
	ClipsEvaluated int                             `json:"clips_evaluated"`
	Results        []ml.ClipEvalMetrics            `json:"results"`
	KeyFailures    map[string][]ml.KeyFailureFrame `json:"key_failures,omitempty"`
	Gate           *ml.GateSummary                 `json:"gate,omitempty"`
	BoardPerf      *ml.BoardPerfMetrics            `json:"board_perf,omitempty"`
}

func main() {
	manifest := flag.String("manifest", "", "input manifest JSON")
	mode := flag.String("mode", "dev", "dev, gate or board")
	out := flag.String("out", "eval-out", "new output directory")
	perf := flag.String("perf", "", "board performance JSON report (required in gate mode)")
	clipFilter := flag.String("clip", "", "optional single clip ID filter (dev mode only)")
	flag.Parse()
	if err := run(*manifest, *mode, *out, *perf, *clipFilter); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func formatReproCommand(manifestPath, mode, out, perf, clipFilter string) string {
	parts := []string{"vbt-eval", "-mode", mode, "-manifest", manifestPath, "-out", out}
	if perf != "" {
		parts = append(parts, "-perf", perf)
	}
	if clipFilter != "" {
		parts = append(parts, "-clip", clipFilter)
	}
	return strings.Join(parts, " ")
}

func run(path, mode, out, perf, clipFilter string) error {
	if mode != "dev" && mode != "gate" && mode != "board" {
		return fmt.Errorf("invalid mode %q (expected dev, gate, or board)", mode)
	}
	if strings.TrimSpace(path) == "" {
		return fmt.Errorf("manifest path must not be empty")
	}
	if strings.TrimSpace(out) == "" {
		return fmt.Errorf("output directory must not be empty")
	}
	if clipFilter != "" && mode != "dev" {
		return fmt.Errorf("-clip filter is only allowed in dev mode, not %q", mode)
	}

	m, err := ml.LoadManifest(path)
	if err != nil {
		return err
	}
	manifestHash, err := sha256File(path)
	if err != nil {
		return fmt.Errorf("hash manifest %q: %w", path, err)
	}

	selectedClips := m.Clips
	if clipFilter != "" {
		selectedClips = nil
		for _, c := range m.Clips {
			if c.ID == clipFilter {
				selectedClips = append(selectedClips, c)
			}
		}
		if len(selectedClips) == 0 {
			return fmt.Errorf("clip %q not found in manifest %q", clipFilter, path)
		}
	}

	manifestDir := filepath.Dir(path)
	for i := range selectedClips {
		c := &selectedClips[i]
		if mode == "gate" && c.ExpectedReps > 0 && len(c.RepWindows) != c.ExpectedReps {
			return fmt.Errorf("%s: gate mode requires %d rep_windows, got %d", c.ID, c.ExpectedReps, len(c.RepWindows))
		}
		for _, file := range []struct {
			p        *string
			hash     string
			required bool
		}{
			{&c.VideoPath, c.SHA256, true},
			{&c.PTSPath, c.PTSSHA256, true},
			{&c.ReferenceGTPath, c.ReferenceSHA256, false},
			{&c.PosePath, c.PoseSHA256, false},
		} {
			if strings.TrimSpace(*file.p) == "" && !file.required {
				continue
			}
			if !filepath.IsAbs(*file.p) {
				*file.p = filepath.Join(manifestDir, *file.p)
			}
			if err := ml.VerifyFileSHA256(*file.p, file.hash); err != nil {
				return err
			}
		}
	}

	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		return err
	}
	if err := os.Mkdir(out, 0o755); err != nil {
		return err
	}

	repro := formatReproCommand(path, mode, out, perf, clipFilter)
	reproText := fmt.Sprintf("# manifest_sha256=%s\n%s\n", manifestHash, repro)
	if err := os.WriteFile(filepath.Join(out, "repro_cmd.txt"), []byte(reproText), 0o644); err != nil {
		return err
	}

	if mode == "board" {
		mBoard := m
		mBoard.Clips = selectedClips
		return runBoard(mBoard, out, path, manifestHash, repro)
	}

	var results []ml.ClipEvalMetrics
	keyFailures := make(map[string][]ml.KeyFailureFrame, len(selectedClips))
	for _, c := range selectedClips {
		inj := c.Injection
		c.Injection = nil

		csvPath := filepath.Join(out, c.ID+".csv")
		f, e := os.Create(csvPath)
		if e != nil {
			return e
		}
		r, fails, e := ml.ReplayClipWithDiagnostics(c, f, nil)
		closeErr := f.Close()
		if e != nil {
			return e
		}
		if closeErr != nil {
			return closeErr
		}
		if len(fails) > 0 {
			keyFailures[c.ID] = fails
		}

		if inj != nil {
			c.Injection = inj
			trial, e := ml.ReplayClip(c, io.Discard, nil)
			if e != nil {
				return e
			}
			r.MislockInjectionTested = trial.MislockInjectionTested
			r.MislockRecoverySec = trial.MislockRecoverySec
		}

		results = append(results, r)
		fmt.Printf(
			"%s: reps=%d/%d hits=%d/%d (%.2f%%, postLock=%.2f%%) lock=%.3fs scale=%.1f\n",
			c.ID, r.DetectedReps, c.ExpectedReps,
			r.MeasuredConfirmedHits, r.ReadableVisibleFrames,
			100*r.VisibleHitRate, 100*r.PostLockHitRate,
			r.FirstMotionLockSec, r.AutoScalePixelsPerMeter,
		)
	}

	if err := writeJSON(filepath.Join(out, "results.json"), results); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(out, "key_failures.json"), keyFailures); err != nil {
		return err
	}

	sum := evalSummary{
		GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
		Mode:           mode,
		ManifestPath:   path,
		ManifestSHA256: manifestHash,
		GoVersion:      runtime.Version(),
		Platform:       runtime.GOOS + "/" + runtime.GOARCH,
		ReproCommand:   repro,
		ClipsEvaluated: len(results),
		Results:        results,
		KeyFailures:    keyFailures,
	}

	if mode == "dev" {
		return writeJSON(filepath.Join(out, "summary.json"), sum)
	}

	var boardPerf *ml.BoardPerfMetrics
	if strings.TrimSpace(perf) != "" {
		raw, e := os.ReadFile(perf)
		if e != nil {
			return fmt.Errorf("read board perf %q: %w", perf, e)
		}
		if e = json.Unmarshal(raw, &boardPerf); e != nil {
			return fmt.Errorf("parse board perf %q: %w", perf, e)
		}
	}
	gate := ml.EvaluateGate(m, results, boardPerf)
	sum.Gate = &gate
	sum.BoardPerf = boardPerf
	if err := writeJSON(filepath.Join(out, "gate.json"), gate); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(out, "summary.json"), sum); err != nil {
		return err
	}
	if !gate.Passed {
		return fmt.Errorf("gate failed (%d failures): %s", len(gate.Failures), strings.Join(gate.Failures, "; "))
	}
	return nil
}

func runBoard(m ml.EvalManifest, out, manifestPath, manifestHash, repro string) (err error) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "arm64" || len(m.Clips) != 1 {
		return fmt.Errorf("board mode requires linux/arm64 and exactly one clip (got %s/%s, clips=%d)", runtime.GOOS, runtime.GOARCH, len(m.Clips))
	}
	c := m.Clips[0]
	if c.Width != ml.GateBoardWidth || c.Height != ml.GateBoardHeight || math.Abs(c.FPS-30.0) > 0.5 || c.PosePath != "" || c.Injection != nil {
		return fmt.Errorf("board mode requires 640x480@30 clip without cached pose or injection")
	}

	lock := hal.NewBusyLock("")
	if err = lock.Acquire(); err != nil {
		return fmt.Errorf("acquire busy lock: %w", err)
	}
	defer func() {
		if e := lock.Release(); err == nil {
			err = e
		}
	}()

	const scope = "Go vbt-eval CPU-only 640x480@30 real-time replay; PeakRSSMB=rusage.Maxrss*1024/1e6 (decimal MB); no online NPU/pose"
	base := ml.BoardPerfMetrics{
		Width:         c.Width,
		Height:        c.Height,
		TargetFPS:     30,
		RealtimePaced: true,
		MeasureScope:  scope,
	}
	report := base
	var roundFails []string

	for i := 0; i < ml.GateMinBoardPerfRounds; i++ {
		r := base
		if _, err = ml.ReplayClip(c, io.Discard, &r); err != nil {
			return fmt.Errorf("board round %d: %w", i+1, err)
		}
		var u syscall.Rusage
		if err = syscall.Getrusage(syscall.RUSAGE_SELF, &u); err != nil {
			return fmt.Errorf("getrusage: %w", err)
		}
		r.PeakRSSMB = float64(u.Maxrss) * 1024.0 / 1e6
		report.Rounds = append(report.Rounds, r)
		report.RoundsCompleted++
		report.FramesProcessed += r.FramesProcessed
		report.SteadyP95MS = math.Max(report.SteadyP95MS, r.SteadyP95MS)
		report.PeakRSSMB = math.Max(report.PeakRSSMB, r.PeakRSSMB)
		report.ColdStartMS = math.Max(report.ColdStartMS, r.ColdStartMS)
		report.ReselectPeakMS = math.Max(report.ReselectPeakMS, r.ReselectPeakMS)
		if i == 0 || r.ActualFPS < report.ActualFPS {
			report.ActualFPS = r.ActualFPS
		}
		report.SustainedBacklog = report.SustainedBacklog || r.SustainedBacklog
		report.ActiveFrameDrops += r.ActiveFrameDrops

		fmt.Printf(
			"board round %d/%d: frames=%d fps=%.2f p95=%.2fms cold=%.2fms reselectPeak=%.2fms rss=%.2fMB drops=%d backlog=%t\n",
			i+1, ml.GateMinBoardPerfRounds, r.FramesProcessed, r.ActualFPS, r.SteadyP95MS,
			r.ColdStartMS, r.ReselectPeakMS, r.PeakRSSMB, r.ActiveFrameDrops, r.SustainedBacklog,
		)
		if r.ActualFPS < ml.GateBoardMinFPS || r.SteadyP95MS > ml.GateMaxSteadyP95MS || r.PeakRSSMB > ml.GateMaxPeakRSSMB || r.ActiveFrameDrops > 0 || r.SustainedBacklog {
			roundFails = append(roundFails, fmt.Sprintf("round %d failed thresholds (fps=%.2f p95=%.2fms rss=%.2fMB drops=%d backlog=%t)", i+1, r.ActualFPS, r.SteadyP95MS, r.PeakRSSMB, r.ActiveFrameDrops, r.SustainedBacklog))
		}
		if err = writeJSON(filepath.Join(out, "perf.json"), report); err != nil {
			return err
		}
	}

	sum := evalSummary{
		GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
		Mode:           "board",
		ManifestPath:   manifestPath,
		ManifestSHA256: manifestHash,
		GoVersion:      runtime.Version(),
		Platform:       runtime.GOOS + "/" + runtime.GOARCH,
		ReproCommand:   repro,
		ClipsEvaluated: 1,
		BoardPerf:      &report,
	}
	if err = writeJSON(filepath.Join(out, "summary.json"), sum); err != nil {
		return err
	}
	if len(roundFails) > 0 {
		return fmt.Errorf("board performance failed: %s", strings.Join(roundFails, "; "))
	}
	return nil
}
