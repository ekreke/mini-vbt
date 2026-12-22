package session

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/ekreke/mini-vbt/internal/llm"
	"github.com/ekreke/mini-vbt/internal/model"
	"github.com/ekreke/mini-vbt/internal/storage"
)

// HRProvider is the extension hook for external heart-rate wearables (e.g. Fitbit Air).
type HRProvider interface {
	LatestHR(ctx context.Context, sessionID string) (model.HRSample, bool, error)
}

// RecoveryConfig configures deterministic inter-set recovery thresholds and optional LLM polishing.
type RecoveryConfig struct {
	// ReadyHRThresholdBPM is the maximum heart rate (BPM) considered recovered for the next heavy set.
	ReadyHRThresholdBPM int
	// HRMaxAge is the maximum sample age before an HR reading is treated as stale and ignored.
	HRMaxAge time.Duration
	// LLMEnrichTimeout bounds optional LLM coaching polish so recovery queries never stall.
	LLMEnrichTimeout time.Duration
}

// DefaultRecoveryConfig returns sports-science defaults for inter-set recovery.
func DefaultRecoveryConfig() RecoveryConfig {
	return RecoveryConfig{
		ReadyHRThresholdBPM: 120,
		HRMaxAge:            60 * time.Second,
		LLMEnrichTimeout:    3 * time.Second,
	}
}

// RecoveryInput carries the last set outcome, elapsed rest, and optional live heart rate.
type RecoveryInput struct {
	SessionID      string
	LastSet        *model.SetSummary
	CompletedSets  int
	ElapsedRestSec int
	CurrentHRBPM   int
	// NowNS and NowUnixSec specify evaluation timestamps for HR freshness checks (optional).
	NowNS      int64
	NowUnixSec int64
}

// RecoveryAdvisor computes deterministic inter-set recovery guidance (optionally fused with Fitbit Air HR)
// and enriches the text advice with an optional LLM provider (gracefully falling back on error/timeout).
type RecoveryAdvisor struct {
	cfg        RecoveryConfig
	store      storage.Store
	hrProvider HRProvider
	llmProv    llm.Provider
}

// NewRecoveryAdvisor constructs a RecoveryAdvisor. store, hrProvider, and llmProv are all optional.
func NewRecoveryAdvisor(cfg RecoveryConfig, store storage.Store, hrProvider HRProvider, llmProv llm.Provider) *RecoveryAdvisor {
	def := DefaultRecoveryConfig()
	if cfg.ReadyHRThresholdBPM <= 0 {
		cfg.ReadyHRThresholdBPM = def.ReadyHRThresholdBPM
	}
	if cfg.HRMaxAge <= 0 {
		cfg.HRMaxAge = def.HRMaxAge
	}
	if cfg.LLMEnrichTimeout <= 0 {
		cfg.LLMEnrichTimeout = def.LLMEnrichTimeout
	}
	return &RecoveryAdvisor{
		cfg:        cfg,
		store:      store,
		hrProvider: hrProvider,
		llmProv:    llmProv,
	}
}

// Advise evaluates readiness for the next set and returns recommended rest duration and coaching text.
func (a *RecoveryAdvisor) Advise(ctx context.Context, in RecoveryInput) (*model.RecoveryAdvice, error) {
	vlPct := 0.0
	loadKg := 0.0
	if in.LastSet != nil {
		vlPct = in.LastSet.VelocityLossPct
		loadKg = in.LastSet.LoadKg
	}

	// 1. Base rest recommendation driven strictly by intra-set velocity loss (fatigue proxy).
	baseRestSec := 90
	switch {
	case vlPct >= 30.0:
		baseRestSec = 240
	case vlPct >= 20.0:
		baseRestSec = 180
	case vlPct >= 10.0:
		baseRestSec = 150
	default:
		baseRestSec = 90
	}

	// Cumulative fatigue adjustment for later sets in a session.
	if in.CompletedSets >= 4 {
		baseRestSec += (in.CompletedSets - 3) * 15
		if baseRestSec > 300 {
			baseRestSec = 300
		}
	}

	// 2. Resolve fresh heart rate from explicit input -> live HRProvider -> stored hr_samples.
	nowNS := in.NowNS
	nowUnix := in.NowUnixSec
	if nowUnix <= 0 {
		nowUnix = time.Now().UTC().Unix()
	}

	hrBPM := 0
	hrSource := ""
	hrIsLive := false
	hrAgeSec := 0

	if in.CurrentHRBPM > 0 {
		hrBPM = in.CurrentHRBPM
		hrSource = "explicit"
		hrIsLive = true
		hrAgeSec = 0
	}
	if hrBPM <= 0 && a.hrProvider != nil && in.SessionID != "" {
		if sample, ok, err := a.hrProvider.LatestHR(ctx, in.SessionID); err == nil && ok && sample.BPM > 0 {
			if age, fresh := hrSampleAge(sample, nowNS, nowUnix); fresh && age <= a.cfg.HRMaxAge {
				hrBPM = sample.BPM
				hrSource = "live_provider"
				hrIsLive = true
				hrAgeSec = int(age / time.Second)
			}
		}
	}
	if hrBPM <= 0 && a.store != nil && in.SessionID != "" {
		if samples, err := a.store.ListSessionHR(ctx, in.SessionID, 1); err == nil && len(samples) > 0 && samples[0].BPM > 0 {
			if age, fresh := hrSampleAge(samples[0], nowNS, nowUnix); fresh && age <= a.cfg.HRMaxAge {
				hrBPM = samples[0].BPM
				hrSource = "stored"
				hrIsLive = false
				hrAgeSec = int(age / time.Second)
			}
		}
	}

	recommendedRest := baseRestSec
	hrReady := true
	if hrBPM > a.cfg.ReadyHRThresholdBPM {
		hrReady = false
		excess := hrBPM - a.cfg.ReadyHRThresholdBPM
		extraSteps := int(math.Ceil(float64(excess) / 10.0))
		recommendedRest += extraSteps * 30
		if recommendedRest > 360 {
			recommendedRest = 360
		}
	}

	ready := in.ElapsedRestSec >= recommendedRest && hrReady

	// 3. Deterministic rule-based advice text (always accurate offline).
	advice := buildRuleRecoveryText(vlPct, loadKg, hrBPM, a.cfg.ReadyHRThresholdBPM, recommendedRest, in.ElapsedRestSec, ready)

	// 4. Optional LLM coaching polish with bounded timeout and seamless fallback.
	if a.llmProv != nil {
		if polished := a.tryLLMPolish(ctx, vlPct, loadKg, hrBPM, recommendedRest, ready); polished != "" {
			advice = polished
		}
	}

	return &model.RecoveryAdvice{
		RecommendedRestSeconds: recommendedRest,
		ReadyForNextSet:        ready,
		AdviceText:             advice,
		CurrentHRBPM:           hrBPM,
		HRSource:               hrSource,
		HRIsLive:               hrIsLive,
		HRAgeSeconds:           hrAgeSec,
		LastVelocityLossPct:    vlPct,
	}, nil
}

// hrSampleAge computes sample age preferring monotonic nanoseconds when both clocks are present,
// falling back to wall-clock Unix seconds for cross-restart or external samples.
func hrSampleAge(sample model.HRSample, nowNS, nowUnixSec int64) (time.Duration, bool) {
	if nowNS > 0 && sample.TimestampNS > 0 {
		diff := nowNS - sample.TimestampNS
		if diff < 0 {
			return 0, false
		}
		return time.Duration(diff), true
	}
	if nowUnixSec > 0 && sample.RecordedAtUnixSec > 0 {
		diffSec := nowUnixSec - sample.RecordedAtUnixSec
		if diffSec < 0 {
			return 0, false
		}
		return time.Duration(diffSec) * time.Second, true
	}
	return 0, false
}

func (a *RecoveryAdvisor) tryLLMPolish(
	ctx context.Context,
	vlPct, loadKg float64,
	hrBPM, restSec int,
	ready bool,
) string {
	llmCtx, cancel := context.WithTimeout(ctx, a.cfg.LLMEnrichTimeout)
	defer cancel()

	prompt := fmt.Sprintf(
		"你是 VBT 力量训练教练。上一组负荷 %.1fkg，速度流失 %.1f%%，当前心率 %d BPM，系统建议总休息 %d 秒，当前是否可开下一组：%v。请用1到2句简洁中文给出组间恢复建议，不要修改上述数字。",
		loadKg, vlPct, hrBPM, restSec, ready,
	)
	resp, err := a.llmProv.Chat(llmCtx, llm.ChatRequest{
		Messages: []llm.Message{
			llm.TextMessage(llm.RoleSystem, "你是专业 VBT 力量训练教练，回答简短客观，绝不编造数字。"),
			llm.TextMessage(llm.RoleUser, prompt),
		},
		MaxTokens: 120,
	})
	if err != nil {
		return ""
	}
	content := strings.TrimSpace(resp.Content)
	if content == "" {
		return ""
	}
	return content
}

func buildRuleRecoveryText(vlPct, loadKg float64, hrBPM, hrThresh, recRest, elapsed int, ready bool) string {
	var b strings.Builder
	if ready {
		fmt.Fprintf(&b, "已恢复到位（建议休息 %d 秒，已休 %d 秒），可以开始下一组。", recRest, elapsed)
	} else {
		rem := recRest - elapsed
		if rem < 0 {
			rem = 0
		}
		fmt.Fprintf(&b, "上一组（%.1fkg）速度流失 %.1f%%，建议总休息 %d 秒（剩余约 %d 秒）。", loadKg, vlPct, recRest, rem)
	}
	if hrBPM > 0 {
		if hrBPM > hrThresh {
			fmt.Fprintf(&b, " 当前心率 %d BPM 仍高于恢复阈值 %d BPM，建议深呼吸待心率回落后再起杠。", hrBPM, hrThresh)
		} else {
			fmt.Fprintf(&b, " 当前心率 %d BPM 已回落至恢复区间（<= %d BPM）。", hrBPM, hrThresh)
		}
	}
	return b.String()
}
