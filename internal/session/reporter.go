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

// ReporterConfig configures cross-period comparison and optional LLM coaching summary.
type ReporterConfig struct {
	LLMSummaryTimeout time.Duration
	// Location specifies the timezone used to compute calendar-week boundaries (defaults to time.Local).
	Location *time.Location
}

// DefaultReporterConfig returns default reporter settings.
func DefaultReporterConfig() ReporterConfig {
	return ReporterConfig{
		LLMSummaryTimeout: 5 * time.Second,
		Location:          time.Local,
	}
}

// Reporter generates structured SessionReports with last-week same-exercise PeriodComparison
// and mobile-friendly Markdown summary cards.
type Reporter struct {
	cfg     ReporterConfig
	store   storage.Store
	llmProv llm.Provider
}

// NewReporter constructs a Reporter backed by store and an optional llmProv.
func NewReporter(cfg ReporterConfig, store storage.Store, llmProv llm.Provider) *Reporter {
	def := DefaultReporterConfig()
	if cfg.LLMSummaryTimeout <= 0 {
		cfg.LLMSummaryTimeout = def.LLMSummaryTimeout
	}
	if cfg.Location == nil {
		cfg.Location = def.Location
	}
	return &Reporter{
		cfg:     cfg,
		store:   store,
		llmProv: llmProv,
	}
}

type reportOverrides struct {
	hasEndedAt        bool
	endedAtNS         int64
	hasRecoveryAdvice bool
	recoveryAdvice    string
}

// Generate loads session data, computes last-week same-exercise PeriodComparison, and optionally
// renders a Markdown report card enriched with an LLM coaching note (with deterministic fallback).
func (r *Reporter) Generate(ctx context.Context, sessionID string, includeMarkdown bool) (*model.SessionReport, error) {
	return r.generateWithOverrides(ctx, sessionID, includeMarkdown, reportOverrides{})
}

func (r *Reporter) generateWithOverrides(ctx context.Context, sessionID string, includeMarkdown bool, ov reportOverrides) (*model.SessionReport, error) {
	sess, err := r.store.GetSession(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	sets, err := r.store.ListSessionSets(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	roms, err := r.store.ListSessionROM(ctx, sessionID)
	if err != nil {
		return nil, err
	}

	endedAtNS := sess.EndedAtNS
	if ov.hasEndedAt {
		endedAtNS = ov.endedAtNS
	}
	recoveryAdvice := sess.RecoveryAdvice
	if ov.hasRecoveryAdvice {
		recoveryAdvice = ov.recoveryAdvice
	}

	report := &model.SessionReport{
		SessionID:      sess.SessionID,
		StartedAtNS:    sess.StartedAtNS,
		EndedAtNS:      endedAtNS,
		Sets:           sets,
		ROMRecords:     roms,
		RecoveryAdvice: recoveryAdvice,
	}

	primary := selectPrimaryExercise(sets)
	if primary.canCompareHistory() && sess.StartedAtUnixSec > 0 {
		sinceUnix, untilUnix := lastCalendarWeekBounds(time.Unix(sess.StartedAtUnixSec, 0), r.cfg.Location)
		baselineSets, histErr := r.store.QueryHistorySets(ctx, storage.HistoryFilter{
			Exercise:           primary.exercise,
			CustomExerciseName: primary.customName,
			SinceUnixSec:       sinceUnix,
			UntilUnixSec:       untilUnix,
			ExcludeSessionID:   sessionID,
		})
		if histErr != nil {
			report.ComparisonError = "history_unavailable"
		} else {
			validBaseline := filterEffectiveSets(baselineSets)
			if len(validBaseline) > 0 {
				currMatching := filterSetsByExercise(sets, primary)
				report.Comparison = computePeriodComparison("last_week", currMatching, validBaseline)
			}
		}
	}

	if includeMarkdown {
		coachNote := r.tryLLMCoachSummary(ctx, report, primary)
		report.MarkdownSummary = renderMarkdownReport(report, primary, coachNote)
	}
	return report, nil
}

// lastCalendarWeekBounds returns the [last Monday 00:00:00, this Monday 00:00:00) Unix range
// for the calendar week immediately preceding now in loc.
func lastCalendarWeekBounds(now time.Time, loc *time.Location) (sinceUnix, untilUnix int64) {
	if loc == nil {
		loc = time.Local
	}
	t := now.In(loc)
	daysSinceMonday := (int(t.Weekday()) + 6) % 7
	thisMonday := time.Date(t.Year(), t.Month(), t.Day()-daysSinceMonday, 0, 0, 0, 0, loc)
	lastMonday := thisMonday.AddDate(0, 0, -7)
	return lastMonday.Unix(), thisMonday.Unix()
}

type exerciseKey struct {
	exercise   model.ExerciseType
	customName string
}

func makeExerciseKey(ex model.ExerciseType, customName string) exerciseKey {
	if ex == model.ExerciseCustom {
		return exerciseKey{exercise: ex, customName: strings.TrimSpace(customName)}
	}
	return exerciseKey{exercise: ex}
}

func (k exerciseKey) displayName() string {
	if k.exercise == model.ExerciseCustom && k.customName != "" {
		return fmt.Sprintf("%s:%s", k.exercise, k.customName)
	}
	return string(k.exercise)
}

func (k exerciseKey) canCompareHistory() bool {
	if k.exercise == "" {
		return false
	}
	if k.exercise == model.ExerciseCustom && k.customName == "" {
		return false
	}
	return true
}

func selectPrimaryExercise(sets []model.SetSummary) exerciseKey {
	if len(sets) == 0 {
		return exerciseKey{}
	}
	repsByEx := make(map[exerciseKey]int)
	var order []exerciseKey
	for _, s := range sets {
		key := makeExerciseKey(s.Exercise, s.CustomExerciseName)
		if _, seen := repsByEx[key]; !seen {
			order = append(order, key)
		}
		repsByEx[key] += s.EffectiveReps
	}
	bestEx := order[0]
	bestReps := repsByEx[bestEx]
	for _, ex := range order[1:] {
		if repsByEx[ex] > bestReps {
			bestEx = ex
			bestReps = repsByEx[ex]
		}
	}
	return bestEx
}

func filterSetsByExercise(sets []model.SetSummary, target exerciseKey) []model.SetSummary {
	out := make([]model.SetSummary, 0, len(sets))
	for _, s := range sets {
		if makeExerciseKey(s.Exercise, s.CustomExerciseName) == target {
			out = append(out, s)
		}
	}
	return out
}

func filterEffectiveSets(sets []model.SetSummary) []model.SetSummary {
	out := make([]model.SetSummary, 0, len(sets))
	for _, s := range sets {
		if s.EffectiveReps > 0 {
			out = append(out, s)
		}
	}
	return out
}

type periodAggregate struct {
	effectiveVolumeKg float64
	weightedMeanVel   float64
	totalReps         int
	vlCompliantSets   int
}

func aggregateSets(sets []model.SetSummary) periodAggregate {
	var agg periodAggregate
	velWeightedSum := 0.0

	for _, s := range sets {
		if s.EffectiveReps > 0 {
			agg.effectiveVolumeKg += s.LoadKg * float64(s.EffectiveReps)
			agg.totalReps += s.EffectiveReps
			velWeightedSum += s.MeanVelocityMPS * float64(s.EffectiveReps)
		}
		if s.VLTargetMet {
			agg.vlCompliantSets++
		}
	}

	if agg.totalReps > 0 {
		agg.weightedMeanVel = velWeightedSum / float64(agg.totalReps)
	}
	return agg
}

func computePeriodComparison(label string, current, baseline []model.SetSummary) *model.PeriodComparison {
	currAgg := aggregateSets(current)
	baseAgg := aggregateSets(baseline)

	comp := &model.PeriodComparison{
		BaselineLabel:          label,
		EffectiveVolumeDeltaKg: currAgg.effectiveVolumeKg - baseAgg.effectiveVolumeKg,
		VLCompliantSetsDelta:   currAgg.vlCompliantSets - baseAgg.vlCompliantSets,
	}
	if baseAgg.effectiveVolumeKg > 0 {
		comp.HasVolumeDeltaPct = true
		comp.EffectiveVolumeDeltaPct = (currAgg.effectiveVolumeKg - baseAgg.effectiveVolumeKg) / baseAgg.effectiveVolumeKg * 100.0
	}
	if currAgg.totalReps > 0 && baseAgg.totalReps > 0 {
		comp.HasMeanVelocityDelta = true
		comp.MeanVelocityDeltaMPS = currAgg.weightedMeanVel - baseAgg.weightedMeanVel
	}
	return comp
}

func (r *Reporter) tryLLMCoachSummary(ctx context.Context, report *model.SessionReport, primary exerciseKey) string {
	if r.llmProv == nil || len(report.Sets) == 0 {
		return ""
	}
	llmCtx, cancel := context.WithTimeout(ctx, r.cfg.LLMSummaryTimeout)
	defer cancel()

	agg := aggregateSets(report.Sets)
	var prompt strings.Builder
	fmt.Fprintf(&prompt, "本场训练主导动作：%s，共完成 %d 组，总有效容量 %.0f kg，加权平均向心速度 %.3f m/s，VL%% 达标 %d 组。",
		primary.displayName(), len(report.Sets), agg.effectiveVolumeKg, agg.weightedMeanVel, agg.vlCompliantSets)
	if report.Comparison != nil && (report.Comparison.HasVolumeDeltaPct || report.Comparison.HasMeanVelocityDelta) {
		var parts []string
		if report.Comparison.HasVolumeDeltaPct {
			parts = append(parts, fmt.Sprintf("有效容量变化 %+.1f%%", report.Comparison.EffectiveVolumeDeltaPct))
		} else {
			parts = append(parts, fmt.Sprintf("有效容量变化 %+.1f kg", report.Comparison.EffectiveVolumeDeltaKg))
		}
		if report.Comparison.HasMeanVelocityDelta {
			parts = append(parts, fmt.Sprintf("平均速度变化 %+.3f m/s", report.Comparison.MeanVelocityDeltaMPS))
		}
		parts = append(parts, fmt.Sprintf("VL%% 达标组数变化 %+d 组", report.Comparison.VLCompliantSetsDelta))
		fmt.Fprintf(&prompt, " 对比上周同动作：%s。", strings.Join(parts, "，"))
	}
	prompt.WriteString(" 请用 2-3 句中文总结本场表现并给出下一次训练建议。")

	resp, err := r.llmProv.Chat(llmCtx, llm.ChatRequest{
		Messages: []llm.Message{
			llm.TextMessage(llm.RoleSystem, "你是专业 VBT 力量训练教练，请严格基于提供的数据给出简洁复盘点评。"),
			llm.TextMessage(llm.RoleUser, prompt.String()),
		},
		MaxTokens: 200,
	})
	if err != nil {
		return ""
	}
	return strings.TrimSpace(resp.Content)
}

func renderMarkdownReport(report *model.SessionReport, primary exerciseKey, coachNote string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# 训练战报 `%s`\n\n", report.SessionID)

	agg := aggregateSets(report.Sets)
	totalReps := 0
	for _, s := range report.Sets {
		totalReps += s.EffectiveReps
	}

	b.WriteString("## 本场概览\n")
	if primary.exercise != "" {
		fmt.Fprintf(&b, "- **主导动作**：`%s`\n", primary.displayName())
	}
	fmt.Fprintf(&b, "- **完成组数 / 有效次数**：%d 组 / %d 次\n", len(report.Sets), totalReps)
	fmt.Fprintf(&b, "- **总有效容量**：%.1f kg\n", agg.effectiveVolumeKg)
	fmt.Fprintf(&b, "- **加权平均速度**：%.3f m/s\n", agg.weightedMeanVel)
	fmt.Fprintf(&b, "- **VL%% 达标组数**：%d / %d\n\n", agg.vlCompliantSets, len(report.Sets))

	if len(report.Sets) > 0 {
		b.WriteString("## 各组 VBT 明细\n")
		b.WriteString("| 组次 | 动作 | 负荷 (kg) | 有效次数 | 均速 (m/s) | 峰速 (m/s) | VL% | 达标 |\n")
		b.WriteString("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
		for _, s := range report.Sets {
			status := "⚠️"
			if s.VLTargetMet {
				status = "✅"
			}
			exLabel := makeExerciseKey(s.Exercise, s.CustomExerciseName).displayName()
			fmt.Fprintf(&b, "| %d | %s | %.1f | %d | %.3f | %.3f | %.1f%% | %s |\n",
				s.SetIndex, exLabel, s.LoadKg, s.EffectiveReps,
				s.MeanVelocityMPS, s.PeakVelocityMPS, s.VelocityLossPct, status)
		}
		b.WriteString("\n")
	}

	if len(report.ROMRecords) > 0 {
		minKnee := math.Inf(1)
		minDepth := math.Inf(1)
		symSum := 0.0
		symCount := 0
		for _, r := range report.ROMRecords {
			if r.HasValid(model.ROMValidLeftKnee) && r.LeftKneeDeg < minKnee {
				minKnee = r.LeftKneeDeg
			}
			if r.HasValid(model.ROMValidRightKnee) && r.RightKneeDeg < minKnee {
				minKnee = r.RightKneeDeg
			}
			if r.HasValid(model.ROMValidSquatDepth) && r.SquatDepthM < minDepth {
				minDepth = r.SquatDepthM
			}
			if r.HasValid(model.ROMValidSymmetry) {
				symSum += r.SymmetryScore
				symCount++
			}
		}
		hasAnyROM := !math.IsInf(minKnee, 1) || !math.IsInf(minDepth, 1) || symCount > 0
		if hasAnyROM {
			b.WriteString("## ROM 关节活动度摘要\n")
			if !math.IsInf(minKnee, 1) {
				fmt.Fprintf(&b, "- **最小膝关节角度**：%.1f°\n", minKnee)
			}
			if !math.IsInf(minDepth, 1) {
				fmt.Fprintf(&b, "- **最深深蹲深度**：%.3f m（负值表示低于平行线）\n", minDepth)
			}
			if symCount > 0 {
				fmt.Fprintf(&b, "- **平均左右对称性**：%.1f / 100\n", symSum/float64(symCount))
			}
			b.WriteString("\n")
		}
	}

	b.WriteString("## 跨周期趋势对比\n")
	switch {
	case report.Comparison != nil:
		fmt.Fprintf(&b, "- **对比基准**：上周同动作（`%s`）\n", report.Comparison.BaselineLabel)
		if report.Comparison.HasVolumeDeltaPct {
			fmt.Fprintf(&b, "- **有效容量变化**：`%+.1f%%`\n", report.Comparison.EffectiveVolumeDeltaPct)
		} else {
			fmt.Fprintf(&b, "- **有效容量变化**：`%+.1f kg`（上周有效容量为 0，无百分比基准）\n", report.Comparison.EffectiveVolumeDeltaKg)
		}
		if report.Comparison.HasMeanVelocityDelta {
			fmt.Fprintf(&b, "- **平均向心速度趋势**：`%+.3f m/s`\n", report.Comparison.MeanVelocityDeltaMPS)
		} else {
			b.WriteString("- **平均向心速度趋势**：暂无可比数据\n")
		}
		fmt.Fprintf(&b, "- **VL%% 达标组数变化**：`%+d 组`\n\n", report.Comparison.VLCompliantSetsDelta)
	case report.ComparisonError != "":
		b.WriteString("- 历史对比暂不可用（历史数据查询失败）。\n\n")
	default:
		b.WriteString("- 暂无上周同动作有效历史记录，本场已记为后续对比基准。\n\n")
	}

	if report.RecoveryAdvice != "" {
		fmt.Fprintf(&b, "## 组间恢复记录\n%s\n\n", report.RecoveryAdvice)
	}

	b.WriteString("## 教练点评\n")
	if coachNote != "" {
		b.WriteString(coachNote)
		b.WriteString("\n")
	} else {
		b.WriteString("本场数据已归档。下次训练继续以目标速度区间与 VL% 阈值控制神经疲劳。\n")
	}
	return b.String()
}
