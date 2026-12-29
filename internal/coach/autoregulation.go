package coach

import (
	"fmt"
	"math"
	"strings"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	standardBarbellFloorKg = 20.0
	plateIncrementKg       = 2.5
	heavyLoadThresholdKg   = 80.0
	lowReadinessThreshold  = 60
	veryLowReadinessScore  = 45
)

// PrescribeNextSet computes a deterministic sports-science VBT load and rest prescription
// for the upcoming set, optionally modulated by prior set history and biometric readiness.
func PrescribeNextSet(
	cfg model.TrainingSetConfig,
	summary model.SetSummary,
	history []model.SetSummary,
	readiness *ReadinessContext,
) LoadPrescription {
	exercise := summary.Exercise
	if exercise == "" {
		exercise = cfg.Exercise
	}
	customName := strings.TrimSpace(summary.CustomExerciseName)
	if customName == "" {
		customName = strings.TrimSpace(cfg.CustomExerciseName)
	}

	currentLoad := summary.LoadKg
	if currentLoad <= 0 && cfg.LoadKg > 0 {
		currentLoad = cfg.LoadKg
	}
	if math.IsNaN(currentLoad) || math.IsInf(currentLoad, 0) || currentLoad < 0 {
		currentLoad = 0
	}

	targetMin := cfg.TargetMinVelocityMPS
	targetMax := cfg.TargetMaxVelocityMPS
	if targetMin <= 0 && targetMax <= 0 {
		def := model.DefaultTrainingSetConfig()
		targetMin = def.TargetMinVelocityMPS
		targetMax = def.TargetMaxVelocityMPS
	} else if targetMax <= 0 {
		targetMax = targetMin + 0.25
	} else if targetMin > targetMax {
		targetMin, targetMax = targetMax, targetMin
	}

	vlThreshold := cfg.VelocityLossThresholdPct
	if vlThreshold <= 0 || math.IsNaN(vlThreshold) || math.IsInf(vlThreshold, 0) {
		vlThreshold = model.DefaultTrainingSetConfig().VelocityLossThresholdPct
	}

	meanVel := summary.MeanVelocityMPS
	if math.IsNaN(meanVel) || math.IsInf(meanVel, 0) || meanVel < 0 {
		meanVel = 0
	}
	vlPct := summary.VelocityLossPct
	if math.IsNaN(vlPct) || math.IsInf(vlPct, 0) || vlPct < 0 {
		vlPct = 0
	}

	targetZone := classifyTargetZone(targetMin, targetMax)
	priorSameExercise, totalSets := analyzeHistory(exercise, customName, summary, history)
	restSec := computeSuggestedRestSec(vlPct, totalSets, targetZone)
	confidence := evaluatePrescriptionConfidence(summary)

	suggestedLoad := currentLoad
	var reasons []string

	// Evaluate core VBT velocity and velocity-loss rules.
	if summary.EffectiveReps <= 0 && meanVel <= 0 {
		reasons = append(reasons, fmt.Sprintf("本组有效次数不足（目标区间 %.2f-%.2f m/s），建议维持当前 %.1f kg", targetMin, targetMax, currentLoad))
	} else if meanVel > targetMax+0.08 && vlPct < 0.65*vlThreshold {
		// Significantly faster than target zone ceiling with low intra-set fatigue -> increase load.
		step := plateIncrementKg
		if currentLoad >= heavyLoadThresholdKg {
			step = 5.0
		}
		suggestedLoad = roundToPlate(currentLoad + step)
		if suggestedLoad <= currentLoad {
			suggestedLoad = roundToPlate(currentLoad) + plateIncrementKg
		}
		reasons = append(reasons, fmt.Sprintf(
			"本组均速 %.2f m/s 明显快于目标上限 %.2f m/s，且速度衰减仅 %.1f%%（低于阈值 %.0f%% 的 65%%），建议加重至 %.1f kg",
			meanVel, targetMax, vlPct, vlThreshold, suggestedLoad,
		))
	} else if (meanVel > 0 && meanVel < targetMin-0.05) || vlPct >= vlThreshold+8.0 {
		// Below velocity floor or excessive velocity loss -> reduce load to protect bar speed and technique.
		drop := 5.0
		if (meanVel > 0 && meanVel < targetMin-0.15) || vlPct >= vlThreshold+15.0 {
			drop = 10.0
		}
		suggestedLoad = applyLoadReduction(currentLoad, drop)
		if meanVel > 0 && meanVel < targetMin-0.05 && vlPct >= vlThreshold+8.0 {
			reasons = append(reasons, fmt.Sprintf(
				"本组均速 %.2f m/s 低于目标下限 %.2f m/s，且速度衰减 %.1f%% 明显超过阈值 %.0f%%，建议减重至 %.1f kg",
				meanVel, targetMin, vlPct, vlThreshold, suggestedLoad,
			))
		} else if meanVel > 0 && meanVel < targetMin-0.05 {
			reasons = append(reasons, fmt.Sprintf(
				"本组均速 %.2f m/s 低于目标下限 %.2f m/s，负荷偏重，建议减重至 %.1f kg",
				meanVel, targetMin, suggestedLoad,
			))
		} else {
			reasons = append(reasons, fmt.Sprintf(
				"本组速度衰减 %.1f%% 明显超过阈值 %.0f%%，神经肌肉疲劳偏高，建议减重至 %.1f kg",
				vlPct, vlThreshold, suggestedLoad,
			))
		}
	} else {
		reasons = append(reasons, fmt.Sprintf(
			"本组均速 %.2f m/s 与速度衰减 %.1f%% 匹配目标区间（%.2f-%.2f m/s），建议维持 %.1f kg",
			meanVel, vlPct, targetMin, targetMax, currentLoad,
		))
	}

	// Apply biometric readiness safeguard when recovery status is low.
	healthAdjusted := false
	if readiness != nil && readiness.Available && readiness.ReadinessScore > 0 && readiness.ReadinessScore < lowReadinessThreshold {
		healthAdjusted = true
		cappedIncrease := suggestedLoad > currentLoad
		if cappedIncrease {
			suggestedLoad = currentLoad
		}

		// Apply conservative load reduction based on readiness severity while respecting the barbell floor.
		extraDrop := plateIncrementKg
		if readiness.ReadinessScore < veryLowReadinessScore {
			extraDrop = 5.0
		}
		baseForDrop := suggestedLoad
		reduced := applyLoadReduction(baseForDrop, extraDrop)
		if reduced < suggestedLoad {
			suggestedLoad = reduced
		}

		restSec += 30

		healthDetail := fmt.Sprintf("恢复度偏低（评分 %d/100）", readiness.ReadinessScore)
		if readiness.LatestHRBPM > 0 {
			healthDetail += fmt.Sprintf("，当前心率 %d bpm", readiness.LatestHRBPM)
		}
		if readiness.IsStale {
			healthDetail += "（健康数据略旧）"
		}
		if cappedIncrease {
			reasons = append(reasons, fmt.Sprintf("%s，已取消加重并保守微调至 %.1f kg，组间休息延长至 %d 秒", healthDetail, suggestedLoad, restSec))
		} else if suggestedLoad < baseForDrop {
			reasons = append(reasons, fmt.Sprintf("%s，已保守微调负荷至 %.1f kg 并将组间休息延长至 %d 秒", healthDetail, suggestedLoad, restSec))
		} else {
			reasons = append(reasons, fmt.Sprintf("%s，已保持安全负荷 %.1f kg 并将组间休息延长至 %d 秒", healthDetail, suggestedLoad, restSec))
		}
	}

	// Append inter-set fatigue trend when prior sets of the same exercise exist.
	if trendNote := buildFatigueTrendNote(priorSameExercise, meanVel); trendNote != "" {
		reasons = append(reasons, trendNote)
	}

	deltaLoad := round2(suggestedLoad - currentLoad)

	return LoadPrescription{
		Exercise:                exercise,
		CustomExerciseName:      customName,
		CurrentLoadKg:           round2(currentLoad),
		SuggestedLoadKg:         round2(suggestedLoad),
		DeltaLoadKg:             deltaLoad,
		SuggestedRestSec:        restSec,
		TargetMinVelocityMPS:    round2(targetMin),
		TargetMaxVelocityMPS:    round2(targetMax),
		AchievedMeanVelocityMPS: round2(meanVel),
		VelocityLossPct:         round2(vlPct),
		TargetZone:              targetZone,
		Rationale:               strings.Join(reasons, "；") + "。",
		Confidence:              confidence,
		HealthAdjusted:          healthAdjusted,
		Applied:                 false,
	}
}

// classifyTargetZone maps target velocity bounds to a VBT adaptation zone using the target midpoint.
func classifyTargetZone(targetMin, targetMax float64) string {
	refVel := (targetMin + targetMax) * 0.5
	switch {
	case refVel <= 0.50:
		return TargetZoneStrengthHeavy
	case refVel <= 0.75:
		return TargetZoneHypertrophyStrength
	default:
		return TargetZonePowerSpeed
	}
}

// computeSuggestedRestSec maps intra-set velocity loss, cumulative session volume, and zone onto
// standard sports-science rest tiers (90 / 120 / 150 / 180 / 240 seconds).
func computeSuggestedRestSec(vlPct float64, totalSets int, targetZone string) int {
	tiers := []int{90, 120, 150, 180, 240}
	idx := 0
	switch {
	case vlPct >= 30.0:
		idx = 4
	case vlPct >= 20.0:
		idx = 3
	case vlPct >= 12.0:
		idx = 2
	case vlPct >= 6.0:
		idx = 1
	default:
		idx = 0
	}

	// Cumulative fatigue across later sets steps up one rest tier.
	if totalSets >= 4 && idx < len(tiers)-1 {
		idx++
	}
	// Heavy maximal-strength sets require at least 150 seconds for CNS and phosphocreatine recovery.
	if targetZone == TargetZoneStrengthHeavy && idx < 2 {
		idx = 2
	}
	return tiers[idx]
}

// analyzeHistory extracts prior sets of the same exercise and counts total completed sets without double-counting summary.
func analyzeHistory(
	exercise model.ExerciseType,
	customName string,
	summary model.SetSummary,
	history []model.SetSummary,
) ([]model.SetSummary, int) {
	if len(history) == 0 {
		return nil, 1
	}

	priorSame := make([]model.SetSummary, 0, len(history))
	summaryIncluded := false
	for _, s := range history {
		if summary.SetIndex > 0 && s.SetIndex == summary.SetIndex && sameExercise(s.Exercise, s.CustomExerciseName, exercise, customName) {
			summaryIncluded = true
			continue
		}
		if sameExercise(s.Exercise, s.CustomExerciseName, exercise, customName) {
			priorSame = append(priorSame, s)
		}
	}

	totalSets := len(history)
	if !summaryIncluded {
		totalSets++
	}
	return priorSame, totalSets
}

func sameExercise(a model.ExerciseType, aCustom string, b model.ExerciseType, bCustom string) bool {
	if a != b {
		return false
	}
	if a == model.ExerciseCustom {
		return strings.EqualFold(strings.TrimSpace(aCustom), strings.TrimSpace(bCustom))
	}
	return true
}

func buildFatigueTrendNote(priorSame []model.SetSummary, currentMeanVel float64) string {
	if len(priorSame) == 0 || currentMeanVel <= 0 {
		return ""
	}

	// Use the earliest valid prior set of the same exercise as the session baseline.
	var baselineVel float64
	for _, s := range priorSame {
		if s.MeanVelocityMPS > 0 {
			baselineVel = s.MeanVelocityMPS
			break
		}
	}
	if baselineVel <= 0 {
		return ""
	}

	driftPct := ((currentMeanVel - baselineVel) / baselineVel) * 100.0
	velDelta := currentMeanVel - baselineVel
	totalSameSets := len(priorSame) + 1

	switch {
	case driftPct <= -8.0 || velDelta <= -0.05:
		return fmt.Sprintf("组间疲劳趋势：同动作第 %d 组均速较首组下降 %.1f%%，累积疲劳明显", totalSameSets, math.Abs(driftPct))
	case driftPct >= 5.0 || velDelta >= 0.04:
		return fmt.Sprintf("组间疲劳趋势：同动作第 %d 组均速较首组提升 %.1f%%，神经激活状态良好", totalSameSets, driftPct)
	default:
		return fmt.Sprintf("组间疲劳趋势：同动作共 %d 组均速波动 %.1f%%，输出保持稳定", totalSameSets, driftPct)
	}
}

func evaluatePrescriptionConfidence(summary model.SetSummary) string {
	if summary.EffectiveReps >= 3 && summary.MeanVelocityMPS > 0 {
		return "high"
	}
	if summary.EffectiveReps >= 1 && summary.MeanVelocityMPS > 0 {
		return "medium"
	}
	return "low"
}

func roundToPlate(kg float64) float64 {
	return math.Round(kg/plateIncrementKg) * plateIncrementKg
}

// applyLoadReduction subtracts dropKg, rounds to the nearest 2.5 kg plate step, and enforces
// the 20.0 kg standard barbell floor whenever currentLoadKg is at or above 20.0 kg.
func applyLoadReduction(currentLoadKg, dropKg float64) float64 {
	if currentLoadKg <= 0 {
		return 0
	}
	next := roundToPlate(currentLoadKg - dropKg)
	if currentLoadKg >= standardBarbellFloorKg {
		if next < standardBarbellFloorKg {
			next = standardBarbellFloorKg
		}
	} else if next < 0 {
		next = 0
	}
	return next
}

func round2(v float64) float64 {
	return math.Round(v*100.0) / 100.0
}
