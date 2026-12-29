package coach

import (
	"math"
	"strings"
	"testing"

	"github.com/ekreke/mini-vbt/internal/model"
)

func TestPrescribeNextSet_TargetZones(t *testing.T) {
	tests := []struct {
		name     string
		minV     float64
		maxV     float64
		wantZone string
	}{
		{name: "heavy strength", minV: 0.30, maxV: 0.50, wantZone: TargetZoneStrengthHeavy},
		{name: "boundary 0.50", minV: 0.50, maxV: 0.50, wantZone: TargetZoneStrengthHeavy},
		{name: "hypertrophy strength", minV: 0.50, maxV: 0.75, wantZone: TargetZoneHypertrophyStrength},
		{name: "boundary 0.75", minV: 0.75, maxV: 0.75, wantZone: TargetZoneHypertrophyStrength},
		{name: "power speed", minV: 0.80, maxV: 1.05, wantZone: TargetZonePowerSpeed},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := model.DefaultTrainingSetConfig()
			cfg.TargetMinVelocityMPS = tc.minV
			cfg.TargetMaxVelocityMPS = tc.maxV

			sum := model.SetSummary{
				SetIndex:        1,
				Exercise:        model.ExerciseSquat,
				LoadKg:          80,
				EffectiveReps:   5,
				MeanVelocityMPS: (tc.minV + tc.maxV) * 0.5,
				VelocityLossPct: 12,
			}

			got := PrescribeNextSet(cfg, sum, nil, nil)
			if got.TargetZone != tc.wantZone {
				t.Fatalf("TargetZone = %q, want %q", got.TargetZone, tc.wantZone)
			}
		})
	}
}

func TestPrescribeNextSet_FastSetIncreasesLoad(t *testing.T) {
	t.Run("below 80kg increases by 2.5kg", func(t *testing.T) {
		cfg := model.DefaultTrainingSetConfig()
		cfg.LoadKg = 60
		cfg.TargetMinVelocityMPS = 0.50
		cfg.TargetMaxVelocityMPS = 0.75
		cfg.VelocityLossThresholdPct = 20

		sum := model.SetSummary{
			SetIndex:        1,
			Exercise:        model.ExerciseSquat,
			LoadKg:          60,
			EffectiveReps:   5,
			MeanVelocityMPS: 0.86, // > 0.75 + 0.08
			VelocityLossPct: 8.0,  // < 0.65 * 20 (13.0)
		}

		got := PrescribeNextSet(cfg, sum, nil, nil)
		if got.SuggestedLoadKg != 62.5 || got.DeltaLoadKg != 2.5 {
			t.Fatalf("got load=%.1f delta=%.1f, want load=62.5 delta=2.5", got.SuggestedLoadKg, got.DeltaLoadKg)
		}
		if got.HealthAdjusted {
			t.Fatal("expected HealthAdjusted=false")
		}
		if got.Confidence != "high" {
			t.Fatalf("Confidence = %q, want high", got.Confidence)
		}
		if !strings.Contains(got.Rationale, "加重") {
			t.Fatalf("expected Chinese rationale mentioning load increase, got %q", got.Rationale)
		}
	})

	t.Run("at or above 80kg increases by 5.0kg", func(t *testing.T) {
		cfg := model.DefaultTrainingSetConfig()
		cfg.LoadKg = 100
		cfg.TargetMinVelocityMPS = 0.50
		cfg.TargetMaxVelocityMPS = 0.75
		cfg.VelocityLossThresholdPct = 20

		sum := model.SetSummary{
			SetIndex:        1,
			Exercise:        model.ExerciseSquat,
			LoadKg:          100,
			EffectiveReps:   5,
			MeanVelocityMPS: 0.85,
			VelocityLossPct: 10.0,
		}

		got := PrescribeNextSet(cfg, sum, nil, nil)
		if got.SuggestedLoadKg != 105.0 || got.DeltaLoadKg != 5.0 {
			t.Fatalf("got load=%.1f delta=%.1f, want load=105.0 delta=5.0", got.SuggestedLoadKg, got.DeltaLoadKg)
		}
	})

	t.Run("fast velocity but high VL keeps load", func(t *testing.T) {
		cfg := model.DefaultTrainingSetConfig()
		cfg.LoadKg = 80
		cfg.VelocityLossThresholdPct = 20

		sum := model.SetSummary{
			SetIndex:        1,
			Exercise:        model.ExerciseSquat,
			LoadKg:          80,
			EffectiveReps:   6,
			MeanVelocityMPS: 0.86,
			VelocityLossPct: 15.0, // >= 0.65 * 20
		}

		got := PrescribeNextSet(cfg, sum, nil, nil)
		if got.SuggestedLoadKg != 80.0 || got.DeltaLoadKg != 0 {
			t.Fatalf("expected load kept at 80.0, got %.1f (delta %.1f)", got.SuggestedLoadKg, got.DeltaLoadKg)
		}
	})
}

func TestPrescribeNextSet_SlowOrHighVLDecreasesLoadAndFloorsAt20Kg(t *testing.T) {
	t.Run("moderately slow decreases by 5kg", func(t *testing.T) {
		cfg := model.DefaultTrainingSetConfig()
		cfg.LoadKg = 90
		cfg.TargetMinVelocityMPS = 0.50
		cfg.TargetMaxVelocityMPS = 0.75
		cfg.VelocityLossThresholdPct = 20

		sum := model.SetSummary{
			SetIndex:        2,
			Exercise:        model.ExerciseSquat,
			LoadKg:          90,
			EffectiveReps:   5,
			MeanVelocityMPS: 0.42, // < 0.50 - 0.05, >= 0.50 - 0.15
			VelocityLossPct: 18.0,
		}

		got := PrescribeNextSet(cfg, sum, nil, nil)
		if got.SuggestedLoadKg != 85.0 || got.DeltaLoadKg != -5.0 {
			t.Fatalf("got load=%.1f delta=%.1f, want load=85.0 delta=-5.0", got.SuggestedLoadKg, got.DeltaLoadKg)
		}
		if got.SuggestedRestSec != 150 {
			t.Fatalf("SuggestedRestSec = %d, want 150", got.SuggestedRestSec)
		}
	})

	t.Run("very slow decreases by 10kg", func(t *testing.T) {
		cfg := model.DefaultTrainingSetConfig()
		cfg.LoadKg = 100
		cfg.TargetMinVelocityMPS = 0.50
		cfg.TargetMaxVelocityMPS = 0.75
		cfg.VelocityLossThresholdPct = 20

		sum := model.SetSummary{
			SetIndex:        2,
			Exercise:        model.ExerciseSquat,
			LoadKg:          100,
			EffectiveReps:   4,
			MeanVelocityMPS: 0.32, // < 0.50 - 0.15
			VelocityLossPct: 22.0,
		}

		got := PrescribeNextSet(cfg, sum, nil, nil)
		if got.SuggestedLoadKg != 90.0 || got.DeltaLoadKg != -10.0 {
			t.Fatalf("got load=%.1f delta=%.1f, want load=90.0 delta=-10.0", got.SuggestedLoadKg, got.DeltaLoadKg)
		}
		if got.SuggestedRestSec != 180 {
			t.Fatalf("SuggestedRestSec = %d, want 180", got.SuggestedRestSec)
		}
	})

	t.Run("excessive VL triggers decrease and high rest", func(t *testing.T) {
		cfg := model.DefaultTrainingSetConfig()
		cfg.LoadKg = 70
		cfg.VelocityLossThresholdPct = 20

		sum := model.SetSummary{
			SetIndex:        3,
			Exercise:        model.ExerciseBenchPress,
			LoadKg:          70,
			EffectiveReps:   8,
			MeanVelocityMPS: 0.55,
			VelocityLossPct: 30.0, // >= 20 + 8
		}

		got := PrescribeNextSet(cfg, sum, nil, nil)
		if got.SuggestedLoadKg != 65.0 || got.DeltaLoadKg != -5.0 {
			t.Fatalf("got load=%.1f delta=%.1f, want load=65.0 delta=-5.0", got.SuggestedLoadKg, got.DeltaLoadKg)
		}
		if got.SuggestedRestSec != 240 {
			t.Fatalf("SuggestedRestSec = %d, want 240", got.SuggestedRestSec)
		}
	})

	t.Run("floors at 20kg barbell weight", func(t *testing.T) {
		cfg := model.DefaultTrainingSetConfig()
		cfg.LoadKg = 22.5
		cfg.TargetMinVelocityMPS = 0.50
		cfg.TargetMaxVelocityMPS = 0.75
		cfg.VelocityLossThresholdPct = 20

		sum := model.SetSummary{
			SetIndex:        1,
			Exercise:        model.ExerciseOverheadPress,
			LoadKg:          22.5,
			EffectiveReps:   5,
			MeanVelocityMPS: 0.30,
			VelocityLossPct: 32.0,
		}

		got := PrescribeNextSet(cfg, sum, nil, nil)
		if got.SuggestedLoadKg != 20.0 {
			t.Fatalf("SuggestedLoadKg = %.1f, want 20.0 floor", got.SuggestedLoadKg)
		}
		if math.Abs(got.DeltaLoadKg-(-2.5)) > 1e-9 {
			t.Fatalf("DeltaLoadKg = %.2f, want -2.5", got.DeltaLoadKg)
		}
	})
}

func TestPrescribeNextSet_LowReadinessOverride(t *testing.T) {
	cfg := model.DefaultTrainingSetConfig()
	cfg.LoadKg = 100
	cfg.TargetMinVelocityMPS = 0.50
	cfg.TargetMaxVelocityMPS = 0.75
	cfg.VelocityLossThresholdPct = 20

	fastSet := model.SetSummary{
		SetIndex:        1,
		Exercise:        model.ExerciseSquat,
		LoadKg:          100,
		EffectiveReps:   5,
		MeanVelocityMPS: 0.88,
		VelocityLossPct: 5.0,
	}

	t.Run("readiness 52 caps load increase and cuts 2.5kg plus 30s rest", func(t *testing.T) {
		baseline := PrescribeNextSet(cfg, fastSet, nil, nil)
		if baseline.DeltaLoadKg <= 0 {
			t.Fatalf("expected positive baseline delta, got %.1f", baseline.DeltaLoadKg)
		}

		got := PrescribeNextSet(cfg, fastSet, nil, &ReadinessContext{
			Available:      true,
			ReadinessScore: 52,
			ReadinessLevel: "low",
			LatestHRBPM:    112,
		})
		if !got.HealthAdjusted {
			t.Fatal("expected HealthAdjusted=true")
		}
		if got.DeltaLoadKg > 0 {
			t.Fatalf("expected load increase capped, got delta=%.1f", got.DeltaLoadKg)
		}
		if got.SuggestedLoadKg != 97.5 || got.DeltaLoadKg != -2.5 {
			t.Fatalf("got load=%.1f delta=%.1f, want load=97.5 delta=-2.5", got.SuggestedLoadKg, got.DeltaLoadKg)
		}
		if got.SuggestedRestSec != baseline.SuggestedRestSec+30 {
			t.Fatalf("SuggestedRestSec = %d, want %d", got.SuggestedRestSec, baseline.SuggestedRestSec+30)
		}
		if !strings.Contains(got.Rationale, "恢复度偏低") {
			t.Fatalf("expected Chinese health readiness explanation in Rationale, got %q", got.Rationale)
		}
	})

	t.Run("readiness 40 cuts 5.0kg", func(t *testing.T) {
		got := PrescribeNextSet(cfg, fastSet, nil, &ReadinessContext{
			Available:      true,
			ReadinessScore: 40,
			ReadinessLevel: "poor",
		})
		if !got.HealthAdjusted {
			t.Fatal("expected HealthAdjusted=true")
		}
		if got.SuggestedLoadKg != 95.0 || got.DeltaLoadKg != -5.0 {
			t.Fatalf("got load=%.1f delta=%.1f, want load=95.0 delta=-5.0", got.SuggestedLoadKg, got.DeltaLoadKg)
		}
	})

	t.Run("good readiness does not adjust", func(t *testing.T) {
		got := PrescribeNextSet(cfg, fastSet, nil, &ReadinessContext{
			Available:      true,
			ReadinessScore: 78,
			ReadinessLevel: "good",
		})
		if got.HealthAdjusted {
			t.Fatal("expected HealthAdjusted=false for score >= 60")
		}
		if got.SuggestedLoadKg != 105.0 {
			t.Fatalf("SuggestedLoadKg = %.1f, want 105.0", got.SuggestedLoadKg)
		}
	})
}

func TestPrescribeNextSet_HistoryCumulativeRestAndFatigueTrend(t *testing.T) {
	cfg := model.DefaultTrainingSetConfig()
	cfg.LoadKg = 80
	cfg.TargetMinVelocityMPS = 0.50
	cfg.TargetMaxVelocityMPS = 0.75
	cfg.VelocityLossThresholdPct = 20

	history := []model.SetSummary{
		{SetIndex: 1, Exercise: model.ExerciseSquat, LoadKg: 80, EffectiveReps: 5, MeanVelocityMPS: 0.72, VelocityLossPct: 10},
		{SetIndex: 2, Exercise: model.ExerciseSquat, LoadKg: 80, EffectiveReps: 5, MeanVelocityMPS: 0.67, VelocityLossPct: 12},
		{SetIndex: 3, Exercise: model.ExerciseSquat, LoadKg: 80, EffectiveReps: 5, MeanVelocityMPS: 0.63, VelocityLossPct: 14},
	}
	current := model.SetSummary{
		SetIndex:        4,
		Exercise:        model.ExerciseSquat,
		LoadKg:          80,
		EffectiveReps:   5,
		MeanVelocityMPS: 0.58, // ~19.4% drop vs set 1
		VelocityLossPct: 15.0, // base rest 150s -> bumped to 180s due to >=4 sets
	}

	got := PrescribeNextSet(cfg, current, history, nil)
	if got.SuggestedRestSec != 180 {
		t.Fatalf("SuggestedRestSec = %d, want 180 with cumulative set fatigue bump", got.SuggestedRestSec)
	}
	if !strings.Contains(got.Rationale, "组间疲劳趋势") || !strings.Contains(got.Rationale, "累积疲劳明显") {
		t.Fatalf("expected inter-set fatigue trend in Rationale, got %q", got.Rationale)
	}
}
