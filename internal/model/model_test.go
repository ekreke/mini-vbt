package model

import (
	"encoding/json"
	"math"
	"testing"
)

func TestPixelFormat_FrameBytes(t *testing.T) {
	got, err := PixelFormatRGB24.FrameBytes(640, 480)
	if err != nil || got != 640*480*3 {
		t.Fatalf("rgb24 640x480: got (%d, %v), want (%d, nil)", got, err, 640*480*3)
	}

	got, err = PixelFormatNV12.FrameBytes(640, 480)
	if err != nil || got != 640*480*3/2 {
		t.Fatalf("nv12 640x480: got (%d, %v), want (%d, nil)", got, err, 640*480*3/2)
	}

	if _, err := PixelFormatNV12.FrameBytes(641, 480); err == nil {
		t.Fatalf("expected error for odd nv12 width")
	}
	if _, err := PixelFormatUnknown.FrameBytes(640, 480); err == nil {
		t.Fatalf("expected error for unknown pixel format")
	}
	// Overflow and board memory budget checks.
	if _, err := PixelFormatRGB24.FrameBytes(math.MaxInt, 2); err == nil {
		t.Fatalf("expected error for overflowing dimensions")
	}
	if _, err := PixelFormatRGB24.FrameBytes(4096, 4096); err == nil {
		t.Fatalf("expected error when rgb24 frame exceeds MaxFrameBytes (48 MiB > 32 MiB)")
	}
	if _, err := PixelFormatRGB24.FrameBytes(MaxFrameWidth+1, 480); err == nil {
		t.Fatalf("expected error when width exceeds MaxFrameWidth")
	}
}

func TestCameraTiltCalibration_GravityEstimationAndCorrection(t *testing.T) {
	cases := []struct {
		name     string
		pitchDeg float64
		rollDeg  float64
		trueDZ   float64
	}{
		{name: "level", pitchDeg: 0, rollDeg: 0, trueDZ: 0.65},
		{name: "upward_pitch_10deg", pitchDeg: 10, rollDeg: 0, trueDZ: 0.65},
		{name: "side_roll_5deg", pitchDeg: 0, rollDeg: 5, trueDZ: 0.65},
		{name: "combined_pitch_12_roll_neg7", pitchDeg: 12, rollDeg: -7, trueDZ: 0.80},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			pitchRad := tc.pitchDeg * math.Pi / 180.0
			rollRad := tc.rollDeg * math.Pi / 180.0
			gUnit := GravityUnitFromTilt(pitchRad, rollRad)

			samples := make([]IMUSample, 20)
			for i := range samples {
				samples[i] = IMUSample{
					TimestampNS: int64(i * 10_000_000),
					AccelMPS2: Vec3{
						X: gUnit.X * GravityMPS2,
						Y: gUnit.Y * GravityMPS2,
						Z: gUnit.Z * GravityMPS2,
					},
				}
			}

			cal, err := EstimateTiltFromGravity(samples, 999)
			if err != nil {
				t.Fatalf("EstimateTiltFromGravity failed: %v", err)
			}
			if !cal.Valid {
				t.Fatalf("expected calibration to be valid")
			}
			if math.Abs(cal.PitchDeg()-tc.pitchDeg) > 1e-6 {
				t.Fatalf("pitch deg got %.6f, want %.6f", cal.PitchDeg(), tc.pitchDeg)
			}
			if math.Abs(cal.RollDeg()-tc.rollDeg) > 1e-6 {
				t.Fatalf("roll deg got %.6f, want %.6f", cal.RollDeg(), tc.rollDeg)
			}

			// Simulate a pure world +Z vertical barbell lift of trueDZ meters projected onto tilted image plane.
			dxImg := tc.trueDZ * math.Cos(pitchRad) * math.Sin(rollRad)
			dyImgUp := tc.trueDZ * math.Cos(pitchRad) * math.Cos(rollRad)

			gotDZ := cal.CorrectVerticalDisplacement(dxImg, dyImgUp)
			relErr := math.Abs(gotDZ-tc.trueDZ) / tc.trueDZ
			if relErr > 1e-6 {
				t.Fatalf("corrected vertical displacement got %.6f, want %.6f (relErr=%.6f)", gotDZ, tc.trueDZ, relErr)
			}
		})
	}
}

func TestConfigs_Validation(t *testing.T) {
	cfg := DefaultTrainingSetConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("default training set config should be valid: %v", err)
	}

	bad := cfg
	bad.PlateDiameterM = 0
	if err := bad.Validate(); err == nil {
		t.Fatalf("expected error for zero plate diameter")
	}

	appCfg := DefaultAppConfig()
	if err := appCfg.Validate(); err != nil {
		t.Fatalf("default app config should be valid: %v", err)
	}

	badApp := appCfg
	badApp.HALMode = HALModeReplay
	badApp.ReplayDir = ""
	if badApp.Validate() == nil {
		t.Fatalf("expected error for empty replay_dir in replay mode")
	}

	badLLM := appCfg
	badLLM.LLM.Provider = LLMProviderOpenAICompat
	badLLM.LLM.BaseURL = ""
	if err := badLLM.Validate(); err == nil {
		t.Fatalf("expected error for empty llm.base_url in openai_compat mode")
	}
}

func TestSessionReport_JSONRoundTrip(t *testing.T) {
	orig := SessionReport{
		SessionID:   "sess-001",
		StartedAtNS: 1000,
		EndedAtNS:   2000,
		Sets: []SetSummary{
			{
				SetIndex:        1,
				Exercise:        ExerciseSquat,
				LoadKg:          100,
				EffectiveReps:   5,
				MeanVelocityMPS: 0.62,
				PeakVelocityMPS: 0.91,
				VelocityLossPct: 16.5,
				VLTargetMet:     true,
			},
		},
		Comparison: &PeriodComparison{
			BaselineLabel:           "last_week",
			EffectiveVolumeDeltaPct: 8.5,
			MeanVelocityDeltaMPS:    0.03,
			VLCompliantSetsDelta:    1,
		},
	}

	raw, err := json.Marshal(orig)
	if err != nil {
		t.Fatalf("marshal failed: %v", err)
	}
	var decoded SessionReport
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal failed: %v", err)
	}
	if decoded.SessionID != orig.SessionID || len(decoded.Sets) != 1 || decoded.Comparison == nil {
		t.Fatalf("unexpected decoded report: %+v", decoded)
	}
}

func TestPoseResult_TopologyJSONRoundTrip(t *testing.T) {
	orig := PoseResult{
		TimestampNS: 42_000_000,
		Topology:    PoseTopologyHalpe26,
		Score:       0.94,
		Keypoints: []Keypoint{
			{ID: 15, X: 300, Y: 400, Confidence: 0.9},
			{ID: 20, X: 330, Y: 410, Confidence: 0.85},
		},
	}

	raw, err := json.Marshal(orig)
	if err != nil {
		t.Fatalf("marshal pose result failed: %v", err)
	}
	var decoded PoseResult
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal pose result failed: %v", err)
	}
	if decoded.Topology != PoseTopologyHalpe26 || len(decoded.Keypoints) != 2 || decoded.Keypoints[1].ID != 20 {
		t.Fatalf("unexpected decoded pose result: %+v", decoded)
	}
}
