package hal

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
)

func TestResolveAXModelPath(t *testing.T) {
	tmpDir := t.TempDir()
	mudPath := filepath.Join(tmpDir, "yolo11n_pose.mud")
	mudContent := `
# Songguo YOLO11n-Pose descriptor
[basic]
type = axmodel
model_npu = yolo11n_pose_640x480_npu.axmodel
model_vnpu = yolo11n_pose_640x480_vnpu.axmodel

[extra]
type = pose
`
	if err := os.WriteFile(mudPath, []byte(mudContent), 0o644); err != nil {
		t.Fatalf("write mud file: %v", err)
	}

	// VNPU mode picks model_vnpu relative to .mud directory.
	gotVNPU, err := ResolveAXModelPath(mudPath, true)
	if err != nil {
		t.Fatalf("ResolveAXModelPath(vnpu=true) unexpected err: %v", err)
	}
	wantVNPU := filepath.Join(tmpDir, "yolo11n_pose_640x480_vnpu.axmodel")
	if gotVNPU != wantVNPU {
		t.Fatalf("VNPU path = %q, want %q", gotVNPU, wantVNPU)
	}

	// Non-VNPU mode picks model_npu relative to .mud directory.
	gotNPU, err := ResolveAXModelPath(mudPath, false)
	if err != nil {
		t.Fatalf("ResolveAXModelPath(vnpu=false) unexpected err: %v", err)
	}
	wantNPU := filepath.Join(tmpDir, "yolo11n_pose_640x480_npu.axmodel")
	if gotNPU != wantNPU {
		t.Fatalf("NPU path = %q, want %q", gotNPU, wantNPU)
	}

	// Direct .axmodel passthrough.
	direct := filepath.Join(tmpDir, "direct.axmodel")
	gotDirect, err := ResolveAXModelPath(direct, true)
	if err != nil {
		t.Fatalf("ResolveAXModelPath(direct) unexpected err: %v", err)
	}
	if gotDirect != direct {
		t.Fatalf("direct path = %q, want %q", gotDirect, direct)
	}

	// Fallback to model_npu if model_vnpu is absent.
	npuOnlyMUD := filepath.Join(tmpDir, "npu_only.mud")
	if err := os.WriteFile(npuOnlyMUD, []byte("[basic]\nmodel_npu = /abs/model.axmodel\n"), 0o644); err != nil {
		t.Fatalf("write npu_only.mud: %v", err)
	}
	gotFallback, err := ResolveAXModelPath(npuOnlyMUD, true)
	if err != nil {
		t.Fatalf("ResolveAXModelPath(fallback) unexpected err: %v", err)
	}
	if gotFallback != "/abs/model.axmodel" {
		t.Fatalf("fallback path = %q, want /abs/model.axmodel", gotFallback)
	}

	// Reject empty and unsupported extensions.
	if _, err := ResolveAXModelPath("", true); err == nil {
		t.Fatal("expected error for empty path")
	}
	if _, err := ResolveAXModelPath(filepath.Join(tmpDir, "bad.onnx"), true); err == nil {
		t.Fatal("expected error for unsupported extension")
	}
}

// setDFLOneHot encodes an exact integer bin distribution (softmax expectation ~= bin) into 16 DFL logits.
func setDFLOneHot(dst []float32, bin int) {
	for i := 0; i < yolo11RegMax; i++ {
		dst[i] = -20.0
	}
	dst[bin] = 20.0
}

func makeSyntheticYOLO11PoseOutputs(inW, inH int) [][]float32 {
	out0 := make([]float32, (inH/8)*(inW/8)*65)
	out1 := make([]float32, (inH/16)*(inW/16)*65)
	out2 := make([]float32, (inH/32)*(inW/32)*65)
	totalAnchors := (inH/8)*(inW/8) + (inH/16)*(inW/16) + (inH/32)*(inW/32)
	out3 := make([]float32, totalAnchors*51)

	// Fill all class logits with strong negative background logit (-10 -> sigmoid ~4.5e-5).
	for _, det := range [][]float32{out0, out1, out2} {
		for off := 64; off < len(det); off += 65 {
			det[off] = -10.0
		}
	}
	return [][]float32{out0, out1, out2, out3}
}

func TestDecodeYOLO11Pose_MultiPersonNMSAndLetterbox(t *testing.T) {
	const (
		inW = 640
		inH = 480
	)
	outputs := makeSyntheticYOLO11PoseOutputs(inW, inH)
	out0, out1, _, kpts := outputs[0], outputs[1], outputs[2], outputs[3]

	// Person A on stride-8 head at anchor (ax=20, ay=30):
	// Model box center = (20.5*8, 30.5*8) = (164, 244).
	// DFL bins = [4, 6, 4, 6] => half-w = 32, half-h = 48 => model box [132, 196, 196, 292].
	axA, ayA := 20, 30
	anchorA := ayA*(inW/8) + axA
	offA := anchorA * 65
	setDFLOneHot(out0[offA+0:offA+16], 4)
	setDFLOneHot(out0[offA+16:offA+32], 6)
	setDFLOneHot(out0[offA+32:offA+48], 4)
	setDFLOneHot(out0[offA+48:offA+64], 6)
	out0[offA+64] = 3.0 // sigmoid(3.0) ~= 0.9526

	// Populate Person A keypoints in kpts[anchorA*51 ..]:
	// Keypoint 0 (nose): raw=(0.5, 0.5), logit=+4.0 (conf ~= 0.982)
	//   model_x = (0.5*2 + 20)*8 = 168, model_y = (0.5*2 + 30)*8 = 248.
	// Keypoint 5 (left shoulder): raw=(-1.0, 2.0), logit=+2.0 (conf ~= 0.881)
	//   model_x = (-1.0*2 + 20)*8 = 144, model_y = (2.0*2 + 30)*8 = 272.
	// Keypoint 16 (right ankle): logit=-3.0 (conf ~= 0.047 < kptTh=0.30 -> zeroed).
	kpBaseA := anchorA * 51
	for k := 0; k < 17; k++ {
		kpts[kpBaseA+k*3+2] = -4.0 // default occluded
	}
	kpts[kpBaseA+0*3+0] = 0.5
	kpts[kpBaseA+0*3+1] = 0.5
	kpts[kpBaseA+0*3+2] = 4.0

	kpts[kpBaseA+5*3+0] = -1.0
	kpts[kpBaseA+5*3+1] = 2.0
	kpts[kpBaseA+5*3+2] = 2.0

	// Overlapping duplicate of Person A at adjacent anchor (ax=21, ay=30) with lower score -> must be suppressed by NMS.
	anchorADup := ayA*(inW/8) + (axA + 1)
	offADup := anchorADup * 65
	setDFLOneHot(out0[offADup+0:offADup+16], 5)
	setDFLOneHot(out0[offADup+16:offADup+32], 6)
	setDFLOneHot(out0[offADup+32:offADup+48], 3)
	setDFLOneHot(out0[offADup+48:offADup+64], 6)
	out0[offADup+64] = 1.5 // sigmoid(1.5) ~= 0.8176 < Person A

	// Person B on stride-16 head at anchor (ax=30, ay=15):
	// Model box center = (30.5*16, 15.5*16) = (488, 248).
	// DFL bins = [2, 3, 2, 3] => half-w = 32, half-h = 48 => model box [456, 200, 520, 296].
	axB, ayB := 30, 15
	anchorBLocal := ayB*(inW/16) + axB
	anchorBGlobal := (inH/8)*(inW/8) + anchorBLocal
	offB := anchorBLocal * 65
	setDFLOneHot(out1[offB+0:offB+16], 2)
	setDFLOneHot(out1[offB+16:offB+32], 3)
	setDFLOneHot(out1[offB+32:offB+48], 2)
	setDFLOneHot(out1[offB+48:offB+64], 3)
	out1[offB+64] = 2.0 // sigmoid(2.0) ~= 0.8808

	kpBaseB := anchorBGlobal * 51
	for k := 0; k < 17; k++ {
		kpts[kpBaseB+k*3+2] = -4.0
	}
	// Keypoint 11 (left hip): raw=(0.25, -0.5), logit=+3.0
	//   model_x = (0.25*2 + 30)*16 = 488, model_y = (-0.5*2 + 15)*16 = 224.
	kpts[kpBaseB+11*3+0] = 0.25
	kpts[kpBaseB+11*3+1] = -0.5
	kpts[kpBaseB+11*3+2] = 3.0

	// Test letterbox mapping: 640x360 frame padded into 640x480 model (scaleX=1, scaleY=1, padX=0, padY=60).
	const tsNS int64 = 123456789
	people := DecodeYOLO11Pose(outputs, inW, inH, 1.0, 1.0, 0.0, 60.0, 0.25, 0.45, 0.30, tsNS)
	if len(people) != 2 {
		t.Fatalf("decoded %d people, want 2 (duplicate must be NMS-suppressed)", len(people))
	}

	// Highest confidence person first: Person A.
	pA := people[0]
	if pA.PersonID != 0 || pA.Box.Label != "person" {
		t.Fatalf("unexpected person A metadata: %+v", pA)
	}
	assertNear(t, "pA.Box.X1", pA.Box.X1, 132.0, 1e-3)
	assertNear(t, "pA.Box.Y1", pA.Box.Y1, 136.0, 1e-3) // 196 - 60
	assertNear(t, "pA.Box.X2", pA.Box.X2, 196.0, 1e-3)
	assertNear(t, "pA.Box.Y2", pA.Box.Y2, 232.0, 1e-3) // 292 - 60

	if pA.Pose == nil || pA.Pose.Topology != model.PoseTopologyCOCO17 || len(pA.Pose.Keypoints) != 17 {
		t.Fatalf("unexpected person A pose metadata: %+v", pA.Pose)
	}
	if pA.Pose.TimestampNS != tsNS {
		t.Fatalf("pA.Pose.TimestampNS = %d, want %d", pA.Pose.TimestampNS, tsNS)
	}
	assertNear(t, "pA.Nose.X", pA.Pose.Keypoints[0].X, 168.0, 1e-3)
	assertNear(t, "pA.Nose.Y", pA.Pose.Keypoints[0].Y, 188.0, 1e-3) // 248 - 60
	assertNear(t, "pA.LShoulder.X", pA.Pose.Keypoints[5].X, 144.0, 1e-3)
	assertNear(t, "pA.LShoulder.Y", pA.Pose.Keypoints[5].Y, 212.0, 1e-3) // 272 - 60
	if pA.Pose.Keypoints[16].X != 0 || pA.Pose.Keypoints[16].Y != 0 || pA.Pose.Keypoints[16].Confidence != 0 {
		t.Fatalf("low-confidence keypoint 16 should be zeroed, got %+v", pA.Pose.Keypoints[16])
	}

	// Second person: Person B.
	pB := people[1]
	if pB.PersonID != 1 {
		t.Fatalf("pB.PersonID = %d, want 1", pB.PersonID)
	}
	assertNear(t, "pB.Box.X1", pB.Box.X1, 456.0, 1e-3)
	assertNear(t, "pB.Box.Y1", pB.Box.Y1, 140.0, 1e-3) // 200 - 60
	assertNear(t, "pB.Box.X2", pB.Box.X2, 520.0, 1e-3)
	assertNear(t, "pB.Box.Y2", pB.Box.Y2, 236.0, 1e-3) // 296 - 60
	assertNear(t, "pB.LHip.X", pB.Pose.Keypoints[11].X, 488.0, 1e-3)
	assertNear(t, "pB.LHip.Y", pB.Pose.Keypoints[11].Y, 164.0, 1e-3) // 224 - 60

	// Verify scaled letterbox mapping: 1280x720 -> 640x480 (scale=0.5, padY=60).
	scaledPeople := DecodeYOLO11Pose(outputs, inW, inH, 0.5, 0.5, 0.0, 60.0, 0.25, 0.45, 0.30, tsNS)
	if len(scaledPeople) != 2 {
		t.Fatalf("scaled decoded %d people, want 2", len(scaledPeople))
	}
	assertNear(t, "scaled pA.Nose.X", scaledPeople[0].Pose.Keypoints[0].X, 336.0, 1e-3)
	assertNear(t, "scaled pA.Nose.Y", scaledPeople[0].Pose.Keypoints[0].Y, 376.0, 1e-3)
}

func TestDecodeYOLO11Pose_InvalidInputsSafe(t *testing.T) {
	if got := DecodeYOLO11Pose(nil, 640, 480, 1, 1, 0, 0, 0.25, 0.45, 0.3, 0); len(got) != 0 {
		t.Fatalf("expected nil/empty for nil outputs, got %d", len(got))
	}
	if got := DecodeYOLO11Pose([][]float32{{1}, {2}, {3}, {4}}, 640, 480, 1, 1, 0, 0, 0.25, 0.45, 0.3, 0); len(got) != 0 {
		t.Fatalf("expected empty for mismatched tensor sizes, got %d", len(got))
	}
}

func TestMapQMI8658RawToIMUSample(t *testing.T) {
	// +/-4g scale => 1g = 32768 / 4 = 8192 LSB.
	// +/-512dps scale => 256 dps = 16384 LSB.
	s := MapQMI8658RawToIMUSample(0, 0, 8192, 16384, -16384, 0, 999)
	if s.TimestampNS != 999 {
		t.Fatalf("TimestampNS = %d, want 999", s.TimestampNS)
	}
	assertNear(t, "Accel.X", s.AccelMPS2.X, 0.0, 1e-6)
	assertNear(t, "Accel.Y", s.AccelMPS2.Y, 0.0, 1e-6)
	assertNear(t, "Accel.Z", s.AccelMPS2.Z, model.GravityMPS2, 1e-6)

	wantGyro := 256.0 * math.Pi / 180.0
	assertNear(t, "Gyro.X", s.GyroRadPS.X, wantGyro, 1e-6)
	assertNear(t, "Gyro.Y", s.GyroRadPS.Y, -wantGyro, 1e-6)
	assertNear(t, "Gyro.Z", s.GyroRadPS.Z, 0.0, 1e-6)

	// Verify EstimateTiltFromGravity recovers ~0 deg pitch and roll from level QMI8658 sample.
	cal, err := model.EstimateTiltFromGravity([]model.IMUSample{s}, 1000)
	if err != nil {
		t.Fatalf("EstimateTiltFromGravity failed: %v", err)
	}
	assertNear(t, "PitchDeg", cal.PitchDeg(), 0.0, 1e-4)
	assertNear(t, "RollDeg", cal.RollDeg(), 0.0, 1e-4)
}

func TestAX620EIMU_GracefulDegradationWhenI2CMissing(t *testing.T) {
	ctx := context.Background()
	clk := clock.NewFakeClock(42)
	missingDev := filepath.Join(t.TempDir(), "nonexistent-i2c-0")

	imu := NewAX620EIMU(0, 0, clk, WithIMUDevicePath(missingDev))

	// ReadSample before Open returns ErrIMUNotOpen.
	if _, err := imu.ReadSample(ctx); !errors.Is(err, ErrIMUNotOpen) {
		t.Fatalf("ReadSample before Open err = %v, want ErrIMUNotOpen", err)
	}

	// Open succeeds gracefully and marks sensor unavailable when I2C device is missing.
	if err := imu.Open(ctx); err != nil {
		t.Fatalf("Open on missing I2C device returned unexpected err: %v", err)
	}
	if imu.Available() {
		t.Fatal("expected Available() == false for missing I2C device")
	}

	// ReadSample after graceful open returns ErrIMUUnavailable.
	if _, err := imu.ReadSample(ctx); !errors.Is(err, ErrIMUUnavailable) {
		t.Fatalf("ReadSample on unavailable IMU err = %v, want ErrIMUUnavailable", err)
	}

	// Close is idempotent and resets opened state.
	if err := imu.Close(); err != nil {
		t.Fatalf("Close unexpected err: %v", err)
	}
	if _, err := imu.ReadSample(ctx); !errors.Is(err, ErrIMUNotOpen) {
		t.Fatalf("ReadSample after Close err = %v, want ErrIMUNotOpen", err)
	}
}

func assertNear(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Fatalf("%s = %.6f, want %.6f (tol %.6f)", name, got, want, tol)
	}
}
