# mini-vbt

Edge Velocity-Based Training (VBT) and Range-of-Motion (ROM) assessment system built for **PineaCAM (MaixCAM2 / AX620E / 512MB RAM / `ov_os04d10` 120FPS / 3.2 TOPS NPU)**.

## Architecture Highlights

- **Single Go Binary**: Go core with a thin CGo bridge for AX620E hardware libraries (`/opt/lib/libax_*.so`, `/usr/lib/libmaixcam_lib.so`). Zero Python runtime and zero OpenCV dependencies.
- **Memory Budget**: Resident memory target ≤ 45 MB on 512MB RAM board.
- **Physics & Time**: World coordinate system **`+Z` vertically up** (`m`, `m/s`, `m/s²`); monotonic **`int64` nanosecond** timestamps end-to-end.
- **IMU Gravity Tilt Correction**: Estimates static camera pitch and roll from resting IMU gravity samples to automatically project barbell displacement onto the true world `+Z` vertical axis.
- **Proto-First RPC Contract**: All frontend and external APIs are defined in `api/proto/minivbt/v1/` using **gRPC + grpc-gateway** (`buf generate`).
- **Hardware Exclusivity**: Coordinates camera/NPU access on board via `/maixapp/modelbest/run/busy` PID busy lock.

## Quick Start

### 1. Generate Protobuf / gRPC / grpc-gateway Code

```bash
make proto
```

### 2. Prepare Offline Replay Dataset (Squat Sample)

```bash
make replay-data
# Or use a local video file:
./scripts/prepare_replay.sh --input /path/to/squat.mp4
```

### 3. Run M1 Tests (with Race Detector)

```bash
make test-m1
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) for milestone breakdown (`M0` – `M5`).
