#!/usr/bin/env python3
"""Export per-frame multi-person YOLO11n-Pose sidecar JSONL on Songguo (MaixCAM2).

This development utility runs directly on the MaixCAM2 board against a raw RGB24
replay file and its corresponding PTS timestamp file, invoking the board NPU via
MaixPy's ``nn.YOLO11`` pose detector. Every detected person in each frame is
exported (never truncated to only the largest person) in a schema aligned with
Go's ``markerless.PersonCandidate``.

Usage example (on Songguo board):
    python3 scripts/export_board_poses.py \
        --rgb clip.rgb \
        --pts clip.pts \
        --out clip.poses.jsonl \
        --stats clip.poses.stats.json
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import re
import resource
import signal
import sys
import time
from pathlib import Path
from typing import Any, Iterator

DEFAULT_MODEL_PATH = "/root/models/yolo11n_pose.mud"
DEFAULT_BUSY_FILE = "/maixapp/modelbest/run/busy"
CMM_INFO_PATH = Path("/proc/ax_proc/mem_cmm_info")
COCO_KEYPOINT_COUNT = 17


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Export per-frame multi-person pose JSONL sidecar and NPU/memory "
            "statistics on Songguo (MaixCAM2)."
        )
    )
    parser.add_argument(
        "--rgb",
        required=True,
        help="Path to raw RGB24 video file (width * height * 3 bytes per frame).",
    )
    parser.add_argument(
        "--pts",
        required=True,
        help="Path to PTS timestamp file (one timestamp in seconds per line).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output JSONL path for per-frame multi-person pose detections.",
    )
    parser.add_argument(
        "--stats",
        required=True,
        help="Output JSON path for NPU latency, peak RSS, and CMM memory stats.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Input frame width in pixels (default: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Input frame height in pixels (default: 480).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        help=f"Path to MaixPy YOLO11 pose .mud model (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--conf-th",
        type=float,
        default=0.25,
        help="Detection confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--iou-th",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45).",
    )
    parser.add_argument(
        "--keypoint-th",
        type=float,
        default=0.35,
        help="Keypoint confidence threshold (default: 0.35).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional cap on number of frames to export (0 = all frames).",
    )
    parser.add_argument(
        "--busy-file",
        default=DEFAULT_BUSY_FILE,
        help=f"Board exclusive busy lock file path (default: {DEFAULT_BUSY_FILE}).",
    )
    parser.add_argument(
        "--skip-busy-lock",
        action="store_true",
        help="Skip acquiring /maixapp/modelbest/run/busy + .flock exclusive lock.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate CLI arguments and input files without loading MaixPy or NPU.",
    )
    return parser.parse_args(argv)


def load_pts(pts_path: Path) -> list[float]:
    """Read per-frame timestamps in seconds from a PTS text file."""
    timestamps: list[float] = []
    with pts_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                value = float(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid timestamp in {pts_path} at line {line_no}: {stripped!r}"
                ) from exc
            if not math.isfinite(value):
                raise ValueError(
                    f"Non-finite timestamp in {pts_path} at line {line_no}: {stripped!r}"
                )
            timestamps.append(value)
    if not timestamps:
        raise ValueError(f"PTS file contains no timestamps: {pts_path}")
    return timestamps


def percentile(values: list[float], pct: float) -> float:
    """Compute a linear-interpolated percentile without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def get_peak_rss_kib() -> float:
    """Return process peak RSS in KiB across Linux and macOS."""
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw_rss / 1024.0
    return float(raw_rss)


def read_cmm_info() -> tuple[str | None, dict[str, int] | None]:
    """Read AXERA CMM memory proc file if available on the board."""
    if not CMM_INFO_PATH.exists():
        return None, None
    try:
        text = CMM_INFO_PATH.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None, None

    summary: dict[str, int] = {}
    patterns = {
        "total_kb": r"total\s+size\s*=\s*(\d+)\s*KB",
        "used_kb": r"used\s*=\s*(\d+)\s*KB",
        "remain_kb": r"remain\s*=\s*(\d+)\s*KB",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            summary[key] = int(match.group(1))
    return text, (summary or None)


@contextlib.contextmanager
def board_busy_lock(busy_path: Path, skip: bool) -> Iterator[None]:
    """Acquire Songguo exclusive busy marker with flock and PID-safe cleanup."""
    if skip:
        yield
        return

    busy_path.parent.mkdir(parents=True, exist_ok=True)
    flock_path = Path(f"{busy_path}.flock")
    pid_str = str(os.getpid())
    created_busy = False

    with flock_path.open("a", encoding="utf-8") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            holder = ""
            if busy_path.exists():
                try:
                    holder = f" (holder PID: {busy_path.read_text(encoding='utf-8').strip()})"
                except OSError:
                    holder = ""
            raise RuntimeError(
                f"Board busy lock is already held at {flock_path}{holder}"
            ) from exc

        try:
            with busy_path.open("x", encoding="utf-8") as busy_fh:
                busy_fh.write(pid_str)
            created_busy = True
        except FileExistsError as exc:
            holder = ""
            try:
                holder = f" (holder PID: {busy_path.read_text(encoding='utf-8').strip()})"
            except OSError:
                holder = ""
            raise RuntimeError(
                f"Board busy marker already exists at {busy_path}{holder}"
            ) from exc

        try:
            yield
        finally:
            if created_busy and busy_path.exists():
                try:
                    if busy_path.read_text(encoding="utf-8").strip() == pid_str:
                        busy_path.unlink()
                except OSError:
                    pass


def extract_keypoints(
    person: Any,
    person_score: float,
    keypoint_th: float,
    scale_x: float,
    scale_y: float,
) -> list[dict[str, Any]]:
    """Convert MaixPy YOLO11 pose keypoints into markerless Keypoint JSON dicts."""
    raw_points = list(getattr(person, "points", []) or [])
    raw_scores = getattr(person, "point_scores", None)
    keypoints: list[dict[str, Any]] = []

    if len(raw_points) == COCO_KEYPOINT_COUNT * 3:
        for kp_id in range(COCO_KEYPOINT_COUNT):
            x = float(raw_points[kp_id * 3]) * scale_x
            y = float(raw_points[kp_id * 3 + 1]) * scale_y
            conf = float(raw_points[kp_id * 3 + 2])
            if x <= 0.0 or y <= 0.0 or conf <= 0.0:
                keypoints.append({"id": kp_id, "x": 0.0, "y": 0.0, "confidence": 0.0})
            else:
                keypoints.append(
                    {
                        "id": kp_id,
                        "x": round(x, 2),
                        "y": round(y, 2),
                        "confidence": round(conf, 4),
                    }
                )
        return keypoints

    pair_count = len(raw_points) // 2
    for kp_id in range(pair_count):
        x = float(raw_points[kp_id * 2]) * scale_x
        y = float(raw_points[kp_id * 2 + 1]) * scale_y
        if x <= 0.0 or y <= 0.0:
            keypoints.append({"id": kp_id, "x": 0.0, "y": 0.0, "confidence": 0.0})
            continue
        if raw_scores is not None and kp_id < len(raw_scores):
            conf = float(raw_scores[kp_id])
        else:
            # MaixPy YOLO11 returns only (x, y) pairs after filtering by keypoint_th.
            conf = max(person_score, keypoint_th)
        keypoints.append(
            {
                "id": kp_id,
                "x": round(x, 2),
                "y": round(y, 2),
                "confidence": round(conf, 4),
            }
        )
    return keypoints


def serialize_person(
    person_id: int,
    person: Any,
    keypoint_th: float,
    scale_x: float,
    scale_y: float,
) -> dict[str, Any]:
    """Serialize one MaixPy person detection aligned with markerless.PersonCandidate."""
    score = float(getattr(person, "score", 0.0))
    x1 = float(getattr(person, "x", 0.0)) * scale_x
    y1 = float(getattr(person, "y", 0.0)) * scale_y
    w = float(getattr(person, "w", 0.0)) * scale_x
    h = float(getattr(person, "h", 0.0)) * scale_y
    x2 = x1 + w
    y2 = y1 + h

    return {
        "person_id": person_id,
        "score": round(score, 4),
        "x1": round(x1, 2),
        "y1": round(y1, 2),
        "x2": round(x2, 2),
        "y2": round(y2, 2),
        "keypoints": extract_keypoints(person, score, keypoint_th, scale_x, scale_y),
    }


def validate_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI parameters and input file geometry."""
    if args.width <= 0 or args.height <= 0:
        raise ValueError(f"Invalid frame dimensions: {args.width}x{args.height}")
    if args.max_frames < 0:
        raise ValueError(f"--max-frames must be >= 0, got {args.max_frames}")
    if not (0.0 <= args.conf_th <= 1.0):
        raise ValueError(f"--conf-th must be within [0, 1], got {args.conf_th}")
    if not (0.0 <= args.iou_th <= 1.0):
        raise ValueError(f"--iou-th must be within [0, 1], got {args.iou_th}")
    if not (0.0 <= args.keypoint_th <= 1.0):
        raise ValueError(f"--keypoint-th must be within [0, 1], got {args.keypoint_th}")

    rgb_path = Path(args.rgb)
    pts_path = Path(args.pts)
    if not rgb_path.is_file():
        raise FileNotFoundError(f"RGB file not found: {rgb_path}")
    if not pts_path.is_file():
        raise FileNotFoundError(f"PTS file not found: {pts_path}")

    pts = load_pts(pts_path)
    frame_bytes = args.width * args.height * 3
    rgb_size = rgb_path.stat().st_size
    available_frames = rgb_size // frame_bytes
    if available_frames < len(pts):
        raise ValueError(
            f"RGB file {rgb_path} has {available_frames} full frames "
            f"({rgb_size} bytes), fewer than {len(pts)} PTS entries"
        )

    total_frames = len(pts)
    if args.max_frames > 0:
        total_frames = min(total_frames, args.max_frames)

    return {
        "rgb_path": rgb_path,
        "pts_path": pts_path,
        "out_path": Path(args.out),
        "stats_path": Path(args.stats),
        "model_path": Path(args.model),
        "pts": pts[:total_frames],
        "frame_bytes": frame_bytes,
        "available_frames": available_frames,
        "total_frames": total_frames,
    }


def run_export(args: argparse.Namespace) -> int:
    """Execute board NPU inference and write JSONL + stats outputs."""
    meta = validate_inputs(args)

    if args.dry_run:
        summary = {
            "dry_run": True,
            "rgb": str(meta["rgb_path"]),
            "pts": str(meta["pts_path"]),
            "out": str(meta["out_path"]),
            "stats": str(meta["stats_path"]),
            "model": str(meta["model_path"]),
            "model_exists": meta["model_path"].is_file(),
            "width": args.width,
            "height": args.height,
            "frame_bytes": meta["frame_bytes"],
            "frames_to_process": meta["total_frames"],
            "available_rgb_frames": meta["available_frames"],
            "busy_file": args.busy_file,
            "skip_busy_lock": args.skip_busy_lock,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not meta["model_path"].is_file():
        raise FileNotFoundError(f"YOLO11 pose model not found: {meta['model_path']}")

    out_path: Path = meta["out_path"]
    stats_path: Path = meta["stats_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    cmm_before_text, cmm_before_summary = read_cmm_info()

    with board_busy_lock(Path(args.busy_file), skip=args.skip_busy_lock):
        t_import_start = time.monotonic()
        try:
            from maix import app, image, nn
        except ImportError as exc:
            raise RuntimeError(
                "Failed to import MaixPy ('maix'). Run this script on the Songguo "
                "(MaixCAM2) board or pass --dry-run to validate arguments offline."
            ) from exc
        import_s = time.monotonic() - t_import_start

        t_load_start = time.monotonic()
        net = nn.YOLO11(str(meta["model_path"]), dual_buff=False)
        model_load_s = time.monotonic() - t_load_start

        model_w = int(net.input_width())
        model_h = int(net.input_height())
        need_resize = (model_w, model_h) != (args.width, args.height)
        scale_x = float(args.width) / float(model_w)
        scale_y = float(args.height) / float(model_h)

        npu_latencies_ms: list[float] = []
        copy_latencies_ms: list[float] = []
        frames_with_people = 0
        total_people_detected = 0
        max_people_in_frame = 0

        pts_list: list[float] = meta["pts"]
        frame_bytes: int = meta["frame_bytes"]
        t_run_start = time.monotonic()

        with meta["rgb_path"].open("rb") as rgb_fh, out_path.open(
            "w", encoding="utf-8"
        ) as out_fh:
            for frame_idx, pts_sec in enumerate(pts_list):
                if app.need_exit():
                    raise RuntimeError(
                        f"Interrupted by app.need_exit() at frame {frame_idx}"
                    )

                raw = rgb_fh.read(frame_bytes)
                if len(raw) != frame_bytes:
                    raise EOFError(
                        f"Unexpected EOF at frame {frame_idx}: "
                        f"expected {frame_bytes} bytes, got {len(raw)}"
                    )

                t_copy = time.monotonic()
                im = image.from_bytes(
                    args.width,
                    args.height,
                    image.Format.FMT_RGB888,
                    raw,
                    copy=True,
                )
                if need_resize:
                    im = im.resize(model_w, model_h)
                t_infer = time.monotonic()
                copy_ms = (t_infer - t_copy) * 1000.0

                detections = net.detect(
                    im,
                    conf_th=args.conf_th,
                    iou_th=args.iou_th,
                    keypoint_th=args.keypoint_th,
                )
                npu_ms = (time.monotonic() - t_infer) * 1000.0

                copy_latencies_ms.append(copy_ms)
                npu_latencies_ms.append(npu_ms)

                # Export every detected person (do not collapse to only the largest box).
                people_payload = [
                    serialize_person(idx, det, args.keypoint_th, scale_x, scale_y)
                    for idx, det in enumerate(detections)
                ]
                count = len(people_payload)
                if count > 0:
                    frames_with_people += 1
                    total_people_detected += count
                    if count > max_people_in_frame:
                        max_people_in_frame = count

                record = {
                    "frame_index": frame_idx,
                    "timestamp_ns": int(round(pts_sec * 1_000_000_000)),
                    "npu_ms": round(npu_ms, 3),
                    "people": people_payload,
                }
                out_fh.write(json.dumps(record, separators=(",", ":")) + "\n")

        elapsed_s = time.monotonic() - t_run_start
        peak_rss_kib = get_peak_rss_kib()
        cmm_after_text, cmm_after_summary = read_cmm_info()

    mean_npu_ms = (
        sum(npu_latencies_ms) / len(npu_latencies_ms) if npu_latencies_ms else 0.0
    )
    stats_payload = {
        "model": str(meta["model_path"]),
        "rgb": str(meta["rgb_path"]),
        "pts": str(meta["pts_path"]),
        "out": str(out_path),
        "width": args.width,
        "height": args.height,
        "model_input_width": model_w,
        "model_input_height": model_h,
        "conf_th": args.conf_th,
        "iou_th": args.iou_th,
        "keypoint_th": args.keypoint_th,
        "frames_processed": len(npu_latencies_ms),
        "frames_with_people": frames_with_people,
        "total_people_detected": total_people_detected,
        "max_people_in_frame": max_people_in_frame,
        "import_s": round(import_s, 4),
        "model_load_s": round(model_load_s, 4),
        "elapsed_s": round(elapsed_s, 4),
        "npu_ms": {
            "count": len(npu_latencies_ms),
            "min": round(min(npu_latencies_ms), 3) if npu_latencies_ms else 0.0,
            "mean": round(mean_npu_ms, 3),
            "p50": round(percentile(npu_latencies_ms, 50.0), 3),
            "p95": round(percentile(npu_latencies_ms, 95.0), 3),
            "max": round(max(npu_latencies_ms), 3) if npu_latencies_ms else 0.0,
        },
        "image_copy_ms": {
            "p50": round(percentile(copy_latencies_ms, 50.0), 3),
            "p95": round(percentile(copy_latencies_ms, 95.0), 3),
            "max": round(max(copy_latencies_ms), 3) if copy_latencies_ms else 0.0,
        },
        "peak_rss_kib": round(peak_rss_kib, 2),
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        "cmm_info_path": str(CMM_INFO_PATH),
        "cmm_summary_before": cmm_before_summary,
        "cmm_summary_after": cmm_after_summary,
        "cmm_info_before": cmm_before_text,
        "cmm_info_after": cmm_after_text,
    }

    stats_path.write_text(json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported {len(npu_latencies_ms)} frames -> {out_path} | "
        f"NPU P50={stats_payload['npu_ms']['p50']:.2f}ms "
        f"P95={stats_payload['npu_ms']['p95']:.2f}ms "
        f"max={stats_payload['npu_ms']['max']:.2f}ms | "
        f"RSS={stats_payload['peak_rss_mib']:.2f}MiB",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    def _handle_sigterm(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        args = parse_args(argv)
        return run_export(args)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
