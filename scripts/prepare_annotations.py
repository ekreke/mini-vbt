#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "opencv-python-headless>=4.10",
#   "onnxruntime>=1.19",
#   "rtmlib>=0.0.13",
# ]
# ///
"""
Offline development-only annotation generator for L2 replay regression tests.

Reads a ReplayCamera raw frame stream (meta.json + frames.rgb24), runs
RTMPose-Halpe26 (via rtmlib BodyWithFeet) and barbell plate detection/tracking,
and exports frame-aligned DetectionBox + PoseResult JSONL into testdata/fixtures/.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from rtmlib import BodyWithFeet


def pick_primary_person(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Select the foreground lifter by combining skeleton bounding-box height and confidence."""
    if keypoints is None or len(keypoints) == 0:
        return None
    best_idx = 0
    best_rank = -1.0
    for i in range(len(keypoints)):
        valid = scores[i] >= 0.25
        if not np.any(valid):
            continue
        pts = keypoints[i][valid]
        span_y = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
        mean_conf = float(np.mean(scores[i][valid]))
        # Foreground lifter spans much more vertical pixels than background gym-goers.
        rank = span_y * (0.5 + mean_conf)
        if rank > best_rank:
            best_rank = rank
            best_idx = i
    return keypoints[best_idx], scores[best_idx]


def estimate_plate_anchor(kpts: np.ndarray | None, scores: np.ndarray | None) -> tuple[float, float] | None:
    """Estimate barbell sleeve region near shoulders/wrists to guide plate search."""
    if kpts is None or scores is None:
        return None
    pts = []
    # Prefer wrists (9, 10) and shoulders (5, 6) in Halpe-26 / COCO17.
    for idx in (9, 10, 5, 6):
        if idx < len(scores) and scores[idx] >= 0.35:
            pts.append(kpts[idx])
    if not pts:
        return None
    arr = np.array(pts, dtype=np.float64)
    return float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))


def build_aruco_detectors() -> list[cv2.aruco.ArucoDetector]:
    """Build detectors for common ArUco dictionaries (4x4, 5x5, 6x6, original)."""
    dicts = [
        cv2.aruco.DICT_4X4_50,
        cv2.aruco.DICT_4X4_250,
        cv2.aruco.DICT_5X5_100,
        cv2.aruco.DICT_6X6_250,
        cv2.aruco.DICT_ARUCO_ORIGINAL,
    ]
    params = cv2.aruco.DetectorParameters()
    return [cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(d), params) for d in dicts]


def detect_aruco_center(
    gray: np.ndarray,
    detectors: list[cv2.aruco.ArucoDetector],
) -> tuple[float, float, float] | None:
    """Return (cx, cy, side_px) of the detected ArUco marker mounted on the barbell plate."""
    for det in detectors:
        corners, ids, _ = det.detectMarkers(gray)
        if ids is not None and len(corners) > 0:
            pts = corners[0][0]
            cx = float(np.mean(pts[:, 0]))
            cy = float(np.mean(pts[:, 1]))
            side = float(
                0.25
                * (
                    math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
                    + math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
                    + math.hypot(pts[3][0] - pts[2][0], pts[3][1] - pts[2][1])
                    + math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1])
                )
            )
            return cx, cy, side
    return None


def detect_barbell_plate(
    bgr: np.ndarray,
    prev_box: tuple[float, float, float, float] | None,
    anchor_xy: tuple[float, float] | None,
    aruco_detectors: list[cv2.aruco.ArucoDetector],
    aruco_locked: bool,
) -> tuple[tuple[float, float, float, float, float] | None, bool]:
    """
    Detect the barbell plate in a 640x480 frame.
    When an ArUco target is mounted on the plate (e.g. test_squat.mov), tracks the ArUco center
    with a stable plate radius ratio (~2.0x marker side) and emits no box on brief motion-blur
    misses so the Go VBTTracker exercises its missing-frame tolerance without false rack jumps.
    Falls back to constrained HoughCircles only for videos without ArUco markers.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    prev_r = 0.25 * ((prev_box[2] - prev_box[0]) + (prev_box[3] - prev_box[1])) if prev_box is not None else 46.0

    aruco = detect_aruco_center(gray, aruco_detectors)
    if aruco is not None:
        cx, cy, marker_side = aruco
        # Reject sudden outlier jumps (>110 px in a single 33ms frame).
        if prev_box is not None:
            px = 0.5 * (prev_box[0] + prev_box[2])
            py = 0.5 * (prev_box[1] + prev_box[3])
            if math.hypot(cx - px, cy - py) > 110.0:
                return None, True
        # Standard 450mm plate radius is ~2.05x the printed ArUco marker side (~46px at 640x480).
        est_r = max(32.0, min(60.0, marker_side * 2.05))
        r = 0.85 * prev_r + 0.15 * est_r if aruco_locked and prev_box is not None else est_r
        return (cx - r, cy - r, cx + r, cy + r, 0.96), True

    # If this video uses an ArUco target, do not jump to random rack circles during brief blur.
    if aruco_locked:
        return None, True

    blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
    if prev_box is not None:
        px = 0.5 * (prev_box[0] + prev_box[2])
        py = 0.5 * (prev_box[1] + prev_box[3])
        roi_half = max(75.0, prev_r * 1.9)
    elif anchor_xy is not None:
        px, py = anchor_xy
        roi_half = 130.0
    else:
        px, py = w * 0.5, h * 0.45
        roi_half = 200.0

    x0 = max(0, int(px - roi_half))
    y0 = max(0, int(py - roi_half))
    x1 = min(w, int(px + roi_half))
    y1 = min(h, int(py + roi_half))
    roi = blur[y0:y1, x0:x1]
    if roi.size == 0:
        return None, False

    min_r = max(20, int(prev_r * 0.75)) if prev_box is not None else 22
    max_r = min(100, int(prev_r * 1.25)) if prev_box is not None else 90

    circles = cv2.HoughCircles(
        roi,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_r),
        param1=90,
        param2=28,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None or len(circles[0]) == 0:
        return None, False

    best_cand = None
    best_cost = float("inf")
    for cx_r, cy_r, r in circles[0]:
        cx = x0 + float(cx_r)
        cy = y0 + float(cy_r)
        r = float(r)
        dist = math.hypot(cx - px, cy - py)
        r_pen = abs(r - prev_r) * 1.5 if prev_box is not None else 0.0
        cost = dist + r_pen
        if cost < best_cost:
            best_cost = cost
            best_cand = (cx, cy, r)

    if best_cand is None:
        return None, False

    cx, cy, r = best_cand
    if prev_box is not None and math.hypot(cx - px, cy - py) > max(65.0, prev_r * 1.5):
        return None, False

    conf = max(0.55, min(0.92, 0.90 - best_cost / 300.0))
    return (cx - r, cy - r, cx + r, cy + r, conf), False


def draw_preview(
    bgr: np.ndarray,
    frame_idx: int,
    det: dict | None,
    pose: dict | None,
    out_path: Path,
) -> None:
    vis = bgr.copy()
    if det is not None:
        p1 = (int(round(det["x1"])), int(round(det["y1"])))
        p2 = (int(round(det["x2"])), int(round(det["y2"])))
        cv2.rectangle(vis, p1, p2, (0, 0, 255), 2)
        cv2.putText(
            vis,
            f"plate {det['confidence']:.2f} h={det['y2']-det['y1']:.0f}px",
            (p1[0], max(15, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
        )

    if pose is not None:
        for kp in pose["keypoints"]:
            if kp["confidence"] < 0.3:
                continue
            color = (0, 255, 0) if kp["id"] >= 20 else (255, 200, 0)
            cv2.circle(vis, (int(round(kp["x"])), int(round(kp["y"]))), 3, color, -1)

    cv2.putText(vis, f"frame {frame_idx}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(out_path), vis)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Halpe-26 + barbell plate JSONL annotations from ReplayCamera stream.")
    ap.add_argument("--replay-dir", default="testdata/replays/squat_sample", help="Directory containing meta.json and frames.rgb24")
    ap.add_argument("--out", default="testdata/fixtures/squat_sample_annotations.jsonl", help="Output JSONL path")
    ap.add_argument("--preview-dir", default="", help="Optional directory to save sample overlay PNGs for visual inspection")
    ap.add_argument("--mode", default="balanced", choices=["lightweight", "balanced", "performance"], help="rtmlib BodyWithFeet preset")
    args = ap.parse_args()

    replay_dir = Path(args.replay_dir)
    meta = json.loads((replay_dir / "meta.json").read_text(encoding="utf-8"))
    width = int(meta["width"])
    height = int(meta["height"])
    fps = float(meta["fps"])
    frame_count = int(meta["frame_count"])
    frame_bytes = int(meta["frame_bytes"])
    frames_path = replay_dir / meta["frames_file"]

    if meta["pixel_format"] != "rgb24":
        raise SystemExit(f"Unsupported pixel format for annotation script: {meta['pixel_format']}")

    print(f"Loading BodyWithFeet (RTMPose-Halpe26, mode={args.mode}) ...")
    pose_model = BodyWithFeet(mode=args.mode, backend="onnxruntime", device="cpu")
    aruco_detectors = build_aruco_detectors()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    preview_indices: set[int] = set()
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview_indices = {int(frame_count * f) for f in (0.05, 0.25, 0.5, 0.75, 0.9)}

    prev_box: tuple[float, float, float, float] | None = None
    aruco_locked = False
    det_hits = 0
    pose_hits = 0

    with frames_path.open("rb") as fin, out_path.open("w", encoding="utf-8") as fout:
        for idx in range(frame_count):
            raw = fin.read(frame_bytes)
            if len(raw) != frame_bytes:
                raise SystemExit(f"Unexpected EOF at frame {idx}")
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            kpts_all, scores_all = pose_model(bgr)
            person = pick_primary_person(kpts_all, scores_all)

            ts_ns = int(round(idx * 1e9 / fps))
            pose_obj = None
            anchor = None
            if person is not None:
                pose_hits += 1
                kpts, sc = person
                anchor = estimate_plate_anchor(kpts, sc)
                pose_obj = {
                    "timestamp_ns": ts_ns,
                    "topology": "halpe26",
                    "score": round(float(np.mean(sc)), 4),
                    "keypoints": [
                        {
                            "id": j,
                            "x": round(float(kpts[j][0]), 2),
                            "y": round(float(kpts[j][1]), 2),
                            "confidence": round(float(sc[j]), 4),
                        }
                        for j in range(len(kpts))
                    ],
                }

            plate, aruco_locked = detect_barbell_plate(bgr, prev_box, anchor, aruco_detectors, aruco_locked)
            detections = []
            if plate is not None:
                x1, y1, x2, y2, conf = plate
                prev_box = (x1, y1, x2, y2)
                det_hits += 1
                detections.append(
                    {
                        "class_id": 0,
                        "label": "barbell_plate",
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                        "confidence": round(conf, 4),
                    }
                )

            rec = {
                "frame_index": idx,
                "detections": detections,
                "pose": pose_obj,
            }
            fout.write(json.dumps(rec, separators=(",", ":")) + "\n")

            if preview_dir is not None and idx in preview_indices:
                draw_preview(
                    bgr,
                    idx,
                    detections[0] if detections else None,
                    pose_obj,
                    preview_dir / f"preview_{idx:04d}.png",
                )

            if (idx + 1) % 100 == 0 or idx + 1 == frame_count:
                print(f"Processed {idx + 1}/{frame_count} frames (pose={pose_hits}, plate={det_hits})")

    print(f"Done! Wrote {out_path} ({frame_count} frames, pose={pose_hits}, plate={det_hits})")


if __name__ == "__main__":
    main()
