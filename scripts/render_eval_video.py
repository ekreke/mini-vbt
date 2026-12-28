#!/usr/bin/env python3
"""Render synchronized offline review MP4 videos and failure frames for vbt-eval.

Reads a raw RGB24 replay file together with the per-frame CSV emitted by
``vbt-eval`` (plus optional pose/candidate JSONL sidecars), overlays ground-truth
crosshairs, state-colored plate ellipses, lifter/candidate boxes, trajectory
trails, and a top telemetry HUD bar, and encodes an H.264 MP4 via
``imageio_ffmpeg`` + ``Pillow``. Missed frames (up to 20 by default) are exported
as PNGs alongside a ``fail_summary.png`` contact sheet in ``--fail-dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

try:
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - validated at runtime in render_video
    imageio_ffmpeg = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

HUD_HEIGHT = 76
FOOTER_HEIGHT = 28
TRAIL_LENGTH = 32
DEFAULT_MAX_FAIL_FRAMES = 20

BG_COLOR = "#101a28"
BORDER_COLOR = "#2c3d52"
TEXT_PRIMARY = "#f2f7fc"
TEXT_MUTED = "#a8bed1"
GT_COLOR = "#83ff72"
GT_RING_COLOR = "#46b85a"
CANDIDATE_COLOR = "#70a1c7"
LIFTER_COLOR = "#38d9ff"
PERSON_OTHER_COLOR = "#64748b"
MISS_LINE_COLOR = "#ff5c6c"

STATE_STYLES: dict[str, tuple[str, str, str]] = {
    # canonical_key -> (display_label, badge_bg_hex, badge_fg_hex)
    "locked": ("LOCKED", "#39e75f", "#081c10"),
    "correcting": ("CORRECTING", "#ff9f2e", "#1f1100"),
    "unconfirmed": ("UNCONFIRMED", "#ffe047", "#1f1a00"),
    "lost": ("LOST", "#ff4d4f", "#ffffff"),
}

COCO_KEYPOINT_FOCUS = (5, 6, 9, 10)  # Left/right shoulders and wrists.


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Render annotated review MP4 and failure PNGs from raw RGB24 frames "
            "and vbt-eval per-frame CSV output."
        )
    )
    parser.add_argument(
        "--rgb",
        required=True,
        help="Path to raw RGB24 replay file (width * height * 3 bytes per frame).",
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to per-frame CSV emitted by vbt-eval.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output MP4 video file path.",
    )
    parser.add_argument(
        "--fail-dir",
        default="",
        help="Optional directory to export up to --max-fail-frames missed frame PNGs and summary sheet.",
    )
    parser.add_argument(
        "--poses",
        default="",
        help="Optional board pose JSONL sidecar to draw person/lifter boxes and keypoints.",
    )
    parser.add_argument(
        "--candidates",
        default="",
        help="Optional per-frame candidate JSONL sidecar to draw candidate boxes/ellipses.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Output MP4 frame rate (default: 30).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Input RGB frame width in pixels (default: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Input RGB frame height in pixels (default: 480).",
    )
    parser.add_argument(
        "--max-fail-frames",
        type=int,
        default=DEFAULT_MAX_FAIL_FRAMES,
        help=f"Maximum number of missed frames to export to --fail-dir (default: {DEFAULT_MAX_FAIL_FRAMES}).",
    )
    return parser.parse_args(argv)


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a clean sans/mono TrueType font with cross-platform fallbacks."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def parse_float(value: str | None, default: float = float("nan")) -> float:
    """Parse a float field safely, returning default for empty or invalid values."""
    if value is None:
        return default
    text = value.strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "-"}:
        return default
    try:
        parsed = float(text)
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def parse_int(value: str | None, default: int = -1) -> int:
    """Parse an integer field safely."""
    if value is None:
        return default
    text = value.strip()
    if not text or text.lower() in {"none", "null", "na", "-"}:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def parse_optional_bool(value: str | None) -> bool | None:
    """Parse a tri-state boolean field ('true'/'1' -> True, 'false'/'0' -> False, empty -> None)."""
    if value is None:
        return None
    text = value.strip().lower()
    if not text or text in {"none", "null", "na", "-"}:
        return None
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    return None


def normalize_state(raw_state: str | None) -> tuple[str, str, str, str]:
    """Map raw state strings to canonical state key, label, fill color, and text color."""
    cleaned = (raw_state or "").strip().lower()
    for prefix in ("state_", "tracker_", "lock_"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]

    if cleaned in {"locked", "lock", "tracking"}:
        key = "locked"
    elif cleaned in {"correcting", "correct", "reacquiring", "reacquire"}:
        key = "correcting"
    elif cleaned in {"unconfirmed", "tentative", "init", "initializing", "searching"}:
        key = "unconfirmed"
    elif cleaned in {"lost", "unlocked", "none", ""}:
        key = "lost"
    else:
        label = (raw_state or "UNKNOWN").strip().upper() or "UNKNOWN"
        return ("unknown", label, "#94a3b8", "#0f172a")

    label, bg, fg = STATE_STYLES[key]
    return (key, label, bg, fg)


def load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read all per-frame CSV records emitted by vbt-eval."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV file contains no data rows: {csv_path}")
    return rows


def load_sidecar_jsonl(path_str: str) -> dict[int, dict[str, Any]]:
    """Load an optional frame-indexed JSONL sidecar (poses or candidates)."""
    if not path_str:
        return {}
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Sidecar JSONL not found: {path}")

    indexed: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            frame_idx = item.get("frame_index", item.get("frame", line_idx))
            indexed[int(frame_idx)] = item
    return indexed


def parse_row_candidates(
    row: dict[str, str], sidecar_entry: dict[str, Any] | None
) -> list[dict[str, float]]:
    """Extract candidate circle/box annotations from optional sidecar or CSV column."""
    raw_list: list[Any] = []
    if sidecar_entry is not None:
        raw_list = list(sidecar_entry.get("candidates") or [])
    elif row.get("candidates"):
        try:
            decoded = json.loads(row["candidates"])
            if isinstance(decoded, list):
                raw_list = decoded
        except json.JSONDecodeError:
            raw_list = []

    parsed: list[dict[str, float]] = []
    for item in raw_list:
        if isinstance(item, dict):
            x = float(item.get("x", item.get("cx", 0.0)))
            y = float(item.get("y", item.get("cy", 0.0)))
            r = float(item.get("r", item.get("radius", 0.0)))
            ar = float(item.get("axis_ratio", item.get("ar", 1.0)))
            if r > 0:
                parsed.append({"x": x, "y": y, "r": r, "ar": ar if ar > 0 else 1.0})
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            x = float(item[0])
            y = float(item[1])
            r = float(item[2])
            ar = float(item[3]) if len(item) >= 4 and float(item[3]) > 0 else 1.0
            if r > 0:
                parsed.append({"x": x, "y": y, "r": r, "ar": ar})
    return parsed


def draw_badge(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    bg_color: str,
    fg_color: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    pad_x: int = 8,
    pad_y: int = 4,
) -> int:
    """Draw a rounded pill badge and return its right-edge x coordinate."""
    x, y = xy
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    rect = (x, y, x + tw + pad_x * 2, y + th + pad_y * 2)
    draw.rounded_rectangle(rect, radius=5, fill=bg_color)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, font=font, fill=fg_color)
    return rect[2]


def draw_pose_overlays(
    draw: ImageDraw.ImageDraw,
    pose_entry: dict[str, Any] | None,
    row: dict[str, str],
    lifter_id: int,
    y_offset: int,
    small_font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    """Draw detected person boxes and highlight the active centered lifter box."""
    if pose_entry is not None:
        people = pose_entry.get("people") or []
        for idx, person in enumerate(people):
            pid = int(person.get("person_id", idx))
            x1 = float(person.get("x1", 0.0))
            y1 = float(person.get("y1", 0.0)) + y_offset
            x2 = float(person.get("x2", 0.0))
            y2 = float(person.get("y2", 0.0)) + y_offset
            if x2 <= x1 or y2 <= y1:
                continue

            is_lifter = lifter_id >= 0 and pid == lifter_id
            color = LIFTER_COLOR if is_lifter else PERSON_OTHER_COLOR
            width = 2 if is_lifter else 1
            draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
            tag = f"LIFTER #{pid}" if is_lifter else f"P{pid}"
            draw.text((x1 + 3, max(y_offset + 2, y1 + 2)), tag, font=small_font, fill=color)

            if is_lifter:
                for kp in person.get("keypoints") or []:
                    kp_id = int(kp.get("id", -1))
                    if kp_id not in COCO_KEYPOINT_FOCUS:
                        continue
                    kx = float(kp.get("x", 0.0))
                    ky = float(kp.get("y", 0.0))
                    conf = float(kp.get("confidence", 0.0))
                    if kx > 0.0 and ky > 0.0 and conf > 0.0:
                        draw.ellipse(
                            (kx - 3, ky + y_offset - 3, kx + 3, ky + y_offset + 3),
                            fill=LIFTER_COLOR,
                        )
        return

    # Fallback: draw lifter bounding box if provided directly in optional CSV columns.
    lx1 = parse_float(row.get("lifter_x1"))
    ly1 = parse_float(row.get("lifter_y1"))
    lx2 = parse_float(row.get("lifter_x2"))
    ly2 = parse_float(row.get("lifter_y2"))
    if (
        math.isfinite(lx1)
        and math.isfinite(ly1)
        and math.isfinite(lx2)
        and math.isfinite(ly2)
        and lx2 > lx1
        and ly2 > ly1
    ):
        draw.rectangle(
            (lx1, ly1 + y_offset, lx2, ly2 + y_offset),
            outline=LIFTER_COLOR,
            width=2,
        )
        label = f"LIFTER #{lifter_id}" if lifter_id >= 0 else "LIFTER"
        draw.text((lx1 + 4, ly1 + y_offset + 2), label, font=small_font, fill=LIFTER_COLOR)


def build_failure_summary(
    fail_frames: list[tuple[int, str, float, Image.Image]],
    output_path: Path,
    total_misses: int,
    total_gt_frames: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    small_font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    """Stitch sampled failure frames into a single review contact-sheet PNG."""
    if not fail_frames:
        return

    cols = min(4, len(fail_frames))
    rows = int(math.ceil(len(fail_frames) / cols))
    sample_w, sample_h = fail_frames[0][3].size
    thumb_w = 320
    thumb_h = max(1, int(round(sample_h * (thumb_w / sample_w))))
    pad = 12
    header_h = 44

    sheet_w = cols * thumb_w + (cols + 1) * pad
    sheet_h = header_h + rows * thumb_h + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(sheet)

    miss_rate = (100.0 * total_misses / total_gt_frames) if total_gt_frames > 0 else 0.0
    title = (
        f"FAILURE FRAMES SUMMARY   |   "
        f"Showing {len(fail_frames)} / {total_misses} missed frames "
        f"(miss rate {miss_rate:.1f}%)"
    )
    draw.text((pad, 13), title, font=font, fill=TEXT_PRIMARY)

    resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
    for idx, (frame_idx, state_label, err_px, frame_img) in enumerate(fail_frames):
        col = idx % cols
        row_idx = idx // cols
        x0 = pad + col * (thumb_w + pad)
        y0 = header_h + pad + row_idx * (thumb_h + pad)
        thumb = frame_img.resize((thumb_w, thumb_h), resample_bilinear)
        sheet.paste(thumb, (x0, y0))
        draw.rectangle(
            (x0, y0, x0 + thumb_w, y0 + thumb_h), outline=BORDER_COLOR, width=1
        )
        err_str = f"{err_px:.1f}px" if math.isfinite(err_px) else "N/A"
        caption = f"F{frame_idx:04d} {state_label} err={err_str}"
        draw.rectangle((x0, y0 + thumb_h - 18, x0 + thumb_w, y0 + thumb_h), fill="#08101a")
        draw.text((x0 + 6, y0 + thumb_h - 16), caption, font=small_font, fill="#ffd166")

    sheet.save(output_path)


def render_video(args: argparse.Namespace) -> int:
    """Render annotated MP4 video and optional failure PNGs."""
    if imageio_ffmpeg is None or Image is None or ImageDraw is None or ImageFont is None:
        raise RuntimeError(
            "Missing required dependencies 'Pillow' and 'imageio-ffmpeg'. "
            "Install them with: pip install pillow imageio-ffmpeg"
        )

    rgb_path = Path(args.rgb)
    csv_path = Path(args.csv)
    out_path = Path(args.out)

    if not rgb_path.is_file():
        raise FileNotFoundError(f"RGB file not found: {rgb_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    if args.width <= 0 or args.height <= 0:
        raise ValueError(f"Invalid dimensions: {args.width}x{args.height}")
    if args.fps <= 0:
        raise ValueError(f"FPS must be > 0, got {args.fps}")

    rows = load_csv_rows(csv_path)
    poses_by_frame = load_sidecar_jsonl(args.poses)
    cands_by_frame = load_sidecar_jsonl(args.candidates)

    frame_bytes = args.width * args.height * 3
    rgb_size = rgb_path.stat().st_size
    available_frames = rgb_size // frame_bytes
    if available_frames <= 0:
        raise ValueError(f"RGB file is smaller than one frame: {rgb_path}")

    # Ensure even dimensions for yuv420p H.264 compatibility.
    canvas_w = args.width + (args.width % 2)
    raw_h = HUD_HEIGHT + args.height + FOOTER_HEIGHT
    canvas_h = raw_h + (raw_h % 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fail_dir = Path(args.fail_dir) if args.fail_dir else None
    if fail_dir is not None:
        fail_dir.mkdir(parents=True, exist_ok=True)

    title_font = load_font(15)
    body_font = load_font(13)
    small_font = load_font(12)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{canvas_w}x{canvas_h}",
        "-r",
        f"{args.fps:g}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(out_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    trail: deque[tuple[float, float]] = deque(maxlen=TRAIL_LENGTH)
    fail_samples: list[tuple[int, str, float, Image.Image]] = []
    rendered_frames = 0
    gt_frames = 0
    hit_frames = 0
    miss_frames = 0

    try:
        with rgb_path.open("rb") as rgb_fh:
            for row_idx, row in enumerate(rows):
                frame_idx = parse_int(row.get("frame"), row_idx)
                if frame_idx < 0 or frame_idx >= available_frames:
                    continue

                rgb_fh.seek(frame_idx * frame_bytes)
                raw = rgb_fh.read(frame_bytes)
                if len(raw) != frame_bytes:
                    break

                seconds = parse_float(row.get("seconds"), frame_idx / args.fps)
                state_key, state_label, state_bg, state_fg = normalize_state(
                    row.get("state")
                )
                vel_valid = parse_optional_bool(row.get("velocity_valid"))
                x = parse_float(row.get("x"), 0.0)
                y = parse_float(row.get("y"), 0.0)
                r = parse_float(row.get("r"), 0.0)
                ar = parse_float(row.get("axis_ratio"), 1.0)
                if not math.isfinite(ar) or ar <= 0.0:
                    ar = 1.0
                track_id = parse_int(row.get("track_id"), -1)
                struct_score = parse_float(row.get("struct_score"))
                motion_score = parse_float(row.get("motion_score"))
                total_score = parse_float(row.get("total_score"))
                ref_x = parse_float(row.get("ref_x"))
                ref_y = parse_float(row.get("ref_y"))
                ref_d = parse_float(row.get("ref_d"))
                err_px = parse_float(row.get("err_px"))
                hit = parse_optional_bool(row.get("hit"))
                lifter_id = parse_int(row.get("lifter_id"), -1)
                cand_count = parse_int(row.get("cand_count"), 0)
                proc_ms = parse_float(row.get("ms"))
                phase = (row.get("phase") or "").strip()
                velocity = parse_float(row.get("velocity"))
                reps_val = parse_int(row.get("reps"), -1)

                has_gt = (
                    math.isfinite(ref_x)
                    and math.isfinite(ref_y)
                    and math.isfinite(ref_d)
                    and ref_d > 0.0
                )
                effective_hit = hit if has_gt else None
                if effective_hit is not None:
                    gt_frames += 1
                    if effective_hit:
                        hit_frames += 1
                    else:
                        miss_frames += 1

                canvas = Image.new("RGB", (canvas_w, canvas_h), BG_COLOR)
                frame_img = Image.frombytes("RGB", (args.width, args.height), raw)
                canvas.paste(frame_img, (0, HUD_HEIGHT))
                draw = ImageDraw.Draw(canvas)

                # 1. Optional person / centered lifter boxes from pose sidecar or CSV.
                draw_pose_overlays(
                    draw,
                    poses_by_frame.get(frame_idx),
                    row,
                    lifter_id,
                    HUD_HEIGHT,
                    small_font,
                )

                # 2. Optional candidate boxes/ellipses from candidate sidecar or CSV.
                for cand in parse_row_candidates(row, cands_by_frame.get(frame_idx)):
                    cx = cand["x"]
                    cy = cand["y"] + HUD_HEIGHT
                    crx = cand["r"] * cand["ar"]
                    cry = cand["r"]
                    draw.rectangle(
                        (cx - crx, cy - cry, cx + crx, cy + cry),
                        outline=CANDIDATE_COLOR,
                        width=1,
                    )

                # 3. Trajectory trail and state-colored locked ellipse.
                has_track = math.isfinite(r) and r > 0.0 and math.isfinite(x) and math.isfinite(y)
                if has_track:
                    trail.append((x, y + HUD_HEIGHT))
                    if len(trail) > 1:
                        draw.line(list(trail), fill=state_bg, width=2)
                    rx = r * ar
                    ry = r
                    cy = y + HUD_HEIGHT
                    draw.ellipse((x - rx, cy - ry, x + rx, cy + ry), outline=state_bg, width=3)
                    draw.ellipse((x - 3, cy - 3, x + 3, cy + 3), fill=state_bg)
                    if track_id >= 0:
                        draw.text(
                            (x + rx + 4, max(HUD_HEIGHT + 2, cy - 8)),
                            f"T{track_id}",
                            font=small_font,
                            fill=state_bg,
                        )
                elif state_key == "lost":
                    trail.clear()

                # 4. Green ground-truth crosshair and reference ring.
                if has_gt:
                    gy = ref_y + HUD_HEIGHT
                    if math.isfinite(ref_d) and ref_d > 0.0:
                        gr = ref_d * 0.5
                        draw.ellipse(
                            (ref_x - gr, gy - gr, ref_x + gr, gy + gr),
                            outline=GT_RING_COLOR,
                            width=1,
                        )
                    draw.line((ref_x - 10, gy, ref_x + 10, gy), fill=GT_COLOR, width=3)
                    draw.line((ref_x, gy - 10, ref_x, gy + 10), fill=GT_COLOR, width=3)
                    if has_track and effective_hit is False:
                        draw.line((x, y + HUD_HEIGHT, ref_x, gy), fill=MISS_LINE_COLOR, width=2)

                # 5. Top HUD bar: state badge, velocity/hit badges, scores, error, timing.
                draw.line((0, HUD_HEIGHT - 1, canvas_w, HUD_HEIGHT - 1), fill=BORDER_COLOR, width=1)
                cursor_x = 12
                cursor_x = draw_badge(
                    draw, (cursor_x, 10), state_label, state_bg, state_fg, title_font
                )
                cursor_x += 8

                vel_text = "VEL OK" if vel_valid else "VEL OFF"
                vel_bg = "#1b4332" if vel_valid else "#2b3645"
                vel_fg = "#74f9a0" if vel_valid else "#94a3b8"
                cursor_x = draw_badge(draw, (cursor_x, 11), vel_text, vel_bg, vel_fg, body_font)
                cursor_x += 8

                if effective_hit is not None:
                    hit_text = "HIT" if effective_hit else "MISS"
                    hit_bg = "#165c2e" if effective_hit else "#8f1d28"
                    hit_fg = "#9dffb0" if effective_hit else "#ffd6da"
                    cursor_x = draw_badge(
                        draw, (cursor_x, 11), hit_text, hit_bg, hit_fg, body_font
                    )
                    cursor_x += 8
                else:
                    cursor_x = draw_badge(
                        draw, (cursor_x, 11), "NO GT", "#2b3645", "#94a3b8", body_font
                    )
                    cursor_x += 8

                err_str = f"ERR {err_px:5.1f}px" if has_gt and math.isfinite(err_px) else "ERR   -- "
                ms_str = f"{proc_ms:4.1f}ms" if math.isfinite(proc_ms) else "--ms"
                right_hud = f"F{frame_idx:04d}  {seconds:06.2f}s  {err_str}  {ms_str}"
                draw.text((cursor_x + 4, 15), right_hud, font=body_font, fill=TEXT_PRIMARY)

                s_str = f"{struct_score:.2f}" if math.isfinite(struct_score) else "--"
                m_str = f"{motion_score:.2f}" if math.isfinite(motion_score) else "--"
                t_str = f"{total_score:.2f}" if math.isfinite(total_score) else "--"
                r_str = f"{r:4.1f}" if has_track else "  --"
                trk_str = f"#{track_id}" if track_id >= 0 else "--"
                lift_str = f"#{lifter_id}" if lifter_id >= 0 else "--"
                v_str = f"{velocity:+.2f}" if math.isfinite(velocity) else "--"
                rep_str = f"{reps_val}" if reps_val >= 0 else "--"
                ph_str = phase[:4].upper() if phase else "--"
                row2 = (
                    f"S {s_str} M {m_str} T {t_str} | "
                    f"TRK {trk_str} L {lift_str} C {cand_count:02d} R {r_str} | "
                    f"{ph_str} V {v_str} REP {rep_str}"
                )
                draw.text((12, 48), row2, font=body_font, fill=TEXT_MUTED)

                # 6. Footer bar with color legend and cumulative hit rate.
                footer_y = HUD_HEIGHT + args.height
                draw.line((0, footer_y, canvas_w, footer_y), fill=BORDER_COLOR, width=1)
                draw.text((12, footer_y + 7), "+ GT", font=small_font, fill=GT_COLOR)
                draw.text((54, footer_y + 7), "Locked", font=small_font, fill=STATE_STYLES["locked"][1])
                draw.text((112, footer_y + 7), "Correcting", font=small_font, fill=STATE_STYLES["correcting"][1])
                draw.text((190, footer_y + 7), "Unconfirmed", font=small_font, fill=STATE_STYLES["unconfirmed"][1])
                draw.text((282, footer_y + 7), "Lost", font=small_font, fill=STATE_STYLES["lost"][1])
                if gt_frames > 0:
                    hit_rate = 100.0 * hit_frames / gt_frames
                    stat_text = f"Hit {hit_rate:5.1f}% ({hit_frames}/{gt_frames})"
                    draw.text((canvas_w - 175, footer_y + 7), stat_text, font=small_font, fill=TEXT_PRIMARY)

                proc.stdin.write(canvas.tobytes())
                rendered_frames += 1

                # Export up to --max-fail-frames missed frames for offline inspection.
                if (
                    fail_dir is not None
                    and effective_hit is False
                    and len(fail_samples) < max(0, args.max_fail_frames)
                ):
                    sample_idx = len(fail_samples) + 1
                    fail_png = fail_dir / f"fail_{sample_idx:02d}_frame_{frame_idx:05d}.png"
                    canvas.save(fail_png)
                    fail_samples.append((frame_idx, state_label, err_px, canvas.copy()))
    finally:
        if proc.stdin is not None:
            proc.stdin.close()

    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    ret = proc.wait()
    if ret != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg exited with status {ret}: {err_msg}")

    if fail_dir is not None and fail_samples:
        build_failure_summary(
            fail_samples,
            fail_dir / "fail_summary.png",
            miss_frames,
            gt_frames,
            title_font,
            small_font,
        )

    print(
        f"Rendered {rendered_frames} frames -> {out_path} | "
        f"GT hits {hit_frames}/{gt_frames} | "
        f"exported {len(fail_samples)} failure PNGs",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    try:
        args = parse_args(argv)
        return render_video(args)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
