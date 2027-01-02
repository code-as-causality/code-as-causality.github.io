"""Probe video files and align source dimensions to the H3 grid."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMeta:
    width: int
    height: int
    num_frames: int
    fps: float
    duration_sec: float


def probe_video(path: Path) -> VideoMeta:
    """Inspect video metadata using ffprobe with OpenCV fallback."""
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    stat = path.stat()
    return _probe_video(path, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=2048)
def _probe_video(path: Path, size: int, mtime_ns: int) -> VideoMeta:
    """Share probes across the two manifests until the file changes."""
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,duration",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            text=True,
            timeout=20,
        )
        parsed = json.loads(raw)
        stream = parsed["streams"][0]
        w = int(stream["width"])
        h = int(stream["height"])

        def _parse_rate(val: Any) -> float:
            s = str(val or "").strip()
            if not s or s.upper() == "N/A":
                return 0.0
            if "/" in s:
                num, den = s.split("/", 1)
                return float(num) / float(den) if float(den) != 0 else 0.0
            return float(s)

        fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate")) or 24.0
        dur = 0.0
        for cand_d in (stream.get("duration"), (parsed.get("format") or {}).get("duration")):
            if cand_d is not None and str(cand_d).strip().upper() not in ("", "N/A", "NONE"):
                try:
                    dur = float(cand_d)
                    break
                except ValueError:
                    pass
        nb_raw = stream.get("nb_frames")
        nb = int(nb_raw) if nb_raw and str(nb_raw).isdigit() else max(1, int(round(dur * fps)))
        if dur <= 0 and fps > 0:
            dur = nb / fps
        return VideoMeta(width=w, height=h, num_frames=nb, fps=fps, duration_sec=dur)
    except Exception:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nb = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        cap.release()
        return VideoMeta(
            width=w, height=h, num_frames=max(1, nb), fps=fps, duration_sec=max(1, nb) / max(fps, 1e-3)
        )


def _round32(val: float) -> int:
    return max(32, int(round(val / 32.0)) * 32)


def _floor32(val: float) -> int:
    return max(32, int(val // 32) * 32)


def aligned_resolution(
    src_w: int,
    src_h: int,
    long_side: int | None = None,
    short_side: int | None = None,
    *,
    mode: str | None = None,
) -> tuple[int, int]:
    """Return an aspect-preserving, MiniMax-H3-compatible (divisible by 32) `(width, height)`.

    Default (`VCAP_RESOLUTION_MODE=native_768p`): preserves native source resolution and aspect
    ratio with zero upscaling (exact zero-resize for clips already <= 768P and divisible by 32,
    e.g. 1344x768, 864x480, 704x384, 480x576; floor-to-32 without upscaling for 720p/480p/square
    sources like 1280x720 -> 1280x704, 854x480 -> 832x480, 944x944 -> 928x928), and proportionally
    scales oversized 1080p/4K/8K inputs to MiniMax-H3's official native 768P canvas ceiling
    (`<= 1344*768` pixels, e.g. 16:9 -> 1344x768, 2:1 -> 1344x672, 1080x1080 -> 992x992).

    Pass mode explicitly to mix resolutions in a batch. Otherwise use the env overrides:
      - `VCAP_RESOLUTION_MODE=native`: no ceiling, strictly nearest 32-multiple without upscaling.
      - `VCAP_RESOLUTION_MODE=640p`: aspect-preserving cap at 640x384 for 24 GB GPUs.
    """
    mode = (mode or os.getenv("VCAP_RESOLUTION_MODE") or "native_768p").strip().lower()
    if mode == "native":
        return _floor32(src_w), _floor32(src_h)

    if mode in ("640p", "384p", "low_vram"):
        max_long, max_short = 640, 384
    elif mode == "native_768p":
        max_long = long_side if long_side is not None else 1344
        max_short = short_side if short_side is not None else 768
    else:
        raise ValueError(f"Unknown resolution mode {mode!r}. Use native, native_768p or 640p.")

    max_pixels = max_long * max_short
    w, h = float(max(32, src_w)), float(max(32, src_h))
    cur_long = max(w, h)

    scale = 1.0
    if cur_long > max_long:
        scale = min(scale, max_long / cur_long)
    if (w * h * scale * scale) > max_pixels:
        scale = min(scale, (max_pixels / (w * h)) ** 0.5)

    if scale >= 1.0:
        out_w, out_h = _floor32(w), _floor32(h)
    else:
        out_w, out_h = _round32(w * scale), _round32(h * scale)
        if out_w * out_h > max_pixels:
            out_w, out_h = _floor32(w * scale), _floor32(h * scale)

    return out_w, out_h


def t2v_canvas(data_dir: Path, width: int, height: int, *, frames: int = 24, value: int = 24) -> Path:
    """Keep the source field in text-only manifests until the first H3 rollout is ready."""
    path = data_dir / f"_t2v_placeholder_{width}x{height}.mp4"
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")
    frame = np.full((height, width, 3), value, dtype=np.uint8)
    try:
        for _ in range(frames):
            writer.write(frame)
    finally:
        writer.release()
    return path
