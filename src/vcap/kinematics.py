"""Measure track positions, velocities and representative frames on demand."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _interpolate_short_gaps(arr: np.ndarray, visible: np.ndarray, max_gap: int = 4) -> np.ndarray:
    """Linearly interpolate isolated invisible gaps of length <= max_gap without extrapolating ends."""
    out = arr.copy()
    n = len(visible)
    if n < 3 or not visible.any():
        return out
    vis_idx = np.flatnonzero(visible)
    for a, b in zip(vis_idx[:-1], vis_idx[1:]):
        gap = int(b - a - 1)
        if 0 < gap <= max_gap:
            frac = np.linspace(0.0, 1.0, gap + 2, dtype=np.float32)[1:-1]
            if out.ndim == 1:
                out[a + 1 : b] = (1.0 - frac) * out[a] + frac * out[b]
            else:
                out[a + 1 : b] = (1.0 - frac[:, None]) * out[a] + frac[:, None] * out[b]
    return out


def _pick_best_sprite_frame(
    m: np.ndarray,
    visible: np.ndarray,
    area: np.ndarray,
    bbox: np.ndarray,
    speed: np.ndarray,
    frames: np.ndarray | None = None,
) -> int:
    """Pick the cleanest, unclipped, lowest-motion-blur frame index for sprite extraction."""
    vis = np.flatnonzero(visible)
    if vis.size == 0:
        return 0
    h, w = m.shape[1], m.shape[2]
    med_area = float(np.median(area[vis]))
    size_ok = vis[area[vis] >= 0.72 * med_area]
    if size_ok.size == 0:
        size_ok = vis

    # Strongly prefer frames where the object is completely inside the image border (not clipped)
    margin = 2.0
    unclipped = np.array(
        [
            t
            for t in size_ok
            if (
                bbox[t, 0] >= margin
                and bbox[t, 1] >= margin
                and bbox[t, 2] <= (w - 1.0 - margin)
                and bbox[t, 3] <= (h - 1.0 - margin)
            )
        ],
        dtype=int,
    )
    pool = unclipped if unclipped.size > 0 else size_ok

    # Strongly prefer lowest-speed frames to avoid motion blur
    sp = speed[pool]
    min_sp = float(np.min(sp))
    calm = pool[sp <= min_sp + max(0.8, 0.15 * max(min_sp, 1.0))]
    if calm.size == 0:
        calm = pool

    if frames is not None and calm.size > 1:
        # Break ties among calm unclipped frames using Laplacian sharpness inside bbox
        sample = calm[np.linspace(0, calm.size - 1, min(12, calm.size), dtype=int)]
        best_t = int(sample[0])
        best_score = -1.0
        for t in sample:
            x1 = max(0, int(bbox[t, 0]))
            y1 = max(0, int(bbox[t, 1]))
            x2 = min(w, int(bbox[t, 2]) + 1)
            y2 = min(h, int(bbox[t, 3]) + 1)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = cv2.cvtColor(frames[int(t), y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
            sharp = float(cv2.Laplacian(crop, cv2.CV_32F).var())
            score = sharp / (1.0 + 0.5 * float(speed[int(t)]))
            if score > best_score:
                best_score = score
                best_t = int(t)
        return best_t

    # Otherwise pick the calmest frame with largest unclipped area
    return int(calm[int(np.argmax(area[calm] - 25.0 * speed[calm]))])


def extract_track_kinematics(
    masks: dict[str, np.ndarray],
    *,
    frames: np.ndarray | None = None,
    min_area: int = 4,
) -> dict[str, dict[str, Any]]:
    """Extract per-frame 24-fps kinematics arrays + best_sprite_frame from SAM 3 `[T, H, W]` masks."""
    out: dict[str, dict[str, Any]] = {}
    for key, raw in masks.items():
        m = np.asarray(raw, dtype=bool)
        if m.ndim != 3:
            continue
        t_len = m.shape[0]
        visible = np.zeros(t_len, dtype=bool)
        area = np.zeros(t_len, dtype=np.float32)
        cx = np.full(t_len, np.nan, dtype=np.float32)
        cy = np.full(t_len, np.nan, dtype=np.float32)
        rad = np.full(t_len, np.nan, dtype=np.float32)
        bbox = np.full((t_len, 4), np.nan, dtype=np.float32)

        for t in range(t_len):
            ys, xs = np.nonzero(m[t])
            cnt = int(xs.size)
            area[t] = float(cnt)
            if cnt < min_area:
                continue
            visible[t] = True
            cx[t] = float(xs.mean())
            cy[t] = float(ys.mean())
            rad[t] = math.sqrt(cnt / math.pi)
            bbox[t, 0] = float(xs.min())
            bbox[t, 1] = float(ys.min())
            bbox[t, 2] = float(xs.max())
            bbox[t, 3] = float(ys.max())

        cx_f = _interpolate_short_gaps(cx, visible)
        cy_f = _interpolate_short_gaps(cy, visible)
        rad_f = _interpolate_short_gaps(rad, visible)
        bbox_f = _interpolate_short_gaps(bbox, visible)
        finite = np.isfinite(cx_f) & np.isfinite(cy_f)

        vx = np.zeros(t_len, dtype=np.float32)
        vy = np.zeros(t_len, dtype=np.float32)
        for t in range(t_len):
            if not finite[t]:
                continue
            has_prev = t > 0 and finite[t - 1]
            has_next = t + 1 < t_len and finite[t + 1]
            if has_prev and has_next:
                vx[t] = 0.5 * (cx_f[t + 1] - cx_f[t - 1])
                vy[t] = 0.5 * (cy_f[t + 1] - cy_f[t - 1])
            elif has_next:
                vx[t] = cx_f[t + 1] - cx_f[t]
                vy[t] = cy_f[t + 1] - cy_f[t]
            elif has_prev:
                vx[t] = cx_f[t] - cx_f[t - 1]
                vy[t] = cy_f[t] - cy_f[t - 1]

        speed = np.hypot(vx, vy).astype(np.float32)
        dv = np.zeros(t_len, dtype=np.float32)
        for t in range(1, t_len):
            if finite[t] and finite[t - 1]:
                dv[t] = float(math.hypot(float(vx[t] - vx[t - 1]), float(vy[t] - vy[t - 1])))

        best_f = _pick_best_sprite_frame(m, visible, area, bbox_f, speed, frames=frames)
        out[key] = {
            "visible": visible,
            "area": area,
            "cx": cx_f,
            "cy": cy_f,
            "r": rad_f,
            "bbox": bbox_f,
            "vx": vx,
            "vy": vy,
            "speed": speed,
            "dv": dv,
            "best_sprite_frame": best_f,
        }
    return out
