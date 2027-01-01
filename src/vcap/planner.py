"""Plan SAM 3 tracks, author a pixel draft, calibrate the render and review the result."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from . import codex, fields, sam3, sandbox
from .config import Config, load_config
from .prompts import render_prompt
from .video_io import rgb_hash, write_json

_NEGATION_LEAK_RE = re.compile(
    r"\b(?:no|without|neither|nor|lack(?:s|ing)?|free\s+of|devoid\s+of|"
    r"absent|removed|remove|missing|deleted|delete|gone|disappear(?:ed|s|ing)?|vanish(?:ed|es|ing)?)\b",
    re.IGNORECASE,
)


_TRACK_PALETTE_BGR: list[tuple[int, int, int]] = [
    (66, 113, 248),  # coral
    (248, 189, 56),  # cyan
    (153, 211, 52),  # green
    (21, 204, 250),  # yellow
    (252, 132, 192),  # violet
    (182, 114, 244),  # pink
    (53, 230, 163),  # lime
    (250, 165, 96),  # blue
    (60, 146, 251),  # orange
    (191, 212, 45),  # teal
    (249, 121, 232),  # magenta
    (116, 186, 253),  # peach
]
_TRACK_PALETTE_NAMES: list[str] = [
    "coral",
    "cyan",
    "green",
    "yellow",
    "violet",
    "pink",
    "lime",
    "blue",
    "orange",
    "teal",
    "magenta",
    "peach",
]


def annotate_names_with_colors(
    names: dict[str, str], candidate_keys: Sequence[str] | None = None
) -> dict[str, str]:
    """Return a prompt-only `{track_id: 'concept [color]'}` mapping matching `_TRACK_PALETTE_BGR`."""
    sorted_keys = sorted(candidate_keys) if candidate_keys is not None else sorted(names.keys())
    col_name_of = {
        k: _TRACK_PALETTE_NAMES[i % len(_TRACK_PALETTE_NAMES)] for i, k in enumerate(sorted_keys)
    }
    return {k: f"{v} [{col_name_of.get(k, 'white')}]" for k, v in names.items()}


def _box_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 3) -> int:
    ix = max(0, min(a[2] + pad, b[2] + pad) - max(a[0] - pad, b[0] - pad))
    iy = max(0, min(a[3] + pad, b[3] + pad) - max(a[1] - pad, b[1] - pad))
    return ix * iy


def _place_non_overlapping_box(
    cx: int,
    cy: int,
    bw: int,
    bh: int,
    img_w: int,
    img_h: int,
    placed: list[tuple[int, int, int, int]],
    *,
    obj_bbox: tuple[int, int, int, int] | None = None,
    avoid_boxes: Sequence[tuple[int, int, int, int]] = (),
    prefer_outside: bool = False,
) -> tuple[int, int, int, int]:
    """Find a clamped pill bounding box near `(cx, cy)` minimizing overlap with badges and small objects."""
    candidates: list[tuple[int, int]] = []
    if prefer_outside and obj_bbox is not None:
        ox0, oy0, ox1, oy1 = obj_bbox
        gap = 8
        candidates.extend(
            [
                (cx, oy0 - bh // 2 - gap),
                (cx, oy1 + bh // 2 + gap),
                (ox1 + bw // 2 + gap, cy),
                (ox0 - bw // 2 - gap, cy),
                (ox1 + bw // 2 + gap, oy0 - bh // 2 - 4),
                (ox0 - bw // 2 - gap, oy0 - bh // 2 - 4),
                (ox1 + bw // 2 + gap, oy1 + bh // 2 + 4),
                (ox0 - bw // 2 - gap, oy1 + bh // 2 + 4),
                (cx, oy0 - bh // 2 - gap - 22),
                (cx, oy1 + bh // 2 + gap + 22),
                (ox1 + bw // 2 + gap + 24, cy),
                (ox0 - bw // 2 - gap - 24, cy),
            ]
        )
    else:
        candidates.extend(
            [
                (cx, cy),
                (cx, cy - 22),
                (cx, cy + 22),
                (cx + 28, cy),
                (cx - 28, cy),
                (cx + 26, cy - 22),
                (cx - 26, cy - 22),
                (cx + 26, cy + 22),
                (cx - 26, cy + 22),
                (cx, cy - 42),
                (cx, cy + 42),
                (cx + 48, cy - 20),
                (cx - 48, cy - 20),
                (cx + 48, cy + 20),
                (cx - 48, cy + 20),
                (cx, cy - 62),
                (cx, cy + 62),
                (cx + 68, cy),
                (cx - 68, cy),
            ]
        )

    best_box = None
    best_cost = 10**12
    for cand_cx, cand_cy in candidates:
        x0 = max(4, min(img_w - bw - 4, int(cand_cx) - bw // 2))
        y0 = max(4, min(img_h - bh - 4, int(cand_cy) - bh // 2))
        box = (x0, y0, x0 + bw, y0 + bh)
        badge_ov = sum(_box_overlap(box, p, pad=3) for p in placed)
        obj_ov = sum(_box_overlap(box, ab, pad=2) for ab in avoid_boxes)
        dist_pen = int(((x0 + bw / 2 - cx) ** 2 + (y0 + bh / 2 - cy) ** 2) ** 0.5)
        cost = badge_ov * 1000 + obj_ov * 200 + dist_pen
        if badge_ov == 0 and obj_ov == 0:
            placed.append(box)
            return box
        if cost < best_cost:
            best_cost = cost
            best_box = box
    assert best_box is not None
    placed.append(best_box)
    return best_box


def _draw_pill_badge(
    im: np.ndarray,
    text: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    border_bgr: tuple[int, int, int],
    *,
    font_scale: float = 0.42,
    text_bgr: tuple[int, int, int] = (255, 255, 255),
    bg_alpha: float = 0.78,
) -> None:
    """Draw a high-contrast dark pill badge with a crisp colored border."""
    roi = im[y0:y1, x0:x1]
    if roi.size > 0:
        dark = np.full_like(roi, (14, 16, 22))
        cv2.addWeighted(dark, bg_alpha, roi, 1.0 - bg_alpha, 0.0, dst=roi)
    cv2.rectangle(im, (x0, y0), (x1 - 1, y1 - 1), border_bgr, 1, cv2.LINE_AA)
    (_, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    tx = x0 + 4
    ty = y0 + (y1 - y0 + th - baseline) // 2 + 1
    cv2.putText(im, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(im, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_bgr, 1, cv2.LINE_AA)


def sample_frame_indices(
    num_frames: int,
    stride: int,
    start: int = 0,
    end: int | None = None,
) -> list[int]:
    """Return sorted unique frame indices at `stride` across [start, eff_end], always including both endpoints."""
    if num_frames <= 0:
        return []
    eff_start = max(0, min(int(start), num_frames - 1))
    eff_end = num_frames - 1 if end is None else max(eff_start, min(int(end), num_frames - 1))
    step = max(1, int(stride))
    idxs = set(range(eff_start, eff_end + 1, step))
    idxs.add(eff_start)
    idxs.add(eff_end)
    return sorted(idxs)


def save_individual_frames(
    frames: np.ndarray,
    out_dir: Path,
    indices: Sequence[int],
    candidates: dict[str, np.ndarray] | None = None,
    *,
    show_grid: bool = False,
    som_style: bool = False,
) -> list[Path]:
    """Save native-resolution source frames or Set-of-Mark overlays for the planner."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    sorted_keys = sorted(candidates.keys()) if candidates else []
    color_of = {k: _TRACK_PALETTE_BGR[i % len(_TRACK_PALETTE_BGR)] for i, k in enumerate(sorted_keys)}
    mean_area_of = {k: float(candidates[k].mean()) for k in sorted_keys} if candidates else {}
    saved: list[Path] = []
    for t_raw in indices:
        t = int(t_raw)
        im = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
        if candidates:
            active_items: list[tuple[str, np.ndarray, int, tuple[int, int, int]]] = []
            for key in sorted_keys:
                mask = candidates[key][t].astype(np.uint8)
                area = int(mask.sum())
                if area <= 0:
                    continue
                active_items.append((key, mask, area, color_of[key]))
            # 1. Subtle 16% translucent tint for non-background masks (largest -> smallest so nested child parts show cleanly)
            for key, mask, area, col in sorted(active_items, key=lambda x: x[2], reverse=True):
                if 0.0004 < mean_area_of.get(key, 0.0) < 0.45:
                    m_bool = mask > 0
                    tint = np.array(col, dtype=np.float32)
                    im[m_bool] = np.clip(0.84 * im[m_bool].astype(np.float32) + 0.16 * tint, 0, 255).astype(
                        np.uint8
                    )
            # 2. Double-stroke contours (4-px dark halo + 2-px vivid color), largest -> smallest so child edges stay on top
            for key, mask, area, col in sorted(active_items, key=lambda x: x[2], reverse=True):
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                cv2.drawContours(im, contours, -1, (10, 10, 10), 4, cv2.LINE_AA)
                cv2.drawContours(im, contours, -1, col, 2, cv2.LINE_AA)
            # 3. Collision-free dark pill SAM ID badges (smallest -> largest; small objects get outside callouts so their pixels stay uncovered)
            placed: list[tuple[int, int, int, int]] = [(0, 0, 62, 26)]  # reserve top-left f=t badge
            small_obj_boxes: list[tuple[int, int, int, int]] = []
            obj_geom: dict[str, tuple[int, int, tuple[int, int, int, int], bool, int, int, np.ndarray]] = {}
            for key, mask, area, col in active_items:
                ys, xs = np.nonzero(mask)
                ox0, oy0, ox1, oy1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                _, _, _, center = cv2.minMaxLoc(cv2.distanceTransform(mask, cv2.DIST_L2, 3))
                cx, cy = int(center[0]), int(center[1])
                (tw, th), _ = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                bw, bh = tw + 8, th + 7
                is_small = (area < bw * bh * 4.5) or ((ox1 - ox0) < bw * 2.2) or ((oy1 - oy0) < bh * 2.2)
                if is_small:
                    small_obj_boxes.append((ox0, oy0, ox1, oy1))
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                pts = np.vstack([c.reshape(-1, 2) for c in contours]) if contours else np.array([[cx, cy]])
                obj_geom[key] = (cx, cy, (ox0, oy0, ox1, oy1), is_small, bw, bh, pts)
            for key, mask, area, col in sorted(active_items, key=lambda x: x[2]):
                cx, cy, obj_bbox, is_small, bw, bh, edge_pts = obj_geom[key]
                x0, y0, x1, y1 = _place_non_overlapping_box(
                    cx,
                    cy,
                    bw,
                    bh,
                    w,
                    h,
                    placed,
                    obj_bbox=obj_bbox,
                    avoid_boxes=small_obj_boxes,
                    prefer_outside=is_small,
                )
                px_mid, py_mid = (x0 + x1) // 2, (y0 + y1) // 2
                if is_small or (px_mid - cx) ** 2 + (py_mid - cy) ** 2 > 144:
                    # Anchor leader line on nearest contour edge pixel so it never paints across the small object's body
                    if is_small and len(edge_pts) > 0:
                        d2 = (edge_pts[:, 0] - px_mid) ** 2 + (edge_pts[:, 1] - py_mid) ** 2
                        best_i = int(np.argmin(d2))
                        ax, ay = int(edge_pts[best_i, 0]), int(edge_pts[best_i, 1])
                    else:
                        ax, ay = cx, cy
                    cv2.line(im, (ax, ay), (px_mid, py_mid), (10, 10, 10), 3, cv2.LINE_AA)
                    cv2.line(im, (ax, ay), (px_mid, py_mid), col, 1, cv2.LINE_AA)
                    cv2.circle(im, (ax, ay), 3, (10, 10, 10), -1, cv2.LINE_AA)
                    cv2.circle(im, (ax, ay), 2, col, -1, cv2.LINE_AA)
                _draw_pill_badge(im, key, x0, y0, x1, y1, col, font_scale=0.42, text_bgr=(255, 255, 255))
        if show_grid:
            for frac in (0.2, 0.4, 0.6, 0.8):
                gx = int(round(w * frac))
                gy = int(round(h * frac))
                cv2.line(im, (gx, 0), (gx, h - 1), (180, 180, 180), 1)
                cv2.line(im, (0, gy), (w - 1, gy), (180, 180, 180), 1)
                if som_style:
                    cv2.putText(im, f"{frac:.1f}", (gx + 2, h - 5), 0, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.putText(im, f"{frac:.1f}", (2, gy - 2), 0, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(im, f"{frac:.1f}", (gx + 2, h - 5), 0, 0.36, (255, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(im, f"{frac:.1f}", (2, gy - 2), 0, 0.36, (255, 255, 0), 1, cv2.LINE_AA)
        badge = f"f={t}"
        if som_style:
            (btw, bth), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            _draw_pill_badge(im, badge, 4, 4, 4 + btw + 10, 4 + bth + 8, (220, 220, 220), font_scale=0.48)
        else:
            cv2.putText(im, badge, (5, 18), 0, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, badge, (5, 18), 0, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        p = out_dir / f"f{t:04d}.jpg"
        cv2.imwrite(str(p), im, [int(cv2.IMWRITE_JPEG_QUALITY), 95 if som_style else 92])
        saved.append(p)
    return saved


def save_individual_draft_check_frames(
    compiled_draft: np.ndarray,
    denoise: np.ndarray,
    start: int,
    end: int,
    out_dir: Path,
    *,
    stride: int = 8,
) -> list[Path]:
    """Save individual native-resolution compiled draft frames with edit-boundary contours."""
    out_dir.mkdir(parents=True, exist_ok=True)
    idxs = sample_frame_indices(len(compiled_draft), stride, start=start, end=end)
    saved: list[Path] = []
    for t in idxs:
        im = cv2.cvtColor(compiled_draft[t], cv2.COLOR_RGB2BGR)
        active = (denoise[t] > 0.05).astype(np.uint8)
        if active.any():
            contours, _ = cv2.findContours(active, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, contours, -1, (10, 10, 10), 4, cv2.LINE_AA)
            cv2.drawContours(im, contours, -1, (255, 255, 0), 2, cv2.LINE_AA)
        badge = f"DRAFT f={t}"
        (btw, bth), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        _draw_pill_badge(im, badge, 4, 4, 4 + btw + 10, 4 + bth + 8, (255, 255, 0), font_scale=0.48)
        p = out_dir / f"draft_f{t:04d}.jpg"
        cv2.imwrite(str(p), im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved.append(p)
    return saved


def plan_directory(
    frames: np.ndarray,
    instruction: str,
    cfg: Config | None = None,
    *,
    ref_image: np.ndarray | None = None,
    ref_frames: np.ndarray | None = None,
) -> Path:
    if ref_image is None and ref_frames is None:
        key_src = instruction
    else:
        ri_h = rgb_hash(ref_image[None, ...]) if ref_image is not None else ""
        rf_h = rgb_hash(ref_frames) if ref_frames is not None else ""
        key_src = f"{instruction}\0ref_img={ri_h}\0ref_fr={rf_h}"
    return sam3.source_dir(frames, cfg) / hashlib.sha256(key_src.encode()).hexdigest()


def validate_concepts(
    data: dict[str, Any],
    *,
    max_concepts: int = 8,
) -> list[str]:
    items = data["concepts"]
    if not isinstance(items, list) or any(
        not isinstance(x, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ’'/.&()-]{0,64}", x.strip())
        for x in items
    ):
        raise ValueError(f"Return up to {max_concepts} short English nouns/noun phrases")
    dedup = list(dict.fromkeys(x.strip().lower() for x in items))
    if not (1 <= len(dedup) <= max_concepts):
        raise ValueError(f"Return 1..{max_concepts} short English nouns/noun phrases")
    return dedup


def _perception_codex_params(c: Config) -> tuple[str, str]:
    """Model and reasoning effort for Session A (Stage 1 queries -> Stage 2B SAM 3 refinement)."""
    return (c.codex_perception_model or c.codex_model, c.codex_perception_effort or c.codex_effort)


def _critic_codex_params(c: Config) -> tuple[str, str]:
    """Model and reasoning effort for Session C (Stage 6 independent post-render critic)."""
    return (c.codex_critic_model or c.codex_model, c.codex_critic_effort or c.codex_effort)


def format_segmentation_notes(
    refinement: Mapping[str, Any] | None,
    names: Mapping[str, str] | None = None,
) -> str:
    """Format Stage 2B's SAM 3 audit outcome into a compact 1-2 line text handoff for Session B (Stage 3A).

    Carries the semantic insight from Session A into Session B without forwarding stale pre-refinement images.
    """
    if not refinement or not isinstance(refinement, Mapping):
        return ""
    reason = str(refinement.get("reason") or "").strip()
    extra = [str(x).strip() for x in (refinement.get("extra_concepts") or []) if str(x).strip()]
    pts = [p for p in (refinement.get("point_prompts") or []) if isinstance(p, Mapping)]
    refined_labels: list[str] = []
    if names:
        for tid, tname in names.items():
            if str(tid).startswith("P"):
                refined_labels.append(f"{tid}={tname!r}")
    elif pts:
        for p in pts:
            nm = str(p.get("name") or "").strip()
            if nm:
                refined_labels.append(repr(nm))
    if extra:
        for ec in extra:
            if not any(ec.lower() in lbl.lower() for lbl in refined_labels):
                refined_labels.append(repr(ec))
    parts: list[str] = []
    if reason:
        parts.append(reason)
    if refined_labels:
        parts.append(f"Refined tracks added: {', '.join(refined_labels[:6])}.")
    if not parts:
        return ""
    return "Segmentation audit notes (Session A -> Session B handoff): " + " ".join(parts)


def _save_reference_images(
    out_dir: Path,
    ref_image: np.ndarray | None = None,
    ref_frames: np.ndarray | None = None,
) -> tuple[list[Path], str]:
    """Save optional reference image / individual reference video frames (zero contact-sheet stitching)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    notes: list[str] = []
    if ref_image is not None:
        p = out_dir / "ref_image.jpg"
        cv2.imwrite(
            str(p),
            cv2.cvtColor(np.asarray(ref_image, dtype=np.uint8), cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )
        paths.append(p)
        h, w = ref_image.shape[:2]
        notes.append(
            f"`masks.ref_image` is available (uint8 RGB shape [{h}, {w}, 3]) representing `<Picture 1>` / reference image."
        )
    if ref_frames is not None and len(ref_frames) > 0:
        for idx, fr in enumerate(ref_frames):
            p = out_dir / f"ref_frame_{idx:02d}.jpg"
            cv2.imwrite(
                str(p),
                cv2.cvtColor(np.asarray(fr, dtype=np.uint8), cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
            paths.append(p)
        t_r, h_r, w_r = ref_frames.shape[:3]
        notes.append(
            f"`masks.ref_frames` is available (uint8 RGB shape [{t_r}, {h_r}, {w_r}, 3]) representing sampled frames of `<Video 2>` / reference video."
        )
    if not notes:
        return [], ""
    note_block = (
        "\n\n### Reference Conditioning Media (Attached Separately After Source Frames)\n"
        + "\n".join(f"- {n}" for n in notes)
        + "\nUse `masks.ref_image` / `masks.ref_frames` (read-only numpy arrays) directly when copying or referencing appearance, subject, or layout.\n"
    )
    return paths, note_block


def queries(
    frames: np.ndarray,
    instruction: str,
    cfg: Config | None = None,
    *,
    session_sink: dict[str, Any] | None = None,
    force_fresh: bool = False,
    ref_image: np.ndarray | None = None,
    ref_frames: np.ndarray | None = None,
) -> list[str]:
    """Fixed Call 1 (Session A start): source frames -> up to cfg.max_concepts grounded SAM 3 concepts."""
    c = cfg or load_config()
    max_c = max(4, int(c.max_concepts))
    directory = plan_directory(frames, instruction, c, ref_image=ref_image, ref_frames=ref_frames)
    prompt_hash = c.prompts.sha256("queries")[:12]
    path = directory / f"concepts-v{max_c}-min-{prompt_hash}.json"
    with sam3.file_lock(path.with_suffix(".lock")):
        if (not force_fresh) and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["concepts"]
        q_imgs = save_individual_frames(
            frames,
            directory / f"source_s{c.planner_frame_stride}",
            sample_frame_indices(len(frames), c.planner_frame_stride),
        )
        ref_imgs, ref_note = _save_reference_images(
            directory / "ref_media", ref_image=ref_image, ref_frames=ref_frames
        )
        if ref_imgs:
            q_imgs = list(q_imgs) + ref_imgs
        prompt = render_prompt(
            c.prompts.queries,
            {"max_concepts": max_c, "instruction": instruction},
            stage="queries",
        )
        if ref_note:
            prompt = prompt + ref_note
        p_model, p_effort = _perception_codex_params(c)
        values, meta = codex.ask_json(
            prompt,
            q_imgs,
            lambda d: validate_concepts(d, max_concepts=max_c),
            model=p_model,
            effort=p_effort,
            timeout_s=c.codex_timeout_s,
            persist_session=bool(c.share_perception_session),
        )
        if session_sink is not None and meta.get("session_id"):
            session_sink["session_id"] = meta["session_id"]
        write_json(path, {"concepts": values, "prompt_sha256": prompt_hash, "codex": meta})
        return values


def _merge_colliding_concept_names(old_name: str, new_name: str) -> str:
    """Strip contradictory relational modifiers (e.g. 'large X' vs 'small X') when two queries return the same 3D mask."""
    a, b = old_name.strip(), new_name.strip()
    if a.lower() == b.lower():
        return a
    stop = {"a", "an", "the"}
    toks_a = [w for w in a.lower().split() if w and w not in stop]
    set_b = {w for w in b.lower().split() if w and w not in stop}
    shared = [w for w in toks_a if w in set_b]
    return " ".join(shared) if shared else a


def _dedupe_insert_candidate(
    masks: dict[str, np.ndarray],
    names: dict[str, str],
    counts: dict[str, int],
    key: str,
    mask: np.ndarray,
    concept_name: str,
    *,
    iou_thresh: float,
) -> None:
    new_cnt = int(np.count_nonzero(mask))
    if new_cnt > 0:
        for k_old, m_old in masks.items():
            old_cnt = counts[k_old]
            if old_cnt <= 0:
                continue
            # Fast upper-bound filter: IoU <= min(a, b) / max(a, b)
            if min(new_cnt, old_cnt) < iou_thresh * max(new_cnt, old_cnt):
                continue
            inter = int(np.count_nonzero(m_old & mask))
            if inter <= 0:
                continue
            uni = old_cnt + new_cnt - inter
            if uni > 0 and (float(inter) / float(uni)) >= iou_thresh:
                names[k_old] = _merge_colliding_concept_names(names[k_old], concept_name)
                return
    masks[key] = mask
    names[key] = concept_name
    counts[key] = new_cnt


def load_candidates(
    frames: np.ndarray,
    concept_list: list[str],
    cfg: Config | None = None,
    *,
    point_specs: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    directory = sam3.source_dir(frames, cfg)
    masks: dict[str, np.ndarray] = {}
    names: dict[str, str] = {}
    counts: dict[str, int] = {}
    seq = 0
    for concept in concept_list:
        with np.load(sam3.mask_file(directory, concept), allow_pickle=False) as packed:
            for obj in sorted(packed.files, key=int):
                key = f"{chr(65 + seq)}{obj}"
                unpacked = np.unpackbits(packed[obj], axis=-1, count=frames.shape[2]).view(bool)
                _dedupe_insert_candidate(masks, names, counts, key, unpacked, concept, iou_thresh=0.82)
        seq += 1
    for pspec in point_specs or []:
        pfile = sam3.mask_file(directory, pspec["key"])
        if not pfile.is_file():
            continue
        with np.load(pfile, allow_pickle=False) as packed:
            for obj in sorted(packed.files, key=int):
                key = f"P{seq}_{obj}"
                unpacked = np.unpackbits(packed[obj], axis=-1, count=frames.shape[2]).view(bool)
                _dedupe_insert_candidate(
                    masks, names, counts, key, unpacked, str(pspec["name"]), iou_thresh=0.92
                )
        seq += 1
    return masks, names


def check_and_plan_sam3_refinement(
    frames: np.ndarray,
    masks: dict[str, np.ndarray],
    names: dict[str, str],
    instruction: str,
    folder: Path,
    cfg: Config | None = None,
    *,
    session_id: str | None = None,
    ref_image: np.ndarray | None = None,
    ref_frames: np.ndarray | None = None,
) -> dict[str, Any]:
    """Optional 1-shot SAM 3 mask audit (Session A continuation when share_perception_session is enabled)."""
    c = cfg or load_config()
    folder.mkdir(parents=True, exist_ok=True)
    audit_idxs = sorted(
        {int(x) for x in np.linspace(0, len(frames) - 1, min(8, len(frames))).round().astype(int)}
    )
    audit_imgs = save_individual_frames(
        frames,
        folder / "sam3_audit_frames",
        audit_idxs,
        masks,
        show_grid=True,
        som_style=True,
    )

    def _validate(d: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(d.get("ok"), bool):
            raise ValueError("Need ok: bool")
        extra = d.get("extra_concepts") or []
        if not isinstance(extra, list) or len(extra) > 3:
            raise ValueError("extra_concepts must be a list of at most 3 short noun phrases")
        clean_extra = [
            x.strip().lower()
            for x in extra
            if isinstance(x, str) and re.fullmatch(r"[A-Za-z][A-Za-z ’'/-]{0,64}", x.strip())
        ]
        pts_raw = d.get("point_prompts") or []
        if not isinstance(pts_raw, list) or len(pts_raw) > 3:
            raise ValueError("point_prompts must be a list of at most 3 objects")
        clean_pts: list[dict[str, Any]] = []
        for item in pts_raw:
            if not isinstance(item, dict):
                raise ValueError("Each point_prompt must be an object")
            nm = str(item.get("name") or "").strip().lower()
            fi = int(item.get("frame_index", 0))
            pts = item.get("points") or []
            lbls = item.get("point_labels") or []
            if not nm or not (0 <= fi < len(frames)) or not pts or len(pts) != len(lbls) or len(pts) > 8:
                raise ValueError(f"Invalid point_prompt: {item!r}")
            norm_pts = []
            for p in pts:
                if not isinstance(p, (list, tuple)) or len(p) != 2:
                    raise ValueError(f"Point must be [x, y], got {p!r}")
                x, y = float(p[0]), float(p[1])
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(f"Point coords must be normalized in [0, 1], got [{x}, {y}]")
                norm_pts.append([round(x, 4), round(y, 4)])
            norm_lbls = [1 if int(v) > 0 else 0 for v in lbls]
            if not any(v == 1 for v in norm_lbls):
                raise ValueError("Each point_prompt needs at least one positive point (label=1)")
            spec = {"name": nm, "frame_index": fi, "points": norm_pts, "point_labels": norm_lbls}
            spec["key"] = sam3.point_prompt_key(spec)
            clean_pts.append(spec)
        return {
            "ok": bool(d["ok"]),
            "extra_concepts": clean_extra,
            "point_prompts": clean_pts,
            "reason": str(d.get("reason", "")),
        }

    prompt_names = annotate_names_with_colors(names, list(masks))
    prompt = render_prompt(
        c.prompts.sam3_refinement,
        {
            "names_json": json.dumps(prompt_names),
            "zoom_clause": ".",
            "instruction": instruction,
        },
        stage="sam3_refinement",
    )
    p_model, p_effort = _perception_codex_params(c)
    resumed = False
    ref_meta: dict[str, Any] = {}
    if not (c.share_perception_session and session_id) and (
        ref_image is not None or ref_frames is not None
    ):
        r_imgs, r_note = _save_reference_images(
            folder / "sam3_audit_ref_media", ref_image=ref_image, ref_frames=ref_frames
        )
        if r_imgs:
            audit_imgs = list(audit_imgs) + r_imgs
        if r_note:
            prompt = f"{prompt.rstrip()}{r_note}"
    if c.share_perception_session and session_id:
        try:
            res, ref_meta = codex.ask_json(
                prompt,
                audit_imgs,
                _validate,
                model=p_model,
                effort=p_effort,
                timeout_s=c.codex_timeout_s,
                session_id=session_id,
            )
            resumed = True
        except Exception:
            res, ref_meta = codex.ask_json(
                prompt,
                audit_imgs,
                _validate,
                model=p_model,
                effort=p_effort,
                timeout_s=c.codex_timeout_s,
            )
    else:
        res, ref_meta = codex.ask_json(
            prompt,
            audit_imgs,
            _validate,
            model=p_model,
            effort=p_effort,
            timeout_s=c.codex_timeout_s,
        )
    if c.share_perception_session:
        res["session_resumed"] = resumed
        if ref_meta.get("session_id"):
            res["session_id"] = ref_meta["session_id"]
    write_json(folder / "sam3-refinement.json", res)
    return res


def validate_concise_prompts(
    caption: str,
    negative_caption: str = "",
    *,
    require_negative: bool = True,
) -> None:
    cap = caption.strip()
    neg = negative_caption.strip()
    if not cap:
        raise ValueError("caption must be non-empty")
    if require_negative and not neg:
        raise ValueError("negative_caption must be a non-empty comma-separated list")
    if len(cap.split()) > 38:
        raise ValueError(f"caption is too long ({len(cap.split())} words; keep <= 38 words)")
    if m := _NEGATION_LEAK_RE.search(cap):
        hint = (
            "move excluded entities into negative_caption."
            if require_negative
            else "describe only visible target content."
        )
        raise ValueError(
            f"Positive-only caption must not contain negation or removed-object phrasing ({m.group(0)!r}); {hint}"
        )


SEMANTIC_REDRAW_STRENGTHS: dict[str, float] = {
    "polish_minimal": 0.42,
    "polish_seams": 0.58,
    "refine_structure": 0.75,
    "synthesize_local": 0.85,
    "synthesize_full": 0.92,
    "synthesize_strong": 0.975,
    "synthesize_deep": 0.985,
}
SEMANTIC_PERM_BG_LEVELS: dict[str, float] = {
    "none": 0.0,
    "soft": 0.65,
    "structured": 0.82,
}
SEMANTIC_SOURCE_RETENTIONS: dict[str, float] = {
    "none": 0.0,
    "light": 0.20,
    "moderate": 0.32,
    "strong": 0.48,
}
SEMANTIC_POLISH_LEVELS: frozenset[str] = frozenset({"polish_minimal", "polish_seams"})


def validate_perm_bg_redraw(perm_bg_redraw: Any) -> tuple[str, float]:
    if perm_bg_redraw is None:
        return "none", 0.0
    if not isinstance(perm_bg_redraw, str):
        raise ValueError(
            f"perm_bg_redraw must be one of {list(SEMANTIC_PERM_BG_LEVELS)}, got {perm_bg_redraw!r}"
        )
    key = perm_bg_redraw.strip().lower()
    if key not in SEMANTIC_PERM_BG_LEVELS:
        raise ValueError(
            f"perm_bg_redraw must be one of {list(SEMANTIC_PERM_BG_LEVELS)}, got {perm_bg_redraw!r}"
        )
    return key, SEMANTIC_PERM_BG_LEVELS[key]


def validate_semantic_params(
    redraw_strength: Any,
    source_retention: Any,
) -> tuple[str, str, float, float]:
    table = SEMANTIC_REDRAW_STRENGTHS
    if not isinstance(redraw_strength, str):
        raise ValueError(f"redraw_strength must be one of {list(table)}, got {redraw_strength!r}")
    if not isinstance(source_retention, str):
        raise ValueError(
            f"source_retention must be one of {list(SEMANTIC_SOURCE_RETENTIONS)}, got {source_retention!r}"
        )
    rs = redraw_strength.strip().lower()
    sr = source_retention.strip().lower()
    if rs not in table:
        raise ValueError(f"redraw_strength must be one of {list(table)}, got {redraw_strength!r}")
    if sr not in SEMANTIC_SOURCE_RETENTIONS:
        raise ValueError(
            f"source_retention must be one of {list(SEMANTIC_SOURCE_RETENTIONS)}, got {source_retention!r}"
        )
    if rs in SEMANTIC_POLISH_LEVELS and sr != "none":
        raise ValueError(
            f"Invalid pair: redraw_strength={rs!r} already preserves the photographic draft directly; "
            f"set source_retention='none' (got {sr!r}, which blends old source content back over the draft)"
        )
    return rs, sr, table[rs], SEMANTIC_SOURCE_RETENTIONS[sr]


def derive_coupled_fields(spec: dict[str, Any]) -> dict[str, Any]:
    """Map the seven redraw and four retention levels to the sampler parameters."""
    rs, sr, sig_raw, lam_raw = validate_semantic_params(
        spec.get("redraw_strength"), spec.get("source_retention")
    )
    spec["redraw_strength"] = rs
    spec["source_retention"] = sr
    sig_val, lam_val = round(sig_raw, 4), round(lam_raw, 4)
    if "perm_bg_redraw" in spec:
        pb_key, pb_val = validate_perm_bg_redraw(spec.get("perm_bg_redraw"))
        spec["perm_bg_redraw"] = pb_key
        spec["perm_bg_target_b"] = round(float(pb_val), 4)
    spec.setdefault("destination", [])
    if spec.get("edit_mode") == "physics":
        spec["protect"] = []
    spec["lam"] = lam_val
    spec["lam_end"] = lam_val
    spec["sigma_start"] = sig_val
    spec["beta"] = round(max(0.0, min(1.0, 1.0 - lam_val)), 4)
    strengths = {k: 0.40 for k in spec["context"]}
    for k in spec["edit"]:
        strengths[k] = 1.0
    spec["strengths"] = strengths
    spec["new_pixel_strength"] = 1.0
    return spec


def validate_author_only_plan(
    data: dict[str, Any],
    names: dict[str, str],
    num_frames: int,
) -> dict[str, Any]:
    """Validate the edit program before running it on the tracked frames."""
    required = {"edit_mode", "code"}
    allowed = required | {"protect"}
    keys = set(data)
    if not required.issubset(keys) or not keys.issubset(allowed):
        raise ValueError(f"Return keys {sorted(required)} (optional: protect), got {sorted(data)}")
    if isinstance(data["edit_mode"], str):
        data["edit_mode"] = data["edit_mode"].strip().lower()
    if data["edit_mode"] not in ("character", "physics"):
        raise ValueError(f"edit_mode must be 'character' or 'physics', got {data['edit_mode']!r}")
    prot = data.get("protect", [])
    if not isinstance(prot, list) or any(k not in names for k in prot):
        raise ValueError("Invalid SAM IDs for protect")
    data["protect"] = [] if data["edit_mode"] == "physics" else prot
    if not isinstance(data.get("code"), str) or not data["code"].strip():
        raise ValueError("Return executable Python source for def edit_video(frames, masks) in `code`")
    data["edit"] = []
    data["context"] = []
    data["reference"] = []
    data["boundary"] = "normal"
    data["caption"] = ""
    data["src_caption"] = ""
    data["negative_caption"] = ""
    data["region_reason"] = ""
    data["start"] = 0
    data["end"] = num_frames - 1
    return data


def validate_render_controls_response(
    data: dict[str, Any],
    *,
    edit_mode: str,
) -> dict[str, Any]:
    """Validate captions and semantic controls for the inspected draft."""
    if not isinstance(data.get("ok"), bool) or not isinstance(data.get("issue"), str):
        raise ValueError("Need ok: bool and issue: str")
    if not isinstance(data.get("caption"), str):
        raise ValueError("caption must be a string")
    validate_concise_prompts(data["caption"], require_negative=False)
    out: dict[str, Any] = {
        "ok": bool(data["ok"]),
        "issue": str(data["issue"]).strip(),
        "caption": str(data["caption"]).strip(),
    }
    rs, sr, sig, lm = validate_semantic_params(data.get("redraw_strength"), data.get("source_retention"))
    out["redraw_strength"] = rs
    out["source_retention"] = sr
    out["sigma_start"] = float(sig)
    out["lam"] = float(lm)
    pb_key, pb_val = validate_perm_bg_redraw(data.get("perm_bg_redraw", "none"))
    out["perm_bg_redraw"] = pb_key
    out["perm_bg_target_b"] = float(pb_val)
    is_pure_sdedit_physics = (edit_mode == "physics") and (sr == "none")
    src_cap = data.get("src_caption")
    if is_pure_sdedit_physics:
        if src_cap is None:
            out["src_caption"] = ""
        elif not isinstance(src_cap, str) or len(src_cap.strip().split()) > 38:
            raise ValueError("src_caption must be a concise string (<= 38 words)")
        else:
            out["src_caption"] = src_cap.strip()
    else:
        if not isinstance(src_cap, str) or not src_cap.strip() or len(src_cap.strip().split()) > 38:
            raise ValueError("src_caption must be a concise non-empty string (<= 38 words)")
        out["src_caption"] = src_cap.strip()

    if not out["ok"]:
        rev = data.get("code")
        if not isinstance(rev, str) or not rev.strip():
            raise ValueError("When ok is false, return revised def edit_video(frames, masks) in `code`")
        out["code"] = rev
    return out


def apply_requested_window(
    program: dict[str, Any], source_spec: dict[str, Any] | None, frame_count: int
) -> dict[str, Any]:
    if not source_spec or ("edit_start_frame" not in source_spec and "edit_end_frame" not in source_spec):
        return program
    start = int(source_spec.get("edit_start_frame", program["start"]))
    end = int(source_spec.get("edit_end_frame", program["end"]))
    if not (0 <= start <= end < frame_count):
        raise ValueError(f"Requested edit window [{start}, {end}] outside [0, {frame_count - 1}]")
    out = dict(program)
    out["start"] = start
    out["end"] = end
    return out


_DYNAMICAL_PARAM_RE = re.compile(
    r"\b(?:friction|speed|velocity|acceleration|mass|heavier|lighter|weight|restitution|bounc\w*|gravity|power|underpowered|overpowered|torque|flow|drag|damping|push|force|impulse)\b",
    re.IGNORECASE,
)
_FRAME0_STRUCTURAL_EDIT_RE = re.compile(
    r"\b(?:add|place|insert|introduce|put|remove|delete|erase|eliminate|replace|swap|color|recolor|brighten|darken|style|transform)\b",
    re.IGNORECASE,
)


def requires_frame0_pixel_change(instruction: str, edit_mode: str = "") -> bool:
    """Return True when a 'From frame 1' instruction genuinely requires mutating frame t=0 pixels.

    Pure dynamical parameter edits in physics (changing initial speed, friction, mass, restitution,
    gravity, or force without adding/removing/replacing an object) satisfy x(0) == x_src(0) at t=0
    and only diverge in position for t >= 1; leaving t=0 untouched is physically exact and preserves
    the crisp frame-0 anchor guide in MiniMax-H3.
    """
    if str(edit_mode or "").strip().lower() == "physics":
        if _DYNAMICAL_PARAM_RE.search(instruction) and not _FRAME0_STRUCTURAL_EDIT_RE.search(instruction):
            return False
    return True


def normalize_first_frame_start(program: dict[str, Any], instruction: str) -> dict[str, Any]:
    """Normalize 1-based 'from frame 1' phrasing mapped off-by-one to start=1 -> 0 when t=0 must change."""
    if (
        int(program.get("start", 0)) == 1
        and re.search(r"\bfrom\s+frame\s+1\b", instruction, re.IGNORECASE)
        and requires_frame0_pixel_change(instruction, str(program.get("edit_mode", "")))
    ):
        out = dict(program)
        out["start"] = 0
        return out
    return program


def validate_compiled_draft_sanity(
    frames: np.ndarray,
    raw_pixels: np.ndarray,
    compiled_draft: np.ndarray,
    alpha: np.ndarray,
    start: int,
    end: int,
    *,
    min_mae: float = 6.0,
    min_survival: float = 0.35,
) -> dict[str, float]:
    """Fast (~0.1s) deterministic sanity check ensuring the edit visibly survived fields.build()."""
    if np.array_equal(frames, compiled_draft):
        raise ValueError("No visible edit survived the compositor (compiled draft == source)")
    sl = slice(start, end + 1)
    src_w = frames[sl].astype(np.float32)
    raw_w = raw_pixels[sl].astype(np.float32)
    cmp_w = compiled_draft[sl].astype(np.float32)
    alp_w = alpha[sl]

    raw_diff = np.mean(np.abs(raw_w - src_w), axis=-1)
    cmp_diff = np.mean(np.abs(cmp_w - src_w), axis=-1)
    raw_changed = raw_diff > 8.0
    cmp_changed = cmp_diff > 8.0
    raw_cnt = int(raw_changed.sum())
    surv_cnt = int((raw_changed & cmp_changed).sum())
    survival = float(surv_cnt / raw_cnt) if raw_cnt > 0 else 0.0

    active = alp_w > 0.25
    if not active.any():
        raise ValueError("Writable alpha mask is empty inside [start..end]")
    active_diffs = cmp_diff[active]
    edit_mae = float(active_diffs.mean())
    edit_p90 = float(np.percentile(active_diffs, 90))
    surv_active = active & cmp_changed
    surv_active_cnt = int(surv_active.sum())
    changed_mae = float(cmp_diff[surv_active].mean()) if surv_active_cnt > 0 else 0.0
    has_clear_localized_edit = surv_active_cnt >= 256 and changed_mae >= 15.0
    if raw_cnt == 0:
        raise ValueError("edit_video(frames) produced almost zero pixel change inside [start..end]")
    if survival < min_survival:
        raise ValueError(
            f"Compositor clipped {100.0 * (1.0 - survival):.1f}% of authored pixels "
            f"(survival={survival:.2f} < {min_survival:.2f}); check SAM 3 roles/protect/reference overlap."
        )
    if edit_mae < min_mae and edit_p90 < 15.0 and not has_clear_localized_edit:
        raise ValueError(
            f"Compiled draft change inside writable mask is too faint (MAE={edit_mae:.2f}, p90={edit_p90:.2f}, "
            f"changed_px={surv_active_cnt}, changed_mae={changed_mae:.2f}); "
            "make the target edit clearly visible in edit_video(frames)."
        )
    draft_flicker_ratio = 1.0
    if len(src_w) >= 3:
        df_src = np.abs(np.diff(src_w, axis=0)).mean(axis=-1)
        df_cmp = np.abs(np.diff(cmp_w, axis=0)).mean(axis=-1)
        act_t = active[1:] & active[:-1]
        if act_t.any():
            src_m = float(df_src[act_t].mean())
            cmp_m = float(df_cmp[act_t].mean())
            draft_flicker_ratio = cmp_m / max(src_m, 0.5)
    return {
        "edit_mae": round(edit_mae, 3),
        "edit_p90": round(edit_p90, 3),
        "survival_ratio": round(survival, 4),
        "raw_changed_pct": round(100.0 * float(raw_changed.mean()), 3),
        "draft_flicker_ratio": round(draft_flicker_ratio, 3),
    }


def plan_and_author(
    frames: np.ndarray,
    masks: dict[str, np.ndarray],
    names: dict[str, str],
    instruction: str,
    folder: Path,
    cfg: Config | None = None,
    *,
    source_spec: dict[str, Any] | None = None,
    executor=sandbox.run_edit_code,
    segmentation_notes: str = "",
    ref_image: np.ndarray | None = None,
    ref_frames: np.ndarray | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Author and check a draft in one session before compiling the spatial fields."""
    c = cfg or load_config()
    folder.mkdir(parents=True, exist_ok=True)
    idxs = sample_frame_indices(len(frames), c.planner_frame_stride)
    author_imgs = save_individual_frames(frames, folder / "author_frames", idxs, masks, som_style=True)
    prompt_names = annotate_names_with_colors(names, list(masks))
    required_keys = ["code", "edit_mode"]
    seg_notes_clean = (
        segmentation_notes.strip() if (c.handoff_segmentation_notes and segmentation_notes) else ""
    )
    seg_notes_block = f"\n{seg_notes_clean}\n" if seg_notes_clean else ""
    prompt = render_prompt(
        c.prompts.plan_and_author,
        {
            "names_json": json.dumps(prompt_names),
            "instruction": instruction,
            "frame_shape": list(frames.shape),
            "num_frames": len(frames),
            "height": frames.shape[1],
            "width": frames.shape[2],
            "last_frame": len(frames) - 1,
            "segmentation_notes_block": seg_notes_block,
            "required_keys": required_keys,
        },
        stage="plan_and_author",
    )
    if seg_notes_clean and not c.prompts.stage_uses("plan_and_author", "segmentation_notes_block"):
        prompt = f"{prompt.rstrip()}\n\n{seg_notes_clean}"
    ref_imgs, ref_note = _save_reference_images(
        folder / "ref_media", ref_image=ref_image, ref_frames=ref_frames
    )
    if ref_imgs:
        author_imgs = list(author_imgs) + ref_imgs
    if ref_note:
        prompt = f"{prompt.rstrip()}{ref_note}"

    data, meta = codex.ask_json(
        prompt,
        author_imgs,
        lambda d: validate_author_only_plan(d, names, len(frames)),
        model=c.codex_model,
        effort=c.codex_effort,
        timeout_s=c.codex_timeout_s,
        persist_session=True,
    )
    session_id = meta.get("session_id")
    code = data.pop("code")
    spec = normalize_first_frame_start(
        apply_requested_window(dict(data), source_spec, len(frames)), instruction
    )
    spec.setdefault("destination", [])
    spec["sigma_start"] = 0.75
    spec["lam"] = 0.0
    spec["lam_end"] = 0.0
    spec["beta"] = 1.0
    spec["strengths"] = {}
    spec["new_pixel_strength"] = 1.0
    prompts_sha = c.prompts.sha256()
    cfg_path_str = str(c.config_path) if c.config_path is not None else None
    write_json(
        folder / "sam3-program.json",
        {
            "program": spec,
            "track_names": names,
            "planner": meta,
            "config_path": cfg_path_str,
            "prompts_sha256": prompts_sha,
        },
    )

    def _compile_fields(
        pixels: np.ndarray,
        support: np.ndarray,
        *,
        eff_spec: dict[str, Any] | None = None,
    ):
        return fields.build(
            frames,
            masks,
            eff_spec or spec,
            draw_frame=lambda t, _p, prop=pixels, wm=support: (prop[t], wm[t]),
            ramp_frames=c.ramp_frames,
            boundary_blur_sigma=c.boundary_blur_sigma,
            distance_buffer_px=c.distance_buffer_px,
            sam_object_wrap=c.sam_object_wrap,
            scale_adaptive_buffer=c.scale_adaptive_buffer,
            st3d_motion_buffer=c.st3d_motion_buffer,
            progress_space_mask=c.progress_space_mask,
            physics_respect_vacated_mask=c.physics_respect_vacated_mask,
            unclamp_mid_write_mask=c.unclamp_mid_write_mask,
            names=names,
        )

    def _run_and_compile(src_code: str, *, preview_only: bool = False):
        (folder / "edit_video.py").write_text(src_code, encoding="utf-8")
        meta_path = folder / "sandbox_meta.json"
        perm_path = folder / "perm_bg.npy"
        if executor is sandbox.run_edit_code:
            meta_path.unlink(missing_ok=True)
            perm_path.unlink(missing_ok=True)
            pixels, support = executor(
                src_code,
                frames,
                sam_tracks=masks,
                sam_names=names,
                timeout_s=sandbox.DEFAULT_SANDBOX_TIMEOUT_S,
                perm_bg_out=perm_path,
                meta_out=meta_path,
                ref_image=ref_image,
                ref_frames=ref_frames,
            )
        else:
            pixels, support = executor(
                src_code, frames, sam_tracks=masks, timeout_s=sandbox.DEFAULT_SANDBOX_TIMEOUT_S
            )
        trial_spec = dict(spec)
        if meta_path.is_file():
            try:
                sbx_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                trial_spec["pure_removal"] = bool(sbx_meta.get("pure_removal", False))
            except Exception:
                trial_spec["pure_removal"] = False
        if not (source_spec and ("edit_start_frame" in source_spec or "edit_end_frame" in source_spec)):
            active_t = np.flatnonzero((np.asarray(support) > 0).reshape(len(frames), -1).any(axis=1))
            if active_t.size == 0:
                raise ValueError("edit_video(frames, masks) produced zero pixel changes (draft == frames)")
            if (
                int(active_t[0]) == 1
                and re.search(r"\bfrom\s+frame\s+1\b", instruction, re.IGNORECASE)
                and requires_frame0_pixel_change(instruction, str(trial_spec.get("edit_mode", "")))
            ):
                raise ValueError(
                    "Instruction starts 'From frame 1 onwards' (0-indexed t=0), but edit_video left frame 0 "
                    "untouched (first edited frame was t=1); include frame t=0 (e.g. range(0, T))."
                )
            trial_spec["start"] = int(active_t[0])
            trial_spec["end"] = int(active_t[-1])
        if preview_only:
            locked = (
                fields.union(masks, trial_spec.get("protect", []), frames.shape[:3])
                if trial_spec.get("protect")
                else np.zeros(frames.shape[:3], dtype=bool)
            )
            sup_f = np.clip(np.asarray(support, dtype=np.float32), 0.0, 1.0) * (~locked)
            prev_draft = np.where((sup_f > 0.0)[..., None], pixels, frames).astype(np.uint8)
            out_compiled = (prev_draft, sup_f, np.zeros_like(sup_f), sup_f)
        else:
            out_compiled = _compile_fields(pixels, support, eff_spec=trial_spec)
        out_sanity = validate_compiled_draft_sanity(
            frames, pixels, out_compiled[0], out_compiled[3], trial_spec["start"], trial_spec["end"]
        )
        spec["start"] = trial_spec["start"]
        spec["end"] = trial_spec["end"]
        if "pure_removal" in trial_spec:
            spec["pure_removal"] = trial_spec["pure_removal"]
        np.save(folder / "authored_support.npy", support)
        if c.post_render_critic:
            np.save(folder / "authored_pixels.npy", pixels)
        perm_arr = np.load(perm_path, allow_pickle=False).astype(bool) if (perm_path.is_file()) else None
        return out_compiled, out_sanity, pixels, support, perm_arr

    compiled = None
    last_pixels = None
    last_support = None
    last_perm_bg = None
    sanity: dict[str, float] = {}
    for attempt in range(2):
        try:
            compiled, sanity, last_pixels, last_support, last_perm_bg = _run_and_compile(
                code, preview_only=True
            )
            break
        except Exception as exc:
            last_err = str(exc)[-1800:]
            if attempt == 1:
                raise RuntimeError(f"Draft execution failed: {last_err}") from exc
            fix_prompt = render_prompt(
                c.prompts.code_fix,
                {
                    "instruction": instruction,
                    "names_json": json.dumps(names),
                    "frame_shape": list(frames.shape),
                    "error": last_err,
                    "code": code,
                },
                stage="code_fix",
            )
            code, fix_meta = codex.ask_json(
                fix_prompt,
                author_imgs if not session_id else (),
                _require_code,
                model=c.codex_model,
                effort=c.codex_effort,
                timeout_s=c.codex_timeout_s,
                session_id=session_id,
            )
            session_id = fix_meta.get("session_id") or session_id

    assert compiled is not None and last_pixels is not None and last_support is not None
    write_json(
        folder / "sam3-program.json",
        {
            "program": spec,
            "track_names": names,
            "planner": meta,
            "config_path": cfg_path_str,
            "prompts_sha256": prompts_sha,
        },
    )

    def save_draft_preview() -> list[Path]:
        return save_individual_draft_check_frames(
            compiled[0],
            compiled[1],
            spec["start"],
            spec["end"],
            folder / "draft_check_frames",
            stride=c.planner_check_stride,
        )

    check_imgs = save_draft_preview()
    is_physics = spec.get("edit_mode") == "physics"
    flicker_val = float(sanity.get("draft_flicker_ratio", 1.0))
    flicker_block = (
        f"WARNING: Temporal flicker telemetry inside the edited draft is HIGH ({flicker_val:.2f}x > 1.25x source)! "
        "Fix edit_video.py to temporally smooth per-frame geometry/masks across frames."
        if ((not is_physics) and flicker_val > 1.25)
        else f"Draft temporal flicker telemetry: {flicker_val:.2f}x source."
    )
    view_desc = (
        "individual full-resolution rendered draft frames "
        "(each overlaid with a high-contrast double-stroke cyan edit-boundary contour)"
    )
    frame0_warn = (
        "\nWARNING: The instruction begins at the first frame (0-indexed t=0), but edit_video.py left "
        "frame t=0 unchanged (derived start=1), causing a visible pop-in on frame 1! Fix your loop so "
        "the edit starts cleanly at t=0 (`range(T)`, not `range(1, T)`)."
        if (
            int(spec.get("start", 0)) == 1
            and requires_frame0_pixel_change(instruction, str(spec.get("edit_mode", "")))
            and re.search(
                r"\b(?:from\s+frame\s+1|frame\s+0|all\s+\d+\s+frames|throughout)\b",
                instruction,
                re.IGNORECASE,
            )
        )
        else ""
    )
    ok_json = '{"ok": true, "issue": "one concise sentence", "caption": str, "src_caption"?: str, "redraw_strength": str, "source_retention": str, "perm_bg_redraw": str}'
    fix_json = '{"ok": false, "issue": "one concise sentence", "code": "complete revised def edit_video(frames, masks)...", "caption": str, "src_caption"?: str, "redraw_strength": str, "source_retention": str, "perm_bg_redraw": str}'
    rc_prompt = render_prompt(
        c.prompts.render_controls,
        {
            "instruction": instruction,
            "edit_mode": spec["edit_mode"],
            "view_desc": view_desc,
            "flicker_block": flicker_block,
            "frame0_warn": frame0_warn,
            "sampler_rubric": c.prompts.sampler_rubric,
            "ok_json": ok_json,
            "fix_json": fix_json,
        },
        stage="render_controls",
    )
    ctrl_res, ctrl_meta = codex.ask_json(
        rc_prompt,
        check_imgs,
        lambda d: validate_render_controls_response(
            d,
            edit_mode=spec["edit_mode"],
        ),
        model=c.codex_model,
        effort=c.codex_effort,
        timeout_s=c.codex_timeout_s,
        session_id=session_id,
    )
    session_id = ctrl_meta.get("session_id") or session_id
    spec["caption"] = ctrl_res["caption"]
    spec["src_caption"] = ctrl_res.get("src_caption", "")
    spec["redraw_strength"] = ctrl_res["redraw_strength"]
    spec["source_retention"] = ctrl_res["source_retention"]
    spec["perm_bg_redraw"] = ctrl_res["perm_bg_redraw"]
    derive_coupled_fields(spec)
    visual_gate_note = f"split_controls ok={ctrl_res['ok']}: {ctrl_res['issue']}"

    if not ctrl_res["ok"]:
        revised_code = ctrl_res["code"]
        prev_start, prev_end = spec["start"], spec["end"]
        rev_ok = False
        for rev_try in range(2):
            try:
                compiled, sanity, last_pixels, last_support, last_perm_bg = _run_and_compile(
                    revised_code, preview_only=False
                )
                code = revised_code
                rev_ok = True
                break
            except Exception as rev_exc:
                if rev_try == 1:
                    spec["start"], spec["end"] = prev_start, prev_end
                    (folder / "edit_video.py").write_text(code, encoding="utf-8")
                    np.save(folder / "authored_support.npy", last_support)
                    if c.post_render_critic and last_pixels is not None:
                        np.save(folder / "authored_pixels.npy", last_pixels)
                    if last_perm_bg is not None:
                        np.save(folder / "perm_bg.npy", last_perm_bg)
                    compiled = _compile_fields(last_pixels, last_support)
                    visual_gate_note += f" -> revision_fallback ({str(rev_exc)[:120]})"
                    break
                tb_prompt = render_prompt(
                    c.prompts.visual_revise_fix,
                    {
                        "instruction": instruction,
                        "names_json": json.dumps(names),
                        "frame_shape": list(frames.shape),
                        "error": str(rev_exc)[-1500:],
                        "code": revised_code,
                    },
                    stage="visual_revise_fix",
                )
                revised_code, tb_meta = codex.ask_json(
                    tb_prompt,
                    (check_imgs + [author_imgs[0]]) if not session_id else (),
                    _require_code,
                    model=c.codex_model,
                    effort=c.codex_effort,
                    timeout_s=c.codex_timeout_s,
                    session_id=session_id,
                )
                session_id = tb_meta.get("session_id") or session_id
        if rev_ok:
            save_draft_preview()
            visual_gate_note += (
                f" -> revised_ok (sig={spec['sigma_start']}, lam={spec['lam']}, beta={spec['beta']})"
            )
    else:
        compiled = _compile_fields(last_pixels, last_support)
        sanity = validate_compiled_draft_sanity(
            frames, last_pixels, compiled[0], compiled[3], spec["start"], spec["end"]
        )
        visual_gate_note += f" (sig={spec['sigma_start']}, lam={spec['lam']}, beta={spec['beta']})"

    write_json(
        folder / "sam3-program.json",
        {
            "program": spec,
            "track_names": names,
            "planner": meta,
            "render_controls": ctrl_meta,
            "config_path": cfg_path_str,
            "prompts_sha256": prompts_sha,
        },
    )
    # 1-shot compact visual sanity gate + post-draft (sigma_start, lam) calibration (~10s, max 1 fix retry).
    receipt = {
        "mode": "split_author_controls",
        "config_path": cfg_path_str,
        "prompts_sha256": prompts_sha,
        "sanity": sanity,
        "visual_gate": visual_gate_note,
        "session_architecture": "3-session",
        "handoff_segmentation_notes": bool(seg_notes_clean),
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "draft_rgb_sha256": rgb_hash(compiled[0]),
    }
    return spec, code, receipt, compiled


def select_post_critic_timestamps(
    src_rgb: np.ndarray,
    draft_rgb: np.ndarray,
    final_rgb: np.ndarray,
    start: int,
    end: int,
    *,
    stride: int = 0,
    num_timestamps: int = 4,
    max_timestamps: int = 0,
    inject_anomalies: bool = False,
) -> list[int]:
    """Select sorted timestamps inside [start, end] for Stage 6 post-render critic inspection."""
    T = len(src_rgb)
    if T <= 0:
        return []
    s = max(0, min(int(start), T - 1))
    e = max(s, min(int(end), T - 1))
    if int(stride) > 0:
        idxs = sample_frame_indices(T, int(stride), start=s, end=e)
        if int(max_timestamps) > 0 and len(idxs) > int(max_timestamps):
            picks = np.linspace(0, len(idxs) - 1, int(max_timestamps)).round().astype(int)
            idxs = sorted({idxs[int(i)] for i in picks} | {s, e})
    else:
        n_pick = min(max(1, int(num_timestamps)), max(1, e - s + 1))
        idxs = sorted({int(x) for x in np.linspace(s, e, n_pick).round().astype(int)})

    if inject_anomalies and e > s:
        chosen = set(idxs)
        fin_f = final_rgb[s : e + 1].astype(np.float32)
        src_f = src_rgb[s : e + 1].astype(np.float32)
        drf_f = draft_rgb[s : e + 1].astype(np.float32)
        # 1. Peak excess temporal jump in FINAL relative to SRC (catches transient flicker/pops).
        if len(fin_f) >= 2:
            fin_jump = np.mean(np.abs(fin_f[1:] - fin_f[:-1]), axis=(1, 2, 3))
            src_jump = np.mean(np.abs(src_f[1:] - src_f[:-1]), axis=(1, 2, 3))
            excess_jump = fin_jump - src_jump
            t_jump = s + 1 + int(np.argmax(excess_jump))
            if float(excess_jump[t_jump - s - 1]) > 1.0 and t_jump not in chosen:
                chosen.add(t_jump)
        # 2. Peak |FINAL - DRAFT| divergence frame (catches worst-case drift/hallucination).
        div = np.mean(np.abs(fin_f - drf_f), axis=(1, 2, 3))
        t_div = s + int(np.argmax(div))
        if float(div[t_div - s]) > 1.0 and t_div not in chosen:
            chosen.add(t_div)
        idxs = sorted(chosen)
    return idxs


def save_per_timestamp_triplet_post_critic_frames(
    src_rgb: np.ndarray,
    draft_rgb: np.ndarray,
    final_rgb: np.ndarray,
    timestamps: Sequence[int],
    out_dir: Path,
) -> tuple[list[Path], str]:
    """Save 1 image per timestamp `t` stacking ONLY SRC, DRAFT, FINAL at 1:1 native pixel resolution.

    - Landscape (W >= H, e.g. 640x384): 3x1 vertical stack (640x1156 with 2px dividers) — SRC top, DRAFT mid, FINAL bottom.
    - Portrait  (H > W,  e.g. 384x640): 1x3 horizontal strip (1156x640 with 2px dividers) — SRC left, DRAFT mid, FINAL right.
    Never tiles multiple timestamps into a single contact-sheet grid, preserving 1:1 pixel fidelity.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    H, W = int(src_rgb.shape[1]), int(src_rgb.shape[2])
    is_landscape = W >= H
    sep_px = 2
    saved: list[Path] = []
    idxs = sorted({int(t) for t in timestamps if 0 <= int(t) < len(src_rgb)})
    for t in idxs:
        panels: list[np.ndarray] = []
        for tag, arr, col in (
            ("SRC", src_rgb, (220, 220, 220)),
            ("DRAFT", draft_rgb, (255, 255, 0)),
            ("FINAL", final_rgb, (80, 240, 120)),
        ):
            im = cv2.cvtColor(arr[t], cv2.COLOR_RGB2BGR)
            badge = f"{tag} f={t}"
            (btw, bth), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            _draw_pill_badge(im, badge, 4, 4, 4 + btw + 10, 4 + bth + 8, col, font_scale=0.48)
            panels.append(im)
        if is_landscape:
            bar = np.full((sep_px, W, 3), 24, dtype=np.uint8)
            triplet = np.concatenate([panels[0], bar, panels[1], bar, panels[2]], axis=0)
        else:
            bar = np.full((H, sep_px, 3), 24, dtype=np.uint8)
            triplet = np.concatenate([panels[0], bar, panels[1], bar, panels[2]], axis=1)
        p = out_dir / f"triplet_f{t:04d}.jpg"
        cv2.imwrite(str(p), triplet, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        saved.append(p)
    orientation_desc = (
        "vertical 3-row 1:1 native-resolution triplets (TOP = `SRC`, MIDDLE = `DRAFT`, BOTTOM = `FINAL`)"
        if is_landscape
        else "horizontal 3-column 1:1 native-resolution triplets (LEFT = `SRC`, MIDDLE = `DRAFT`, RIGHT = `FINAL`)"
    )
    view_desc = (
        f"{len(saved)} per-timestamp {orientation_desc}, one image per sampled frame across the active edit window "
        f"(frames {idxs[0]}..{idxs[-1]})"
        if saved
        else orientation_desc
    )
    return saved, view_desc


def validate_post_render_critic_response(
    data: dict[str, Any],
    *,
    current_spec: dict[str, Any],
    perm_bg_frac: float = 1.0,
) -> dict[str, Any]:
    """Validate 1-turn post-render critic JSON response (`accept` | `rerender` | `revise_code`)."""
    action = data.get("action")
    if not isinstance(action, str) or action.strip().lower() not in ("accept", "rerender", "revise_code"):
        raise ValueError(f"action must be 'accept', 'rerender', or 'revise_code', got {action!r}")
    act = action.strip().lower()
    issue = data.get("issue")
    if not isinstance(issue, str) or not issue.strip():
        raise ValueError("Supply a concise non-empty `issue` string")
    out: dict[str, Any] = {"action": act, "issue": issue.strip()}
    if act == "accept":
        return out

    rs, sr, sig, lm = validate_semantic_params(
        data.get("redraw_strength", current_spec.get("redraw_strength", "synthesize_local")),
        data.get("source_retention", current_spec.get("source_retention", "none")),
    )
    pb_key, pb_val = validate_perm_bg_redraw(
        data.get("perm_bg_redraw", current_spec.get("perm_bg_redraw", "none"))
    )
    has_perm_bg = float(perm_bg_frac) > 1e-6
    if not has_perm_bg and act == "rerender":
        # Permanently occluded background boost is a no-op when perm_bg_frac == 0; normalize to avoid wasted rerenders.
        pb_key, pb_val = "none", 0.0
    cap = data.get("caption", current_spec.get("caption", ""))
    if not isinstance(cap, str):
        raise ValueError("caption must be a string")
    validate_concise_prompts(cap, require_negative=False)
    src_cap = data.get("src_caption", current_spec.get("src_caption", ""))
    is_pure_sdedit_physics = (current_spec.get("edit_mode") == "physics") and (sr == "none")
    if is_pure_sdedit_physics:
        if src_cap is None:
            src_cap = ""
        elif not isinstance(src_cap, str) or len(src_cap.strip().split()) > 38:
            raise ValueError("src_caption must be a concise string (<= 38 words)")
        else:
            src_cap = src_cap.strip()
    else:
        if not isinstance(src_cap, str) or not src_cap.strip() or len(src_cap.strip().split()) > 38:
            raise ValueError("src_caption must be a concise non-empty string (<= 38 words)")
        src_cap = src_cap.strip()

    out.update(
        redraw_strength=rs,
        source_retention=sr,
        sigma_start=float(sig),
        lam=float(lm),
        perm_bg_redraw=pb_key,
        perm_bg_target_b=float(pb_val),
        caption=cap.strip(),
        src_caption=src_cap,
    )
    eff_cur_pb = str(current_spec.get("perm_bg_redraw", "none")) if has_perm_bg else "none"
    if act == "revise_code":
        rev_code = data.get("code")
        if not isinstance(rev_code, str) or not rev_code.strip():
            raise ValueError(
                "When action is 'revise_code', return complete revised def edit_video(frames, masks) in `code`"
            )
        out["code"] = rev_code
    elif (
        out["redraw_strength"] == current_spec.get("redraw_strength")
        and out["source_retention"] == current_spec.get("source_retention")
        and out["perm_bg_redraw"] == eff_cur_pb
        and out["caption"] == str(current_spec.get("caption", "")).strip()
        and out["src_caption"] == str(current_spec.get("src_caption", "")).strip()
    ):
        # Prevent no-op GPU rerenders when controls and captions are unchanged.
        out["action"] = "accept"
        out["downgraded_noop"] = True
    return out


def _require_code(data: dict[str, Any]) -> str:
    code = data.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Missing code")
    return code


def fix_revised_code(
    *,
    code: str,
    error: str,
    instruction: str,
    names: dict[str, str],
    frame_shape: Sequence[int],
    cfg: Config | None = None,
    session_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """1-shot traceback repair for a failed post-render critic `revise_code` draft."""
    c = cfg or load_config()
    tb_prompt = render_prompt(
        c.prompts.visual_revise_fix,
        {
            "instruction": instruction,
            "names_json": json.dumps(names, ensure_ascii=False),
            "frame_shape": list(frame_shape),
            "error": str(error)[-1500:],
            "code": code,
        },
        stage="visual_revise_fix",
    )
    c_model, c_effort = _critic_codex_params(c)
    return codex.ask_json(
        tb_prompt,
        (),
        _require_code,
        model=c_model,
        effort=c_effort,
        timeout_s=c.codex_timeout_s,
        session_id=session_id,
    )


def post_render_critic(
    *,
    src_rgb: np.ndarray,
    draft_rgb: np.ndarray,
    final_rgb: np.ndarray,
    instruction: str,
    spec: dict[str, Any],
    code: str,
    perm_bg_frac: float,
    out_dir: Path,
    names: dict[str, str] | None = None,
    cfg: Config | None = None,
    ref_image: np.ndarray | None = None,
    ref_frames: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """1-turn visual critic over rendered video output (isolated Session C: `accept` | `rerender` | `revise_code`)."""
    c = cfg or load_config()
    start_f = int(spec.get("start", 0))
    end_f = int(spec.get("end", len(src_rgb) - 1))
    timestamps = select_post_critic_timestamps(
        src_rgb,
        draft_rgb,
        final_rgb,
        start_f,
        end_f,
        stride=c.post_critic_frame_stride,
        num_timestamps=4,
        max_timestamps=c.post_critic_max_timestamps,
        inject_anomalies=c.post_critic_inject_anomalies,
    )
    imgs, view_desc = save_per_timestamp_triplet_post_critic_frames(
        src_rgb,
        draft_rgb,
        final_rgb,
        timestamps,
        out_dir / "post_critic_frames",
    )
    prompt = render_prompt(
        c.prompts.post_render_critic,
        {
            "instruction": instruction,
            "edit_mode": str(spec.get("edit_mode", "character")),
            "redraw_strength": str(spec.get("redraw_strength", "")),
            "source_retention": str(spec.get("source_retention", "")),
            "perm_bg_redraw": str(spec.get("perm_bg_redraw", "none")),
            "perm_bg_pct": f"{100.0 * float(perm_bg_frac):.1f}",
            "caption": str(spec.get("caption", "")),
            "src_caption": str(spec.get("src_caption", "")),
            "sampler_rubric": c.prompts.sampler_rubric,
            "names_json": json.dumps(names or {}, ensure_ascii=False),
            "code": code,
            "view_desc": view_desc,
        },
        stage="post_render_critic",
    )
    ref_imgs, ref_note = _save_reference_images(
        out_dir / "post_critic_ref_media", ref_image=ref_image, ref_frames=ref_frames
    )
    if ref_imgs:
        imgs = list(imgs) + ref_imgs
    if ref_note:
        prompt = f"{prompt.rstrip()}{ref_note}"
    c_model, c_effort = _critic_codex_params(c)
    res, meta = codex.ask_json(
        prompt,
        imgs,
        lambda d: validate_post_render_critic_response(d, current_spec=spec, perm_bg_frac=perm_bg_frac),
        model=c_model,
        effort=c_effort,
        timeout_s=c.codex_timeout_s,
        persist_session=True,
    )
    return res, meta
