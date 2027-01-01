"""Compile SAM 3 tracks and authored pixel drafts into spatial and temporal control fields."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
from skimage.graph import MCP_Geometric


def smoothstep(x: np.ndarray | float) -> np.ndarray:
    u = np.clip(x, 0.0, 1.0)
    return (u * u * (3.0 - 2.0 * u)).astype(np.float32)


def linear_envelope(n: int, start: int, end: int, ramp: int = 6) -> np.ndarray:
    """Zero outside [start, end], linear [0..1] ramp across internal boundaries (pre-smoothstep)."""
    t = np.arange(n, dtype=np.float32)
    active = (t >= start) & (t <= end)
    out = np.zeros(n, dtype=np.float32)
    length = end - start + 1
    # Preserve the ramp width for all multi-frame edits (length >= 2);
    # only disable internal ramp on 1-frame edits (length <= 1) so the sole active frame reaches 1.0.
    width = 0 if length <= 1 else min(ramp, max(1, (length + 1) // 2))
    out[active] = 1.0
    if start > 0 and width > 0:
        out[active] = np.minimum(out[active], np.clip((t[active] - start + 1) / (width + 1), 0.0, 1.0))
    if end < n - 1 and width > 0:
        out[active] = np.minimum(out[active], np.clip((end - t[active] + 1) / (width + 1), 0.0, 1.0))
    return out


def envelope(n: int, start: int, end: int, ramp: int = 6) -> np.ndarray:
    """Zero outside [start, end], smoothstep ramp across internal boundaries."""
    return smoothstep(linear_envelope(n, start, end, ramp=ramp))


def _fill_small_interior_holes(
    mask_3d: np.ndarray,
    *,
    max_frac: float = 0.03,
    min_area: int = 128,
) -> np.ndarray:
    """Close small enclosed interior pinholes in foreground protect masks without filling large real loops."""
    if not mask_3d.any():
        return mask_3d
    out = mask_3d.copy()
    h, w = out.shape[1:3]
    for t in range(out.shape[0]):
        m = out[t]
        fg_area = int(m.sum())
        if fg_area == 0:
            continue
        inv = (~m).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        if n_lbl <= 1:
            continue
        border_lbls = set(np.unique(labels[0, :]).tolist())
        border_lbls.update(np.unique(labels[h - 1, :]).tolist())
        border_lbls.update(np.unique(labels[:, 0]).tolist())
        border_lbls.update(np.unique(labels[:, w - 1]).tolist())
        max_hole = max(int(min_area), int(round(float(max_frac) * fg_area)))
        for lbl in range(1, n_lbl):
            if lbl in border_lbls:
                continue
            if int(stats[lbl, cv2.CC_STAT_AREA]) <= max_hole:
                m[labels == lbl] = True
    return out


def union(masks: dict[str, np.ndarray], keys: list[str], shape: tuple[int, int, int]) -> np.ndarray:
    if not keys:
        return np.zeros(shape, dtype=bool)
    return np.logical_or.reduce([masks[k] for k in keys])


def dedupe_edit_against_reference(
    masks: dict[str, np.ndarray],
    spec: dict,
    iou_thresh: float = 0.85,
) -> dict:
    """Drop duplicate SAM `edit` tracks that overlap any `reference` track with 3D IoU >= iou_thresh."""
    edit_keys = list(spec.get("edit", []))
    ref_keys = [k for k in spec.get("reference", []) if k in masks]
    if not edit_keys or not ref_keys:
        return spec
    keep_edit: list[str] = []
    dropped: set[str] = set()
    for ek in edit_keys:
        if ek not in masks:
            keep_edit.append(ek)
            continue
        em = masks[ek]
        is_dup = False
        for rk in ref_keys:
            rm = masks[rk]
            inter = int(np.count_nonzero(em & rm))
            if inter == 0:
                continue
            uni = int(np.count_nonzero(em | rm))
            if uni > 0 and (float(inter) / float(uni)) >= iou_thresh:
                is_dup = True
                break
        if is_dup:
            dropped.add(ek)
        else:
            keep_edit.append(ek)
    if not dropped:
        return spec
    out = dict(spec)
    out["edit"] = keep_edit
    if isinstance(spec.get("strengths"), dict):
        out["strengths"] = {k: v for k, v in spec["strengths"].items() if k not in dropped}
    return out


_FG_SUBJECT_TOKENS: frozenset[str] = frozenset(
    {
        "person",
        "woman",
        "man",
        "girl",
        "boy",
        "child",
        "face",
        "head",
        "body",
        "human",
        "player",
        "dancer",
        "runner",
        "dog",
        "cat",
        "animal",
        "horse",
        "bird",
        "car",
        "robot",
        "figurine",
        "doll",
        "plush",
    }
)
_BG_SURFACE_TOKENS: frozenset[str] = frozenset(
    {
        "background",
        "backdrop",
        "scenery",
        "sky",
        "wall",
        "floor",
        "ground",
        "grass",
        "meadow",
        "field",
        "lawn",
        "road",
        "path",
        "street",
        "sidewalk",
        "water",
        "ocean",
        "sea",
        "lake",
        "river",
        "hillside",
        "mountain",
        "mountains",
        "forest",
        "trees",
        "foliage",
        "desk",
        "table",
        "tabletop",
        "surface",
        "counter",
        "countertop",
        "room",
        "studio",
        "landscape",
        "terrain",
        "beach",
        "sand",
        "snow",
        "ceiling",
        "ramp",
        "board",
        "shelf",
        "cabinet",
        "sink",
        "basin",
        "rail",
        "track",
        "mat",
        "ice",
        "lane",
        "alley",
        "tile",
        "tiles",
    }
)


def _is_exterior_background_track(m: np.ndarray, name: str = "") -> bool:
    """Identify exterior scene background tracks (floor/wall/meadow/path/sky) without rejecting close-up foreground subjects."""
    toks = {w for w in str(name or "").lower().replace("-", " ").replace("_", " ").split() if w}
    if toks & _FG_SUBJECT_TOKENS:
        return False
    if toks & _BG_SURFACE_TOKENS:
        return True
    area_frac = float(m.mean())
    if area_frac >= 0.85:
        return True
    if area_frac >= 0.35:
        n_edges = (
            int(bool(m[0, :].any()))
            + int(bool(m[-1, :].any()))
            + int(bool(m[:, 0].any()))
            + int(bool(m[:, -1].any()))
        )
        if n_edges >= 3:
            return True
    return False


def _enclosed_carved_untouched_holes(
    authored_bool: np.ndarray,
    locked: np.ndarray,
    draw_diff: np.ndarray | None,
    *,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Detect small thin-stroke untouched interior islands (`write_mask == 0`, `draw == src`) carved out inside an edit.

    Preserves on-screen broadcast typography, watermarks, subtitles, or fine HUD cutouts (stroke inscribed
    radius <= 7.5 px) that `edit_video.py` deliberately left at `write_mask = 0` inside an edited canvas
    without locking untouched human heads/faces (inscribed radius ~20-35 px) enclosed between sky and coat edits.
    """
    if draw_diff is None or not authored_bool.any():
        return np.zeros(authored_bool.shape, dtype=bool)
    h, w = authored_bool.shape
    wall = authored_bool | locked
    inv_pad = np.pad((~wall).astype(np.uint8), 1, mode="constant", constant_values=1)
    cv2.floodFill(inv_pad, None, (0, 0), 2)
    enclosed = inv_pad[1:-1, 1:-1] == 1
    cand = enclosed & (~authored_bool) & (~locked) & (draw_diff <= 0.5)
    if not cand.any():
        return np.zeros(authored_bool.shape, dtype=bool)
    max_island = max(32, int(0.018 * float(h * w)))
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    keep: list[int] = []
    for i in range(1, num_cc):
        area_i = int(stats[i, cv2.CC_STAT_AREA])
        if not (3 <= area_i <= max_island):
            continue
        x0 = int(stats[i, cv2.CC_STAT_LEFT])
        y0 = int(stats[i, cv2.CC_STAT_TOP])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        comp_crop = labels[y0 : y0 + ch, x0 : x0 + cw] == i
        if exclude_mask is not None:
            ex_crop = exclude_mask[y0 : y0 + ch, x0 : x0 + cw]
            if ex_crop.any() and float((comp_crop & ex_crop).sum()) >= 0.10 * float(area_i):
                continue
        comp_pad = np.pad(comp_crop.astype(np.uint8), 1, mode="constant", constant_values=0)
        max_rad = float(cv2.distanceTransform(comp_pad, cv2.DIST_L2, 3).max())
        if max_rad <= 7.5:
            keep.append(i)
    if not keep:
        return np.zeros(authored_bool.shape, dtype=bool)
    return np.isin(labels, keep)


def _has_tight_face_host(
    masks: dict[str, np.ndarray],
    names: dict[str, str] | None,
    t: int,
    authored_bool: np.ndarray,
    locked: np.ndarray,
    prot_keys: set[str] | list[str] = (),
) -> bool:
    """Return True when `authored_bool` is localized inside a SAM `face`/`head` track (< 40% frame area)."""
    auth_area = float(authored_bool.sum())
    if auth_area <= 0.0 or not masks or not names:
        return False
    prot_set = set(prot_keys)
    for key, seq in masks.items():
        if key in prot_set:
            continue
        toks = {w for w in str(names.get(key, "")).lower().replace("-", " ").replace("_", " ").split() if w}
        if not (toks & {"face", "head"}):
            continue
        m = seq[t] & (~locked)
        if not m.any() or float(m.mean()) >= 0.40:
            continue
        if (float((m & authored_bool).sum()) / auth_area) >= 0.70 and auth_area <= 1.35 * float(m.sum()):
            return True
    return False


def _split_minimal_core_and_subtle_ctx(
    authored_bool: np.ndarray,
    vacated_bg: np.ndarray,
    draw_diff: np.ndarray | None,
    locked: np.ndarray,
    *,
    base_lam: float = 0.0,
    is_tight_face_host: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Split minimal-schema authored pixels into (edit_core, implicit_ctx) for localized warps.

    - Non-facial pure-SDEdit edits (base_lam <= 1e-4 and not is_tight_face_host) and full-frame/global
      transformations (authored area >= 75%, e.g. style transfer, lighting, weather, camera motion)
      keep all authored pixels in edit_core (never demoting dark sleeves or sky pixels to FlowEdit z_src).
    - Localized FlowEdit-anchored edits (base_lam > 0 and area < 75%) AND localized facial expression
      warps inside a tight `face`/`head` SAM host (even at base_lam == 0 for open-mouth surprise/laugh):
      gentle surrounding nose/cheek/skin warps remain in calm `implicit_ctx` (low progress-space
      denoise + high FlowEdit lam) while strongly altered mouth/eyebrow features promote into `edit_core`.
    """
    if (
        draw_diff is None
        or not authored_bool.any()
        or float(authored_bool.mean()) >= 0.75
        or (base_lam <= 1e-4 and not is_tight_face_host)
    ):
        return authored_bool & (~locked), np.zeros_like(authored_bool)
    diffs = draw_diff[authored_bool]
    p95 = float(np.percentile(diffs, 95)) if diffs.size else 0.0
    if base_lam <= 1e-4:
        thresh = min(16.0, max(10.0, 0.35 * p95))
    else:
        thresh = min(28.0, max(14.0, 0.55 * p95)) if p95 < 50.0 else 28.0
    strong = authored_bool & ((draw_diff > thresh) | vacated_bg)
    if not strong.any() or not (authored_bool & (~strong)).any():
        return authored_bool & (~locked), np.zeros_like(authored_bool)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    strong_closed = (cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_CLOSE, k5) > 0) & authored_bool
    core = strong_closed & (~locked)
    implicit_ctx = authored_bool & (~strong_closed) & (~locked)
    return core, implicit_ctx


def sam_host_object_mask(
    masks: dict[str, np.ndarray],
    spec: dict,
    t: int,
    edit_core: np.ndarray,
    locked: np.ndarray,
    *,
    names: dict[str, str] | None = None,
) -> tuple[np.ndarray, bool]:
    """Return (O_t, is_tight_context_host) for frame t.

    Tightest-Parent Rule:
      - If explicit `context` tracks already enclose >= 80% of `edit_core` and extend beyond it
        (e.g. `face` enclosing `eyes/eyebrows/mouth` in facial edits), `context` IS the host
        envelope O_t (`is_tight_context_host=True`) so edits stay bounded inside `face`.
      - In minimal-schema mode (`edit == context == reference == []`), reject exterior scene
        background surfaces (never rejecting close-up foreground subjects like `person` >= 50%
        area), and select the TIGHTEST enclosing host (`face` over `person`, setting
        `is_tight_context_host=True` when a tighter sub-host like `face` sits inside `person`).
      - With explicit region roles, union touching/overlapping non-edit, non-protect SAM tracks.
      - Returns empty mask when all tracked objects are in `edit` (e.g. full-subject removal/action).
    """
    edit_set = set(spec.get("edit", []))
    prot_set = set(spec.get("protect", []))
    ctx_keys = [
        k for k in spec.get("context", []) if k in masks and k not in edit_set and k not in prot_set
    ]
    if ctx_keys and edit_core.any():
        ctx_t = np.logical_or.reduce([masks[k][t] for k in ctx_keys]) & (~locked)
        if ctx_t.any():
            enclosed_ratio = float((edit_core & ctx_t).sum()) / float(edit_core.sum())
            ctx_outside = float((ctx_t & ~edit_core).sum()) / float(ctx_t.sum())
            if enclosed_ratio >= 0.80 and ctx_outside >= 0.15:
                return ctx_t, True

    role_host_set = (set(spec.get("context", [])) | set(spec.get("reference", []))) - edit_set - prot_set
    edit_keys = [k for k in edit_set if k in masks]
    is_minimal_roles = (not edit_keys) and (not role_host_set)
    edit_t = (
        np.logical_or.reduce([masks[k][t] for k in edit_keys])
        if edit_keys
        else np.zeros(edit_core.shape, dtype=bool)
    )
    edit_t_area = float(edit_t.sum())

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    touch_zone = cv2.dilate(edit_core.astype(np.uint8), kernel).astype(bool)

    if is_minimal_roles:
        core_area = float(edit_core.sum())
        if core_area <= 0.0:
            return np.zeros(edit_core.shape, dtype=bool), False
        enclosing: list[tuple[int, str, np.ndarray]] = []
        adjacent = np.zeros(edit_core.shape, dtype=bool)
        for key, seq in masks.items():
            if key in prot_set:
                continue
            m = seq[t] & (~locked)
            if not m.any() or not (m & touch_zone).any():
                continue
            track_name = (names or {}).get(key, "")
            if _is_exterior_background_track(m, track_name):
                continue
            area = int(m.sum())
            outside_ratio = float((m & ~edit_core).sum()) / float(area)
            if (float((m & edit_core).sum()) / core_area) >= 0.65:
                if outside_ratio >= 0.10:
                    enclosing.append((area, track_name, m))
            elif outside_ratio >= 0.30:
                # Connected unedited part of a multi-part foreground host (e.g. neck, head,
                # forearms, hands touching an edited garment when no enclosing "person" mask exists).
                adjacent |= m
        if enclosing:
            enclosing.sort(key=lambda item: item[0])
            min_area, best_name, best_m = enclosing[0]
            max_area = enclosing[-1][0]
            name_toks = {w for w in best_name.lower().replace("-", " ").split() if w}
            is_tight = bool(name_toks & {"face", "head"}) or (max_area >= int(round(1.45 * min_area)))
            return best_m, is_tight
        if adjacent.any():
            return adjacent, False
        return np.zeros(edit_core.shape, dtype=bool), False

    host = np.zeros(edit_core.shape, dtype=bool)
    for key, seq in masks.items():
        if key in edit_set or key in prot_set:
            continue
        m = seq[t] & (~locked)
        if not m.any() or not (m & touch_zone).any():
            continue
        if key not in role_host_set:
            if edit_t_area <= 0.0 or (float((m & edit_t).sum()) / edit_t_area) < 0.65:
                continue
        outside_ratio = float((m & ~edit_core).sum()) / float(m.sum())
        if outside_ratio >= 0.10:
            host |= m
    return host, False


def _geodesic_u_2d(
    edit_core: np.ndarray,
    locked: np.ndarray,
    cost_px: np.ndarray,
    max_reach_px: float,
) -> np.ndarray:
    """Compute fast cropped half-res weighted geodesic normalized distance u in [0, 1] via MCP_Geometric."""
    h, w = edit_core.shape
    u_full = np.ones((h, w), dtype=np.float32)
    if not edit_core.any():
        return u_full
    ys, xs = np.nonzero(edit_core)
    pad = int(np.ceil(max_reach_px)) + 12
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    c_crop = edit_core[y0:y1, x0:x1]
    l_crop = locked[y0:y1, x0:x1]
    cost_crop = cost_px[y0:y1, x0:x1]
    ch, cw = c_crop.shape

    # Downsample 2x when crop is large enough; preserve thin edit strands with INTER_AREA > 0.
    scale = 2 if (ch >= 64 and cw >= 64) else 1
    if scale == 2:
        h2, w2 = max(2, ch // 2), max(2, cw // 2)
        c2 = cv2.resize(c_crop.astype(np.float32), (w2, h2), interpolation=cv2.INTER_AREA) > 0.0
        l2 = cv2.resize(l_crop.astype(np.float32), (w2, h2), interpolation=cv2.INTER_AREA) >= 0.5
        c2 = c2 & (~l2)
        if not c2.any():
            c2 = cv2.resize(c_crop.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST).astype(
                bool
            ) & (~l2)
        cost2 = cv2.resize(cost_crop.astype(np.float32), (w2, h2), interpolation=cv2.INTER_AREA) * float(
            scale
        )
    else:
        c2, l2 = c_crop & (~l_crop), l_crop
        cost2 = cost_crop.astype(np.float32)

    if not c2.any():
        u_full[edit_core] = 0.0
        return u_full

    cost2 = np.where(l2, -1.0, np.where(c2, 1e-4, np.maximum(cost2, 1e-4))).astype(np.float32)
    border = c2 & ~cv2.erode(c2.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not border.any():
        border = c2
    starts = np.argwhere(border)

    mcp = MCP_Geometric(cost2, fully_connected=True)
    cum, _ = mcp.find_costs(starts)
    u2 = np.where(np.isfinite(cum), np.clip(cum, 0.0, 1.0), 1.0).astype(np.float32)
    if scale == 2:
        u_crop = cv2.resize(u2, (cw, ch), interpolation=cv2.INTER_LINEAR)
    else:
        u_crop = u2
    u_crop = np.clip(u_crop, 0.0, 1.0)
    u_crop[c_crop] = 0.0
    u_crop[l_crop] = 1.0
    u_full[y0:y1, x0:x1] = u_crop
    return u_full


def compute_spatiotemporal_distance_u(
    edit_core_seq: np.ndarray,
    masks: dict[str, np.ndarray],
    spec: dict,
    locked_seq: np.ndarray,
    timing: np.ndarray,
    *,
    distance_buffer_px: int,
    ramp_frames: int = 6,
    sam_object_wrap: bool = False,
    scale_adaptive_buffer: bool = False,
    st3d_motion_buffer: bool = False,
    names: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized distance fields (u_space, u_total) in [0, 1] across all frames.

    Three orthogonal SAM-guided axes:
      - sam_object_wrap: anisotropic geodesic metric (wide inside enclosing/adjacent SAM host O_t,
        compact across foreground-to-background occlusion boundary; >=1 VAE-cell scene radius when O_t is empty).
      - scale_adaptive_buffer: per-frame radius R(t) derived from smoothed SAM mask scale sqrt(area(E_t)).
      - st3d_motion_buffer: 3D spacetime coupling hypot(u_space, u_time_linear) + motion-front widening
        along SAM mask velocity band (E_t XOR E_{t-1}) | (E_t XOR E_{t+1}).
    """
    n, h, w = edit_core_seq.shape
    u_space = np.ones((n, h, w), dtype=np.float32)
    u_total = np.ones((n, h, w), dtype=np.float32)
    b_scale = {"tight": 0.75, "normal": 1.0, "wide": 1.25}.get(str(spec.get("boundary", "normal")), 1.0)
    base_R = float(int(distance_buffer_px)) * b_scale
    if base_R <= 0.0:
        return u_space, u_total

    start, end = int(spec["start"]), int(spec["end"])
    lin_timing = linear_envelope(n, start, end, ramp=ramp_frames)

    # Per-frame smoothed SAM characteristic length L(t) = sqrt(area(E_t))
    areas = edit_core_seq.reshape(n, -1).sum(axis=1).astype(np.float32)
    raw_L = np.sqrt(np.maximum(areas, 1.0))
    active_t = (timing > 0.0) & (areas > 0.0)
    smooth_L = raw_L.copy()
    if active_t.sum() >= 3:
        # 7-frame triangular smoothing strictly over active frames to avoid onset/offset dips
        idx = np.nonzero(active_t)[0]
        vals = raw_L[idx]
        ker = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
        ker /= ker.sum()
        padded = np.pad(vals, 3, mode="edge")
        smooth_L[idx] = np.convolve(padded, ker, mode="valid")

    for t in range(n):
        weight = float(timing[t])
        if weight <= 0.0 or not edit_core_seq[t].any():
            continue
        core_t = edit_core_seq[t]
        locked_t = locked_seq[t]
        L_t = float(smooth_L[t])

        if scale_adaptive_buffer:
            if sam_object_wrap:
                r_obj = float(np.clip(0.20 * L_t * b_scale, 10.0, 38.0))
                r_bg = float(np.clip(0.055 * L_t * b_scale, 6.0, 10.0))
                # Empty host (full-object removal / scene-wide action): ~1 full 16x16 H3 VAE cell
                # without over-softening crisp surrounding scenery.
                r_scene = float(np.clip(0.18 * L_t * b_scale, 18.0, 22.0))
            else:
                r_iso = float(np.clip(0.16 * L_t * b_scale, 14.0, 42.0))
                r_obj = r_bg = r_scene = r_iso
        else:
            if sam_object_wrap:
                r_obj = float(max(12.0, base_R))
                r_bg = float(np.clip(8.0 * b_scale, 6.0, 10.0))
                r_scene = float(np.clip(base_R * 0.80, 18.0, 22.0))
            else:
                r_obj = r_bg = r_scene = base_R

        if not sam_object_wrap and not st3d_motion_buffer:
            dist_out = cv2.distanceTransform((~core_t).astype(np.uint8), cv2.DIST_L2, 5)
            u_s = np.clip(dist_out / r_obj, 0.0, 1.0).astype(np.float32)
            u_s[core_t] = 0.0
            u_s[locked_t] = 1.0
        else:
            host_t, is_tight_ctx = (
                sam_host_object_mask(masks, spec, t, core_t, locked_t, names=names)
                if sam_object_wrap
                else (None, False)
            )
            if host_t is not None and host_t.any():
                eff_r_bg = 5.5 if is_tight_ctx else r_bg
                cost_px = np.where(host_t, 1.0 / r_obj, 1.0 / eff_r_bg).astype(np.float32)
                max_r = max(r_obj, eff_r_bg)
            else:
                cost_px = np.full((h, w), 1.0 / r_scene, dtype=np.float32)
                max_r = r_scene

            if st3d_motion_buffer:
                prev_t = edit_core_seq[max(0, t - 1)]
                next_t = edit_core_seq[min(n - 1, t + 1)]
                xor_band = (core_t ^ prev_t) | (core_t ^ next_t)
                if xor_band.any():
                    v_map = np.clip(
                        cv2.GaussianBlur(xor_band.astype(np.float32), (0, 0), 10.0) * 2.5, 0.0, 1.0
                    )
                    cost_px = cost_px / (1.0 + 0.55 * v_map)
                    max_r *= 1.55

            u_s = _geodesic_u_2d(core_t, locked_t, cost_px, max_r)

        u_space[t] = u_s
        lin_w = float(lin_timing[t])
        if st3d_motion_buffer and lin_w < 1.0:
            # Linear temporal distance u_time avoids double-smoothstep crushing onset frames to <0.01
            u_time = 1.0 - lin_w
            u_tot = np.clip(np.hypot(u_s, u_time), 0.0, 1.0).astype(np.float32)
            u_tot[locked_t] = 1.0
            u_total[t] = u_tot
        else:
            u_total[t] = u_s

    return u_space, u_total


def regional_fields(
    masks: dict[str, np.ndarray],
    spec: dict,
    t: int,
    authored: np.ndarray,
    locked: np.ndarray,
    reference: np.ndarray,
    radius: int,
    weight: float,
    *,
    draw_diff: np.ndarray | None = None,
    boundary_blur_sigma: float = 0.0,
    distance_buffer_px: int = 0,
    precomputed_u: tuple[np.ndarray, np.ndarray] | None = None,
    st3d_coupled: bool = False,
    sam_object_wrap: bool = False,
    progress_space_mask: bool = False,
    physics_respect_vacated_mask: bool = False,
    unclamp_mid_write_mask: bool = False,
    names: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-frame (alpha, noise, identity) fields with decoupled write permission and denoise strength.

    Supports both boolean `authored` masks and continuous float32 `authored` in [0, 1]:
      - 1.0: newly synthesized target foreground content (full denoise)
      - 0.35–0.45: vacated/disoccluded background or gentle seam harmonization (prevents hallucinating
        foreground fabric/limbs into erased regions, even inside old SAM `edit` tracks)
      - 0.0: untouched

    Identity guidance (pulling toward z_src) applies strictly to non-edited context/reference pixels
    and is unconditionally 0 inside edit tracks and substantially replaced authored pixels.
    """
    is_float_authored = np.issubdtype(authored.dtype, np.floating)
    if is_float_authored:
        authored_strength = np.clip(authored.astype(np.float32), 0.0, 1.0) * (~locked)
        authored_bool = authored_strength > 0.0
    else:
        authored_bool = authored.astype(bool) & (~locked)
        authored_strength = authored_bool.astype(np.float32)

    marked = authored_bool.copy()
    nps = float(spec["new_pixel_strength"])
    levels = (authored_strength * nps).astype(np.float32)
    context_union = np.zeros(authored_bool.shape, dtype=bool)
    edit_union = np.zeros(authored_bool.shape, dtype=bool)
    for role in ("context", "edit"):
        ids = sorted(spec[role], key=lambda k: int(masks[k][t].sum()), reverse=True)
        for key in ids:
            region = masks[key][t]
            marked |= region
            levels[region] = float(spec["strengths"][key])
            if role == "context":
                context_union |= region
            else:
                edit_union |= region
        if role == "context" and authored_bool.any():
            authored_outside_ctx = authored_bool & ~context_union
            levels[authored_outside_ctx] = np.maximum(
                levels[authored_outside_ctx], authored_strength[authored_outside_ctx] * nps
            )
            if draw_diff is not None:
                authored_in_ctx = authored_bool & context_union
                if authored_in_ctx.any():
                    replace_w = smoothstep((draw_diff[authored_in_ctx] - 10.0) / 22.0)
                    target_lvl = (
                        levels[authored_in_ctx] * (1.0 - replace_w)
                        + (authored_strength[authored_in_ctx] * nps) * replace_w
                    )
                    levels[authored_in_ctx] = np.maximum(levels[authored_in_ctx], target_lvl)

    # For low-noise physics edits, retain the authored weight over vacated
    # background. Character removals at the same sigma need the full strength.
    vac_upper = 0.48 if unclamp_mid_write_mask else 0.75
    vacated_bg = is_float_authored & (authored_strength > 0.0) & (authored_strength < vac_upper)
    preserved_fg = is_float_authored & (authored_strength > 0.0) & (authored_strength <= 0.32)
    disoccl_only = vacated_bg & (~preserved_fg)
    mid_authored = (
        is_float_authored & (authored_strength >= vac_upper) & (authored_strength < 0.75)
        if unclamp_mid_write_mask
        else np.zeros_like(vacated_bg)
    )
    if vacated_bg.any():
        sig_s = float(spec.get("sigma_start", 0.85))
        if sig_s <= 0.65:
            if physics_respect_vacated_mask and spec.get("edit_mode") == "physics":
                levels[vacated_bg] = authored_strength[vacated_bg] * nps
            else:
                levels[vacated_bg] = nps
        elif progress_space_mask:
            # Under shift=12.0 progress-space mapping:
            # - disoccluded background holes (0.32 < s < 0.75) get 0.22..0.30 progress (~10-14% noise)
            #   for seam harmonization without hallucinating ghost bodies, with a smooth 14-px (1-VAE-cell)
            #   transition ramp away from adjacent newly painted foreground (`authored_strength >= 0.75`)
            #   so narrowed garment/limb silhouettes never hit an internal 1.0 -> 0.30 sub-token cliff.
            # - explicit detail-preservation interiors (0 < s <= 0.32) scale proportionally to 0.08..0.18
            #   progress (~3.5-5.5% noise) so small relocated faces/logos stay tack-sharp.
            if disoccl_only.any():
                base_dis = np.minimum(np.maximum(authored_strength[disoccl_only], 0.22), 0.30) * nps
                high_fg = authored_strength >= 0.75
                if high_fg.any():
                    d_fg = cv2.distanceTransform((~high_fg).astype(np.uint8), cv2.DIST_L2, 5)
                    rim_taper = 1.0 - smoothstep(d_fg[disoccl_only] / 14.0)
                    levels[disoccl_only] = base_dis + (0.82 * nps - base_dis) * rim_taper
                else:
                    levels[disoccl_only] = base_dis
            if preserved_fg.any():
                levels[preserved_fg] = np.clip(authored_strength[preserved_fg] * 0.55, 0.08, 0.18) * nps
        else:
            if disoccl_only.any():
                levels[disoccl_only] = np.maximum(authored_strength[disoccl_only], 0.45) * nps
            if preserved_fg.any():
                levels[preserved_fg] = np.clip(authored_strength[preserved_fg], 0.15, 0.35) * nps

    support = marked & ~locked
    # A parent track in `reference` (e.g., enclosing `person`) anchors only its
    # non-edited/non-context pixels (head, neck, legs) — never freeze explicitly
    # selected `edit`, `context`, or `authored` child pixels inside it.
    ref_pinned = reference & ~marked & ~locked

    def blur(field: np.ndarray) -> np.ndarray:
        sig = float(boundary_blur_sigma) if float(boundary_blur_sigma) > 0.0 else max(1.0, radius / 3.0)
        return cv2.GaussianBlur(field.astype(np.float32), (0, 0), sig)

    if int(distance_buffer_px) > 0:
        # Apply a continuous spatial gradient.
        # Around the edited core E (edit U newly_authored, minus locked), extend a smooth
        # outward buffer of width R = distance_buffer_px (strictly clipped by ~locked).
        # Across 0 < d < R, both alpha and denoise decay smoothly to 0 with distance while
        # build_spatiotemporal_lam smoothly ramps lambda UP toward 0.85 (FlowEdit anchoring).
        strong_in_ctx = (
            (authored_strength >= 0.75) & (draw_diff > 18.0)
            if draw_diff is not None
            else np.zeros_like(authored_bool)
        )
        implicit_ctx = np.zeros_like(authored_bool)
        if sam_object_wrap and (not edit_union.any()) and (not context_union.any()):
            edit_core, implicit_ctx = _split_minimal_core_and_subtle_ctx(
                authored_bool,
                vacated_bg,
                draw_diff,
                locked,
                base_lam=float(spec.get("lam", 0.0)),
                is_tight_face_host=_has_tight_face_host(
                    masks, names, t, authored_bool, locked, spec.get("protect", ())
                ),
            )
            if implicit_ctx.any():
                levels[implicit_ctx] = np.minimum(levels[implicit_ctx], 0.40)
        else:
            edit_core = (edit_union | (authored_bool & ~context_union) | strong_in_ctx) & ~locked
        if sam_object_wrap and edit_core.any():
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            edit_core = (cv2.morphologyEx(edit_core.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0) & (~locked)
            if implicit_ctx.any():
                implicit_ctx = implicit_ctx & (~edit_core)
        if not edit_core.any():
            edit_core = support
        if not support.any() and not edit_core.any():
            z = np.zeros(authored_bool.shape, dtype=np.float32)
            return z, z, z
        b_scale = {"tight": 0.75, "normal": 1.0, "wide": 1.25}.get(str(spec.get("boundary", "normal")), 1.0)
        R = float(int(distance_buffer_px)) * b_scale
        if precomputed_u is not None:
            _u_space, u = precomputed_u
        else:
            dist_out = cv2.distanceTransform((~edit_core).astype(np.uint8), cv2.DIST_L2, 5)
            u = np.clip(dist_out / R, 0.0, 1.0)
        decay = (1.0 - smoothstep(u)) * (~locked)

        # Also preserve explicit context support (e.g., whole face in expression edits)
        # Keep the outer rim of `context` tight (5 px) when sam_object_wrap is active so
        # `face` never spills onto hair/window/background.
        ctx_only = ((context_union | implicit_ctx) & ~edit_core) & ~locked
        if ctx_only.any():
            dist_ctx = cv2.distanceTransform((~support).astype(np.uint8), cv2.DIST_L2, 5)
            ctx_rim = 5.0 if sam_object_wrap else max(6.0, R * 0.5)
            ctx_seam = (1.0 - smoothstep(np.clip(dist_ctx / ctx_rim, 0.0, 1.0))) * (~locked)
            if st3d_coupled:
                ctx_w = float(weight)
                buf_alpha = np.maximum(decay, ctx_w * np.where(ctx_only, 1.0, ctx_seam))
            else:
                buf_alpha = np.maximum(decay, np.where(ctx_only, 1.0, ctx_seam))
        else:
            buf_alpha = decay

        # When st3d_coupled is True, `u` already embeds the smooth temporal onset/offset decay
        # via hypot(u_space, u_time), so avoid double-multiplying by `weight`.
        alpha = (buf_alpha if st3d_coupled else (weight * buf_alpha)) * (1.0 if weight > 0.0 else 0.0)

        # Smoothly extrapolate core edit levels outward across the buffer with C0/C1 continuity
        # (no discontinuous 1.0 -> 0.45 cliff at u=0+; faster decay exponent under sam_object_wrap
        # keeps host transition zones calm while explicit `context` respects its assigned 0.40 ceiling).
        ext_sigma = max(4.0, R * 0.4)
        core_f = edit_core.astype(np.float32)
        blur_lvl = cv2.GaussianBlur(levels * core_f, (0, 0), ext_sigma)
        blur_w = cv2.GaussianBlur(core_f, (0, 0), ext_sigma)
        edge_lvl = np.where(
            blur_w > 1e-4, blur_lvl / np.maximum(blur_w, 1e-4), float(spec["new_pixel_strength"])
        )
        core_smooth = blur(levels * core_f) / np.maximum(blur(core_f), 1e-6)
        decay_exp = (1.35 if progress_space_mask else 1.75) if sam_object_wrap else 1.25
        buf_denoise = np.clip(edge_lvl, 0.0, 1.0) * (decay**decay_exp)
        if ctx_only.any():
            ctx_lvl = np.where(ctx_only, levels, 0.0)
            if progress_space_mask:
                # Under shift=12.0 progress-space mapping, 0.22 progress (~7% actual noise at 0.85)
                # matches the calm identity-preserving regime of linear 0.40 (~4-6% noise).
                ctx_lvl = np.minimum(ctx_lvl, 0.22)
            if sam_object_wrap:
                ctx_target = np.where(ctx_only, ctx_lvl * buf_alpha, buf_denoise)
                buf_denoise = np.where(ctx_only, ctx_target, buf_denoise)
            else:
                buf_denoise = np.maximum(buf_denoise, ctx_lvl * buf_alpha)
        raw_denoise = np.where(
            edit_core, np.clip(core_smooth, 0.0, 1.0) * (decay if st3d_coupled else 1.0), buf_denoise
        )
        # Light final smoothing across the edit_core -> buffer boundary for multi-patch continuity
        # (~1 VAE cell width eliminates half-active 16x16 DiT patch comb stripes at vacated sleeve rims).
        den_sigma = 3.6 if sam_object_wrap else 3.5
        den_smooth = cv2.GaussianBlur(raw_denoise.astype(np.float32), (0, 0), den_sigma)
        if preserved_fg.any() and float(spec.get("sigma_start", 0.85)) >= 0.55:
            pf_inner = (
                cv2.erode(
                    preserved_fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                )
                > 0
            )
            if pf_inner.any():
                den_smooth = np.where(pf_inner, np.minimum(den_smooth, levels * 1.15 + 0.02), den_smooth)
        den_active = np.where(buf_alpha > 0.015, np.maximum(den_smooth, 0.025), den_smooth)
        # Prevent frozen zero-noise ghost silhouettes inside high-noise full-scene swaps (e.g. camera-pan
        # or full-environment replacements at sigma_start >= 0.95): when >= 70% of the frame is synthesized
        # at high noise (`authored_strength >= 0.75`), any unlocked pixel whose draft differs from source
        # (`draw_diff > 3.0`, i.e. NOT an unchanged static logo/text/subject) must stay active (`alpha=1`)
        # with `denoise >= 0.32` so it harmonizes into the new scene instead of freezing a translucent gray
        # draft ghost beside the subject.
        if (
            progress_space_mask
            and float(spec.get("sigma_start", 0.0)) >= 0.95
            and float((authored_strength >= 0.75).mean()) >= 0.70
        ):
            changed_px = (draw_diff > 3.0) if draw_diff is not None else np.ones_like(locked, dtype=bool)
            ghost_risk = (~locked) & changed_px & ((buf_alpha > 0.5) | (authored_strength < 0.30))
            if ghost_risk.any():
                buf_alpha = np.where(ghost_risk, np.maximum(buf_alpha, 1.0), buf_alpha)
                alpha = np.where(ghost_risk, np.maximum(alpha, float(weight)), alpha)
                den_floored = np.where(ghost_risk, np.maximum(den_active, 0.32), den_active)
                den_active = cv2.GaussianBlur(den_floored.astype(np.float32), (0, 0), 3.0)
        noise_scale = 1.0 if st3d_coupled else weight
        noise = noise_scale * np.where(buf_alpha > 0.0, np.clip(den_active, 0.0, 1.0), 0.0) * (~locked)
    else:
        if not support.any():
            z = np.zeros(authored_bool.shape, dtype=np.float32)
            return z, z, z
        # Non-eroding tight outward soft seam (4–6 px) so thin limbs/wrists/ankles keep full
        # alpha=1.0 inside support instead of being eroded inward by 7–13 px, while both alpha
        # and denoise taper smoothly to 0 across the narrow seam (no 26px halo shadows).
        seam_px = min(6, max(4, radius - 2))
        dist_out = cv2.distanceTransform((~support).astype(np.uint8), cv2.DIST_L2, 5)
        seam = (1.0 - smoothstep(dist_out / float(seam_px))) * (~locked)
        pin_depth = cv2.distanceTransform(ref_pinned.astype(np.uint8), cv2.DIST_L2, 5)
        writable = (seam > 0) * (1.0 - smoothstep(pin_depth / max(3, radius)))
        alpha = weight * writable * seam
        support_f = support.astype(np.float32)
        levels_smooth = blur(levels * support_f) / np.maximum(blur(support_f), 1e-6)
        # Inside the outward seam, taper noise down with `seam` so it never hallucinates outside support
        noise = alpha * np.clip(levels_smooth, 0.0, 1.0) * np.where(support, 1.0, seam)

    strong_authored = (
        authored_bool & (draw_diff > 24.0) if draw_diff is not None else (authored_bool & ~context_union)
    )
    # Vacated/disoccluded background MUST stay in `edited` so identity == 0.0 (never pull
    # an erased person/sleeve/limb back toward z_src!), while keeping its gentler denoise (0.40).
    edited = edit_union | (authored_bool & ~context_union) | strong_authored | vacated_bg | mid_authored
    identity = (alpha > 0) * (~edited) * (1.0 - noise)
    return alpha.astype(np.float32), noise.astype(np.float32), identity.astype(np.float32)


def apply_perm_bg_provenance_boost(
    denoise: np.ndarray,
    alpha: np.ndarray,
    perm_bg_mask: np.ndarray | None,
    spec: dict,
    *,
    authored: np.ndarray | None = None,
    perm_bg_target_b: float = 0.0,
    flow_shift: float = 12.0,
) -> tuple[np.ndarray, dict]:
    """Boost denoising progress strictly on permanently-occluded Stage-2 background holes while
    preserving exact original progress `b_tok` on Stage-1 temporal donors and untouched regions.
    """
    target_b = float(perm_bg_target_b)
    if target_b <= 0.0 or perm_bg_mask is None:
        return denoise, dict(spec)
    perm = np.asarray(perm_bg_mask, dtype=bool) & (alpha > 1e-4)
    if authored is not None and not bool(spec.get("pure_removal", False)):
        arr = np.asarray(authored)
        if np.issubdtype(arr.dtype, np.floating):
            perm = perm & (arr < 0.75)
    if not perm.any():
        return denoise, dict(spec)

    s = max(1.0, float(flow_shift))
    sig0 = min(0.999, max(0.05, float(spec.get("sigma_start", 0.85))))
    b0 = sig0 / (s + sig0 * (1.0 - s))
    b_top = max(b0, min(0.95, target_b))
    sig_eff = (s * b_top) / (1.0 + (s - 1.0) * b_top)

    out_spec = dict(spec)
    out_spec["sigma_start"] = round(float(sig_eff), 4)
    scale = float(b0 / max(b_top, 1e-6))
    new_den = (denoise.astype(np.float32) * scale).copy()
    perm_level = float(min(b_top, target_b) / max(b_top, 1e-6))
    for t in range(new_den.shape[0]):
        pm = perm[t]
        if not pm.any():
            continue
        soft_pm = cv2.GaussianBlur(pm.astype(np.float32), (0, 0), 2.5)
        soft_pm = np.where(pm, np.maximum(soft_pm, 1.0), soft_pm)
        boost = perm_level * soft_pm * alpha[t]
        new_den[t] = np.where(alpha[t] > 1e-4, np.maximum(new_den[t], boost), 0.0)
    return np.clip(new_den, 0.0, 1.0).astype(np.float32), out_spec


def build(
    frames: np.ndarray,
    masks: dict[str, np.ndarray],
    spec: dict,
    *,
    draw_frame: Callable[[int, float], tuple[np.ndarray, np.ndarray]],
    ramp_frames: int = 6,
    boundary_blur_sigma: float = 0.0,
    distance_buffer_px: int = 0,
    sam_object_wrap: bool = False,
    scale_adaptive_buffer: bool = False,
    st3d_motion_buffer: bool = False,
    progress_space_mask: bool = False,
    physics_respect_vacated_mask: bool = False,
    unclamp_mid_write_mask: bool = False,
    names: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compile authored draft and SAM 3 masks into (draft_rgb, denoise, identity, alpha)."""
    from .sandbox import CPU_HEAVY_SEM

    with CPU_HEAVY_SEM:
        return _build_impl(
            frames,
            masks,
            spec,
            draw_frame=draw_frame,
            ramp_frames=ramp_frames,
            boundary_blur_sigma=boundary_blur_sigma,
            distance_buffer_px=distance_buffer_px,
            sam_object_wrap=sam_object_wrap,
            scale_adaptive_buffer=scale_adaptive_buffer,
            st3d_motion_buffer=st3d_motion_buffer,
            progress_space_mask=progress_space_mask,
            physics_respect_vacated_mask=physics_respect_vacated_mask,
            unclamp_mid_write_mask=unclamp_mid_write_mask,
            names=names,
        )


def _build_impl(
    frames: np.ndarray,
    masks: dict[str, np.ndarray],
    spec: dict,
    *,
    draw_frame: Callable[[int, float], tuple[np.ndarray, np.ndarray]],
    ramp_frames: int = 6,
    boundary_blur_sigma: float = 0.0,
    distance_buffer_px: int = 0,
    sam_object_wrap: bool = False,
    scale_adaptive_buffer: bool = False,
    st3d_motion_buffer: bool = False,
    progress_space_mask: bool = False,
    physics_respect_vacated_mask: bool = False,
    unclamp_mid_write_mask: bool = False,
    names: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compile authored draft and SAM 3 masks into (draft_rgb, denoise, identity, alpha)."""
    eff_spec = dedupe_edit_against_reference(masks, spec)
    n, h, w = frames.shape[:3]
    shape = (n, h, w)
    is_physics = eff_spec.get("edit_mode") == "physics"
    eff_ramp = 0 if is_physics else ramp_frames
    reference = union(masks, eff_spec["reference"], shape)
    locked = (
        _fill_small_interior_holes(union(masks, eff_spec["protect"], shape))
        if eff_spec["protect"]
        else np.zeros(shape, dtype=bool)
    )
    start, end = int(eff_spec["start"]), int(eff_spec["end"])
    timing = envelope(n, start, end, ramp=eff_ramp)
    radius = {"tight": 3, "normal": 7, "wide": 13}[eff_spec["boundary"]]

    draft = frames.copy()
    denoise = np.zeros(shape, dtype=np.float32)
    identity = np.zeros(shape, dtype=np.float32)
    alpha = np.zeros(shape, dtype=np.float32)

    use_advanced_u = int(distance_buffer_px) > 0 and (
        sam_object_wrap or scale_adaptive_buffer or st3d_motion_buffer
    )
    draws_by_t: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    edit_core_seq = np.zeros(shape, dtype=bool)
    edit_union_seq = union(masks, eff_spec.get("edit", []), shape) if use_advanced_u else None
    ctx_union_seq = union(masks, eff_spec.get("context", []), shape) if use_advanced_u else None
    prot_set_carve = set(eff_spec.get("protect", []))
    head_face_keys = [
        k
        for k in masks
        if k not in prot_set_carve
        and any(
            w in {"head", "face", "hair"}
            for w in str((names or {}).get(k, "")).lower().replace("-", " ").replace("_", " ").split()
        )
    ]
    head_face_seq = union(masks, head_face_keys, shape) if head_face_keys else None

    for t, weight in enumerate(timing):
        if weight <= 0.0:
            continue
        progress = float(smoothstep((t - start) / max(1, end - start)))
        draw, core = draw_frame(t, progress)
        if np.issubdtype(np.asarray(core).dtype, np.floating):
            core = np.clip(np.asarray(core, dtype=np.float32), 0.0, 1.0) * (~locked[t])
            core_bool = core > 0.0
        else:
            core = np.asarray(core, dtype=bool) & ~locked[t]
            core_bool = core
        # In physics mode, frames where edit_video.py left write_mask[t] completely empty
        # (e.g. pre-event frames before water/motion starts) must stay strictly untouched.
        if is_physics and not core_bool.any():
            continue
        draw_diff_t = np.mean(
            np.abs(draw.astype(np.float32) - frames[t].astype(np.float32)),
            axis=-1,
        )
        carved_t = _enclosed_carved_untouched_holes(
            core_bool,
            locked[t],
            draw_diff_t,
            exclude_mask=(head_face_seq[t] if head_face_seq is not None else None),
        )
        if carved_t.any():
            locked[t] = locked[t] | carved_t
            if np.issubdtype(core.dtype, np.floating):
                core = core * (~locked[t])
                core_bool = core > 0.0
            else:
                core = core & (~locked[t])
                core_bool = core
        if use_advanced_u:
            assert edit_union_seq is not None and ctx_union_seq is not None
            draws_by_t[t] = (draw, core, draw_diff_t)
            core_str = (
                core.astype(np.float32)
                if np.issubdtype(core.dtype, np.floating)
                else core_bool.astype(np.float32)
            )
            if sam_object_wrap and (not edit_union_seq[t].any()) and (not ctx_union_seq[t].any()):
                vac_t = np.issubdtype(core.dtype, np.floating) & (core_str > 0.0) & (core_str < 0.75)
                ec, _ = _split_minimal_core_and_subtle_ctx(
                    core_bool,
                    vac_t,
                    draw_diff_t,
                    locked[t],
                    base_lam=float(eff_spec.get("lam", 0.0)),
                    is_tight_face_host=_has_tight_face_host(
                        masks, names, t, core_bool, locked[t], eff_spec.get("protect", ())
                    ),
                )
            else:
                strong_in_ctx = (core_str >= 0.75) & (draw_diff_t > 18.0)
                ec = (edit_union_seq[t] | (core_bool & ~ctx_union_seq[t]) | strong_in_ctx) & ~locked[t]
            if sam_object_wrap and ec.any():
                k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                ec = (cv2.morphologyEx(ec.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0) & (~locked[t])
            if not ec.any():
                ec = (edit_union_seq[t] | ctx_union_seq[t] | core_bool) & ~locked[t]
            edit_core_seq[t] = ec
        else:
            alpha[t], denoise[t], identity[t] = regional_fields(
                masks,
                eff_spec,
                t,
                core,
                locked[t],
                reference[t],
                radius,
                float(weight),
                draw_diff=draw_diff_t,
                boundary_blur_sigma=boundary_blur_sigma,
                distance_buffer_px=distance_buffer_px,
                physics_respect_vacated_mask=physics_respect_vacated_mask,
                unclamp_mid_write_mask=unclamp_mid_write_mask,
                names=names,
            )
            draft[t] = (
                np.rint(frames[t] + (draw.astype(np.float32) - frames[t]) * alpha[t, ..., None])
                .clip(0, 255)
                .astype(np.uint8)
            )

    if use_advanced_u:
        u_space_seq, u_total_seq = compute_spatiotemporal_distance_u(
            edit_core_seq,
            masks,
            eff_spec,
            locked,
            timing,
            distance_buffer_px=distance_buffer_px,
            ramp_frames=eff_ramp,
            sam_object_wrap=sam_object_wrap,
            scale_adaptive_buffer=scale_adaptive_buffer,
            st3d_motion_buffer=st3d_motion_buffer,
            names=names,
        )
        for t, (draw, core, draw_diff_t) in draws_by_t.items():
            alpha[t], denoise[t], identity[t] = regional_fields(
                masks,
                eff_spec,
                t,
                core,
                locked[t],
                reference[t],
                radius,
                float(timing[t]),
                draw_diff=draw_diff_t,
                boundary_blur_sigma=boundary_blur_sigma,
                distance_buffer_px=distance_buffer_px,
                precomputed_u=(u_space_seq[t], u_total_seq[t]),
                st3d_coupled=st3d_motion_buffer,
                sam_object_wrap=sam_object_wrap,
                progress_space_mask=progress_space_mask,
                physics_respect_vacated_mask=physics_respect_vacated_mask,
                unclamp_mid_write_mask=unclamp_mid_write_mask,
                names=names,
            )
            draft[t] = (
                np.rint(frames[t] + (draw.astype(np.float32) - frames[t]) * alpha[t, ..., None])
                .clip(0, 255)
                .astype(np.uint8)
            )
    return draft, denoise, identity, alpha


def build_spatiotemporal_lam(
    masks: dict[str, np.ndarray],
    spec: dict,
    alpha: np.ndarray,
    denoise: np.ndarray,
    *,
    authored: np.ndarray | None = None,
    frames: np.ndarray | None = None,
    draft: np.ndarray | None = None,
    ramp_frames: int = 6,
    context_lam: float = 0.65,
    temporal_lam_max: float = 0.75,
    distance_buffer_px: int = 0,
    far_lam: float = 0.85,
    sam_object_wrap: bool = False,
    scale_adaptive_buffer: bool = False,
    st3d_motion_buffer: bool = False,
    names: dict[str, str] | None = None,
) -> np.ndarray:
    """Compile a continuous spatiotemporal SDEdit <-> FlowEdit field lam(x, y, t) in [0, 1]."""
    from .sandbox import CPU_HEAVY_SEM

    with CPU_HEAVY_SEM:
        return _build_spatiotemporal_lam_impl(
            masks,
            spec,
            alpha,
            denoise,
            authored=authored,
            frames=frames,
            draft=draft,
            ramp_frames=ramp_frames,
            context_lam=context_lam,
            temporal_lam_max=temporal_lam_max,
            distance_buffer_px=distance_buffer_px,
            far_lam=far_lam,
            sam_object_wrap=sam_object_wrap,
            scale_adaptive_buffer=scale_adaptive_buffer,
            st3d_motion_buffer=st3d_motion_buffer,
            names=names,
        )


def _build_spatiotemporal_lam_impl(
    masks: dict[str, np.ndarray],
    spec: dict,
    alpha: np.ndarray,
    denoise: np.ndarray,
    *,
    authored: np.ndarray | None = None,
    frames: np.ndarray | None = None,
    draft: np.ndarray | None = None,
    ramp_frames: int = 6,
    context_lam: float = 0.65,
    temporal_lam_max: float = 0.75,
    distance_buffer_px: int = 0,
    far_lam: float = 0.85,
    sam_object_wrap: bool = False,
    scale_adaptive_buffer: bool = False,
    st3d_motion_buffer: bool = False,
    names: dict[str, str] | None = None,
) -> np.ndarray:
    """Compile a continuous spatiotemporal SDEdit <-> FlowEdit field lam(x, y, t) in [0, 1].

    When distance_buffer_px > 0 (unified distance-field gradient):
      - Inside edited core E (d == 0): lam == base_lam (strictly 0.0 for clothes/removal/motion -> zero z_src ghosting)
      - Across outward transition buffer (0 < u <= 1): lam smoothly INCREASES with normalized distance:
            lam(u) = base_lam + (far_lam - base_lam) * smoothstep(u)
        while denoise(u) smoothly DECREASES toward 0.0, anchoring neck/wrists/hair/surroundings to source flow.
      - Across temporal onset/offset ramp frames (0 < w_t < 1): lam eases from temporal_lam_max * (1 - w_t) into target.
    """
    eff_spec = dedupe_edit_against_reference(masks, spec)
    n, h, w = alpha.shape
    shape = (n, h, w)
    base_lam = float(np.clip(eff_spec.get("lam", 0.0), 0.0, 1.0))
    # For pure-SDEdit physics edits (edit_mode=="physics", base_lam==0), NEVER ramp FlowEdit lam > 0
    # spatially onto non-enclosing reference surfaces (ramps/floors/tables) or temporally at onset,
    # otherwise MiniMax-H3 mixes z_src (the old relocated/removed body!) back on top of clean draft.mp4.
    if eff_spec.get("edit_mode") == "physics" and base_lam <= 1e-4:
        return np.zeros(shape, dtype=np.float32)
    # Pure borrow_background removals with base_lam == 0 never mix removed-subject z_src back in.
    if base_lam <= 1e-4 and bool(eff_spec.get("pure_removal", False)):
        return np.zeros(shape, dtype=np.float32)
    eff_ramp = 0 if eff_spec.get("edit_mode") == "physics" else ramp_frames
    edit_union = union(masks, eff_spec.get("edit", []), shape)
    ctx_union = union(masks, eff_spec.get("context", []), shape)
    prot_keys = eff_spec.get("protect", [])
    locked = (
        _fill_small_interior_holes(union(masks, prot_keys, shape))
        if prot_keys
        else np.zeros(shape, dtype=bool)
    )
    start, end = int(eff_spec["start"]), int(eff_spec["end"])
    timing = envelope(n, start, end, ramp=eff_ramp)

    lam_map = np.zeros(shape, dtype=np.float32)
    b_scale = {"tight": 0.75, "normal": 1.0, "wide": 1.25}.get(str(eff_spec.get("boundary", "normal")), 1.0)
    R = float(int(distance_buffer_px)) * b_scale
    use_advanced_u = R > 0.0 and (sam_object_wrap or scale_adaptive_buffer or st3d_motion_buffer)

    authored_str_seq: np.ndarray | None = None
    authored_bool_seq: np.ndarray | None = None
    if authored is not None:
        arr = np.asarray(authored)
        if np.issubdtype(arr.dtype, np.floating):
            authored_str_seq = np.clip(arr.astype(np.float32), 0.0, 1.0) * (~locked)
            authored_bool_seq = authored_str_seq > 0.0
        else:
            authored_bool_seq = arr.astype(bool) & (~locked)
            authored_str_seq = authored_bool_seq.astype(np.float32)

    newly_painted_seq = np.zeros(shape, dtype=bool)
    implicit_ctx_seq = np.zeros(shape, dtype=bool)
    edit_core_seq = np.zeros(shape, dtype=bool)
    for t, weight in enumerate(timing):
        active = alpha[t] > 0.0
        if weight <= 0.0 or not active.any():
            continue
        diff_t = (
            np.mean(np.abs(draft[t].astype(np.float32) - frames[t].astype(np.float32)), axis=-1)
            if (frames is not None and draft is not None)
            else None
        )
        # Unattenuate `draft[t] - frames[t]` across temporal onset/offset ramps (where 0 < alpha[t] < 1)
        # so `strong_in_ctx_t` matches `fields.build`'s raw `draw_diff_t > 18.0` criterion without amplifying <=0.5 u8 rounding.
        raw_diff_t = (
            np.where(
                alpha[t] > 0.02,
                np.maximum(diff_t, (diff_t - 0.5) / np.maximum(alpha[t], 0.05)),
                diff_t,
            )
            if diff_t is not None
            else None
        )
        if authored_bool_seq is not None and authored_str_seq is not None:
            if (
                sam_object_wrap
                and (not edit_union[t].any())
                and (not ctx_union[t].any())
                and (raw_diff_t is not None)
            ):
                vac_t = (authored_str_seq[t] > 0.0) & (authored_str_seq[t] < 0.75)
                ec_min, imp_ctx = _split_minimal_core_and_subtle_ctx(
                    authored_bool_seq[t],
                    vac_t,
                    raw_diff_t,
                    locked[t],
                    base_lam=base_lam,
                    is_tight_face_host=_has_tight_face_host(
                        masks, names, t, authored_bool_seq[t], locked[t], prot_keys
                    ),
                )
                newly_painted_seq[t] = ec_min
                implicit_ctx_seq[t] = imp_ctx
                strong_in_ctx_t = np.zeros((h, w), dtype=bool)
            else:
                strong_in_ctx_t = (
                    (authored_str_seq[t] >= 0.75) & (raw_diff_t > 18.0)
                    if raw_diff_t is not None
                    else np.zeros((h, w), dtype=bool)
                )
                newly_painted_seq[t] = (authored_bool_seq[t] & ~ctx_union[t]) | strong_in_ctx_t
        elif raw_diff_t is not None:
            newly_painted_seq[t] = raw_diff_t > 12.0
            strong_in_ctx_t = (raw_diff_t > 18.0) & (denoise[t] >= 0.70)
        else:
            strong_in_ctx_t = np.zeros((h, w), dtype=bool)
        if R > 0.0:
            ec = (edit_union[t] | (newly_painted_seq[t] & ~ctx_union[t]) | strong_in_ctx_t) & ~locked[t]
            if sam_object_wrap and ec.any():
                k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                ec = (cv2.morphologyEx(ec.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0) & (~locked[t])
                if implicit_ctx_seq[t].any():
                    implicit_ctx_seq[t] &= ~ec
            if not ec.any():
                auth_t = (
                    authored_bool_seq[t] if authored_bool_seq is not None else np.zeros((h, w), dtype=bool)
                )
                ec = (edit_union[t] | ctx_union[t] | auth_t) & ~locked[t]
            edit_core_seq[t] = ec

    u_total_seq = None
    if use_advanced_u:
        _, u_total_seq = compute_spatiotemporal_distance_u(
            edit_core_seq,
            masks,
            eff_spec,
            locked,
            timing,
            distance_buffer_px=int(distance_buffer_px),
            ramp_frames=eff_ramp,
            sam_object_wrap=sam_object_wrap,
            scale_adaptive_buffer=scale_adaptive_buffer,
            st3d_motion_buffer=st3d_motion_buffer,
            names=names,
        )

    for t, weight in enumerate(timing):
        active = alpha[t] > 0.0
        if weight <= 0.0 or not active.any():
            continue
        is_edit = edit_union[t]
        newly_painted = newly_painted_seq[t]

        if R > 0.0:
            edit_core = edit_core_seq[t]
            # Under sam_object_wrap, outward FlowEdit anchoring (ramping lam -> far_lam) applies ONLY
            # inside a touching/enclosing foreground host object `host_t` (e.g. neck/cheeks/wrists
            # attached to an edited garment or mouth). Exterior background pixels (`~host_t`) keep
            # `base_lam` so 16x16 border VAE cells straddling newly added objects, ice floes, or
            # reshaped silhouettes never mix 85% empty/old background z_src into rectangular block halos.
            host_t: np.ndarray | None = None
            if sam_object_wrap and edit_core.any():
                host_t, _ = sam_host_object_mask(masks, eff_spec, t, edit_core, locked[t], names=names)
                has_host_anchor = bool(host_t.any())
            else:
                has_host_anchor = True
            if edit_core.any() and has_host_anchor:
                if u_total_seq is not None:
                    u = u_total_seq[t]
                else:
                    dist_out = cv2.distanceTransform((~edit_core).astype(np.uint8), cv2.DIST_L2, 5)
                    u = np.clip(dist_out / R, 0.0, 1.0)
                # C1-smooth outward FlowEdit ramp inside foreground host (u==0 -> base_lam, u->1 -> far_lam)
                lam_ramp = (base_lam + (float(far_lam) - base_lam) * smoothstep(u)).astype(np.float32)
                if host_t is not None:
                    lam_t = np.where(host_t | edit_core, lam_ramp, np.float32(base_lam))
                else:
                    lam_t = lam_ramp
                # Explicit unedited context (and subtle low-diff cheek warps) gets at least context_lam
                is_true_ctx = (
                    active & (ctx_union[t] | implicit_ctx_seq[t]) & (~edit_core) & (~newly_painted)
                )
                lam_t = np.where(is_true_ctx, np.maximum(lam_t, float(context_lam)), lam_t)
            else:
                lam_t = np.full((h, w), base_lam, dtype=np.float32)
            if weight < 1.0:
                t_lam = float(temporal_lam_max) * (1.0 - float(weight))
                lam_t = np.maximum(lam_t, t_lam)
            lam_map[t] = np.where(active & (~locked[t]), np.clip(lam_t, 0.0, 0.95), 0.0)
        else:
            is_true_ctx = active & ctx_union[t] & (~is_edit) & (~newly_painted)
            lam_t = np.where(is_true_ctx, float(context_lam), base_lam).astype(np.float32)
            if weight < 1.0:
                t_lam = float(temporal_lam_max) * (1.0 - float(weight))
                lam_t = np.maximum(lam_t, t_lam)
            if float(lam_t.max()) > 1e-4:
                lam_t = cv2.GaussianBlur(lam_t, (0, 0), 2.5)
                if base_lam == 0.0 and weight >= 1.0:
                    lam_t = np.where(is_edit | newly_painted, 0.0, lam_t)
                lam_map[t] = np.where(active, np.clip(lam_t, 0.0, 0.95), 0.0)
    return lam_map


def verify_write_permission(
    source: np.ndarray,
    output: np.ndarray,
    alpha: np.ndarray,
    *,
    start: int,
    end: int,
    head_mask: np.ndarray | None = None,
) -> dict:
    """Lossless pixel-level check that alpha == 0 pixels are strictly unchanged."""
    outside = alpha == 0
    changed = np.any(output != source, axis=-1)
    leaks = int(np.count_nonzero(changed & outside))
    if leaks:
        raise ValueError(f"Write permission violated on {leaks} pixels outside alpha > 0")
    delta = output.astype(np.int16) - source.astype(np.int16)
    return {
        "outside_write_pixels_changed": leaks,
        "protected_frame_count": start + len(source) - 1 - end,
        "head_rgb_mae": round(float(np.abs(delta[head_mask]).mean()), 3)
        if (head_mask is not None and head_mask.any())
        else None,
        "onset_delta_jump_mae": round(float(np.abs(delta[start] - delta[start - 1]).mean()), 4)
        if start > 0
        else None,
        "written_pixels_changed": int(changed.sum()),
    }


def build_preserve_draft_weight(
    authored: np.ndarray | None,
    spec: dict,
    locked: np.ndarray | None = None,
) -> np.ndarray | None:
    """Build smooth [0, 0.90] direct pixel-draft detail retention field for composite_with_vae_poisson.

    Prevents MiniMax-H3's 16x16/32x32 `.amax()` DiT patch pooling from melting small relocated real
    photographic crops (`0 < write_mask <= 0.32`, e.g. jumping/scaled faces or chest logos) at high
    `sigma_start > 0.65` where `z_src` holds unrelated background instead of the relocated subject.
    """
    if authored is None:
        return None
    arr = np.asarray(authored)
    if not np.issubdtype(arr.dtype, np.floating):
        return None
    sig_s = float(spec.get("sigma_start", 0.85))
    s = np.clip(arr.astype(np.float32), 0.0, 1.0)
    if locked is not None:
        s = s * (~np.asarray(locked, dtype=bool))
    has_pres = sig_s >= 0.55 and bool(np.any((s > 0.0) & (s <= 0.32)))
    if not has_pres:
        return None
    out = np.zeros(s.shape, dtype=np.float32)
    for t in range(s.shape[0]):
        st = s[t]
        wt = np.zeros_like(st, dtype=np.float32)
        if sig_s >= 0.55:
            m_p = (st > 0.0) & (st <= 0.32)
            if m_p.any():
                # Fade preservation smoothly to 0 across the outer 4 px paste rim so H3 fuses cutout
                # seams (e.g. warped sleeves crossing a torso or fast relocated sprites) while keeping
                # interior faces, logos, and photographic textures (>= 5 px inward) tack-sharp.
                d_in_p = cv2.distanceTransform(m_p.astype(np.uint8), cv2.DIST_L2, 3)
                rim_fade = smoothstep((d_in_p - 1.0) / 4.0)
                wt = np.where(m_p, 0.88 * smoothstep((0.34 - st) / 0.14) * rim_fade, 0.0)
        if np.any(wt > 1e-4):
            wt = cv2.GaussianBlur(wt.astype(np.float32), (0, 0), 1.4)
            if locked is not None:
                wt = wt * (~locked[t])
            out[t] = np.clip(wt, 0.0, 0.90)
    return out if bool(np.any(out > 1e-3)) else None
