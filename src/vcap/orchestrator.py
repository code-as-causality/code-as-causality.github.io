"""Plan, track, render and verify edits across the selected GPUs."""

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from itertools import batched
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import fields, h3_pe, ownership, planner, renderer, sam3, sandbox
from .config import Config, load_config
from .video_io import (
    load_reference_media,
    load_source_rgb,
    rgb_hash,
    save_lossless_rgb,
    save_mp4_rgb,
    write_json,
)


def _compile_signature(cfg: Config) -> str:
    settings = asdict(cfg)
    for key in (
        "runs_root",
        "comfy_input",
        "sam3_cache",
        "comfy_ports",
        "gpus",
        "config_path",
        "codex_workers",
        "author_workers",
    ):
        settings.pop(key, None)
    payload = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _ref_sig(ref_image: np.ndarray | None, ref_frames: np.ndarray | None) -> str:
    if ref_image is None and ref_frames is None:
        return ""
    ri_h = rgb_hash(ref_image[None, ...]) if ref_image is not None else ""
    rf_h = rgb_hash(ref_frames) if ref_frames is not None else ""
    return f"{ri_h}:{rf_h}"


_ROLE_PALETTE: list[tuple[int, int, int]] = [
    (248, 113, 66),  # vivid coral-orange
    (56, 189, 248),  # sky cyan
    (52, 211, 153),  # emerald green
    (250, 204, 21),  # amber yellow
    (192, 132, 252),  # soft violet
    (244, 114, 182),  # rose pink
    (163, 230, 53),  # lime
    (96, 165, 250),  # cobalt blue
    (251, 146, 60),  # tangerine
    (45, 212, 191),  # teal
    (232, 121, 249),  # fuchsia
    (253, 186, 116),  # peach
]


def render_sam_preview(
    frames: np.ndarray,
    masks: dict[str, np.ndarray],
    names: dict[str, str],
    spec: dict[str, Any],
) -> np.ndarray:
    """Render a multi-color regional SAM 3 segmentation overlay with contours and role labels."""
    role_of: dict[str, str] = {}
    for role, tag in (("protect", "prot"), ("reference", "ref"), ("context", "ctx"), ("edit", "edit")):
        for key in spec.get(role, []):
            if key in masks:
                role_of[key] = tag
    has_region_roles = bool(spec.get("edit") or spec.get("context") or spec.get("reference"))
    ordered = (list(role_of.keys()) or list(masks.keys())) if has_region_roles else list(masks.keys())
    if not ordered:
        return frames.copy()

    # Draw largest masks first so smaller child parts (eyes, hands, cup) remain visible on top.
    ordered.sort(key=lambda k: int(masks[k].sum()), reverse=True)
    color_of = {k: _ROLE_PALETTE[i % len(_ROLE_PALETTE)] for i, k in enumerate(ordered)}
    out = frames.copy()
    for t in range(len(frames)):
        canvas = out[t].astype(np.float32)
        labels_to_draw: list[tuple[int, int, str, tuple[int, int, int]]] = []
        for k in ordered:
            m = masks[k][t]
            if not m.any():
                continue
            col = np.array(color_of[k], dtype=np.float32)
            canvas[m] = canvas[m] * 0.62 + col * 0.38
            mu8 = m.astype(np.uint8)
            contours, _ = cv2.findContours(mu8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color_of[k], 2)
            ys, xs = np.nonzero(m)
            cx, cy = int(np.median(xs)), int(np.median(ys))
            short_name = names.get(k, k)
            if len(short_name) > 16:
                short_name = short_name[:15] + "."
            tag = role_of.get(k, "")
            lbl = f"{k}:{short_name}" + (f"[{tag}]" if tag else "")
            labels_to_draw.append((cx, cy, lbl, color_of[k]))
        img = np.clip(canvas, 0, 255).astype(np.uint8)
        for cx, cy, lbl, col in labels_to_draw:
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            x0 = max(2, min(img.shape[1] - tw - 6, cx - tw // 2))
            y0 = max(th + 4, min(img.shape[0] - 4, cy))
            cv2.rectangle(img, (x0 - 2, y0 - th - 3), (x0 + tw + 3, y0 + 2), (15, 15, 20), -1)
            cv2.rectangle(img, (x0 - 2, y0 - th - 3), (x0 + tw + 3, y0 + 2), col, 1)
            cv2.putText(
                img, lbl, (x0, y0 - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA
            )
        out[t] = img
    return out


def schedule_primer_longest_first(
    items: list[Any],
    frame_count_fn,
    *,
    num_primers: int = 2,
) -> list[Any]:
    """2-Primer + Longest-First lossless scheduling: submit `num_primers` shortest clips first
    to eliminate initial GPU startup bubble, followed by all remaining clips longest-first to
    eliminate tail bubbles. Pure permutation (100% bit-identical outputs).
    """
    if len(items) <= max(2, int(num_primers) + 1):
        return sorted(items, key=lambda x: -int(frame_count_fn(x)))
    by_short = sorted(enumerate(items), key=lambda pair: (int(frame_count_fn(pair[1])), pair[0]))
    k = max(0, min(int(num_primers), len(items) // 2))
    primer_idx = {idx for idx, _ in by_short[:k]}
    primers = [item for _, item in by_short[:k]]
    rest = [item for idx, item in enumerate(items) if idx not in primer_idx]
    rest.sort(key=lambda x: -int(frame_count_fn(x)))
    return primers + rest


def _effective_render_spec(spec: dict[str, Any], cfg: Config) -> dict[str, Any]:
    out = dict(spec)
    if int(cfg.num_steps) <= 0 and not int(out.get("num_steps", 0) or 0):
        if float(out.get("sigma_start", 0.0)) >= 0.98:
            out["num_steps"] = 16
    return out


def _author_one_case(
    row: dict[str, Any],
    frames: np.ndarray,
    concepts: list[str],
    res_dir: Path,
    cfg: Config,
    *,
    point_specs: list[dict[str, Any]] | None = None,
    refinement: dict[str, Any] | None = None,
    ref_image: np.ndarray | None = None,
    ref_frames: np.ndarray | None = None,
) -> dict[str, Any]:
    res_dir.mkdir(parents=True, exist_ok=True)
    masks, names = planner.load_candidates(frames, concepts, cfg, point_specs=point_specs)
    seg_notes = (
        planner.format_segmentation_notes(refinement, names) if cfg.handoff_segmentation_notes else ""
    )
    spec, code, receipt, compiled = planner.plan_and_author(
        frames,
        masks,
        names,
        row["instruction"],
        res_dir,
        cfg,
        source_spec=row,
        segmentation_notes=seg_notes,
        ref_image=ref_image,
        ref_frames=ref_frames,
    )
    draft, base_denoise, _, alpha = compiled

    sup_path = res_dir / "authored_support.npy"
    authored_sup = np.load(sup_path, allow_pickle=False) if sup_path.is_file() else None
    pix_path = res_dir / "authored_pixels.npy"
    authored_pix = np.load(pix_path, allow_pickle=False) if pix_path.is_file() else None
    perm_path = res_dir / "perm_bg.npy"
    perm_bg = np.load(perm_path, allow_pickle=False).astype(bool) if perm_path.is_file() else None

    eff_perm_b = max(float(cfg.perm_bg_target_b), float(spec.get("perm_bg_target_b", 0.0)))
    if eff_perm_b > 0.0 and perm_bg is not None:
        denoise, spec = fields.apply_perm_bg_provenance_boost(
            base_denoise,
            alpha,
            perm_bg,
            spec,
            authored=authored_sup,
            perm_bg_target_b=eff_perm_b,
            flow_shift=cfg.flow_shift,
        )
    else:
        denoise = base_denoise

    out_fps = (
        float(row.get("src_fps") or cfg.fps)
        if str(row.get("task_mode", "v2v")).lower() not in ("i2v", "t2v")
        else float(cfg.fps)
    )
    (res_dir / "edit_video.py").write_text(code, encoding="utf-8")
    sam_preview = render_sam_preview(frames, masks, names, spec)
    mask_rgb = np.repeat(((alpha > 0).astype(np.uint8) * 255)[..., None], 3, axis=-1)
    noise_rgb = np.repeat(np.rint(denoise * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
    with ThreadPoolExecutor(max_workers=5) as mp4_pool:
        futs = [
            mp4_pool.submit(save_mp4_rgb, frames, res_dir / "source.mp4", out_fps),
            mp4_pool.submit(save_mp4_rgb, draft, res_dir / "draft.mp4", out_fps),
            mp4_pool.submit(save_mp4_rgb, sam_preview, res_dir / "sam_draft.mp4", out_fps),
            mp4_pool.submit(save_mp4_rgb, mask_rgb, res_dir / "write_mask.mp4", out_fps),
            mp4_pool.submit(save_mp4_rgb, noise_rgb, res_dir / "noise_strength.mp4", out_fps, "0"),
        ]
        for fut in futs:
            fut.result()
    lam_map = fields.build_spatiotemporal_lam(
        masks,
        spec,
        alpha,
        denoise,
        authored=authored_sup,
        frames=frames,
        draft=draft,
        ramp_frames=cfg.ramp_frames,
        distance_buffer_px=cfg.distance_buffer_px,
        sam_object_wrap=cfg.sam_object_wrap,
        scale_adaptive_buffer=cfg.scale_adaptive_buffer,
        st3d_motion_buffer=cfg.st3d_motion_buffer,
        names=names,
    )
    fields_payload = {
        "draft": draft,
        "denoise": denoise,
        "alpha": alpha,
        "lam_map": lam_map,
    }
    if cfg.post_render_critic:
        fields_payload["base_denoise"] = base_denoise
        if authored_sup is not None:
            fields_payload["authored_support"] = authored_sup
        if authored_pix is not None:
            fields_payload["authored_pixels"] = authored_pix
        if perm_bg is not None:
            fields_payload["perm_bg"] = perm_bg.astype(np.uint8)
    locked_sup = (
        fields.union(masks, spec.get("protect", []), denoise.shape) if spec.get("protect") else None
    )
    pres_w = fields.build_preserve_draft_weight(authored_sup, spec, locked_sup)
    if pres_w is not None:
        fields_payload["preserve_draft"] = pres_w
    np.savez(res_dir / "compiled_fields.npz", **fields_payload)
    sup_path.unlink(missing_ok=True)
    perm_path.unlink(missing_ok=True)
    write_json(
        res_dir / "sam3-concepts.json",
        {
            "concepts": concepts,
            "point_specs": point_specs or [],
            **({"segmentation_notes": seg_notes} if seg_notes else {}),
        },
    )
    bundle = {
        "case": row["case"],
        "instruction": row["instruction"],
        "source_sha256": rgb_hash(frames),
        "compile_signature": _compile_signature(cfg),
        "ref_media_sig": _ref_sig(ref_image, ref_frames),
        "spec": spec,
        "names": names,
        "code": code,
        "receipt": receipt,
        "concepts": concepts,
        "point_specs": point_specs or [],
        **({"segmentation_notes": seg_notes} if seg_notes else {}),
    }
    write_json(res_dir / "authored_bundle.json", bundle)
    return bundle


def run_pipeline(
    *,
    manifest_path: Path,
    run_label: str,
    cfg: Config | None = None,
    ports: list[int] | None = None,
    gpus: list[int | str] | None = None,
    preauthor_only: bool = False,
    discard_render_cache: bool = False,
    h3_prompt_mode: str | None = None,
) -> dict[str, Any]:
    c = cfg or load_config()
    mode = h3_prompt_mode or h3_pe.default_mode()
    eff_ports = list(ports) if ports else list(c.comfy_ports)
    eff_gpus = list(gpus) if gpus else list(c.gpus)
    rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"Empty manifest: {manifest_path}")

    if not run_label or Path(run_label).name != run_label or run_label in (".", ".."):
        raise ValueError(f"Invalid run label: {run_label!r}")
    ids = [str(row["case"]) for row in rows]
    if any(not key or Path(key).name != key or key in (".", "..") for key in ids):
        raise ValueError("Each case ID must be a single directory name")
    if len(set(ids)) != len(ids):
        raise ValueError("Case IDs must be unique within a run")

    run_root = c.runs_root / run_label
    for subdir in ("results", "work"):
        (run_root / subdir).mkdir(parents=True, exist_ok=True)
    provenance = {"config_path": str(c.config_path), "prompts_sha256": c.prompts.sha256()}
    write_json(run_root / "prompts_snapshot.json", {**provenance, "prompts": c.prompts.to_dict()})

    # A full manifest can contain terabytes of decoded RGB and mask data.
    # Keep only enough clips in memory to feed the two render slots per worker.
    timings: dict[str, float] = {}
    failures: dict[str, str] = {}
    completed = 0
    for batch in batched(rows, max(1, len(eff_ports)) * 2):
        # A reused run label may contain a saved authoring pass. Only remove newly created caches.
        new_cases = {}
        if discard_render_cache and not preauthor_only:
            for row in batch:
                case = str(row["case"])
                folder = run_root / "results" / case
                if not folder.exists():
                    new_cases[case] = folder
        n_done, errors, elapsed = _run_batch(batch, run_root, c, eff_ports, eff_gpus, mode, preauthor_only)
        for case, folder in new_cases.items():
            if case in errors or not (folder / "summary.json").is_file():
                continue
            if (folder / "video_cap_final.mp4").is_file():
                for name in ("compiled_fields.npz", "authored_pixels.npy"):
                    (folder / name).unlink(missing_ok=True)
        completed += n_done
        failures.update(errors)
        for key, seconds in elapsed.items():
            timings[key] = round(timings.get(key, 0) + seconds, 2)

    report = {
        "run_label": run_label,
        **provenance,
        **({"preauthor_only": True} if preauthor_only else {}),
        "completed": completed,
        "failed": failures,
        "timings": timings,
    }
    write_json(run_root / "run_report.json", report)
    return report


def _run_batch(
    rows: tuple[dict[str, Any], ...],
    run_root: Path,
    c: Config,
    eff_ports: list[int],
    eff_gpus: list[int | str],
    mode: str,
    preauthor_only: bool,
) -> tuple[int, dict[str, str], dict[str, float]]:
    results_root = run_root / "results"
    work_root = run_root / "work"
    vae_cache = run_root / "vae_cache"
    t0 = time.monotonic()
    timings: dict[str, float] = {}

    # Layer 1: Parallel Codex concept queries (reusing pre-authored bundles when present)
    t1 = time.monotonic()
    frames_by_case: dict[str, np.ndarray] = {}
    ref_media_by_case: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}
    concepts_by_case: dict[str, list[str]] = {}
    cached_bundles: dict[str, dict[str, Any]] = {}
    rows_to_author: list[dict[str, Any]] = []

    for row in rows:
        ck = str(row["case"])
        b_path = results_root / ck / "authored_bundle.json"
        f_path = results_root / ck / "compiled_fields.npz"
        fr = load_source_rgb(
            row["video_path"],
            int(row.get("start_offset", 0)),
            row.get("num_frames"),
            int(row["width"]),
            int(row["height"]),
            uniform_center_crop=row.get("uniform_center_crop", False),
        )
        frames_by_case[ck] = fr
        ref_img_cur, ref_fr_cur = load_reference_media(
            row, width=int(row["width"]), height=int(row["height"])
        )
        ref_media_by_case[ck] = (ref_img_cur, ref_fr_cur)
        cur_ref_sig = _ref_sig(ref_img_cur, ref_fr_cur)
        cache_ok = False
        if b_path.is_file() and f_path.is_file():
            try:
                b_data = json.loads(b_path.read_text(encoding="utf-8"))
                with np.load(f_path) as arr:
                    cache_ok = (
                        b_data.get("source_sha256") == rgb_hash(fr)
                        and b_data.get("compile_signature") == _compile_signature(c)
                        and arr["draft"].shape == fr.shape
                        and arr["alpha"].shape == fr.shape[:3]
                        and str(b_data.get("instruction") or "") == str(row["instruction"])
                        and str(b_data.get("ref_media_sig") or "") == cur_ref_sig
                    )
            except Exception:
                cache_ok = False
        if cache_ok:
            concepts_by_case[ck] = list(b_data.get("concepts") or [])
            cached_bundles[ck] = b_data
        else:
            rows_to_author.append(row)

    perception_sessions: dict[str, str] = {}

    def _l1(row: dict[str, Any]) -> tuple[str, np.ndarray, list[str], str | None]:
        ck = str(row["case"])
        fr = frames_by_case[ck]
        ref_img, ref_fr = ref_media_by_case.get(ck, (None, None))
        sess: dict[str, Any] = {}
        q = planner.queries(
            fr, row["instruction"], c, session_sink=sess, ref_image=ref_img, ref_frames=ref_fr
        )
        return ck, fr, q, sess.get("session_id")

    # Start up to two short clips, then prioritize long multi-window edits.
    rows_to_author = schedule_primer_longest_first(
        rows_to_author, lambda r: len(frames_by_case[str(r["case"])]), num_primers=min(2, len(eff_gpus))
    )

    failures: dict[str, str] = {}
    if rows_to_author:
        ok_rows_to_author: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, min(c.codex_workers, len(rows_to_author)))) as pool:
            l1_futs = {pool.submit(_l1, row): row for row in rows_to_author}
            for fut in as_completed(l1_futs):
                row = l1_futs[fut]
                ck = str(row["case"])
                try:
                    ck_out, fr, q, sid = fut.result()
                    frames_by_case[ck_out] = fr
                    concepts_by_case[ck_out] = q
                    if sid:
                        perception_sessions[ck_out] = sid
                    ok_rows_to_author.append(row)
                except Exception as exc:
                    failures[ck] = f"layer1_concepts: {exc}"
        rows_to_author = schedule_primer_longest_first(
            ok_rows_to_author,
            lambda r: len(frames_by_case[str(r["case"])]),
            num_primers=min(2, len(eff_gpus)),
        )
    timings["layer1_concepts_s"] = round(time.monotonic() - t1, 2)

    # Layer 2: Warm multi-GPU SAM 3 source tracking + optional 1-shot point/concept refinement + overlapped Codex authoring
    t2 = time.monotonic()
    point_specs_by_case: dict[str, list[dict[str, Any]]] = {
        row["case"]: list(cached_bundles.get(row["case"], {}).get("point_specs") or []) for row in rows
    }
    need_sam: list[tuple[dict[str, Any], list[str]]] = []
    ready_now: list[dict[str, Any]] = []
    for row in rows_to_author:
        ck = row["case"]
        directory = sam3.source_dir(frames_by_case[ck], c)
        missing = [q for q in concepts_by_case[ck] if not sam3.mask_file(directory, q).is_file()]
        (need_sam if missing else ready_now).append((row, missing) if missing else row)
    ready_now = schedule_primer_longest_first(
        ready_now, lambda r: len(frames_by_case[str(r["case"])]), num_primers=min(2, len(eff_gpus))
    )
    need_sam = schedule_primer_longest_first(
        need_sam, lambda item: len(frames_by_case[str(item[0]["case"])]), num_primers=min(2, len(eff_gpus))
    )

    author_pool = ThreadPoolExecutor(max_workers=max(1, min(c.author_workers, max(1, len(rows)))))
    author_futs: dict[Future, dict[str, Any]] = {}
    for row in rows:
        ck = str(row["case"])
        if ck in cached_bundles:
            fut_done: Future = Future()
            fut_done.set_result(cached_bundles[ck])
            author_futs[fut_done] = row

    refinement_by_case: dict[str, dict[str, Any]] = {}

    def _submit_author(row: dict[str, Any]) -> None:
        ck = row["case"]
        ref_img, ref_fr = ref_media_by_case.get(ck, (None, None))
        author_futs[
            author_pool.submit(
                _author_one_case,
                row,
                frames_by_case[ck],
                concepts_by_case[ck],
                results_root / ck,
                c,
                point_specs=point_specs_by_case[ck],
                refinement=refinement_by_case.get(ck),
                ref_image=ref_img,
                ref_frames=ref_fr,
            )
        ] = row

    def _audit_sam_one(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        ck = row["case"]
        ref_img_a, ref_fr_a = ref_media_by_case.get(ck, (None, None))
        masks, names = planner.load_candidates(frames_by_case[ck], concepts_by_case[ck], c)
        res = planner.check_and_plan_sam3_refinement(
            frames_by_case[ck],
            masks,
            names,
            row["instruction"],
            results_root / ck,
            c,
            session_id=perception_sessions.get(ck),
            ref_image=ref_img_a,
            ref_frames=ref_fr_a,
        )
        return row, res

    def new_sam_pool(count: int):
        sam3.unload_comfy_models(eff_ports, gpu_ids=eff_gpus)
        return sam3.PersistentSamPool(eff_gpus, max_workers=count, cfg=c)

    if c.sam3_refine:
        sam_pool_ctx = None
        sam_pool = None
        audit_pool = ThreadPoolExecutor(max_workers=max(1, min(c.codex_workers, len(rows))))
        audit_futs: dict[Future, dict[str, Any]] = {}
        try:
            for r_ready in ready_now:
                audit_futs[audit_pool.submit(_audit_sam_one, r_ready)] = r_ready
            if need_sam:
                sam_pool_ctx = new_sam_pool(len(rows))
                sam_pool = sam_pool_ctx.__enter__()
                with ThreadPoolExecutor(max_workers=max(1, sam_pool.num_workers)) as disp:
                    sam_futs = {
                        disp.submit(sam_pool.track_source, frames_by_case[row["case"]], miss, c): row
                        for row, miss in need_sam
                    }
                    for fut in as_completed(sam_futs):
                        row_done = sam_futs[fut]
                        fut.result()
                        audit_futs[audit_pool.submit(_audit_sam_one, row_done)] = row_done

            # Collect overlapped 1-shot SAM 3 mask audits and launch authoring immediately for ok=True cases
            need_refine: list[tuple[dict[str, Any], list[str], list[dict[str, Any]]]] = []
            for fut in as_completed(audit_futs):
                row, ref = fut.result()
                ck = row["case"]
                refinement_by_case[ck] = ref
                extra_c = [x for x in ref.get("extra_concepts", []) if x not in concepts_by_case[ck]]
                pts = list(ref.get("point_prompts", []))
                if (not ref.get("ok", True)) and (extra_c or pts):
                    concepts_by_case[ck] = list(dict.fromkeys(concepts_by_case[ck] + extra_c))
                    point_specs_by_case[ck] = pts
                    need_refine.append((row, extra_c, pts))
                else:
                    _submit_author(row)
            audit_pool.shutdown(wait=True)

            if need_refine:
                if sam_pool is None:
                    sam_pool_ctx = new_sam_pool(len(need_refine))
                    sam_pool = sam_pool_ctx.__enter__()

                def _run_refine(
                    item: tuple[dict[str, Any], list[str], list[dict[str, Any]]],
                ) -> dict[str, Any]:
                    row, extra_c, pts = item
                    fr = frames_by_case[row["case"]]
                    sam_pool.track_bundle(fr, extra_c, pts, c)
                    return row

                with ThreadPoolExecutor(max_workers=max(1, sam_pool.num_workers)) as ref_disp:
                    ref_futs = [ref_disp.submit(_run_refine, it) for it in need_refine]
                    for fut in as_completed(ref_futs):
                        _submit_author(fut.result())
        finally:
            if sam_pool_ctx is not None:
                sam_pool_ctx.__exit__(None, None, None)
    else:
        for row in ready_now:
            _submit_author(row)
        if need_sam:
            with new_sam_pool(len(need_sam)) as sam_pool:
                with ThreadPoolExecutor(max_workers=max(1, sam_pool.num_workers)) as disp:
                    sam_futs = {
                        disp.submit(sam_pool.track_source, frames_by_case[row["case"]], miss, c): row
                        for row, miss in need_sam
                    }
                    for fut in as_completed(sam_futs):
                        row = sam_futs[fut]
                        fut.result()
                        _submit_author(row)
    timings["layer2_sam_s"] = round(time.monotonic() - t2, 2)

    if preauthor_only:
        pre_ok = 0
        pre_fail = dict(failures)
        for fut in as_completed(author_futs):
            ck = author_futs[fut]["case"]
            try:
                fut.result()
                pre_ok += 1
            except Exception as exc:
                pre_fail[ck] = f"author: {exc}"
        author_pool.shutdown(wait=True)
        timings["total_s"] = round(time.monotonic() - t0, 2)
        return pre_ok, pre_fail, timings

    # Layer 3: Stream completed authored cases straight onto ComfyUI GPU workers
    t3 = time.monotonic()
    port_q = queue.Queue()
    for port in eff_ports:
        port_q.put(port)

    rendered: dict[str, dict[str, Any]] = {}
    rows_by_case: dict[str, dict[str, Any]] = {str(r["case"]): r for r in rows}

    def _render_one(bundle: dict[str, Any]) -> dict[str, Any]:
        ck = bundle["case"]
        cur_row = rows_by_case[ck]
        res_dir = results_root / ck
        w_dir = work_root / ck
        with np.load(res_dir / "compiled_fields.npz", allow_pickle=False) as arr:
            draft, denoise, alpha = arr["draft"], arr["denoise"], arr["alpha"]
            identity = arr["identity"] if "identity" in arr else None
            lam_map = arr["lam_map"] if "lam_map" in arr else None
            preserve_draft = arr["preserve_draft"] if "preserve_draft" in arr else None
            base_denoise = arr["base_denoise"] if "base_denoise" in arr else denoise
            authored_sup = arr["authored_support"] if "authored_support" in arr else None
            authored_pix = arr["authored_pixels"] if "authored_pixels" in arr else None
            perm_bg = arr["perm_bg"].astype(bool) if "perm_bg" in arr else None
        src_rgb = frames_by_case[ck]
        baseline_pe = cur_row.get("h3_stage1_pe") or {}
        context = {
            "mode": mode,
            "instruction": cur_row["instruction"],
            "references": ref_media_by_case.get(ck, ()),
            "baseline": baseline_pe.get("prompt"),
            "windows": cur_row.get("h3_pe_windows"),
        }
        eff_spec = _effective_render_spec(bundle["spec"], c)
        row_cfg = replace(c, seed=int(cur_row["seed"])) if cur_row.get("seed") is not None else c
        raw_h3, svae, r_meta = renderer.render_h3_clip(
            case_id=ck,
            src_rgb=src_rgb,
            draft_rgb=draft,
            denoise_mask=denoise,
            identity_mask=identity,
            lam_map=lam_map,
            alpha_mask=alpha,
            preserve_draft_3d=preserve_draft,
            spec=eff_spec,
            work_dir=w_dir,
            cache_dir=vae_cache,
            port_q=port_q,
            cfg=row_cfg,
            prompt_context=context,
        )
        comp = renderer.composite_with_vae_poisson(
            src_rgb, draft, raw_h3, svae, alpha, preserve_draft_3d=preserve_draft
        )
        out_fps = (
            float(cur_row.get("src_fps") or c.fps)
            if str(cur_row.get("task_mode", "v2v")).lower() not in ("i2v", "t2v")
            else float(c.fps)
        )
        ref_img_c, ref_fr_c = ref_media_by_case.get(ck, (None, None))
        critic_record: dict[str, Any] | None = None
        if c.save_turn1_output:
            save_mp4_rgb(comp, res_dir / "video_cap_turn1.mp4", out_fps)
            save_mp4_rgb(raw_h3, res_dir / "raw_sampler_turn1.mp4", out_fps)
            write_json(res_dir / "turn1_program.json", {"program": dict(bundle["spec"]), "render": r_meta})

        if c.post_render_critic and int(c.post_render_critic_max_retries) > 0:
            turn1_spec = dict(bundle["spec"])
            perm_frac = float((perm_bg & (alpha > 1e-4)).mean()) if perm_bg is not None else 0.0
            try:
                critic_res, critic_meta = planner.post_render_critic(
                    src_rgb=src_rgb,
                    draft_rgb=draft,
                    final_rgb=comp,
                    instruction=bundle["instruction"],
                    spec=turn1_spec,
                    code=bundle["code"],
                    perm_bg_frac=perm_frac,
                    out_dir=res_dir,
                    names=bundle.get("names"),
                    cfg=c,
                    ref_image=ref_img_c,
                    ref_frames=ref_fr_c,
                )
            except Exception as exc:
                critic_res = {"action": "accept", "issue": f"critic_error: {str(exc)[:180]}"}
                critic_meta = {}
            critic_record = {
                "turn1_program": turn1_spec,
                "perm_bg_frac": round(perm_frac, 4),
                "decision": critic_res,
                "meta": critic_meta,
            }
            act = str(critic_res.get("action", "accept"))
            if act in ("rerender", "revise_code"):
                new_spec = dict(turn1_spec)
                new_spec["redraw_strength"] = critic_res["redraw_strength"]
                new_spec["source_retention"] = critic_res["source_retention"]
                new_spec["perm_bg_redraw"] = critic_res.get("perm_bg_redraw", "none")
                new_spec["caption"] = critic_res["caption"]
                new_spec["src_caption"] = critic_res.get("src_caption", "")
                new_spec.pop("num_steps", None)
                planner.derive_coupled_fields(new_spec)

                retry_ready = False
                new_draft, new_denoise, new_alpha, new_lam, new_pres = (
                    draft,
                    base_denoise,
                    alpha,
                    lam_map,
                    preserve_draft,
                )
                new_code = bundle["code"]
                masks_c, names_c = planner.load_candidates(
                    src_rgb, concepts_by_case[ck], c, point_specs=bundle.get("point_specs")
                )
                if act == "revise_code":
                    rev_code = str(critic_res["code"])
                    rev_sid = critic_meta.get("session_id")
                    for rev_try in range(2):
                        try:
                            rev_perm_p = res_dir / "rev_perm_bg.npy"
                            rev_meta_p = res_dir / "rev_meta.json"
                            rev_pix, rev_sup = sandbox.run_edit_code(
                                rev_code,
                                src_rgb,
                                sam_tracks=masks_c,
                                sam_names=names_c,
                                timeout_s=sandbox.DEFAULT_SANDBOX_TIMEOUT_S,
                                perm_bg_out=rev_perm_p,
                                meta_out=rev_meta_p,
                                ref_image=ref_img_c,
                                ref_frames=ref_fr_c,
                            )
                            if rev_meta_p.is_file():
                                new_spec["pure_removal"] = bool(
                                    json.loads(rev_meta_p.read_text(encoding="utf-8")).get(
                                        "pure_removal", False
                                    )
                                )
                            active_t = np.flatnonzero(
                                (np.asarray(rev_sup) > 0).reshape(len(src_rgb), -1).any(axis=1)
                            )
                            if active_t.size == 0:
                                raise ValueError("revised code produced empty write_mask")
                            if not (
                                cur_row and ("edit_start_frame" in cur_row or "edit_end_frame" in cur_row)
                            ):
                                new_spec["start"] = int(active_t[0])
                                new_spec["end"] = int(active_t[-1])
                            rev_draft, rev_base_den, rev_id, rev_alpha = fields.build(
                                src_rgb,
                                masks_c,
                                new_spec,
                                draw_frame=lambda t, _p, prop=rev_pix, wm=rev_sup: (prop[t], wm[t]),
                                ramp_frames=c.ramp_frames,
                                boundary_blur_sigma=c.boundary_blur_sigma,
                                distance_buffer_px=c.distance_buffer_px,
                                sam_object_wrap=c.sam_object_wrap,
                                scale_adaptive_buffer=c.scale_adaptive_buffer,
                                st3d_motion_buffer=c.st3d_motion_buffer,
                                progress_space_mask=c.progress_space_mask,
                                physics_respect_vacated_mask=c.physics_respect_vacated_mask,
                                unclamp_mid_write_mask=c.unclamp_mid_write_mask,
                                names=names_c,
                            )
                            planner.validate_compiled_draft_sanity(
                                src_rgb,
                                rev_pix,
                                rev_draft,
                                rev_alpha,
                                int(new_spec["start"]),
                                int(new_spec["end"]),
                            )
                            rev_perm = (
                                np.load(rev_perm_p, allow_pickle=False).astype(bool)
                                if rev_perm_p.is_file()
                                else None
                            )
                            rev_perm_p.unlink(missing_ok=True)
                            rev_meta_p.unlink(missing_ok=True)
                            eff_pb = max(
                                float(c.perm_bg_target_b), float(new_spec.get("perm_bg_target_b", 0.0))
                            )
                            if eff_pb > 0.0 and rev_perm is not None:
                                rev_den, new_spec = fields.apply_perm_bg_provenance_boost(
                                    rev_base_den,
                                    rev_alpha,
                                    rev_perm,
                                    new_spec,
                                    authored=rev_sup,
                                    perm_bg_target_b=eff_pb,
                                    flow_shift=c.flow_shift,
                                )
                            else:
                                rev_den = rev_base_den
                            rev_lam = fields.build_spatiotemporal_lam(
                                masks_c,
                                new_spec,
                                rev_alpha,
                                rev_den,
                                authored=rev_sup,
                                frames=src_rgb,
                                draft=rev_draft,
                                ramp_frames=c.ramp_frames,
                                distance_buffer_px=c.distance_buffer_px,
                                sam_object_wrap=c.sam_object_wrap,
                                scale_adaptive_buffer=c.scale_adaptive_buffer,
                                st3d_motion_buffer=c.st3d_motion_buffer,
                                names=names_c,
                            )
                            locked_r = (
                                fields.union(masks_c, new_spec.get("protect", []), rev_den.shape)
                                if new_spec.get("protect")
                                else None
                            )
                            rev_pres = fields.build_preserve_draft_weight(rev_sup, new_spec, locked_r)
                            new_draft, new_denoise, new_alpha, new_lam, new_pres = (
                                rev_draft,
                                rev_den,
                                rev_alpha,
                                rev_lam,
                                rev_pres,
                            )
                            identity = rev_id
                            new_code = rev_code
                            retry_ready = True
                            break
                        except Exception as rev_exc:
                            if rev_try == 0:
                                try:
                                    rev_code, tb_meta = planner.fix_revised_code(
                                        code=rev_code,
                                        error=str(rev_exc),
                                        instruction=bundle["instruction"],
                                        names=names_c,
                                        frame_shape=src_rgb.shape,
                                        cfg=c,
                                        session_id=rev_sid,
                                    )
                                    rev_sid = tb_meta.get("session_id") or rev_sid
                                    continue
                                except Exception as fix_exc:
                                    critic_record["revision_fallback"] = str(fix_exc)[:240]
                                    retry_ready = False
                                    break
                            critic_record["revision_fallback"] = str(rev_exc)[:240]
                            retry_ready = False
                else:
                    # Rebuild base_denoise & draft from raw authored_pixels when sigma_start changes so
                    # sigma-threshold branches in fields.build stay exact without losing Turn-1 masked pixels.
                    cur_base_den = base_denoise
                    cur_alpha = alpha
                    cur_draft = draft
                    raw_pix_src = authored_pix if authored_pix is not None else draft
                    if (
                        authored_sup is not None
                        and abs(float(new_spec["sigma_start"]) - float(turn1_spec["sigma_start"])) > 1e-4
                    ):
                        cur_draft, cur_base_den, identity, cur_alpha = fields.build(
                            src_rgb,
                            masks_c,
                            new_spec,
                            draw_frame=lambda t, _p, prop=raw_pix_src, wm=authored_sup: (prop[t], wm[t]),
                            ramp_frames=c.ramp_frames,
                            boundary_blur_sigma=c.boundary_blur_sigma,
                            distance_buffer_px=c.distance_buffer_px,
                            sam_object_wrap=c.sam_object_wrap,
                            scale_adaptive_buffer=c.scale_adaptive_buffer,
                            st3d_motion_buffer=c.st3d_motion_buffer,
                            progress_space_mask=c.progress_space_mask,
                            physics_respect_vacated_mask=c.physics_respect_vacated_mask,
                            unclamp_mid_write_mask=c.unclamp_mid_write_mask,
                            names=names_c,
                        )
                        new_draft = cur_draft
                        new_alpha = cur_alpha
                    eff_pb = max(float(c.perm_bg_target_b), float(new_spec.get("perm_bg_target_b", 0.0)))
                    if eff_pb > 0.0 and perm_bg is not None:
                        new_denoise, new_spec = fields.apply_perm_bg_provenance_boost(
                            cur_base_den,
                            cur_alpha,
                            perm_bg,
                            new_spec,
                            authored=authored_sup,
                            perm_bg_target_b=eff_pb,
                            flow_shift=c.flow_shift,
                        )
                    else:
                        new_denoise = cur_base_den
                    den_changed = not np.allclose(new_denoise, denoise, atol=1e-4)
                    if abs(float(new_spec["lam"]) - float(turn1_spec["lam"])) > 1e-4 or den_changed:
                        new_lam = fields.build_spatiotemporal_lam(
                            masks_c,
                            new_spec,
                            cur_alpha,
                            new_denoise,
                            authored=authored_sup,
                            frames=src_rgb,
                            draft=cur_draft,
                            ramp_frames=c.ramp_frames,
                            distance_buffer_px=c.distance_buffer_px,
                            sam_object_wrap=c.sam_object_wrap,
                            scale_adaptive_buffer=c.scale_adaptive_buffer,
                            st3d_motion_buffer=c.st3d_motion_buffer,
                            names=names_c,
                        )
                    if authored_sup is not None:
                        locked_r = (
                            fields.union(masks_c, new_spec.get("protect", []), new_denoise.shape)
                            if new_spec.get("protect")
                            else None
                        )
                        new_pres = fields.build_preserve_draft_weight(authored_sup, new_spec, locked_r)
                    retry_ready = True

                if retry_ready:
                    eff_spec2 = _effective_render_spec(new_spec, c)
                    raw_h3, svae, r_meta2 = renderer.render_h3_clip(
                        case_id=f"{ck}_t2",
                        src_rgb=src_rgb,
                        draft_rgb=new_draft,
                        denoise_mask=new_denoise,
                        identity_mask=identity,
                        lam_map=new_lam,
                        alpha_mask=new_alpha,
                        preserve_draft_3d=new_pres,
                        spec=eff_spec2,
                        work_dir=w_dir,
                        cache_dir=vae_cache,
                        port_q=port_q,
                        cfg=row_cfg,
                        prompt_context=context,
                    )
                    comp = renderer.composite_with_vae_poisson(
                        src_rgb, new_draft, raw_h3, svae, new_alpha, preserve_draft_3d=new_pres
                    )
                    draft, denoise, alpha, preserve_draft = new_draft, new_denoise, new_alpha, new_pres
                    bundle["spec"] = new_spec
                    bundle["code"] = new_code
                    r_meta = {"turn1": r_meta, "turn2": r_meta2, **r_meta2}
                    critic_record["applied"] = True
                    critic_record["turn2_program"] = dict(new_spec)
                    noise_rgb2 = np.repeat(np.rint(denoise * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
                    save_mp4_rgb(noise_rgb2, res_dir / "noise_strength.mp4", out_fps, "0")
                    mask_rgb2 = np.repeat(((alpha > 0).astype(np.uint8) * 255)[..., None], 3, axis=-1)
                    save_mp4_rgb(mask_rgb2, res_dir / "write_mask.mp4", out_fps)
                    if act == "revise_code":
                        (res_dir / "edit_video.py").write_text(new_code, encoding="utf-8")
                        save_mp4_rgb(draft, res_dir / "draft.mp4", out_fps)
                        if isinstance(bundle.get("receipt"), dict):
                            bundle["receipt"]["code_sha256"] = hashlib.sha256(new_code.encode()).hexdigest()
                            bundle["receipt"]["draft_rgb_sha256"] = planner.rgb_hash(draft)
            write_json(res_dir / "post_render_critic.json", critic_record)

        with ThreadPoolExecutor(max_workers=3 if c.save_lossless_mkv else 2) as save_pool:
            save_futs = [
                save_pool.submit(save_mp4_rgb, raw_h3, res_dir / "raw_sampler.mp4", out_fps),
                save_pool.submit(save_mp4_rgb, comp, res_dir / "video_cap_final.mp4", out_fps),
            ]
            if c.save_lossless_mkv:
                save_futs.append(
                    save_pool.submit(save_lossless_rgb, comp, res_dir / "video_cap_final_rgb.mkv", out_fps)
                )
            for fut in save_futs:
                fut.result()
        return {
            "case": ck,
            "bundle": bundle,
            "raw": raw_h3,
            "final": comp,
            "draft": draft,
            "alpha": alpha,
            "render_meta": r_meta,
            "out_fps": out_fps,
            "post_render_critic": critic_record,
        }

    render_pool = ThreadPoolExecutor(max_workers=max(2, len(eff_ports) * 2))
    render_futs: dict[Future, str] = {}
    for fut in as_completed(author_futs):
        ck = author_futs[fut]["case"]
        try:
            bundle = fut.result()
            render_futs[render_pool.submit(_render_one, bundle)] = ck
        except Exception as exc:
            failures[ck] = f"author: {exc}"
    author_pool.shutdown(wait=True)

    for fut in as_completed(render_futs):
        ck = render_futs[fut]
        try:
            rendered[ck] = fut.result()
        except Exception as exc:
            failures[ck] = f"render: {exc}"
    render_pool.shutdown(wait=True)
    timings["layer3_render_s"] = round(time.monotonic() - t3, 2)

    # Layer 4: Deferred warm multi-worker SAM 3 ownership writeback + lossless verification
    t4 = time.monotonic()
    need_own = [
        item
        for item in rendered.values()
        if c.ownership_writeback and ownership.protected_ids(item["bundle"]["spec"])
    ]
    if need_own:
        with new_sam_pool(len(need_own)) as sam_pool:

            def _own_one(item: dict[str, Any]) -> None:
                ck = item["case"]
                res_dir = results_root / ck
                spec = item["bundle"]["spec"]
                names = item["bundle"]["names"]
                keys = ownership.protected_ids(spec)
                concepts = list(dict.fromkeys(names[k] for k in keys))
                archive_path = res_dir / "sampled-tracks.npz"
                sam_pool.track_ownership(item["raw"], concepts, archive_path)
                masks, _ = planner.load_candidates(
                    frames_by_case[ck],
                    concepts_by_case[ck],
                    c,
                    point_specs=item["bundle"].get("point_specs"),
                )
                fixed, own_rec = ownership.reconcile(
                    item["final"],
                    item["draft"],
                    item["alpha"] > 0,
                    masks,
                    names,
                    spec,
                    archive_path,
                    res_dir,
                )
                item["final"] = fixed
                item["ownership"] = own_rec
                out_fps = float(item.get("out_fps") or c.fps)
                save_mp4_rgb(fixed, res_dir / "video_cap_final.mp4", fps=out_fps)
                if c.save_lossless_mkv:
                    save_lossless_rgb(fixed, res_dir / "video_cap_final_rgb.mkv", fps=out_fps)

            with ThreadPoolExecutor(max_workers=max(1, sam_pool.num_workers)) as own_pool:
                for fut in [own_pool.submit(_own_one, it) for it in need_own]:
                    fut.result()

    # Lossless pixel-level permission verification & summary export
    for ck, item in rendered.items():
        res_dir = results_root / ck
        spec = item["bundle"]["spec"]
        masks, names = planner.load_candidates(
            frames_by_case[ck], concepts_by_case[ck], c, point_specs=item["bundle"].get("point_specs")
        )
        head_pool = spec["reference"] or list(names.keys())
        head_keys = [k for k in head_pool if any(w in names[k].split() for w in ("head", "hair", "face"))]
        head_mask = fields.union(masks, head_keys, item["alpha"].shape) if head_keys else None
        ver = fields.verify_write_permission(
            frames_by_case[ck],
            item["final"],
            item["alpha"],
            start=int(spec["start"]),
            end=int(spec["end"]),
            head_mask=head_mask,
        )
        summary = {
            "case": ck,
            "instruction": item["bundle"]["instruction"],
            "program": spec,
            "receipt": item["bundle"]["receipt"],
            "render": item["render_meta"],
            "generator": "vcap",
            "h3_prompt_mode": mode,
            "h3_pe_revision": h3_pe.REV,
            "h3_stage1_pe": rows_by_case[ck].get("h3_stage1_pe"),
            "ownership": item.get("ownership", {"source_tracks": [], "frames_with_conflict": 0}),
            "verification": ver,
            **(
                {"post_render_critic": item["post_render_critic"]}
                if item.get("post_render_critic") is not None
                else {}
            ),
        }
        write_json(res_dir / "summary.json", summary)
    timings["layer4_ownership_verify_s"] = round(time.monotonic() - t4, 2)
    timings["total_s"] = round(time.monotonic() - t0, 2)

    return len(rendered), failures, timings


def main() -> None:
    ap = argparse.ArgumentParser(description="Code as Causality unified SDEdit/FlowEdit multi-GPU runner")
    ap.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    ap.add_argument("--manifest", type=Path, required=True, help="Input JSONL manifest")
    ap.add_argument("--run-label", required=True, help="Output run name under work/runs/")
    ap.add_argument("--ports", type=int, nargs="+", default=None, help="ComfyUI worker ports")
    ap.add_argument(
        "--gpus",
        type=lambda s: int(s) if s.isdigit() else s,
        nargs="+",
        default=None,
        help="CUDA GPU IDs or UUIDs",
    )
    ap.add_argument("--h3-prompt-mode", choices=h3_pe.MODES, default=h3_pe.default_mode())
    ap.add_argument("--seed", type=int, default=None, help="Override sampler seed from config.yaml")
    ap.add_argument(
        "--preauthor-only",
        action="store_true",
        help="Run Layers 1-2 (SAM 3 + Codex authoring) and save compiled_fields.npz without Layer 3 diffusion rendering.",
    )
    ap.add_argument(
        "--discard-render-cache",
        action="store_true",
        help="Discard new render arrays after successful edits",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg = replace(cfg, seed=int(args.seed))
    rep = run_pipeline(
        manifest_path=args.manifest,
        run_label=args.run_label,
        cfg=cfg,
        ports=args.ports,
        gpus=args.gpus,
        preauthor_only=bool(args.preauthor_only),
        discard_render_cache=args.discard_render_cache,
        h3_prompt_mode=args.h3_prompt_mode,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep.get("failed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
