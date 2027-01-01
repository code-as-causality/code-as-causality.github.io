"""Run MiniMax H3 and pair its outputs with Code as Causality.

Ref2VA edits source clips. FL2VA generates clips from a prompt and an optional
first frame. Code as Causality uses the actual scored FL2VA video for each editing task.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from benchmarks import REPO_ROOT
from benchmarks.common.media import probe_video
from vcap import h3_pe
from vcap.config import Config, load_config
from vcap.renderer import _stage_file, _upload_png, submit_and_decode
from vcap.sam3 import unload_comfy_models
from vcap.video_io import (
    align_h3_frame_count,
    decode_video_rgb,
    load_source_rgb,
    pad_frames_to_h3,
    rgb_hash,
    save_mp4_rgb,
    sha256_file,
    write_json,
)

REF2VA_UNET_DEFAULT = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
FL2VA_UNET_DEFAULT = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
DEFAULT_H3_STEPS = 20
DEFAULT_H3_SAMPLER = "euler"
DEFAULT_H3_SCHEDULER = "simple"
DEFAULT_H3_DENOISE = 1.0


def build_raw_ref2va_prompt(
    instruction: str,
    *,
    has_ref_image: bool = False,
    has_ref_video: bool = False,
) -> str:
    """Format a zero-PE canonical MiniMax-H3 Ref2VA editing prompt with exact 1-based modality tags."""
    clean = instruction.strip()
    if re.match(r"^Edit\s+<Video\s+1>", clean, flags=re.IGNORECASE):
        return clean
    refs = []
    if has_ref_image and "<Picture 1>" not in clean:
        refs.append("<Picture 1> as the reference image")
    if has_ref_video and "<Video 2>" not in clean:
        refs.append("<Video 2> as the reference video")
    suffix = " using " + " and ".join(refs) if refs else ""
    return f"Edit <Video 1>{suffix}. {clean}"


def generation_prompt(row, cond, cfg, mode, frames):
    return h3_pe.enhance(
        mode,
        str(row.get("gen_prompt") or row["instruction"]).strip(),
        cfg=cfg,
        frames=frames,
        width=int(row["width"]),
        height=int(row["height"]),
        media={"<Picture 1>": cond} if cond is not None else {},
    )


def _aux_video(ref_video_path, n, fps):
    from benchmarks.common.media import aligned_resolution

    aux = probe_video(ref_video_path)
    aw, ah = aligned_resolution(aux.width, aux.height)
    if aux.fps <= 0:
        raise ValueError(f"Invalid reference frame rate: {ref_video_path}")
    ref = load_source_rgb(ref_video_path, 0, None, aw, ah)
    count = min(n, max(1, round(len(ref) * fps / aux.fps)))
    indices = np.rint(np.arange(count) * aux.fps / fps).astype(int)
    return ref[np.minimum(indices, len(ref) - 1)]


def render_ref2va_window(
    *,
    case_id: str,
    src_rgb: np.ndarray,
    prompt: str,
    prompt_mode: str = "enhanced",
    offset: int = 0,
    work_dir: Path,
    port: int,
    seed: int,
    steps: int = DEFAULT_H3_STEPS,
    ref_image_path: Path | None = None,
    ref_video_path: Path | None = None,
    ref2va_unet: str = REF2VA_UNET_DEFAULT,
    cfg: Config | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run one ComfyUI MiniMaxH3ReferenceToVideo (`Ref2VA`) job on `src_rgb` (`<= 124` frames)."""
    c = cfg or load_config()
    base = f"http://127.0.0.1:{port}"
    work_dir.mkdir(parents=True, exist_ok=True)
    padded_src, orig_n = pad_frames_to_h3(src_rgb)
    n, h, w = int(padded_src.shape[0]), int(padded_src.shape[1]), int(padded_src.shape[2])

    media = {"<Video 1>": src_rgb}
    if ref_image_path is not None:
        bgr = cv2.imread(str(ref_image_path))
        if bgr is None:
            raise ValueError(f"Unreadable reference image: {ref_image_path}")
        media["<Picture 1>"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if ref_video_path is not None:
        aux_rgb = _aux_video(ref_video_path, n, c.fps)
        media["<Video 2>"] = aux_rgb
    if offset:
        prompt += f" This window starts at original frame {offset + 1} (1-based). Use local cut times."
    prompt, pe = h3_pe.enhance(prompt_mode, prompt, cfg=c, frames=orig_n, width=w, height=h, media=media)
    src_mp4 = work_dir / f"{case_id}_ref2va_src.mp4"
    save_mp4_rgb(padded_src, src_mp4, fps=c.fps, crf="10", preset="ultrafast")

    tag = uuid.uuid4().hex[:8]
    src_name = f"h3_ref_{case_id}_{tag}.mp4"
    staged: list[Path] = []
    if p := _stage_file(src_mp4, src_name, base, c.comfy_input):
        staged.append(p)

    ref_inputs: dict[str, Any] = {
        "clip": ["103", 0],
        "vae": ["101", 0],
        "prompt": prompt,
        "width": w,
        "height": h,
        "length": n,
        "ref_image_size": "match",
        "ref_videos.ref_video_0": ["105", 0],
    }

    graph: dict[str, Any] = {
        "101": {"class_type": "VAELoader", "inputs": {"vae_name": c.video_vae}},
        "102": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": ref2va_unet, "weight_dtype": "default"},
        },
        "103": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": c.text_encoder, "type": "minimax", "device": "default"},
        },
        "104": {"class_type": "LoadVideo", "inputs": {"file": src_name}},
        "105": {"class_type": "GetVideoComponents", "inputs": {"video": ["104", 0]}},
        "106": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": ref_inputs},
        "107": {"class_type": "BasicGuider", "inputs": {"model": ["102", 0], "conditioning": ["106", 0]}},
        "108": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "109": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": DEFAULT_H3_SAMPLER}},
        "110": {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["102", 0],
                "scheduler": DEFAULT_H3_SCHEDULER,
                "steps": int(steps),
                "denoise": DEFAULT_H3_DENOISE,
            },
        },
        "111": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["108", 0],
                "guider": ["107", 0],
                "sampler": ["109", 0],
                "sigmas": ["110", 0],
                "latent_image": ["106", 1],
            },
        },
        "112": {"class_type": "VAEDecode", "inputs": {"samples": ["111", 0], "vae": ["101", 0]}},
        "113": {"class_type": "CreateVideo", "inputs": {"images": ["112", 0], "fps": float(c.fps)}},
        "114": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["113", 0],
                "filename_prefix": f"h3_baseline/{case_id}_{tag}",
                "format": "auto",
                "format.codec": "auto",
            },
        },
    }

    if ref_image_path is not None:
        png_tmp = work_dir / f"{case_id}_aux_pic1.png"
        if not cv2.imwrite(str(png_tmp), bgr):
            raise OSError(f"Cannot write reference image: {png_tmp}")
        up_img = _upload_png(png_tmp, base, subfolder="h3_ref")
        graph["120"] = {"class_type": "LoadImage", "inputs": {"image": up_img}}
        ref_inputs["ref_images.ref_image_0"] = ["120", 0]

    if ref_video_path is not None:
        padded_aux, _ = pad_frames_to_h3(aux_rgb)
        aux_mp4 = work_dir / f"{case_id}_aux_vid2.mp4"
        save_mp4_rgb(padded_aux, aux_mp4, fps=c.fps, crf="12", preset="ultrafast")
        aux_name = f"h3_auxv_{case_id}_{tag}.mp4"
        if p2 := _stage_file(aux_mp4, aux_name, base, c.comfy_input):
            staged.append(p2)
        graph["121"] = {"class_type": "LoadVideo", "inputs": {"file": aux_name}}
        graph["122"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["121", 0]}}
        ref_inputs["ref_videos.ref_video_1"] = ["122", 0]

    try:
        decoded, meta = submit_and_decode(graph, "114", f"{case_id}_{tag}", work_dir, base, expected_n=n)
        meta.update(
            mode="ref2va",
            prompt_enhancement=pe,
            unet=ref2va_unet,
            steps=int(steps),
            denoise=DEFAULT_H3_DENOISE,
            sampler=DEFAULT_H3_SAMPLER,
            scheduler=DEFAULT_H3_SCHEDULER,
            seed=int(seed),
            gpu_port=port,
        )
        return decoded[:orig_n], meta
    finally:
        for p in staged:
            p.unlink(missing_ok=True)


def render_ref2va_clip(
    *,
    case_id: str,
    src_rgb: np.ndarray,
    prompt: str,
    prompt_mode: str = "enhanced",
    work_dir: Path,
    port: int,
    seed: int,
    steps: int = DEFAULT_H3_STEPS,
    ref_image_path: Path | None = None,
    ref_video_path: Path | None = None,
    ref2va_unet: str = REF2VA_UNET_DEFAULT,
    cfg: Config | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render full-length Ref2VA edit, using matched 124-frame (17-frame context) windows when T > 124."""
    total = int(len(src_rgb))
    if total <= 0:
        raise ValueError(f"Empty source frames for {case_id}")
    window, context = 124, 17
    if total <= window:
        return render_ref2va_window(
            case_id=case_id,
            src_rgb=src_rgb,
            prompt=prompt,
            prompt_mode=prompt_mode,
            work_dir=work_dir,
            port=port,
            seed=seed,
            steps=steps,
            ref_image_path=ref_image_path,
            ref_video_path=ref_video_path,
            ref2va_unet=ref2va_unet,
            cfg=cfg,
        )

    out_clip = np.empty_like(src_rgb)
    records: list[dict[str, Any]] = []
    for start in range(0, total, window - 2 * context):
        stop = min(start + window, total)
        job_id = f"{case_id}_frames_{start}_{stop}"
        seg, meta = render_ref2va_window(
            case_id=job_id,
            src_rgb=src_rgb[start:stop],
            offset=start if prompt_mode != "raw" else 0,
            prompt=prompt,
            prompt_mode=prompt_mode,
            work_dir=work_dir,
            port=port,
            seed=seed,
            steps=steps,
            ref_image_path=ref_image_path,
            ref_video_path=ref_video_path,
            ref2va_unet=ref2va_unet,
            cfg=cfg,
        )
        first = start + context if start else 0
        last = stop - context if stop < total else total
        retained = slice(first - start, last - start)
        out_clip[first:last] = seg[retained]
        records.append(dict(meta, start=start, stop=stop, kept_start=first, kept_stop=last))
        if stop == total:
            break
    return out_clip, {"mode": "ref2va", "num_frames": total, "windows": records}


def _extract_cond_frame_rgb(
    row: dict[str, Any],
    width: int,
    height: int,
) -> np.ndarray:
    """Resolve the conditioning keyframe RGB [H, W, 3] for an I2V task (strictly zero GT access)."""
    cond_img = row.get("cond_image_path")
    if cond_img:
        if not Path(cond_img).is_file():
            raise FileNotFoundError(cond_img)
        if row.get("cond_resize") == "pillow":
            from PIL import Image

            with Image.open(cond_img) as image:
                return np.asarray(image.convert("RGB").resize((width, height)))
        bgr = cv2.imread(str(cond_img))
        if bgr is None:
            raise RuntimeError(f"Failed to read conditioning image: {cond_img}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if (rgb.shape[1], rgb.shape[0]) != (width, height):
            interp = (
                cv2.INTER_LANCZOS4 if (width > rgb.shape[1] or height > rgb.shape[0]) else cv2.INTER_AREA
            )
            rgb = cv2.resize(rgb, (width, height), interpolation=interp)
        return rgb

    vpath = Path(row["video_path"])
    if not vpath.is_absolute():
        vpath = (REPO_ROOT / vpath).resolve()
    use_last = bool(row.get("cond_use_last_frame", False))
    all_fr = load_source_rgb(
        vpath,
        int(row.get("start_offset", 0)),
        None if use_last else 1,
        width,
        height,
        uniform_center_crop=bool(row.get("uniform_center_crop", False)),
    )
    return all_fr[-1] if use_last else all_fr[0]


def i2v_rollout_cache_path(
    *,
    cond_frame_rgb: np.ndarray,
    prompt: str,
    width: int,
    height: int,
    target_frames: int,
    seed: int,
    steps: int = DEFAULT_H3_STEPS,
    fl2va_unet: str = FL2VA_UNET_DEFAULT,
    cache_root: Path | None = None,
) -> Path:
    root = cache_root or (REPO_ROOT / "work/h3_i2v_cache")
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps(
            {
                "frame_sha256": rgb_hash(cond_frame_rgb[None, ...]),
                "prompt": prompt.strip(),
                "width": int(width),
                "height": int(height),
                "target_frames": int(target_frames),
                "seed": int(seed),
                "steps": int(steps),
                "unet": fl2va_unet,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:24]
    return root / f"fl2va_i2v_{digest}.mp4"


def t2v_rollout_cache_path(
    *,
    prompt: str,
    width: int,
    height: int,
    target_frames: int,
    seed: int,
    steps: int = DEFAULT_H3_STEPS,
    fl2va_unet: str = FL2VA_UNET_DEFAULT,
) -> Path:
    root = REPO_ROOT / "work/h3_i2v_cache"
    root.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    h.update(b"fl2va_t2v")
    h.update(prompt.strip().encode("utf-8"))
    h.update(f"|{width}x{height}|{target_frames}|{seed}|{steps}|{fl2va_unet}".encode("utf-8"))
    return root / f"fl2va_t2v_{h.hexdigest()[:16]}.mp4"


def render_fl2va(
    *,
    case_id: str,
    cond_frame_rgb: np.ndarray | None,
    prompt: str,
    width: int,
    height: int,
    target_frames: int,
    work_dir: Path,
    port: int,
    seed: int,
    steps: int = DEFAULT_H3_STEPS,
    fl2va_unet: str | None = None,
    force: bool = False,
    cfg: Config | None = None,
) -> tuple[np.ndarray, dict[str, Any], Path]:
    """Render from text alone or condition the same FL2VA graph on an image."""
    c = cfg or load_config()
    unet_name = fl2va_unet or c.unet
    task = "i2v" if cond_frame_rgb is not None else "t2v"
    cache_options = dict(
        prompt=prompt,
        width=width,
        height=height,
        target_frames=target_frames,
        seed=seed,
        steps=steps,
        fl2va_unet=unet_name,
    )
    if cond_frame_rgb is None:
        cache_mp4 = t2v_rollout_cache_path(**cache_options)
    else:
        cache_mp4 = i2v_rollout_cache_path(cond_frame_rgb=cond_frame_rgb, **cache_options)
    if not force and cache_mp4.is_file() and cache_mp4.stat().st_size > 0:
        cached_rgb = decode_video_rgb(cache_mp4, expected_n=target_frames)
        return (
            cached_rgb,
            {
                "mode": f"fl2va_{task}",
                "unet": unet_name,
                "steps": int(steps),
                "seed": int(seed),
                "target_frames": int(target_frames),
                "reused_cache": True,
                "cache_mp4": str(cache_mp4),
            },
            cache_mp4,
        )

    base = f"http://127.0.0.1:{port}"
    work_dir.mkdir(parents=True, exist_ok=True)
    model_len = align_h3_frame_count(max(5, int(target_frames)))

    tag = uuid.uuid4().hex[:8]

    graph: dict[str, Any] = {
        "101": {"class_type": "VAELoader", "inputs": {"vae_name": c.video_vae}},
        "102": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "103": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": c.text_encoder, "type": "minimax", "device": "default"},
        },
        "106": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["103", 0],
                "vae": ["101", 0],
                "prompt": prompt.strip(),
                "width": int(width),
                "height": int(height),
                "length": int(model_len),
            },
        },
        "107": {"class_type": "BasicGuider", "inputs": {"model": ["102", 0], "conditioning": ["106", 0]}},
        "108": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "109": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": DEFAULT_H3_SAMPLER}},
        "110": {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["102", 0],
                "scheduler": DEFAULT_H3_SCHEDULER,
                "steps": int(steps),
                "denoise": DEFAULT_H3_DENOISE,
            },
        },
        "111": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["108", 0],
                "guider": ["107", 0],
                "sampler": ["109", 0],
                "sigmas": ["110", 0],
                "latent_image": ["106", 1],
            },
        },
        "112": {"class_type": "VAEDecode", "inputs": {"samples": ["111", 0], "vae": ["101", 0]}},
        "113": {"class_type": "CreateVideo", "inputs": {"images": ["112", 0], "fps": float(c.fps)}},
        "114": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["113", 0],
                "filename_prefix": f"h3_{task}/{case_id}_{tag}",
                "format": "auto",
                "format.codec": "auto",
            },
        },
    }

    if cond_frame_rgb is not None:
        frame = work_dir / f"{case_id}_i2v_frame0.png"
        if not cv2.imwrite(str(frame), cv2.cvtColor(cond_frame_rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save {frame}")
        image = _upload_png(frame, base, subfolder="h3_i2v")
        graph["104"] = {"class_type": "LoadImage", "inputs": {"image": image}}
        graph["106"]["inputs"]["first_frame"] = ["104", 0]

    decoded, meta = submit_and_decode(
        graph, "114", f"{case_id}_{task}_{tag}", work_dir, base, expected_n=model_len
    )
    trimmed = decoded[: int(target_frames)]
    tmp_cache = cache_mp4.with_name(f".tmp_{os.getpid()}_{tag}_{cache_mp4.name}")
    save_mp4_rgb(trimmed, tmp_cache, fps=c.fps)
    tmp_cache.replace(cache_mp4)
    meta.update(
        mode=f"fl2va_{task}",
        unet=unet_name,
        steps=int(steps),
        denoise=DEFAULT_H3_DENOISE,
        sampler=DEFAULT_H3_SAMPLER,
        scheduler=DEFAULT_H3_SCHEDULER,
        seed=int(seed),
        target_frames=int(target_frames),
        model_frames=int(model_len),
        gpu_port=port,
        reused_cache=False,
        cache_mp4=str(cache_mp4),
    )
    return trimmed, meta, cache_mp4


def resolve_row_h3_mode(row: dict[str, Any]) -> str:
    task = row.get("task_mode", "v2v").lower()
    return {"v2v": "ref2va", "i2v": "fl2va_i2v", "t2v": "fl2va_t2v"}[task]


def run_minimax_h3_manifest(
    *,
    rows: list[dict[str, Any]],
    run_label: str,
    ports: list[int],
    h3_prompt_mode: str = "enhanced",
    seed: int = 7591,
    steps: int = DEFAULT_H3_STEPS,
    ref2va_unet: str = REF2VA_UNET_DEFAULT,
    fl2va_unet: str | None = None,
    force: bool = False,
    cfg: Config | None = None,
) -> dict[str, Path]:
    """Execute local open-source MiniMax-H3 baseline across `ports` and return `{case: mp4_path}`."""
    if not rows:
        raise ValueError("Empty manifest rows for MiniMax-H3 baseline.")
    if not ports:
        raise ValueError("At least one ComfyUI worker port is required for --generator minimax_h3.")

    c = cfg or load_config()
    uses_ref2va = any(resolve_row_h3_mode(r) == "ref2va" for r in rows)
    keep_warm = os.environ.get("VCAP_KEEP_H3_WARM", "0").strip() == "1"
    if uses_ref2va and not keep_warm:
        unload_comfy_models(ports)
    run_root = REPO_ROOT / "work/runs" / run_label
    results_root = run_root / "results"
    work_root = run_root / "work"
    results_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    task_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for row in rows:
        task_q.put(row)
    for _ in ports:
        task_q.put(None)

    outputs: dict[str, Path] = {}
    failures: dict[str, str] = {}
    lock = threading.Lock()
    t0 = time.monotonic()

    def _worker(port: int) -> None:
        while True:
            row = task_q.get()
            if row is None:
                task_q.task_done()
                return
            cid = str(row["case"])
            res_dir = results_root / cid
            w_dir = work_root / cid
            res_dir.mkdir(parents=True, exist_ok=True)
            w_dir.mkdir(parents=True, exist_ok=True)
            final_mp4 = res_dir / "minimax_h3_final.mp4"
            compat_mp4 = res_dir / "video_cap_final.mp4"

            try:
                if (
                    not force
                    and h3_pe.matches(res_dir, h3_prompt_mode, "minimax_h3")
                    and final_mp4.is_file()
                    and final_mp4.stat().st_size > 0
                ):
                    if not compat_mp4.exists():
                        shutil.copy2(final_mp4, compat_mp4)
                    with lock:
                        outputs[cid] = final_mp4
                    print(f"[minimax_h3 p={port}] {cid} CACHED -> {final_mp4}", flush=True)
                    continue

                mode = resolve_row_h3_mode(row)
                width, height = int(row["width"]), int(row["height"])
                row_seed = int(row.get("seed", seed))

                if mode in ("fl2va_i2v", "fl2va_t2v"):
                    is_image = mode == "fl2va_i2v"
                    target_frames = int(row.get("target_frames") or (120 if is_image else 96))
                    out_fps = float(c.fps)
                    cond_rgb = _extract_cond_frame_rgb(row, width, height) if is_image else None
                    gen_prompt, pe = generation_prompt(row, cond_rgb, c, h3_prompt_mode, target_frames)
                    (res_dir / "prompt.txt").write_text(gen_prompt + "\n", encoding="utf-8")
                    out_rgb, meta, _ = render_fl2va(
                        case_id=cid,
                        cond_frame_rgb=cond_rgb,
                        prompt=gen_prompt,
                        width=width,
                        height=height,
                        target_frames=target_frames,
                        work_dir=w_dir,
                        port=port,
                        seed=row_seed,
                        steps=steps,
                        fl2va_unet=fl2va_unet or c.unet,
                        force=force,
                        cfg=c,
                    )
                else:
                    src_rgb = load_source_rgb(
                        row["video_path"],
                        int(row.get("start_offset", 0)),
                        row.get("num_frames"),
                        width,
                        height,
                        uniform_center_crop=bool(row.get("uniform_center_crop", False)),
                    )
                    out_fps = float(row.get("src_fps") or c.fps)
                    src_copy = res_dir / "source.mp4"
                    if not src_copy.is_file() or force:
                        save_mp4_rgb(src_rgb, src_copy, fps=out_fps)

                    ref_img = Path(row["ref_image_path"]) if row.get("ref_image_path") else None
                    ref_vid = Path(row["ref_video_path"]) if row.get("ref_video_path") else None
                    if ref_img is not None and not ref_img.is_file():
                        raise FileNotFoundError(ref_img)
                    if ref_vid is not None and not ref_vid.is_file():
                        raise FileNotFoundError(ref_vid)

                    prompt = build_raw_ref2va_prompt(
                        instruction=str(row["instruction"]),
                        has_ref_image=ref_img is not None,
                        has_ref_video=ref_vid is not None,
                    )
                    # PhyCoVE scores the returned H3 clip. Keep all generated frames
                    # on its model grid. Only the conditioning tensor is padded.
                    if row.get("h3_keep_model_length"):
                        src_rgb, _ = pad_frames_to_h3(src_rgb)
                    out_rgb, meta = render_ref2va_clip(
                        case_id=cid,
                        src_rgb=src_rgb,
                        prompt=prompt,
                        prompt_mode=h3_prompt_mode,
                        work_dir=w_dir,
                        port=port,
                        seed=row_seed,
                        steps=steps,
                        ref_image_path=ref_img,
                        ref_video_path=ref_vid,
                        ref2va_unet=ref2va_unet,
                        cfg=c,
                    )

                    records = [m["prompt_enhancement"] for m in meta.get("windows", [meta])]
                    pe = records[0] if len(records) == 1 else {"windows": records}
                    (res_dir / "prompt.txt").write_text(
                        "\n\n".join(r.get("prompt", prompt) for r in records) + "\n", encoding="utf-8"
                    )

                if out_rgb.shape[1:3] != (height, width):
                    raise ValueError(f"{cid}: unexpected H3 canvas {out_rgb.shape[1:3]}")
                save_mp4_rgb(out_rgb, final_mp4, fps=out_fps)
                shutil.copy2(final_mp4, compat_mp4)
                summary = {
                    "case": cid,
                    "generator": "minimax_h3",
                    "h3_mode": mode,
                    "h3_prompt_mode": h3_prompt_mode,
                    "h3_pe_revision": h3_pe.REV,
                    "prompt_enhancement": pe,
                    "sha256": sha256_file(final_mp4),
                    "instruction": row["instruction"],
                    "num_frames": int(len(out_rgb)),
                    "fps": out_fps,
                    "width": width,
                    "height": height,
                    "seed": row_seed,
                    "render": meta,
                }
                write_json(res_dir / "summary.json", summary)
                with lock:
                    outputs[cid] = final_mp4
                print(
                    f"[minimax_h3 ({mode}) p={port}] {cid} OK ({len(out_rgb)}f {width}x{height}, "
                    f"{meta.get('seconds', 0):.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                with lock:
                    failures[cid] = str(exc)
                print(f"[minimax_h3 p={port}] FAIL {cid}: {exc}", flush=True)
            finally:
                task_q.task_done()

    threads = [threading.Thread(target=_worker, args=(p,), daemon=True) for p in ports]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    report = {
        "generator": "minimax_h3",
        "run_label": run_label,
        "h3_mode": "auto",
        "h3_prompt_mode": h3_prompt_mode,
        "seed": seed,
        "steps": steps,
        "completed": len(outputs),
        "failed": failures,
        "total_s": round(time.monotonic() - t0, 2),
    }
    write_json(run_root / "run_report.json", report)
    if uses_ref2va and not keep_warm:
        unload_comfy_models(ports)
    if failures:
        raise RuntimeError(f"MiniMax-H3 baseline had {len(failures)} failed case(s): {failures}")
    return outputs


def read_paired_pe(movie, mode):
    if not h3_pe.matches(movie.parent, mode, "minimax_h3"):
        raise ValueError(f"H3 prompt mode or revision mismatch: {movie}")
    info = json.loads((movie.parent / "summary.json").read_text())
    if info.get("sha256") != sha256_file(movie):
        raise ValueError(f"H3 video hash mismatch: {movie}")
    return info


def prepare_i2v_rollouts_for_vcap(
    *,
    rows: list[dict[str, Any]],
    run_label: str,
    ports: list[int],
    h3_prompt_mode: str = "enhanced",
    baseline_dir: Path | None = None,
    seed: int = 7591,
    steps: int = DEFAULT_H3_STEPS,
    force: bool = False,
    cfg: Config | None = None,
) -> list[dict[str, Any]]:
    """Ensure every `task_mode` in `('i2v', 't2v')` row has its MiniMax-H3 FL2VA rollout before Code as Causality edits it."""
    gen_indices = [
        idx for idx, r in enumerate(rows) if str(r.get("task_mode", "v2v")).lower() in ("i2v", "t2v")
    ]
    if not gen_indices:
        return rows
    if not ports:
        raise ValueError(
            "ComfyUI worker port(s) required to generate MiniMax-H3 FL2VA rollouts for I2V/T2V tasks."
        )

    c = cfg or load_config()
    updated = [dict(r) for r in rows]
    work_root = REPO_ROOT / "work/runs" / run_label / "h3_stage1_rollouts"
    work_root.mkdir(parents=True, exist_ok=True)

    port_cycle: queue.Queue[int] = queue.Queue()
    for p in ports:
        port_cycle.put(p)

    def _prep_one(idx: int) -> tuple[int, Path]:
        row = updated[idx]
        cid = str(row["case"])
        tm = str(row.get("task_mode", "i2v")).lower()
        width, height = int(row["width"]), int(row["height"])
        target_frames = int(row.get("target_frames") or (96 if tm == "t2v" else 120))
        row_seed = int(row.get("seed", seed))

        # An explicit baseline is a paired input, independent of the render cache.
        if baseline_dir is not None:
            broot = baseline_dir.resolve()
            for cand in (
                broot / f"{cid}.mp4",
                broot / cid / "minimax_h3_final.mp4",
                broot / "results" / cid / "minimax_h3_final.mp4",
            ):
                if cand.is_file() and cand.stat().st_size > 0:
                    try:
                        meta = probe_video(cand)
                    except (RuntimeError, OSError, ValueError):
                        continue
                    if (meta.width, meta.height, meta.num_frames) != (width, height, target_frames) or abs(
                        meta.fps - c.fps
                    ) >= 0.01:
                        continue
                    if cand.name == "minimax_h3_final.mp4":
                        info = read_paired_pe(cand, h3_prompt_mode)
                        row["h3_stage1_pe"] = info["prompt_enhancement"]
                    return idx, cand.resolve()
            raise ValueError(
                f"{cid}: missing or incompatible paired baseline ({target_frames} frames) in {broot}"
            )

        cond_rgb = _extract_cond_frame_rgb(row, width, height) if tm == "i2v" else None
        gen_prompt, row["h3_stage1_pe"] = generation_prompt(row, cond_rgb, c, h3_prompt_mode, target_frames)
        port = port_cycle.get()
        try:
            _, meta, cache_mp4 = render_fl2va(
                case_id=cid,
                cond_frame_rgb=cond_rgb,
                prompt=gen_prompt,
                width=width,
                height=height,
                target_frames=target_frames,
                work_dir=work_root / cid,
                port=port,
                seed=row_seed,
                steps=steps,
                fl2va_unet=c.unet,
                force=force,
                cfg=c,
            )
            tag = (
                "reused cached"
                if meta.get("reused_cache")
                else f"generated in {meta.get('seconds', 0):.1f}s"
            )
            print(f"[vcap stage-1 FL2VA {tm.upper()} p={port}] {cid} ({tag}) -> {cache_mp4}", flush=True)
            return idx, cache_mp4
        finally:
            port_cycle.put(port)

    with ThreadPoolExecutor(max_workers=max(1, len(ports))) as pool:
        for idx, rollout_mp4 in pool.map(_prep_one, gen_indices):
            row = updated[idx]
            target_frames = int(row.get("target_frames") or (96 if row.get("task_mode") == "t2v" else 120))
            row["h3_stage1_rollout_path"] = str(rollout_mp4)
            row["video_path"] = str(rollout_mp4)
            row["start_offset"] = 0
            row["num_frames"] = target_frames
            if row.get("vcap_edit_instruction"):
                row["instruction"] = str(row["vcap_edit_instruction"]).strip()

    return updated
