"""ComfyUI MiniMax-H3 unified SDEdit/FlowEdit graph builder, VAE roundtrip, and Screened-Poisson writeback."""

from __future__ import annotations

import hashlib
import os
import queue
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import requests
import torch
import torch.nn.functional as F

from .config import Config, load_config
from .video_io import (
    decode_video_rgb,
    pad_frames_to_h3,
    pad_mask_to_h3,
    save_lossless_mask_mp4,
    save_mp4_rgb,
    sha256_file,
)


def _wait_history(base: str, prompt_id: str, timeout_s: int) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = requests.get(f"{base}/history/{prompt_id}", timeout=60)
            if r.ok:
                data = r.json()
                if prompt_id in data:
                    return data[prompt_id]
        except requests.exceptions.RequestException:
            time.sleep(2.0)
            continue
        time.sleep(1.0)
    raise TimeoutError(f"ComfyUI job {prompt_id} on {base} exceeded {timeout_s}s (VCAP_COMFY_TIMEOUT_S)")


def _retry_transfer(request: Callable[[], requests.Response]) -> requests.Response:
    """Retry only repeatable file transfers. Submitting a graph is never retried here."""
    for delay in (1, 2, 4, 8, None):
        try:
            response = request()
            response.raise_for_status()
            return response
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ):
            if delay is None:
                raise
            time.sleep(delay)
    raise RuntimeError("No transfer attempts")


def _upload_file(
    base: str, path: Path, name: str, mime: str, fields: dict[str, str], timeout: int
) -> requests.Response:
    def upload() -> requests.Response:
        # Start at byte zero on each attempt, even if a previous request read to EOF.
        with path.open("rb") as fh:
            return requests.post(
                f"{base}/upload/image",
                files={"image": (name, fh, mime)},
                data={**fields, "overwrite": "true"},
                timeout=timeout,
            )

    return _retry_transfer(upload)


def _stage_file(src: Path, name: str, base: str, comfy_input: Path | None) -> Path | None:
    if comfy_input is not None:
        comfy_input.mkdir(parents=True, exist_ok=True)
        dst = comfy_input / name
        tmp = comfy_input / f".tmp_{os.getpid()}_{threading.get_ident()}_{name}"
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        return dst
    _upload_file(base, src, name, "video/mp4", {"type": "input"}, 300)
    return None


def _upload_png(img_path: Path, base: str, subfolder: str = "vcap") -> str:
    name = f"{sha256_file(img_path)[:20]}.png"
    r = _upload_file(base, img_path, name, "image/png", {"subfolder": subfolder}, 60)
    info = r.json()
    sub = info.get("subfolder", subfolder)
    return f"{sub}/{info['name']}" if sub else info["name"]


def submit_and_decode_multi(
    graph: dict[str, Any],
    out_nodes: dict[str, int | None],
    job_key: str,
    work_dir: Path,
    base: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Submit one ComfyUI graph and decode one or more SaveVideo output nodes in parallel."""
    timeout_s = int(os.getenv("VCAP_COMFY_TIMEOUT_S", "5400"))
    if timeout_s <= 0:
        raise ValueError("VCAP_COMFY_TIMEOUT_S must be a positive number of seconds")
    t0 = time.monotonic()
    resp = requests.post(f"{base}/prompt", json={"prompt": graph}, timeout=60)
    if not resp.ok:
        raise RuntimeError(f"ComfyUI rejected {job_key}: {resp.status_code} {resp.text[:500]}")
    prompt_id = resp.json()["prompt_id"]
    history = _wait_history(base, prompt_id, timeout_s)
    if not history.get("status", {}).get("completed"):
        raise RuntimeError(f"ComfyUI failed {job_key}: {history.get('status', {}).get('messages')}")

    def _fetch_one(node_id: str, expected_n: int | None) -> tuple[str, np.ndarray]:
        item = history["outputs"][node_id]["images"][0]
        dl = _retry_transfer(
            lambda: requests.get(
                f"{base}/view",
                params={k: item.get(k, "") for k in ("filename", "subfolder", "type")},
                timeout=120,
            )
        )
        raw_mp4 = work_dir / f"{job_key}_{node_id}_raw.mp4"
        raw_mp4.write_bytes(dl.content)
        return node_id, decode_video_rgb(raw_mp4, expected_n=expected_n)

    decoded: dict[str, np.ndarray] = {}
    if len(out_nodes) == 1:
        nid, exp_n = next(iter(out_nodes.items()))
        _, arr = _fetch_one(nid, exp_n)
        decoded[nid] = arr
    else:
        with ThreadPoolExecutor(max_workers=len(out_nodes)) as ex:
            for nid, arr in ex.map(lambda kv: _fetch_one(kv[0], kv[1]), out_nodes.items()):
                decoded[nid] = arr
    return decoded, {"prompt_id": prompt_id, "seconds": round(time.monotonic() - t0, 2)}


def submit_and_decode(
    graph: dict[str, Any],
    out_node: str,
    job_key: str,
    work_dir: Path,
    base: str,
    expected_n: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    decoded_map, meta = submit_and_decode_multi(graph, {out_node: expected_n}, job_key, work_dir, base)
    return decoded_map[out_node], meta


def _svae_cache_file(src_mp4: Path, case_id: str, cache_dir: Path, cfg: Config) -> tuple[Path, str, str]:
    h10 = sha256_file(src_mp4)[:10]
    vae_tag = hashlib.sha256(str(cfg.video_vae).encode("utf-8")).hexdigest()[:6]
    return cache_dir / f"{case_id}_{h10}_{vae_tag}_svae.npy", h10, vae_tag


def _load_cached_svae(npy: Path, orig_n: int) -> np.ndarray | None:
    if npy.is_file():
        arr = np.load(npy)
        if arr.shape[0] >= orig_n:
            return arr[:orig_n]
    return None


def _save_cached_svae(svae: np.ndarray, npy: Path, case_id: str, h10: str, vae_tag: str) -> None:
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.parent / f".tmp_{os.getpid()}_{threading.get_ident()}_{case_id}_{h10}_{vae_tag}.npy"
    np.save(tmp, svae.astype(np.uint8))
    tmp.replace(npy)


def _is_full_frame_composite_noop(
    src_rgb: np.ndarray,
    draft_rgb: np.ndarray,
    alpha_3d: np.ndarray,
    preserve_draft_3d: np.ndarray | None = None,
) -> bool:
    """Return True when alpha == 1.0 everywhere, no draft bypass is requested, and draft changed >=98% of pixels
    (e.g. global style transfer / full-frame camera motion), so neither VAE roundtrip nor Poisson rim matching applies."""
    if preserve_draft_3d is not None and bool(np.any(preserve_draft_3d > 1e-4)):
        return False
    if not bool(np.all(alpha_3d >= 1.0 - 1e-4)):
        return False
    # Strided check keeps cost < 5 ms even on 240-frame clips while accurately detecting full-frame edits
    d_sub = draft_rgb[::2, ::2, ::2].astype(np.int16)
    s_sub = src_rgb[::2, ::2, ::2].astype(np.int16)
    diff_max = np.max(np.abs(d_sub - s_sub), axis=-1)
    return float((diff_max > 6).mean()) >= 0.98


_TEXT_COND_CACHE_CAPABLE: dict[str, bool] = {}
_TEXT_COND_CACHE_LOCK = threading.Lock()


def _supports_text_cond_cache(base: str) -> bool:
    with _TEXT_COND_CACHE_LOCK:
        if base in _TEXT_COND_CACHE_CAPABLE:
            return _TEXT_COND_CACHE_CAPABLE[base]
    ok = False
    try:
        r = requests.get(f"{base}/object_info/VideoCaPLoadMiniMaxTextCond", timeout=5)
        if r.ok and "VideoCaPLoadMiniMaxTextCond" in (r.json() or {}):
            ok = True
    except Exception:
        ok = False
    with _TEXT_COND_CACHE_LOCK:
        _TEXT_COND_CACHE_CAPABLE[base] = ok
    return ok


def _text_cond_cache_path(cache_dir: Path, text_encoder: str, prompt: str) -> Path:
    key = hashlib.sha256(f"minimax_h3_te_v1|{text_encoder}|{prompt}".encode("utf-8")).hexdigest()[:24]
    return cache_dir / "text_cond_cache" / f"{key}.pt"


def render_h3(
    *,
    case_id: str,
    src_rgb: np.ndarray,
    draft_rgb: np.ndarray,
    denoise_mask: np.ndarray,
    identity_mask: np.ndarray | None = None,
    spec: dict[str, Any],
    work_dir: Path,
    port: int,
    cfg: Config | None = None,
    lam_map: np.ndarray | None = None,
    svae_cache_dir: Path | None = None,
    svae_sink: dict[str, np.ndarray] | None = None,
    text_cond_cache_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run unified SDEdit/FlowEdit sampling on a MiniMax-H3 ComfyUI worker."""
    c = cfg or load_config()
    if draft_rgb.shape != src_rgb.shape:
        raise ValueError(f"draft_rgb shape {draft_rgb.shape} != src_rgb shape {src_rgb.shape}")
    if denoise_mask.shape != src_rgb.shape[:3]:
        raise ValueError(f"denoise_mask shape {denoise_mask.shape} != src_rgb[:3] {src_rgb.shape[:3]}")
    base = f"http://127.0.0.1:{port}"
    work_dir.mkdir(parents=True, exist_ok=True)
    padded_src, orig_n = pad_frames_to_h3(src_rgb)
    padded_drf, _ = pad_frames_to_h3(draft_rgb)
    n, h, w = int(padded_src.shape[0]), int(padded_src.shape[1]), int(padded_src.shape[2])

    m_u8 = np.clip(np.rint(pad_mask_to_h3(denoise_mask, n) * 255.0), 0, 255).astype(np.uint8)
    aux_field = (
        lam_map
        if (lam_map is not None)
        else (identity_mask if identity_mask is not None else np.zeros_like(denoise_mask, dtype=np.float32))
    )
    aux_u8 = np.clip(np.rint(pad_mask_to_h3(aux_field, n) * 255.0), 0, 255).astype(np.uint8)
    msk_rgb = np.stack([m_u8, aux_u8, np.zeros_like(m_u8)], axis=-1)

    src_mp4 = work_dir / f"{case_id}_src.mp4"
    drf_mp4 = work_dir / f"{case_id}_drf.mp4"
    msk_mp4 = work_dir / f"{case_id}_msk.mp4"
    with ThreadPoolExecutor(max_workers=3) as enc_pool:
        f_s = enc_pool.submit(save_mp4_rgb, padded_src, src_mp4, c.fps, "10", "ultrafast")
        f_d = enc_pool.submit(save_mp4_rgb, padded_drf, drf_mp4, c.fps, "10", "ultrafast")
        f_m = enc_pool.submit(save_lossless_mask_mp4, msk_rgb, msk_mp4, c.fps)
        f_s.result()
        f_d.result()
        f_m.result()

    fuse_svae = False
    svae_npy: Path | None = None
    svae_h10 = svae_vtag = ""
    if svae_sink is not None and svae_cache_dir is not None:
        svae_npy, svae_h10, svae_vtag = _svae_cache_file(src_mp4, case_id, svae_cache_dir, c)
        cached_svae = _load_cached_svae(svae_npy, orig_n)
        if cached_svae is not None:
            svae_sink["svae"] = cached_svae
        else:
            fuse_svae = True

    tag = uuid.uuid4().hex[:8]
    src_name = f"vcap_s_{case_id}_{tag}.mp4"
    drf_name = f"vcap_d_{case_id}_{tag}.mp4"
    msk_name = f"vcap_m_{case_id}_{tag}.mp4"
    staged: list[Path] = []
    for lp, nm in ((src_mp4, src_name), (drf_mp4, drf_name), (msk_mp4, msk_name)):
        if p := _stage_file(lp, nm, base, c.comfy_input):
            staged.append(p)

    start, end = int(spec["start"]), int(spec["end"])
    lam = float(spec["lam"])
    lam_end = float(spec["lam_end"])
    sigma_start = float(spec["sigma_start"])
    beta = float(spec["beta"])
    if lam_map is not None:
        need_src = bool(np.any(lam_map > 1e-4))
    else:
        need_src = max(lam, lam_end) > 1e-4
    neg_prompt = str(spec.get("negative_caption") or "").strip()
    need_neg = bool(neg_prompt) and c.neg_cfg > 1.0

    # Endpoint anchor guides when editing starts mid-clip or ends early
    anchors: list[tuple[int, str]] = []
    if start > 0:
        g0 = work_dir / f"{case_id}_anchor0.png"
        cv2.imwrite(str(g0), cv2.cvtColor(src_rgb[0], cv2.COLOR_RGB2BGR))
        anchors.append((0, _upload_png(g0, base)))
    if end < orig_n - 1 and orig_n > 1:
        ge = work_dir / f"{case_id}_anchorEnd.png"
        cv2.imwrite(str(ge), cv2.cvtColor(src_rgb[orig_n - 1], cv2.COLOR_RGB2BGR))
        anchors.append((orig_n - 1, _upload_png(ge, base)))

    render_inputs: dict[str, Any] = {
        "model": ["102", 0],
        "cond_tar": ["111", 0],
        "z_src": ["123", 0],
        "z_draft": ["133", 0],
        "mask": ["142", 0],
        "lam_mask": ["143", 0],
        "sigma_start": sigma_start,
        "seed": int(c.seed),
        "context_floor": float(c.spatial_context_floor),
        "progress_space_mask": bool(c.progress_space_mask),
    }
    eff_steps = int(spec.get("num_steps", c.num_steps) or 0)
    if eff_steps > 0:
        render_inputs["num_steps"] = eff_steps
    eff_lam_end_ratio = float(spec.get("lam_end_ratio", c.lam_end_ratio))
    if eff_lam_end_ratio < 0.999:
        render_inputs["lam_end_ratio"] = eff_lam_end_ratio
    if need_neg:
        render_inputs["cfg"] = float(c.neg_cfg)

    tc_dir = text_cond_cache_dir or svae_cache_dir
    use_tc_cache = (tc_dir is not None) and _supports_text_cond_cache(base)

    def _make_text_cond_node(prompt_str: str) -> tuple[dict[str, Any], bool]:
        if use_tc_cache and tc_dir is not None:
            cf = _text_cond_cache_path(tc_dir, c.text_encoder, prompt_str)
            if cf.is_file():
                return (
                    {
                        "class_type": "VideoCaPLoadMiniMaxTextCond",
                        "inputs": {"cond_path": str(cf), "width": w, "height": h, "length": n},
                    },
                    False,
                )
            cf.parent.mkdir(parents=True, exist_ok=True)
            return (
                {
                    "class_type": "VideoCaPEncodeAndCacheMiniMaxTextCond",
                    "inputs": {
                        "clip": ["103", 0],
                        "vae": ["101", 0],
                        "prompt": prompt_str,
                        "width": w,
                        "height": h,
                        "length": n,
                        "cond_path": str(cf),
                    },
                },
                True,
            )
        return (
            {
                "class_type": "MiniMaxH3ImageToVideo",
                "inputs": {
                    "clip": ["103", 0],
                    "vae": ["101", 0],
                    "prompt": prompt_str,
                    "width": w,
                    "height": h,
                    "length": n,
                },
            },
            True,
        )

    node_111, need_clip_tar = _make_text_cond_node(str(spec["caption"]))
    need_clip = need_clip_tar
    node_110: dict[str, Any] | None = None
    node_113: dict[str, Any] | None = None
    if need_src:
        node_110, need_clip_src = _make_text_cond_node(str(spec.get("src_caption") or spec["caption"]))
        need_clip = need_clip or need_clip_src
    if need_neg:
        node_113, need_clip_neg = _make_text_cond_node(neg_prompt)
        need_clip = need_clip or need_clip_neg

    graph: dict[str, Any] = {
        "101": {"class_type": "VAELoader", "inputs": {"vae_name": c.video_vae}},
        "102": {"class_type": "UNETLoader", "inputs": {"unet_name": c.unet, "weight_dtype": "default"}},
        "111": node_111,
        "112": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["111", 1]}},
        "120": {"class_type": "LoadVideo", "inputs": {"file": src_name}},
        "121": {"class_type": "GetVideoComponents", "inputs": {"video": ["120", 0]}},
        "122": {"class_type": "VAEEncode", "inputs": {"pixels": ["121", 0], "vae": ["101", 0]}},
        "123": {
            "class_type": "LTXVConcatAVLatent",
            "inputs": {"video_latent": ["122", 0], "audio_latent": ["112", 1]},
        },
        "130": {"class_type": "LoadVideo", "inputs": {"file": drf_name}},
        "131": {"class_type": "GetVideoComponents", "inputs": {"video": ["130", 0]}},
        "132": {"class_type": "VAEEncode", "inputs": {"pixels": ["131", 0], "vae": ["101", 0]}},
        "133": {
            "class_type": "LTXVConcatAVLatent",
            "inputs": {"video_latent": ["132", 0], "audio_latent": ["112", 1]},
        },
        "140": {"class_type": "LoadVideo", "inputs": {"file": msk_name}},
        "141": {"class_type": "GetVideoComponents", "inputs": {"video": ["140", 0]}},
        "142": {"class_type": "ImageToMask", "inputs": {"image": ["141", 0], "channel": "red"}},
        "143": {"class_type": "ImageToMask", "inputs": {"image": ["141", 0], "channel": "green"}},
        "150": {"class_type": "VideoCaPSpatialFlowRender", "inputs": render_inputs},
        "160": {"class_type": "VAEDecode", "inputs": {"samples": ["150", 0], "vae": ["101", 0]}},
        "161": {"class_type": "CreateVideo", "inputs": {"images": ["160", 0], "fps": float(c.fps)}},
        "162": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["161", 0],
                "filename_prefix": f"vcap/{case_id}_{tag}",
                "format": "auto",
                "format.codec": "auto",
            },
        },
    }
    if need_clip:
        graph["103"] = {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": c.text_encoder, "type": "minimax", "device": "default"},
        }
    if node_110 is not None:
        graph["110"] = node_110
    if node_113 is not None:
        graph["113"] = node_113

    cond_tar_ref, cond_src_ref, cond_neg_ref = ["111", 0], ["110", 0], ["113", 0]
    nid = 170
    for fidx, up_name in anchors:
        img_id = str(nid)
        nid += 1
        graph[img_id] = {"class_type": "LoadImage", "inputs": {"image": up_name}}
        gt = str(nid)
        nid += 1
        graph[gt] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": cond_tar_ref,
                "latent": ["111", 1],
                "vae": ["101", 0],
                "frame_idx": fidx,
                "image": [img_id, 0],
            },
        }
        cond_tar_ref = [gt, 0]
        if need_src:
            gs = str(nid)
            nid += 1
            graph[gs] = {
                "class_type": "MiniMaxH3AddGuide",
                "inputs": {
                    "positive": cond_src_ref,
                    "latent": ["110", 1],
                    "vae": ["101", 0],
                    "frame_idx": fidx,
                    "image": [img_id, 0],
                },
            }
            cond_src_ref = [gs, 0]
        if need_neg:
            gn = str(nid)
            nid += 1
            graph[gn] = {
                "class_type": "MiniMaxH3AddGuide",
                "inputs": {
                    "positive": cond_neg_ref,
                    "latent": ["113", 1],
                    "vae": ["101", 0],
                    "frame_idx": fidx,
                    "image": [img_id, 0],
                },
            }
            cond_neg_ref = [gn, 0]

    render_inputs["cond_tar"] = cond_tar_ref
    if need_src:
        render_inputs["cond_src"] = cond_src_ref
    if need_neg:
        render_inputs["cond_neg"] = cond_neg_ref

    if fuse_svae:
        # Fuse VAEDecode(z_src) into the same ComfyUI graph — reuses node "122" (VAEEncode(src))
        # with zero duplicate LoadVideo, zero duplicate VAEEncode, and zero second queue roundtrip.
        graph["165"] = {"class_type": "VAEDecode", "inputs": {"samples": ["122", 0], "vae": ["101", 0]}}
        graph["166"] = {"class_type": "CreateVideo", "inputs": {"images": ["165", 0], "fps": float(c.fps)}}
        graph["167"] = {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["166", 0],
                "filename_prefix": f"vcap/vaert_{case_id}_{svae_h10}",
                "format": "auto",
                "format.codec": "auto",
            },
        }

    try:
        if fuse_svae:
            dec_map, meta = submit_and_decode_multi(
                graph, {"162": n, "167": None}, f"{case_id}_{tag}", work_dir, base
            )
            decoded = dec_map["162"]
            svae_dec = dec_map["167"]
            if svae_dec.shape[0] < orig_n:
                raise RuntimeError(
                    f"fused vae_roundtrip decoded {svae_dec.shape[0]} frames < orig_n={orig_n} for {case_id}"
                )
            svae_u8 = svae_dec[:orig_n].astype(np.uint8)
            assert svae_npy is not None and svae_sink is not None
            _save_cached_svae(svae_u8, svae_npy, case_id, svae_h10, svae_vtag)
            svae_sink["svae"] = svae_u8
            meta["fused_svae"] = True
        else:
            decoded, meta = submit_and_decode(
                graph, "162", f"{case_id}_{tag}", work_dir, base, expected_n=n
            )
        meta.update(
            sigma_start=sigma_start,
            lam=lam,
            lam_end=lam_end,
            beta=beta,
            seed=c.seed,
            gpu_port=port,
            num_steps=int(spec.get("num_steps", c.num_steps) or 0),
            lam_end_ratio=float(spec.get("lam_end_ratio", c.lam_end_ratio)),
        )
        return decoded[:orig_n], meta
    finally:
        for p in staged:
            p.unlink(missing_ok=True)


def vae_roundtrip(
    src_mp4: Path,
    orig_n: int,
    case_id: str,
    port: int,
    work_dir: Path,
    cache_dir: Path,
    cfg: Config | None = None,
) -> np.ndarray:
    c = cfg or load_config()
    cache_dir.mkdir(parents=True, exist_ok=True)
    h10 = sha256_file(src_mp4)[:10]
    vae_tag = hashlib.sha256(str(c.video_vae).encode("utf-8")).hexdigest()[:6]
    npy = cache_dir / f"{case_id}_{h10}_{vae_tag}_svae.npy"
    if npy.is_file():
        arr = np.load(npy)
        if arr.shape[0] >= orig_n:
            return arr[:orig_n]
    base = f"http://127.0.0.1:{port}"
    name = f"vcap_vaert_{case_id}_{uuid.uuid4().hex[:8]}.mp4"
    staged = _stage_file(src_mp4, name, base, c.comfy_input)
    graph = {
        "101": {"class_type": "VAELoader", "inputs": {"vae_name": c.video_vae}},
        "120": {"class_type": "LoadVideo", "inputs": {"file": name}},
        "121": {"class_type": "GetVideoComponents", "inputs": {"video": ["120", 0]}},
        "122": {"class_type": "VAEEncode", "inputs": {"pixels": ["121", 0], "vae": ["101", 0]}},
        "160": {"class_type": "VAEDecode", "inputs": {"samples": ["122", 0], "vae": ["101", 0]}},
        "161": {"class_type": "CreateVideo", "inputs": {"images": ["160", 0], "fps": float(c.fps)}},
        "162": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["161", 0],
                "filename_prefix": f"vcap/vaert_{case_id}_{h10}",
                "format": "auto",
                "format.codec": "auto",
            },
        },
    }
    try:
        decoded, _ = submit_and_decode(graph, "162", f"vaert_{case_id}_{h10}", work_dir, base)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    if decoded.shape[0] < orig_n:
        raise RuntimeError(
            f"vae_roundtrip decoded {decoded.shape[0]} frames < orig_n={orig_n} for {case_id}"
        )
    svae = decoded[:orig_n].astype(np.uint8)
    tmp = cache_dir / f".tmp_{case_id}_{h10}_{vae_tag}.npy"
    np.save(tmp, svae)
    tmp.replace(npy)
    return svae


def _window_spec(spec: dict[str, Any], start: int, stop: int) -> dict[str, Any]:
    out = dict(spec)
    out["start"] = max(0, min(stop - start - 1, int(spec.get("start", 0)) - start))
    out["end"] = max(out["start"], min(stop - start - 1, int(spec.get("end", stop - 1)) - start))
    return out


def render_h3_clip(
    *,
    case_id: str,
    src_rgb: np.ndarray,
    draft_rgb: np.ndarray,
    denoise_mask: np.ndarray,
    identity_mask: np.ndarray | None = None,
    lam_map: np.ndarray | None = None,
    alpha_mask: np.ndarray | None = None,
    preserve_draft_3d: np.ndarray | None = None,
    spec: dict[str, Any],
    work_dir: Path,
    cache_dir: Path,
    port: int | None = None,
    port_q: queue.Queue[int] | None = None,
    cfg: Config | None = None,
    prompt_context: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Render long clips in overlapping windows on the available workers.

    Reuse the source VAE decode, skip untouched windows and bypass the VAE round
    trip when the draft covers the entire frame.
    """
    from . import h3_pe  # Only the clip planner needs optional prompt enhancement.

    if port is None and port_q is None:
        raise ValueError("render_h3_clip requires either port or port_q")
    c = cfg or load_config()
    total = int(len(src_rgb))
    window, context = int(c.window_frames), int(c.window_context)
    if c.causal_window_conditioning and context > 1:
        if context % 17:
            # Snap MiniMax-H3 causal prefix onto H3's 17-frame (1,4,4,4,4) VAE chunk boundary
            # so amax temporal pooling never straddles a locked/unlocked temporal token.
            context = ((context + 16) // 17) * 17
    skip_svae_global = alpha_mask is not None and _is_full_frame_composite_noop(
        src_rgb, draft_rgb, alpha_mask, preserve_draft_3d
    )
    if total <= window:
        svae_sink: dict[str, np.ndarray] | None = None if skip_svae_global else {}
        render_spec, pe = h3_pe.edit_prompts(prompt_context, spec, src_rgb, draft_rgb, lam_map, 0, c)
        p = port_q.get() if port_q is not None else int(port)  # type: ignore[arg-type]
        try:
            raw_h3, r_meta = render_h3(
                case_id=case_id,
                src_rgb=src_rgb,
                draft_rgb=draft_rgb,
                denoise_mask=denoise_mask,
                identity_mask=identity_mask,
                spec=render_spec,
                work_dir=work_dir,
                port=p,
                cfg=c,
                lam_map=lam_map,
                svae_cache_dir=(None if skip_svae_global else cache_dir),
                svae_sink=svae_sink,
                text_cond_cache_dir=cache_dir,
            )
            if pe:
                r_meta["prompt_enhancement"] = pe
            if skip_svae_global:
                r_meta["skipped_svae_full_frame"] = True
                return raw_h3, src_rgb, r_meta
            svae = (
                svae_sink["svae"]
                if (svae_sink and "svae" in svae_sink)
                else vae_roundtrip(
                    work_dir / f"{case_id}_src.mp4", total, case_id, p, work_dir, cache_dir, cfg=c
                )
            )
            return raw_h3, svae, r_meta
        finally:
            if port_q is not None:
                port_q.put(p)

    raw_clip = np.empty_like(src_rgb)
    svae_clip = np.empty_like(src_rgb)
    render_stop = total
    window_plan: list[tuple[int, int, int, int, slice, bool]] = []
    for start in range(0, render_stop, window - 2 * context):
        stop = min(start + window, total)
        first = start + context if start else 0
        last = stop - context if stop < render_stop else render_stop
        retained = slice(first - start, last - start)
        seg_denoise = denoise_mask[start:stop]
        seg_alpha = alpha_mask[start:stop] if alpha_mask is not None else None
        skipped = not bool(np.any(seg_denoise > 1e-4)) and (
            seg_alpha is None or not bool(np.any(seg_alpha > 1e-4))
        )
        window_plan.append((start, stop, first, last, retained, skipped))
        if stop == render_stop:
            break

    records: list[dict[str, Any] | None] = [None] * len(window_plan)
    active_jobs: list[tuple[int, int, int, int, int, slice]] = []
    for idx, (start, stop, first, last, retained, skipped) in enumerate(window_plan):
        if skipped:
            raw_clip[first:last] = src_rgb[first:last]
            svae_clip[first:last] = src_rgb[first:last]
            records[idx] = dict(
                skipped_untouched_window=True, start=start, stop=stop, kept_start=first, kept_stop=last
            )
        else:
            active_jobs.append((idx, start, stop, first, last, retained))

    def _run_window(
        job: tuple[int, int, int, int, int, slice], *, use_causal_prefix: bool = False
    ) -> tuple[int, dict[str, Any]]:
        idx, start, stop, first, last, retained = job
        job_id = f"{case_id}_frames_{start}_{stop}"
        prefix = first - start
        seg_src = src_rgb[start:stop]
        seg_draft = draft_rgb[start:stop]
        seg_denoise = denoise_mask[start:stop]
        seg_alpha = alpha_mask[start:stop] if alpha_mask is not None else None
        seg_id = identity_mask[start:stop] if identity_mask is not None else None
        seg_lam = lam_map[start:stop] if lam_map is not None else None
        seg_skip_svae = skip_svae_global or (
            seg_alpha is not None
            and _is_full_frame_composite_noop(
                seg_src[retained],
                seg_draft[retained],
                seg_alpha[retained],
                preserve_draft_3d[first:last] if preserve_draft_3d is not None else None,
            )
        )
        causal_prefix_used = 0
        if use_causal_prefix and prefix > 0:
            # Feed the already-rendered overlap prefix [start:first] from the previous window as a
            # locked, zero-noise conditioning prefix (exactly five H3 temporal latent tokens).
            # On partial-edit clips (alpha < 1), cancel VAE domain shift on the 17f prefix via
            # composite_with_vae_poisson so Window k never sees a double-VAE color step across the rim.
            if alpha_mask is not None:
                cond_prefix = composite_with_vae_poisson(
                    src_rgb[start:first],
                    draft_rgb[start:first],
                    raw_clip[start:first],
                    svae_clip[start:first],
                    alpha_mask[start:first],
                    preserve_draft_3d=(
                        preserve_draft_3d[start:first] if preserve_draft_3d is not None else None
                    ),
                )
            else:
                cond_prefix = raw_clip[start:first]
            seg_src = seg_src.copy()
            seg_src[:prefix] = cond_prefix
            seg_draft = seg_draft.copy()
            seg_draft[:prefix] = cond_prefix
            seg_denoise = seg_denoise.copy()
            seg_denoise[:prefix] = 0.0
            if seg_lam is not None:
                seg_lam = seg_lam.copy()
                seg_lam[:prefix] = 0.0
            if seg_id is not None:
                seg_id = seg_id.copy()
                seg_id[:prefix] = 0.0
            causal_prefix_used = int(prefix)
        render_spec, pe = h3_pe.edit_prompts(
            prompt_context, _window_spec(spec, start, stop), seg_src, seg_draft, seg_lam, start, c
        )
        svae_sink_w: dict[str, np.ndarray] | None = None if seg_skip_svae else {}
        p = port_q.get() if port_q is not None else int(port)  # type: ignore[arg-type]
        try:
            raw_seg, r_meta = render_h3(
                case_id=job_id,
                src_rgb=seg_src,
                draft_rgb=seg_draft,
                denoise_mask=seg_denoise,
                identity_mask=seg_id,
                spec=render_spec,
                work_dir=work_dir,
                port=p,
                cfg=c,
                lam_map=seg_lam,
                svae_cache_dir=(None if seg_skip_svae else cache_dir),
                svae_sink=svae_sink_w,
                text_cond_cache_dir=cache_dir,
            )
            if pe:
                r_meta["prompt_enhancement"] = pe
            if seg_skip_svae:
                svae_seg = src_rgb[start:stop]
                r_meta["skipped_svae_full_frame"] = True
            elif svae_sink_w and "svae" in svae_sink_w:
                svae_seg = svae_sink_w["svae"]
            else:
                svae_seg = vae_roundtrip(
                    work_dir / f"{job_id}_src.mp4", stop - start, job_id, p, work_dir, cache_dir, cfg=c
                )
        finally:
            if port_q is not None:
                port_q.put(p)
        raw_clip[first:last] = raw_seg[retained]
        svae_clip[first:last] = svae_seg[retained]
        return idx, dict(
            r_meta,
            start=start,
            stop=stop,
            kept_start=first,
            kept_stop=last,
            causal_prefix_frames=causal_prefix_used,
        )

    causal_flags = [
        bool(c.causal_window_conditioning)
        and (first - start) > 0
        and bool(np.any(denoise_mask[start:first] > 1e-4))
        for _, start, _, first, _, _ in active_jobs
    ]
    if any(causal_flags):
        # Strictly chain overlapping edited windows in chronological order so each window sees the
        # previous window's rendered output on its locked prefix [start:first].
        for job, use_causal in zip(active_jobs, causal_flags):
            idx, rec = _run_window(job, use_causal_prefix=use_causal)
            records[idx] = rec
    elif port_q is not None and len(active_jobs) > 1:
        with ThreadPoolExecutor(max_workers=len(active_jobs)) as win_pool:
            for idx, rec in win_pool.map(_run_window, active_jobs):
                records[idx] = rec
    else:
        for job in active_jobs:
            idx, rec = _run_window(job, use_causal_prefix=False)
            records[idx] = rec

    final_records = [rec for rec in records if rec is not None]
    if render_stop < total:
        final_records.append(
            dict(
                skipped_untouched_window=True,
                start=render_stop,
                stop=total,
                kept_start=render_stop,
                kept_stop=total,
            )
        )
    return raw_clip, svae_clip, {"num_frames": total, "windows": final_records}


def _torch_rb_sor_batch(
    c_init: torch.Tensor,
    interior: torch.Tensor,
    *,
    mu: float = 0.0005,
    iters: int = 120,
    omega: float = 1.45,
) -> torch.Tensor:
    """Vectorized batched Red-Black SOR on CPU across [K, 3, H, W] (zero GPU VRAM)."""
    _, _, hh, ww = c_init.shape
    denom = 4.0 + mu
    inv_d = omega / denom
    one_m = 1.0 - omega
    yy = torch.arange(hh, dtype=torch.int64).view(1, 1, hh, 1)
    xx = torch.arange(ww, dtype=torch.int64).view(1, 1, 1, ww)
    red = interior & (((yy + xx) & 1) == 0)
    blk = interior & (((yy + xx) & 1) == 1)
    cp = F.pad(c_init, (1, 1, 1, 1), mode="replicate")
    for _ in range(iters):
        nr = cp[:, :, :-2, 1:-1] + cp[:, :, 2:, 1:-1] + cp[:, :, 1:-1, :-2] + cp[:, :, 1:-1, 2:]
        cp[:, :, 1:-1, 1:-1] = torch.where(
            red, one_m * cp[:, :, 1:-1, 1:-1] + inv_d * nr, cp[:, :, 1:-1, 1:-1]
        )
        nb = cp[:, :, :-2, 1:-1] + cp[:, :, 2:, 1:-1] + cp[:, :, 1:-1, :-2] + cp[:, :, 1:-1, 2:]
        cp[:, :, 1:-1, 1:-1] = torch.where(
            blk, one_m * cp[:, :, 1:-1, 1:-1] + inv_d * nb, cp[:, :, 1:-1, 1:-1]
        )
    return cp[:, :, 1:-1, 1:-1]


def _solve_screened_laplace_batch(
    disc_list: list[np.ndarray],
    inner_list: list[np.ndarray],
    *,
    mu: float = 0.0005,
) -> list[np.ndarray]:
    """Solve Screened Laplace equation across all active frames in one batched CPU 2-level MG-SOR pass."""
    k = len(disc_list)
    if k == 0:
        return []
    max_h = max(d.shape[0] for d in disc_list)
    max_w = max(d.shape[1] for d in disc_list)
    b_pad = np.zeros((k, 3, max_h, max_w), dtype=np.float32)
    in_pad = np.zeros((k, 1, max_h, max_w), dtype=bool)
    for i, (d, m) in enumerate(zip(disc_list, inner_list)):
        hh, ww = d.shape[:2]
        b_pad[i, :, :hh, :ww] = np.transpose(d, (2, 0, 1))
        in_pad[i, 0, :hh, :ww] = m
        # Pad edge values outside frame bbox so replicate padding never sees artificial zeros
        if hh < max_h:
            b_pad[i, :, hh:, :ww] = b_pad[i, :, hh - 1 : hh, :ww]
        if ww < max_w:
            b_pad[i, :, :, ww:] = b_pad[i, :, :, ww - 1 : ww]

    prev_threads = torch.get_num_threads()
    if prev_threads > 16:
        torch.set_num_threads(16)
    try:
        with torch.no_grad():
            c_t = torch.from_numpy(b_pad)
            in_t = torch.from_numpy(in_pad)
            if min(max_h, max_w) >= 24:
                ch, cw = max(4, max_h // 2), max(4, max_w // 2)
                b_c = F.interpolate(c_t, size=(ch, cw), mode="area")
                in_c = F.interpolate(in_t.float(), size=(ch, cw), mode="nearest") > 0.5
                sol_c = _torch_rb_sor_batch(b_c, in_c, mu=mu * 4.0, iters=48, omega=1.55)
                init = F.interpolate(sol_c, size=(max_h, max_w), mode="bilinear", align_corners=False)
                c0 = torch.where(in_t, init, c_t)
                sol_t = _torch_rb_sor_batch(c0, in_t, mu=mu, iters=28, omega=1.60)
            else:
                sol_t = _torch_rb_sor_batch(c_t, in_t, mu=mu, iters=120, omega=1.45)
            sol_np = sol_t.numpy()
    finally:
        if prev_threads > 16:
            torch.set_num_threads(prev_threads)

    return [
        np.transpose(sol_np[i, :, : disc_list[i].shape[0], : disc_list[i].shape[1]], (1, 2, 0))
        for i in range(k)
    ]


def composite_with_vae_poisson(
    src_rgb: np.ndarray,
    draft_rgb: np.ndarray,
    raw_h3_rgb: np.ndarray,
    svae_rgb: np.ndarray,
    alpha_3d: np.ndarray,
    preserve_draft_3d: np.ndarray | None = None,
) -> np.ndarray:
    """Cancel 3D-VAE roundtrip domain shift on unchanged regions and blend cleanly via Screened Poisson."""
    if (
        draft_rgb.shape != src_rgb.shape
        or raw_h3_rgb.shape != src_rgb.shape
        or svae_rgb.shape != src_rgb.shape
    ):
        raise ValueError(
            f"Shape mismatch in composite_with_vae_poisson: src={src_rgb.shape}, draft={draft_rgb.shape}, raw={raw_h3_rgb.shape}, svae={svae_rgb.shape}"
        )
    if alpha_3d.shape != src_rgb.shape[:3]:
        raise ValueError(f"alpha_3d shape {alpha_3d.shape} != src_rgb[:3] {src_rgb.shape[:3]}")
    if _is_full_frame_composite_noop(src_rgb, draft_rgb, alpha_3d, preserve_draft_3d):
        return raw_h3_rgb.copy()

    n, h, w, _ = src_rgb.shape
    out = src_rgb.copy()
    active_ts = [t for t in range(n) if np.any(alpha_3d[t] > 0.0)]
    if not active_ts:
        return out

    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k3 = np.ones((3, 3), np.uint8)
    workers = max(1, min(8, os.cpu_count() or 4, len(active_ts)))

    r_vae = np.zeros((n, h, w, 3), dtype=np.float32)

    def _blur_r(t: int) -> None:
        r_vae[t] = cv2.GaussianBlur(
            src_rgb[t].astype(np.float32) - svae_rgb[t].astype(np.float32), (0, 0), 6.0
        )

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_blur_r, active_ts))
    else:
        for t in active_ts:
            _blur_r(t)
    if n >= 3:
        r_sm = r_vae.copy()
        r_sm[1:-1] = 0.25 * r_vae[:-2] + 0.50 * r_vae[1:-1] + 0.25 * r_vae[2:]
        r_vae = r_sm

    # Phase 1 (parallel CPU): compute per-frame y_cal and prepare half-res Poisson inputs
    def _prep_frame(t: int) -> dict[str, Any]:
        a_t = alpha_3d[t]
        sup = a_t > 0.0
        ys, xs = np.where(sup)
        y0, y1 = max(0, int(ys.min()) - 14), min(h, int(ys.max()) + 15)
        x0, x1 = max(0, int(xs.min()) - 14), min(w, int(xs.max()) + 15)

        sc = src_rgb[t, y0:y1, x0:x1].astype(np.float32)
        dc = draft_rgb[t, y0:y1, x0:x1].astype(np.float32)
        yc = raw_h3_rgb[t, y0:y1, x0:x1].astype(np.float32)
        svc = svae_rgb[t, y0:y1, x0:x1].astype(np.float32)
        ac = a_t[y0:y1, x0:x1].astype(np.float32)
        sup_c = (ac > 0.0).astype(np.uint8)

        chg_bin = (
            np.max(np.abs(cv2.GaussianBlur(dc, (0, 0), 1.5) - cv2.GaussianBlur(sc, (0, 0), 1.5)), axis=-1)
            > 6.5
        ).astype(np.uint8)
        unchg_gate = (
            1.0 - cv2.GaussianBlur(cv2.dilate(chg_bin, k_guard).astype(np.float32), (0, 0), 3.0)
        ).clip(0.0, 1.0)
        col_dist2 = np.sum(
            (cv2.GaussianBlur(yc, (0, 0), 4.0) - cv2.GaussianBlur(svc, (0, 0), 4.0)) ** 2, axis=-1
        )
        g_bg = (unchg_gate * np.exp(-col_dist2 / (2.0 * 144.0))).astype(np.float32)
        y_cal = yc + g_bg[..., None] * r_vae[t, y0:y1, x0:x1]

        disc_h = inner_h = None
        inner = cv2.erode(sup_c, k_erode) > 0
        if np.any(inner):
            chg_tight = cv2.dilate(chg_bin, k3) > 0
            rim_ok = (sup_c > 0) & (~chg_tight) & (~inner)
            if not np.any(rim_ok):
                rim_ok = (~chg_tight) & (~inner)
            if np.any(rim_ok):
                ch, cw = sc.shape[:2]
                ch2, cw2 = max(4, ch // 2), max(4, cw // 2)
                w_m = rim_ok.astype(np.float32)
                b_num = cv2.GaussianBlur(np.clip((sc - y_cal) * w_m[..., None], -12.0, 12.0), (0, 0), 3.0)
                b_den = cv2.GaussianBlur(w_m, (0, 0), 3.0)
                disc = np.where(
                    rim_ok[..., None],
                    np.clip(b_num / np.maximum(b_den[..., None], 1e-4), -12.0, 12.0),
                    0.0,
                ).astype(np.float32)
                disc_h = cv2.resize(disc, (cw2, ch2), interpolation=cv2.INTER_AREA)
                inner_h = (
                    cv2.resize(inner.astype(np.uint8), (cw2, ch2), interpolation=cv2.INTER_NEAREST) > 0
                )

        return {
            "t": t,
            "bbox": (y0, y1, x0, x1),
            "sc": sc,
            "dc": dc,
            "ac": ac,
            "y_cal": y_cal,
            "disc_h": disc_h,
            "inner_h": inner_h,
        }

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            prepped = list(ex.map(_prep_frame, active_ts))
    else:
        prepped = [_prep_frame(t) for t in active_ts]

    # Phase 2: Solve all active frames' Screened Laplace PDE in one batched CPU PyTorch 2-level MG-SOR pass
    need_solve = [idx for idx, p in enumerate(prepped) if p["disc_h"] is not None]
    if need_solve:
        sols = _solve_screened_laplace_batch(
            [prepped[idx]["disc_h"] for idx in need_solve],
            [prepped[idx]["inner_h"] for idx in need_solve],
            mu=0.0005,
        )
        for idx, c_half in zip(need_solve, sols):
            prepped[idx]["c_half"] = c_half

    # Phase 3 (parallel CPU): upsample harmonic correction & alpha-composite onto src_rgb
    def _finish_frame(p: dict[str, Any]) -> None:
        t = p["t"]
        y0, y1, x0, x1 = p["bbox"]
        sc, dc, ac, y_cal = p["sc"], p["dc"], p["ac"], p["y_cal"]
        if "c_half" in p:
            ch, cw = sc.shape[:2]
            y_harm = y_cal + np.clip(
                cv2.resize(p["c_half"], (cw, ch), interpolation=cv2.INTER_LINEAR), -12.0, 12.0
            )
        else:
            y_harm = y_cal
        if preserve_draft_3d is not None:
            pw = np.clip(preserve_draft_3d[t, y0:y1, x0:x1].astype(np.float32), 0.0, 0.95)
            if np.any(pw > 1e-4):
                y_harm = (1.0 - pw[..., None]) * y_harm + pw[..., None] * dc
        comp = np.clip(np.rint(ac[..., None] * y_harm + (1.0 - ac[..., None]) * sc), 0, 255).astype(
            np.uint8
        )
        out[t, y0:y1, x0:x1] = np.where((ac > 0.0)[..., None], comp, src_rgb[t, y0:y1, x0:x1])

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_finish_frame, prepped))
    else:
        for p in prepped:
            _finish_frame(p)
    return out
