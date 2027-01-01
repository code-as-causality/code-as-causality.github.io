"""SAM 3 source tracking, visual-feature caching, and persistent multi-GPU worker pool."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import requests

from .config import REPO_ROOT, Config, load_config

RECIPE = "sam3-original-8a0d491-forward-png-v1"


def default_cache(cfg: Config | None = None) -> Path:
    c = cfg or load_config()
    return Path(os.environ.get("VCAP_SAM3_CACHE", str(c.sam3_cache)))


def source_dir(frames: np.ndarray, cfg: Config | None = None) -> Path:
    c = cfg or load_config()
    sha = os.environ.get("VCAP_SAM3_SHA256", c.sam3_sha256)
    fp = hashlib.sha256(memoryview(np.ascontiguousarray(frames))).hexdigest()
    return default_cache(c) / RECIPE / sha / fp


def mask_file(directory: Path, concept: str) -> Path:
    return directory / (hashlib.sha256(concept.encode()).hexdigest() + ".npz")


@contextlib.contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def shm_root() -> Path:
    shm = Path("/dev/shm")
    return shm if (shm.is_dir() and os.access(shm, os.W_OK)) else Path(tempfile.gettempdir())


@contextlib.contextmanager
def staged_frames_fast(frames: np.ndarray, *, base_dir: Path | None = None, workers: int = 8):
    root = base_dir if base_dir is not None else shm_root()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vcap-sam3-png-", dir=root) as folder:
        folder_path = Path(folder)

        def write_one(t: int) -> None:
            ok = cv2.imwrite(
                str(folder_path / f"{t:05}.png"),
                cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
            if not ok:
                raise OSError(f"Could not stage SAM 3 frame {t}")

        n = len(frames)
        n_workers = max(1, min(workers, n))
        if n_workers == 1:
            for t in range(n):
                write_one(t)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                list(pool.map(write_one, range(n)))
        yield folder


@contextlib.contextmanager
def reuse_visual_features(predictor):
    """Cache strictly read-only vision-backbone features AND decoded folder frame tensors across prompts.

    Never shares or mutates SAM 3 propagation/tracking memory across prompts (100% bit-identical).
    """
    import torch

    trunk = predictor.model.detector.backbone.vision_backbone.trunk
    original = trunk.forward
    cache: dict[tuple, list] = {}
    stored = 0

    def forward(image, *args, **kwargs):
        nonlocal stored
        if args or kwargs or not isinstance(image, torch.Tensor) or trunk.training:
            return original(image, *args, **kwargs)
        pixels = image.detach().contiguous().view(torch.uint8).cpu().numpy()
        key = (
            tuple(image.shape),
            image.dtype,
            torch.get_autocast_dtype("cuda"),
            hashlib.sha256(memoryview(pixels)).digest(),
        )
        if key in cache:
            return [item.to(image.device) for item in cache[key]]
        values = original(image)
        if isinstance(values, list) and all(isinstance(v, torch.Tensor) for v in values):
            size = sum(v.numel() * v.element_size() for v in values)
            if stored + size <= 4 * 1024**3:
                cache[key] = [v.detach().cpu() for v in values]
                stored += size
        return values

    # Also cache read-only decoded folder frames so multi-concept / multi-point passes on the same
    # staged PNG directory don't re-decode every PNG from disk on each isolated start_session call.
    io_mod = None
    orig_loader = None
    frame_cache: dict[tuple, tuple] = {}
    try:
        from sam3.model import io_utils as _io_mod

        io_mod = _io_mod
        orig_loader = getattr(io_mod, "load_video_frames_from_image_folder", None)
    except Exception:
        io_mod = None
        orig_loader = None

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(trunk, "forward", forward))
        if io_mod is not None and callable(orig_loader):

            def cached_loader(
                image_folder,
                image_size,
                offload_video_to_cpu,
                img_mean,
                img_std,
                async_loading_frames,
            ):
                if async_loading_frames:
                    return orig_loader(
                        image_folder,
                        image_size,
                        offload_video_to_cpu,
                        img_mean,
                        img_std,
                        async_loading_frames,
                    )
                fkey = (
                    str(image_folder),
                    int(image_size),
                    bool(offload_video_to_cpu),
                    tuple(float(x) for x in img_mean),
                    tuple(float(x) for x in img_std),
                )
                if fkey in frame_cache:
                    imgs, vh, vw = frame_cache[fkey]
                    return imgs.clone(), vh, vw
                imgs, vh, vw = orig_loader(
                    image_folder, image_size, offload_video_to_cpu, img_mean, img_std, async_loading_frames
                )
                if isinstance(imgs, torch.Tensor) and imgs.numel() * imgs.element_size() <= 2 * 1024**3:
                    frame_cache[fkey] = (imgs.detach(), vh, vw)
                    return imgs.clone(), vh, vw
                return imgs, vh, vw

            stack.enter_context(patch.object(io_mod, "load_video_frames_from_image_folder", cached_loader))
        yield


def _run_track_session(
    model, frames: np.ndarray, concept: str, *, folder: str | None = None
) -> dict[str, np.ndarray]:
    n, h, w = frames.shape[:3]
    resource = contextlib.nullcontext(folder) if folder else staged_frames_fast(frames)
    with resource as staged:
        session = model.handle_request(
            {"type": "start_session", "resource_path": staged, "offload_video_to_cpu": True}
        )["session_id"]
        packed: dict[str, np.ndarray] = {}
        seen: set[int] = set()
        try:
            model.handle_request(
                {"type": "add_prompt", "session_id": session, "frame_index": 0, "text": concept}
            )
            for row in model.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": session,
                    "start_frame_index": 0,
                    "propagation_direction": "forward",
                }
            ):
                t = int(row["frame_index"])
                seen.add(t)
                for obj, m in zip(row["outputs"]["out_obj_ids"], row["outputs"]["out_binary_masks"]):
                    key = str(int(obj))
                    if key not in packed:
                        packed[key] = np.zeros((n, h, (w + 7) // 8), dtype=np.uint8)
                    packed[key][t] = np.packbits(m.reshape(h, w), axis=-1)
        finally:
            model.handle_request({"type": "close_session", "session_id": session})
        if len(seen) != n:
            raise ValueError(f"Incomplete {concept} propagation: {len(seen)}/{n}")
        return packed


def _merge_overlap_chunk(
    cand: dict[str, np.ndarray],
    sub: dict[str, np.ndarray],
    *,
    s0: int,
    s1: int,
    n: int,
    h: int,
    w: int,
    iou_thresh: float = 0.15,
) -> None:
    """Merge a 1-frame-overlapping chunk [max(0, s0-1):s1] into `cand` via Hungarian IoU matching on frame s0-1."""
    if s0 == 0:
        for key, arr in sub.items():
            if key not in cand:
                cand[key] = np.zeros((n, h, (w + 7) // 8), dtype=np.uint8)
            cand[key][0:s1] = arr
        return

    from scipy.optimize import linear_sum_assignment

    prev_keys = sorted(cand.keys())
    sub_keys = sorted(sub.keys())
    if not sub_keys:
        return
    prev_masks = [np.unpackbits(cand[k][s0 - 1], axis=-1)[:, :w].astype(bool) for k in prev_keys]
    sub_masks = [np.unpackbits(sub[k][0], axis=-1)[:, :w].astype(bool) for k in sub_keys]

    matched_sub: dict[str, str] = {}
    if prev_keys:
        iou = np.zeros((len(prev_keys), len(sub_keys)), dtype=np.float32)
        for i, pm in enumerate(prev_masks):
            pa = int(pm.sum())
            if pa == 0:
                continue
            for j, sm in enumerate(sub_masks):
                sa = int(sm.sum())
                if sa == 0:
                    continue
                inter = int(np.count_nonzero(pm & sm))
                if inter > 0:
                    iou[i, j] = float(inter) / float(pa + sa - inter)
        r_idx, c_idx = linear_sum_assignment(-iou)
        for i, j in zip(r_idx, c_idx):
            if float(iou[i, j]) >= float(iou_thresh):
                matched_sub[sub_keys[j]] = prev_keys[i]

    used_int = {int(k) for k in cand.keys() if k.isdigit()}
    next_id = (max(used_int) + 1) if used_int else 0
    for sk in sub_keys:
        gk = matched_sub.get(sk)
        if gk is None:
            while str(next_id) in cand:
                next_id += 1
            gk = str(next_id)
            next_id += 1
            cand[gk] = np.zeros((n, h, (w + 7) // 8), dtype=np.uint8)
        cand[gk][s0:s1] = sub[sk][1:]


def track_one(
    model, frames: np.ndarray, directory: Path, concept: str, *, folder: str | None = None
) -> None:
    import gc

    import torch

    path = mask_file(directory, concept)
    with file_lock(path.with_suffix(".lock")):
        if path.is_file():
            return
        n, h, w = frames.shape[:3]
        packed: dict[str, np.ndarray] | None = None
        if n <= 160:
            oom = False
            try:
                packed = _run_track_session(model, frames, concept, folder=folder)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom:
                gc.collect()
                torch.cuda.empty_cache()
        if packed is None:
            # Long or dense multi-object clips (e.g. 192-240f with 50+ instances) can exceed 24 GB VRAM;
            # step down temporal chunk size adaptively (80 -> 32 -> 16) with 1-frame overlap and
            # Hungarian IoU identity matching on the shared boundary frame so obj_ids never swap.
            for chunk in (80, 32, 16):
                oom_chunk = False
                cand: dict[str, np.ndarray] = {}
                try:
                    for s0 in range(0, n, chunk):
                        s1 = min(n, s0 + chunk)
                        ov0 = max(0, s0 - 1)
                        sub = _run_track_session(model, frames[ov0:s1], concept, folder=None)
                        gc.collect()
                        torch.cuda.empty_cache()
                        _merge_overlap_chunk(cand, sub, s0=s0, s1=s1, n=n, h=h, w=w)
                    packed = cand
                    break
                except torch.cuda.OutOfMemoryError:
                    oom_chunk = True
                if oom_chunk:
                    gc.collect()
                    torch.cuda.empty_cache()
            if packed is None:
                packed = {}
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **packed)
        tmp.replace(path)


def track_concepts(model, frames: np.ndarray, directory: Path, concepts: list[str]) -> int:
    missing = [c for c in concepts if not mask_file(directory, c).is_file()]
    if not missing:
        return 0
    with staged_frames_fast(frames) as folder, reuse_visual_features(model):
        for concept in missing:
            track_one(model, frames, directory, concept, folder=folder)
    return len(missing)


def point_prompt_key(spec: dict) -> str:
    """Deterministic cache key for a SAM 3 point-prompt track."""
    payload = {
        "name": str(spec["name"]).strip().lower(),
        "frame_index": int(spec["frame_index"]),
        "points": [[round(float(x), 4), round(float(y), 4)] for x, y in spec["points"]],
        "point_labels": [int(v) for v in spec["point_labels"]],
    }
    return "pt:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def _run_point_session(
    model,
    frames: np.ndarray,
    fi: int,
    pts: list[list[float]],
    lbls: list[int],
    *,
    folder: str | None = None,
    name: str = "point",
) -> dict[str, np.ndarray]:
    n, h, w = frames.shape[:3]
    resource = contextlib.nullcontext(folder) if folder else staged_frames_fast(frames)
    with resource as staged:
        session = model.handle_request(
            {"type": "start_session", "resource_path": staged, "offload_video_to_cpu": True}
        )["session_id"]
        packed: dict[str, np.ndarray] = {}
        seen: set[int] = set()
        try:
            model.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session,
                    "frame_index": int(fi),
                    "points": pts,
                    "point_labels": lbls,
                    "obj_id": 1,
                    "rel_coordinates": True,
                }
            )
            directions = ["forward", "backward"] if fi > 0 else ["forward"]
            for direction in directions:
                for row in model.handle_stream_request(
                    {
                        "type": "propagate_in_video",
                        "session_id": session,
                        "start_frame_index": int(fi),
                        "propagation_direction": direction,
                        "force_tracker_propagation": True,
                    }
                ):
                    t = int(row["frame_index"])
                    seen.add(t)
                    for obj, m in zip(row["outputs"]["out_obj_ids"], row["outputs"]["out_binary_masks"]):
                        key = str(int(obj))
                        if key not in packed:
                            packed[key] = np.zeros((n, h, (w + 7) // 8), dtype=np.uint8)
                        packed[key][t] = np.packbits(m.reshape(h, w), axis=-1)
        finally:
            model.handle_request({"type": "close_session", "session_id": session})
        if len(seen) != n:
            raise ValueError(f"Incomplete point_prompt ({name}) propagation: {len(seen)}/{n}")
        return packed


def _mask_seed_points(mask_2d: np.ndarray) -> tuple[list[list[float]], list[int]]:
    """Sample up to 2 interior positive seed points from a binary mask in normalized [0, 1] coords."""
    import cv2

    m = np.asarray(mask_2d, dtype=bool)
    h, w = m.shape
    if not m.any():
        return [], []
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
    pts = [[float((px + 0.5) / w), float((py + 0.5) / h)]]
    lbls = [1]
    return pts, lbls


def _track_point_specs_in_folder(
    model,
    frames: np.ndarray,
    directory: Path,
    point_specs: list[dict],
    folder: str,
) -> int:
    """Run isolated SAM 3 sessions for each point_spec inside an already-staged PNG folder, with OOM chunk fallback."""
    import gc

    import torch

    n, h, w = frames.shape[:3]
    done = 0
    for spec in point_specs:
        path = mask_file(directory, spec["key"])
        with file_lock(path.with_suffix(".lock")):
            if path.is_file():
                continue
            fi = max(0, min(n - 1, int(spec["frame_index"])))
            pts = [[float(x), float(y)] for x, y in spec["points"]]
            lbls = [int(v) for v in spec["point_labels"]]
            name = str(spec.get("name") or "point")
            packed: dict[str, np.ndarray] | None = None
            try:
                packed = _run_point_session(model, frames, fi, pts, lbls, folder=folder, name=name)
            except torch.cuda.OutOfMemoryError:
                packed = None
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if packed is None:
                # Bidirectional 1-frame-overlapping chunk fallback centered on `fi`
                for chunk in (80, 32, 16):
                    oom_chunk = False
                    out_arr = np.zeros((n, h, (w + 7) // 8), dtype=np.uint8)
                    try:
                        c0 = max(0, fi - chunk // 2)
                        c1 = min(n, c0 + chunk)
                        sub0 = _run_point_session(
                            model, frames[c0:c1], fi - c0, pts, lbls, folder=None, name=name
                        )
                        if "1" in sub0:
                            out_arr[c0:c1] = sub0["1"]
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        # Forward chunks [cur-1 : nxt]
                        cur = c1
                        while cur < n:
                            nxt = min(n, cur + chunk)
                            b_mask = np.unpackbits(out_arr[cur - 1], axis=-1)[:, :w].astype(bool)
                            s_pts, s_lbls = _mask_seed_points(b_mask)
                            if not s_pts:
                                break
                            sub_f = _run_point_session(
                                model, frames[cur - 1 : nxt], 0, s_pts, s_lbls, folder=None, name=name
                            )
                            if "1" in sub_f:
                                out_arr[cur:nxt] = sub_f["1"][1:]
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            cur = nxt
                        # Backward chunks [prv : cur+1]
                        cur = c0
                        while cur > 0:
                            prv = max(0, cur - chunk)
                            b_mask = np.unpackbits(out_arr[cur], axis=-1)[:, :w].astype(bool)
                            s_pts, s_lbls = _mask_seed_points(b_mask)
                            if not s_pts:
                                break
                            sub_b = _run_point_session(
                                model,
                                frames[prv : cur + 1],
                                cur - prv,
                                s_pts,
                                s_lbls,
                                folder=None,
                                name=name,
                            )
                            if "1" in sub_b:
                                out_arr[prv:cur] = sub_b["1"][:-1]
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            cur = prv
                        packed = {"1": out_arr}
                        break
                    except torch.cuda.OutOfMemoryError:
                        oom_chunk = True
                    if oom_chunk:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                if packed is None:
                    packed = {}
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **packed)
            tmp.replace(path)
            done += 1
    return done


def track_point_prompts(model, frames: np.ndarray, directory: Path, point_specs: list[dict]) -> int:
    """Track objects seeded/refined by interactive positive/negative points in normalized [0, 1] coords."""
    missing = [s for s in point_specs if not mask_file(directory, s["key"]).is_file()]
    if not missing:
        return 0
    with staged_frames_fast(frames) as folder, reuse_visual_features(model):
        _track_point_specs_in_folder(model, frames, directory, missing, folder)
    return len(missing)


def track_concepts_and_points(
    model,
    frames: np.ndarray,
    directory: Path,
    concepts: list[str],
    point_specs: list[dict],
) -> int:
    """Track text concepts and point prompts for the same video under ONE staged PNG folder and ONE
    backbone-only feature cache (each prompt still uses its own isolated start_session/close_session).
    """
    miss_c = [c for c in concepts if not mask_file(directory, c).is_file()]
    miss_p = [s for s in point_specs if not mask_file(directory, s["key"]).is_file()]
    if not miss_c and not miss_p:
        return 0
    with staged_frames_fast(frames) as folder, reuse_visual_features(model):
        for concept in miss_c:
            track_one(model, frames, directory, concept, folder=folder)
        if miss_p:
            _track_point_specs_in_folder(model, frames, directory, miss_p, folder)
    return len(miss_c) + len(miss_p)


def verify_checkpoint(cfg: Config | None = None) -> Path:
    c = cfg or load_config()
    ckpt = Path(os.environ.get("VCAP_SAM3_CHECKPOINT", str(c.sam3_checkpoint)))
    expected_sha = os.environ.get("VCAP_SAM3_SHA256", c.sam3_sha256)
    with ckpt.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected_sha:
            raise ValueError(f"SAM 3 checkpoint hash mismatch: {ckpt}")
    return ckpt


def _gpu_free_mib(gpu_id: int | str) -> int:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def load_sam3_model(cfg: Config | None = None, *, skip_hash_check: bool = False):
    c = cfg or load_config()
    ckpt = Path(os.environ.get("VCAP_SAM3_CHECKPOINT", str(c.sam3_checkpoint)))
    if not skip_hash_check:
        verify_checkpoint(c)
    from sam3.model_builder import build_sam3_video_predictor

    return build_sam3_video_predictor(checkpoint_path=str(ckpt), gpus_to_use=[0])


def unload_comfy_models(
    ports: list[int],
    *,
    gpu_ids: list[int | str] | tuple[int | str, ...] | None = None,
    target_vram_mib: int = 4096,
    wait_timeout_s: float = 15.0,
) -> dict[int, bool]:
    results: dict[int, bool] = {}
    for port in ports:
        try:
            r = requests.post(
                f"http://127.0.0.1:{port}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=15,
            )
            results[port] = r.ok
        except requests.RequestException:
            results[port] = False
    smi_cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    if gpu_ids:
        smi_cmd.insert(1, "--id=" + ",".join(str(g) for g in dict.fromkeys(gpu_ids)))
    deadline = time.monotonic() + wait_timeout_s
    while time.monotonic() < deadline:
        try:
            out = subprocess.check_output(smi_cmd, text=True, timeout=5)
            used = [int(x.strip()) for x in out.splitlines() if x.strip()]
            if used and all(u <= target_vram_mib for u in used):
                break
        except Exception:
            break
        time.sleep(0.5)
    return results


def _sam_pythonpath() -> str:
    roots = [
        REPO_ROOT / "src",
        REPO_ROOT / "work/sam3/deps",
        REPO_ROOT / "work/sam3/vendor/sam3",
    ]
    parts = [str(r) for r in roots if r.exists()]
    if existing := os.environ.get("PYTHONPATH", ""):
        parts.append(existing)
    return os.pathsep.join(parts)


class _SamWorkerHandle:
    def __init__(self, gpu_id: int | str, *, python_exe: str | None = None, cfg: Config | None = None):
        self.gpu_id: int | str = int(gpu_id) if str(gpu_id).isdigit() else str(gpu_id)
        self.python_exe = python_exe or os.environ.get("VCAP_SAM_PYTHON") or sys.executable
        self.cfg = cfg
        self.proc: subprocess.Popen | None = None
        self.load_seconds: float = 0.0
        self.jobs_completed: int = 0
        self._lock = threading.Lock()

    def start(self, timeout_s: float = 180.0) -> None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        env["PYTHONPATH"] = _sam_pythonpath()
        if self.cfg is not None:
            env.setdefault("VCAP_SAM3_CACHE", str(self.cfg.sam3_cache))
            env.setdefault("VCAP_SAM3_CHECKPOINT", str(self.cfg.sam3_checkpoint))
            env.setdefault("VCAP_SAM3_SHA256", str(self.cfg.sam3_sha256))
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            [self.python_exe, "-u", "-m", "vcap.sam3", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        msg = json.loads(self._readline(timeout_s))
        if not msg.get("ready"):
            raise RuntimeError(f"SAM 3 worker GPU {self.gpu_id} failed to start: {msg}")
        self.load_seconds = round(time.monotonic() - t0, 3)

    def _readline(self, timeout_s: float) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        out_box: list[str] = []
        th = threading.Thread(target=lambda: out_box.append(self.proc.stdout.readline()), daemon=True)
        th.start()
        th.join(timeout_s)
        if th.is_alive():
            raise TimeoutError(f"SAM 3 worker GPU {self.gpu_id} timed out after {timeout_s}s")
        line = out_box[0] if out_box else ""
        if not line:
            raise RuntimeError(
                f"SAM 3 worker GPU {self.gpu_id} exited unexpectedly (rc={self.proc.poll()})"
            )
        return line

    def request(self, payload: dict, timeout_s: float = 900.0) -> dict:
        with self._lock:
            assert self.proc is not None and self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            resp = json.loads(self._readline(timeout_s))
            if not resp.get("ok"):
                raise RuntimeError(f"SAM 3 worker GPU {self.gpu_id} error: {resp.get('error', 'unknown')}")
            self.jobs_completed += 1
            return resp

    def shutdown(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)


class PersistentSamPool:
    """Load-balanced pool of persistent warm SAM 3 workers (up to 2 per >=18 GiB GPU)."""

    def __init__(
        self,
        gpu_ids: list[int | str],
        *,
        python_exe: str | None = None,
        workers_per_gpu: int | None = None,
        max_workers: int | None = None,
        cfg: Config | None = None,
    ):
        self.gpu_ids: list[int | str] = [int(g) if str(g).isdigit() else str(g) for g in gpu_ids]
        self.python_exe = python_exe
        self.cfg = cfg
        if workers_per_gpu is None:
            env_w = os.environ.get("VCAP_SAM_WORKERS_PER_GPU")
            if env_w is not None:
                workers_per_gpu = max(1, int(env_w))
            else:
                min_free = min((_gpu_free_mib(g) for g in self.gpu_ids), default=0)
                workers_per_gpu = 2 if min_free >= 18000 else 1
        self.workers_per_gpu = max(1, int(workers_per_gpu))
        slots = [g for _ in range(self.workers_per_gpu) for g in self.gpu_ids]
        if max_workers is not None:
            slots = slots[: max(1, int(max_workers))]
        self._worker_gpu_slots = slots
        self.handles: list[_SamWorkerHandle] = []
        self._idle: queue.Queue[_SamWorkerHandle] = queue.Queue()
        self._closed = False
        self.load_count = 0

    @property
    def num_workers(self) -> int:
        return len(self.handles) or len(self._worker_gpu_slots)

    def start(self) -> "PersistentSamPool":
        # Verify checkpoint once in parent before parallel workers spawn (avoids N-way disk contention)
        verify_checkpoint(self.cfg)
        handles = [
            _SamWorkerHandle(g, python_exe=self.python_exe, cfg=self.cfg) for g in self._worker_gpu_slots
        ]
        with ThreadPoolExecutor(max_workers=max(1, len(handles))) as pool:
            for fut in [pool.submit(h.start) for h in handles]:
                fut.result()
        self.handles = handles
        self.load_count = len(handles)
        for h in handles:
            self._idle.put(h)
        return self

    def __enter__(self) -> "PersistentSamPool":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        with ThreadPoolExecutor(max_workers=max(1, len(self.handles))) as pool:
            list(pool.map(lambda h: h.shutdown(), self.handles))

    def _run_on_worker(self, payload: dict, timeout_s: float | None = None) -> dict:
        eff_timeout = (
            float(timeout_s)
            if timeout_s is not None
            else float(os.environ.get("VCAP_SAM3_TIMEOUT_S", "2400"))
        )
        handle = self._idle.get()
        try:
            return handle.request(payload, timeout_s=eff_timeout)
        finally:
            self._idle.put(handle)

    def track_source(self, frames: np.ndarray, concepts: list[str], cfg: Config | None = None) -> dict:
        directory = source_dir(frames, cfg)
        missing = [c for c in concepts if not mask_file(directory, c).is_file()]
        if not missing:
            return {"ok": True, "cached": True, "gpu_id": None, "seconds": 0.0, "tracked": 0}
        npy_path = shm_root() / f"vcap-sam3-src-{uuid.uuid4().hex}.npy"
        try:
            np.save(npy_path, np.ascontiguousarray(frames))
            return self._run_on_worker(
                {"cmd": "track_source", "npy_path": str(npy_path), "concepts": missing}
            )
        finally:
            npy_path.unlink(missing_ok=True)

    def track_points(self, frames: np.ndarray, point_specs: list[dict], cfg: Config | None = None) -> dict:
        directory = source_dir(frames, cfg)
        missing = [s for s in point_specs if not mask_file(directory, s["key"]).is_file()]
        if not missing:
            return {"ok": True, "cached": True, "gpu_id": None, "seconds": 0.0, "tracked": 0}
        npy_path = shm_root() / f"vcap-sam3-pts-{uuid.uuid4().hex}.npy"
        try:
            np.save(npy_path, np.ascontiguousarray(frames))
            return self._run_on_worker(
                {"cmd": "track_points", "npy_path": str(npy_path), "point_specs": missing}
            )
        finally:
            npy_path.unlink(missing_ok=True)

    def track_bundle(
        self,
        frames: np.ndarray,
        concepts: list[str],
        point_specs: list[dict],
        cfg: Config | None = None,
    ) -> dict:
        """Track missing text concepts + point prompts in one worker roundtrip sharing backbone/frame cache."""
        directory = source_dir(frames, cfg)
        miss_c = [c for c in concepts if not mask_file(directory, c).is_file()]
        miss_p = [s for s in point_specs if not mask_file(directory, s["key"]).is_file()]
        if not miss_c and not miss_p:
            return {"ok": True, "cached": True, "gpu_id": None, "seconds": 0.0, "tracked": 0}
        npy_path = shm_root() / f"vcap-sam3-bnd-{uuid.uuid4().hex}.npy"
        try:
            np.save(npy_path, np.ascontiguousarray(frames))
            return self._run_on_worker(
                {
                    "cmd": "track_bundle",
                    "npy_path": str(npy_path),
                    "concepts": miss_c,
                    "point_specs": miss_p,
                }
            )
        finally:
            npy_path.unlink(missing_ok=True)

    def track_ownership(self, frames: np.ndarray, concepts: list[str], dest_npz: Path) -> dict:
        npy_path = shm_root() / f"vcap-sam3-own-{uuid.uuid4().hex}.npy"
        try:
            np.save(npy_path, np.ascontiguousarray(frames))
            return self._run_on_worker(
                {
                    "cmd": "track_ownership",
                    "npy_path": str(npy_path),
                    "concepts": concepts,
                    "dest_npz": str(dest_npz),
                }
            )
        finally:
            npy_path.unlink(missing_ok=True)

    def stats(self) -> dict:
        return {
            "load_count": self.load_count,
            "workers": [
                {"gpu_id": h.gpu_id, "load_seconds": h.load_seconds, "jobs_completed": h.jobs_completed}
                for h in self.handles
            ],
        }


def _worker_main() -> None:
    proto_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    gpu_env = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    predictor = None
    try:
        t0 = time.monotonic()
        predictor = load_sam3_model(skip_hash_check=True)
        proto_out.write(
            json.dumps(
                {
                    "ready": True,
                    "cuda_visible_devices": gpu_env,
                    "load_seconds": round(time.monotonic() - t0, 3),
                }
            )
            + "\n"
        )
        proto_out.flush()
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            req = json.loads(raw)
            cmd = req.get("cmd")
            if cmd == "shutdown":
                break
            t_job = time.monotonic()
            try:
                frames = np.load(req["npy_path"], allow_pickle=False)
                if cmd == "track_points":
                    cache_dir = source_dir(frames)
                    tracked = track_point_prompts(predictor, frames, cache_dir, list(req["point_specs"]))
                elif cmd == "track_bundle":
                    cache_dir = source_dir(frames)
                    tracked = track_concepts_and_points(
                        predictor,
                        frames,
                        cache_dir,
                        list(req.get("concepts") or []),
                        list(req.get("point_specs") or []),
                    )
                elif cmd == "track_source":
                    cache_dir = source_dir(frames)
                    tracked = track_concepts(predictor, frames, cache_dir, list(req["concepts"]))
                elif cmd == "track_ownership":
                    # Avoid polluting the persistent source-video SAM 3 cache with one-off generated videos.
                    concepts = list(req["concepts"])
                    dest = Path(req["dest_npz"])
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(prefix="vcap-own-sam-", dir=shm_root()) as own_tmp:
                        own_dir = Path(own_tmp)
                        tracked = track_concepts(predictor, frames, own_dir, concepts)
                        packed = {}
                        for i, concept in enumerate(concepts):
                            with np.load(mask_file(own_dir, concept), allow_pickle=False) as masks:
                                packed.update({f"{i}_{key}": masks[key] for key in masks.files})
                        tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp.npz")
                        np.savez_compressed(tmp, **packed)
                        tmp.replace(dest)
                else:
                    raise ValueError(f"Unknown SAM worker command: {cmd!r}")
                proto_out.write(
                    json.dumps(
                        {
                            "ok": True,
                            "cmd": cmd,
                            "cuda_visible_devices": gpu_env,
                            "tracked": tracked,
                            "seconds": round(time.monotonic() - t_job, 3),
                        }
                    )
                    + "\n"
                )
                proto_out.flush()
            except Exception as exc:
                proto_out.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
                proto_out.flush()
    finally:
        if predictor is not None:
            try:
                predictor.shutdown()
            except Exception:
                pass
        proto_out.close()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
    else:
        raise SystemExit("Usage: python -m vcap.sam3 --worker")
