"""Video I/O, H3 frame alignment, lossless RGB archiving, and atomic JSON helpers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import REPO_ROOT


def temp_dir() -> str | None:
    for key in ("VCAP_TMPDIR", "TMPDIR"):
        val = os.environ.get(key, "").strip()
        if val:
            p = Path(val)
            p.mkdir(parents=True, exist_ok=True)
            return str(p.resolve())
    return None


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rgb_hash(frames: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(frames))).hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def resolve_video_path(video_path: str | Path) -> Path:
    p = Path(video_path)
    if p.is_file():
        return p
    cand = REPO_ROOT / p
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Source video not found: {video_path}")


def load_source_rgb(
    video_path: str | Path,
    start_offset: int,
    num_frames: int | None,
    width: int,
    height: int,
    *,
    uniform_center_crop: bool = False,
) -> np.ndarray:
    if width <= 0 or height <= 0 or (width % 16 != 0) or (height % 16 != 0):
        raise ValueError(
            f"MiniMax-H3 16x16 Video VAE requires dimensions divisible by 16, got {width}x{height}"
        )
    path = resolve_video_path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    frames: list[np.ndarray] = []
    idx = 0
    end_idx = None if (num_frames is None or num_frames <= 0) else (start_offset + num_frames)
    try:
        while uniform_center_crop or end_idx is None or idx < end_idx:
            if not cap.grab():
                break
            if idx >= start_offset:
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                if uniform_center_crop:
                    h, w = bgr.shape[:2]
                    scale = max(width / w, height / h)
                    resized = cv2.resize(
                        bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LANCZOS4
                    )
                    top = (resized.shape[0] - height) // 2
                    left = (resized.shape[1] - width) // 2
                    resized = resized[top : top + height, left : left + width]
                else:
                    if bgr.shape[:2] == (height, width):
                        resized = bgr
                    else:
                        interp = (
                            cv2.INTER_LANCZOS4
                            if (width > bgr.shape[1] or height > bgr.shape[0])
                            else cv2.INTER_AREA
                        )
                        resized = cv2.resize(bgr, (width, height), interpolation=interp)
                frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
            idx += 1
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {path} (start_offset={start_offset})")
    if uniform_center_crop and num_frames and len(frames) > num_frames:
        sample_idxs = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
        frames = [frames[int(i)] for i in sample_idxs]
    elif (not uniform_center_crop) and num_frames and len(frames) != num_frames:
        raise RuntimeError(f"Expected {num_frames} frames from {path}, got {len(frames)}")
    return np.stack(frames, axis=0)


def load_reference_media(
    row: dict[str, Any],
    *,
    width: int | None = None,
    height: int | None = None,
    max_ref_frames: int = 8,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load optional OmniEdit/reference-conditioned image (`ref_image_path`) and video frames (`ref_video_path`).

    Returns `(ref_image_rgb_HWC_or_None, ref_frames_rgb_THWC_or_None)`.
    """
    ref_image: np.ndarray | None = None
    ref_frames: np.ndarray | None = None

    def _resize_fit(rgb: np.ndarray) -> np.ndarray:
        if width is None or height is None or width <= 0 or height <= 0:
            return rgb
        h, w = rgb.shape[:2]
        if (w, h) == (width, height):
            return rgb
        scale = min(width / float(max(1, w)), height / float(max(1, h)))
        if scale >= 1.0:
            return rgb
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    raw_img = row.get("ref_image_path") or row.get("reference_image_path")
    if not raw_img:
        ref_cand = row.get("reference_path")
        if ref_cand and str(ref_cand).lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
            raw_img = ref_cand
    if raw_img:
        p = Path(str(raw_img))
        if not p.is_file():
            cand = REPO_ROOT / p
            if cand.is_file():
                p = cand
        if p.is_file():
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None:
                ref_image = _resize_fit(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    raw_vid = row.get("ref_video_path") or row.get("reference_video_path")
    if not raw_vid:
        ref_cand = row.get("reference_path")
        if ref_cand and str(ref_cand).lower().endswith((".mp4", ".mov", ".webm", ".mkv", ".avi")):
            raw_vid = ref_cand
    if raw_vid:
        p = Path(str(raw_vid))
        if not p.is_file():
            cand = REPO_ROOT / p
            if cand.is_file():
                p = cand
        if p.is_file():
            cap = cv2.VideoCapture(str(p))
            all_fr: list[np.ndarray] = []
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total > 0 and max_ref_frames > 0:
                    idxs = np.rint(
                        np.linspace(0, max(0, total - 1), num=min(max_ref_frames, total))
                    ).astype(int)
                    for idx in idxs:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                        ok, bgr = cap.read()
                        if ok and bgr is not None:
                            all_fr.append(_resize_fit(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                else:
                    while True:
                        ok, bgr = cap.read()
                        if not ok or bgr is None:
                            break
                        all_fr.append(_resize_fit(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    if max_ref_frames > 0 and len(all_fr) > max_ref_frames:
                        idxs = np.linspace(0, len(all_fr) - 1, max_ref_frames, dtype=int)
                        all_fr = [all_fr[int(i)] for i in idxs]
            finally:
                cap.release()
            if all_fr:
                ref_frames = np.stack(all_fr, axis=0)

    return ref_image, ref_frames


def decode_video_rgb(video_path: Path, expected_n: int | None = None) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if expected_n is not None and len(frames) != expected_n:
        raise RuntimeError(f"Decoded {len(frames)} frames from {video_path}, expected {expected_n}")
    return np.stack(frames, axis=0)


def _fps_str(fps: int | float) -> str:
    return f"{float(fps):.4f}".rstrip("0").rstrip(".") or "24"


def save_lossless_rgb(frames_rgb: np.ndarray, out_path: Path, fps: int | float = 24) -> None:
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3 or frames_rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB frames in [T, H, W, 3]")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_rgb.shape
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            _fps_str(fps),
            "-i",
            "-",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            "-threads",
            "2",
            str(out_path),
        ],
        input=frames_rgb.tobytes(),
        check=True,
    )


def save_lossless_mask_mp4(frames_rgb: np.ndarray, out_path: Path, fps: int | float = 24) -> None:
    """Encode multi-channel control masks into a lossless planar-RGB MP4 (zero 4:2:0 chroma subsampling leakage)."""
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3 or frames_rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB mask frames in [T, H, W, 3]")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_rgb.shape
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        _fps_str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-qp",
        "0",
        "-pix_fmt",
        "gbrp",
        "-preset",
        "ultrafast",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
    ]
    with tempfile.TemporaryDirectory(prefix=".msk-", dir=out_path.parent) as tmp:
        encoded = Path(tmp) / out_path.name
        subprocess.run([*cmd, str(encoded)], input=frames_rgb.tobytes(), check=True)
        encoded.replace(out_path)


def save_mp4_rgb(
    frames_rgb: np.ndarray,
    out_path: Path,
    fps: int | float = 24,
    crf: str = "14",
    preset: str = "fast",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_rgb.shape
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        _fps_str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        crf,
        "-preset",
        preset,
        "-threads",
        "2",
        "-movflags",
        "+faststart",
    ]
    with tempfile.TemporaryDirectory(prefix=".enc-", dir=out_path.parent) as tmp:
        encoded = Path(tmp) / out_path.name
        subprocess.run([*cmd, str(encoded)], input=frames_rgb.tobytes(), check=True)
        encoded.replace(out_path)


def align_h3_frame_count(n: int) -> int:
    """Snap frame count up to MiniMax-H3's native 17k + 5 temporal VAE grid."""
    m = max(5, int(n))
    while m % 17 != 5:
        m += 1
    return m


def pad_frames_to_h3(frames_rgb: np.ndarray) -> tuple[np.ndarray, int]:
    orig_n = int(frames_rgb.shape[0])
    target_n = align_h3_frame_count(orig_n)
    if target_n == orig_n:
        return frames_rgb, orig_n
    pad = np.repeat(frames_rgb[-1:], target_n - orig_n, axis=0)
    return np.concatenate([frames_rgb, pad], axis=0), orig_n


def pad_mask_to_h3(mask_3d: np.ndarray, target_n: int) -> np.ndarray:
    orig_n = int(mask_3d.shape[0])
    if target_n < orig_n:
        raise ValueError(f"pad_mask_to_h3 target_n={target_n} < orig_n={orig_n}")
    if target_n == orig_n:
        return mask_3d
    pad = np.repeat(mask_3d[-1:], target_n - orig_n, axis=0)
    return np.concatenate([mask_3d, pad], axis=0)
