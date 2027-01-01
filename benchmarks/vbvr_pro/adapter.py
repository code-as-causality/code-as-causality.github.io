"""Prepare VBVR-Pro-Bench inputs for both generators."""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path
from typing import Any

import cv2

from benchmarks import REPO_ROOT
from benchmarks.common.media import aligned_resolution, probe_video

VBVR_HF_REPO = "Video-Reason/VBVR-Pro-Bench"
VBVR_HF_REV = "fee09ecc6dcf78f44622cb7d80dc578e07ccf804"
VBVR_ARCHIVE = "VBVR-Pro-Bench-Video.tar.gz"
DEFAULT_H3_FRAMES = 124
DEFAULT_DATA_DIR = REPO_ROOT / "work/benchmarks/vbvr_pro/data"
DEFAULT_SRC_DIR = REPO_ROOT / "work/benchmarks/official/vbvr_pro"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "work/benchmarks/vbvr_pro/manifests"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results/benchmarks/vbvr_pro"


def _ensure_cond_mp4(first_frame: Path, out_mp4: Path, fps: float = 24.0) -> Path:
    if out_mp4.is_file() and out_mp4.stat().st_size > 1000:
        return out_mp4
    img = cv2.imread(str(first_frame))
    if img is None:
        raise RuntimeError(f"Failed to read VBVR first_frame: {first_frame}")
    h, w = img.shape[:2]
    w2, h2 = max(32, (w // 2) * 2), max(32, (h // 2) * 2)
    if (w2, h2) != (w, h):
        img = cv2.resize(img, (w2, h2))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
    if not vw.isOpened():
        raise RuntimeError(f"Cannot write {out_mp4}")
    for _ in range(12):
        vw.write(img)
    vw.release()
    return out_mp4


def _normalize_split(split: str) -> list[str]:
    folders = {"id": "In-Domain_50", "ood": "Out-of-Domain_50"}
    return list(folders.values()) if split == "all" else [folders[split]]


def setup_vbvr_pro(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    src_dir: Path = DEFAULT_SRC_DIR,
    limit_videos: int = 0,
) -> dict[str, Any]:
    """Download VBVR-Pro-Bench-Video.tar.gz from HF."""
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "work/hf"))
    data_dir.mkdir(parents=True, exist_ok=True)
    extracted = data_dir / "VBVR-Pro-Bench-Video"
    if not (extracted / "In-Domain_50").is_dir() or not (extracted / "Out-of-Domain_50").is_dir():
        archive = Path(
            hf_hub_download(VBVR_HF_REPO, VBVR_ARCHIVE, repo_type="dataset", revision=VBVR_HF_REV)
        )
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(path=data_dir, filter="data")

    def count_tasks(name: str) -> int:
        return sum(path.is_dir() for path in (extracted / name).iterdir())

    return {
        "benchmark": "vbvr_pro",
        "data_dir": str(extracted),
        "src_dir": str(src_dir),
        "id_tasks": count_tasks("In-Domain_50"),
        "ood_tasks": count_tasks("Out-of-Domain_50"),
        "limit_videos": limit_videos,
    }


def load_vbvr_pro_tasks(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "all",
    limit: int = 0,
) -> list[dict[str, Any]]:
    root = data_dir / "VBVR-Pro-Bench-Video"
    splits = _normalize_split(split)
    tasks: list[dict[str, Any]] = []
    for sp in splits:
        sp_dir = root / sp
        if not sp_dir.is_dir():
            continue
        for task_dir in sorted(sp_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            tname = task_dir.name
            for inst_dir in sorted(task_dir.iterdir()):
                if not inst_dir.is_dir() or len(inst_dir.name) != 5 or not inst_dir.name.isdigit():
                    continue
                ff = inst_dir / "first_frame.png"
                ptxt = inst_dir / "prompt.txt"
                if not (ff.is_file() and ptxt.is_file()):
                    continue
                prompt = ptxt.read_text(encoding="utf-8", errors="ignore").strip()
                short_slug = tname.replace("_data-generator", "")
                tasks.append(
                    {
                        "task_id": f"vbvr_{short_slug}_{inst_dir.name}",
                        "task_name": tname,
                        "short_name": short_slug,
                        "sample_idx": inst_dir.name,
                        "split": sp,
                        "first_frame": str(ff.resolve()),
                        "instruction": prompt,
                    }
                )
                if limit > 0 and len(tasks) >= limit:
                    return tasks
    return tasks


def build_vbvr_pro_manifest(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "all",
    manifest_out: Path | None = None,
    limit: int = 0,
    target_frames: int = DEFAULT_H3_FRAMES,
) -> Path:
    if not 5 <= target_frames <= 3600 or target_frames % 17 != 5:
        raise ValueError("Use an H3 length of 17k+5 frames within the ComfyUI node range (5 to 3600)")
    # The release gives only the first image and prompt as inference inputs.
    tasks = load_vbvr_pro_tasks(data_dir=data_dir, split=split, limit=limit)
    if not tasks:
        raise RuntimeError(f"No VBVR-Pro tasks found under {data_dir}. Run setup_vbvr_pro() first.")
    cond_dir = data_dir / "_cond_mp4"
    rows: list[dict[str, Any]] = []
    for t in tasks:
        cond_mp4 = _ensure_cond_mp4(Path(t["first_frame"]), cond_dir / f"{t['task_id']}.mp4")
        meta = probe_video(cond_mp4)
        w, h = aligned_resolution(meta.width, meta.height, long_side=1024, short_side=1024)
        rows.append(
            {
                "case": t["task_id"],
                "task_id": t["task_id"],
                "video_id": f"{t['short_name']}_{t['sample_idx']}",
                "external_candidates": [
                    f"{t['split']}/{t['task_name']}/{t['sample_idx']}.mp4",
                    f"{t['task_name']}/{t['sample_idx']}.mp4",
                    f"{t['task_name']}_{t['sample_idx']}.mp4",
                ],
                "benchmark": "VBVR-Pro",
                "track": t["split"],
                "subcategory": t["short_name"],
                "task_mode": "i2v",
                "cond_use_last_frame": False,
                "target_frames": int(target_frames),
                "video_path": str(cond_mp4.resolve()),
                "cond_image_path": t["first_frame"],
                "conditioning_image": t["first_frame"],
                "gen_prompt": t["instruction"],
                "instruction": t["instruction"],
                "vcap_edit_instruction": (
                    "From frame 2 onwards (keeping frame 1's initial puzzle/scene layout unchanged), "
                    f"compute the exact deterministic visual-reasoning solution step by step and render it cleanly: {t['instruction']}"
                ),
                "start_offset": 0,
                "width": w,
                "height": h,
                "src_width": meta.width,
                "src_height": meta.height,
                "src_frames": int(target_frames),
                "src_fps": 24.0,
            }
        )
    out = manifest_out or (
        DEFAULT_MANIFEST_DIR / f"vbvr_pro_{split}{f'_limit{limit}' if limit else ''}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return out
