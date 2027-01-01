"""Prepare PhyCoVE inputs for both generators."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common.media import aligned_resolution, probe_video

PHYCOVE_HF_REPO = "ccmoony/PhyCoVE"
PHYCOVE_HF_REV = "1a89d25bcd8ea64d1bb323612bbd5aca2c242c6e"
DEFAULT_DATA_DIR = REPO_ROOT / "work/benchmarks/phycove/data"
DEFAULT_SRC_DIR = REPO_ROOT / "work/benchmarks/official/phycove"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "work/benchmarks/phycove/manifests"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results/benchmarks/phycove"


def setup_phycove(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "real",
    limit_videos: int = 0,
) -> dict[str, Any]:
    """Fetch the requested split, reference clips and judge metadata."""
    resolved_data = data_dir.resolve()
    resolved_data.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download, snapshot_download

    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "work/hf"))
    splits = ["sim", "real"] if split == "all" else [split]
    downloaded = 0
    for sp in splits:
        prefix = "real/" if sp == "real" else ""
        man_rel = f"{prefix}benchmark_manifest.json"
        if not (resolved_data / man_rel).is_file():
            hf_hub_download(
                PHYCOVE_HF_REPO,
                man_rel,
                repo_type="dataset",
                revision=PHYCOVE_HF_REV,
                local_dir=str(resolved_data),
            )
        meta_rel = f"{prefix}metadata.jsonl"
        if not (resolved_data / meta_rel).is_file():
            hf_hub_download(
                PHYCOVE_HF_REPO,
                meta_rel,
                repo_type="dataset",
                revision=PHYCOVE_HF_REV,
                local_dir=str(resolved_data),
            )
        if limit_videos > 0:
            rem = max(0, limit_videos - downloaded)
            if rem == 0:
                continue
            edits = json.loads((resolved_data / man_rel).read_text(encoding="utf-8"))["edits"][:rem]
            for e in edits:
                for key in ("source_video", "edited_video"):
                    rel = e.get(key)
                    if not rel:
                        continue
                    full_rel = f"{prefix}{rel}"
                    if not (resolved_data / full_rel).is_file():
                        hf_hub_download(
                            PHYCOVE_HF_REPO,
                            full_rel,
                            repo_type="dataset",
                            revision=PHYCOVE_HF_REV,
                            local_dir=str(resolved_data),
                        )
                downloaded += 1
        else:
            allow = ["real/**"] if sp == "real" else None
            ignore = ["real/**"] if sp == "sim" else None
            snapshot_download(
                PHYCOVE_HF_REPO,
                repo_type="dataset",
                revision=PHYCOVE_HF_REV,
                allow_patterns=allow,
                ignore_patterns=ignore,
                local_dir=str(resolved_data),
                max_workers=6,
            )

    return {
        "benchmark": "phycove",
        "split": split,
        "data_dir": str(resolved_data),
        "sim_manifest": (resolved_data / "benchmark_manifest.json").is_file(),
        "real_manifest": (resolved_data / "real/benchmark_manifest.json").is_file(),
    }


def _load_phycove_tasks(
    data_dir: Path,
    split: str = "real",
    limit: int = 0,
    *,
    require_sources: bool = False,
) -> list[dict[str, Any]]:
    resolved = data_dir.resolve()
    splits = ["sim", "real"] if split == "all" else [split]
    tasks: list[dict[str, Any]] = []
    for sp in splits:
        base = resolved / "real" if sp == "real" else resolved
        man_path = base / "benchmark_manifest.json"
        if not man_path.is_file():
            raise FileNotFoundError(f"PhyCoVE {sp} manifest missing: {man_path}. Run setup first.")
        edits = json.loads(man_path.read_text(encoding="utf-8"))["edits"]
        for e in edits:
            src = base / e["source_video"]
            gt = base / e["edited_video"]
            if not src.is_file():
                if require_sources:
                    raise FileNotFoundError(f"Missing PhyCoVE {sp} source video: {src}")
                continue
            if require_sources and not gt.is_file():
                raise FileNotFoundError(f"Missing PhyCoVE {sp} edited ground truth: {gt}")
            gid = str(e["global_id"])
            tid = f"{sp}__{gid.replace('/', '__')}"
            prompts = e.get("prompts", {})
            q_prompt = (
                (prompts.get("quantitative") or {}).get("en")
                or (prompts.get("vague") or {}).get("en")
                or (prompts.get("qualitative") or {}).get("en")
                or ""
            )
            tasks.append(
                {
                    "task_id": tid,
                    "split": sp,
                    "global_id": gid,
                    "scene": str(e["scene"]),
                    "case_id": str(e["case_id"]),
                    "category": str(
                        e.get("interaction_category")
                        or e.get("category")
                        or e.get("physics_category")
                        or sp
                    ),
                    "edit_kind": str(e.get("kind") or e.get("edit_kind") or ""),
                    "applies_from_frame": int(e.get("applies_from_frame", 1)),
                    "video_path": str(src.resolve()),
                    "gt_path": str(gt.resolve()) if gt.is_file() else "",
                    "instruction": str(q_prompt).strip(),
                }
            )
            if limit > 0 and len(tasks) >= limit:
                return tasks
    return tasks


def build_phycove_manifest(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "real",
    manifest_out: Path | None = None,
    limit: int = 0,
    require_sources: bool = False,
) -> Path:
    tasks = _load_phycove_tasks(
        data_dir=data_dir, split=split, limit=limit, require_sources=require_sources
    )
    if not tasks:
        raise RuntimeError(f"No PhyCoVE source videos found under {data_dir} for split={split!r}")

    rows: list[dict[str, Any]] = []
    for t in tasks:
        src = Path(t["video_path"])
        meta = probe_video(src)
        # The released 4 s H3 API baseline returns 1344x768, 107 frames
        # for the 1280x720, 96-frame source (supp_models, generation settings).
        released_shape = (meta.width, meta.height, meta.num_frames) == (1280, 720, 96)
        w, h = (
            aligned_resolution(1344, 768) if released_shape else aligned_resolution(meta.width, meta.height)
        )
        rows.append(
            {
                "case": t["task_id"],
                "task_id": t["task_id"],
                "global_id": t["global_id"],
                "video_id": t["task_id"],
                "benchmark": "PhyCoVE",
                "h3_keep_model_length": released_shape,
                "track": t["split"],
                "group": t["scene"],
                "subcategory": t["edit_kind"] or t["category"],
                "video_path": str(src),
                "instruction": t["instruction"],
                "start_offset": 0,
                "width": w,
                "height": h,
                "src_width": meta.width,
                "src_height": meta.height,
                "src_frames": meta.num_frames,
                "src_fps": round(meta.fps, 3),
            }
        )

    out_path = manifest_out or (
        DEFAULT_MANIFEST_DIR
        / (f"phycove_{split}_limit{limit}.jsonl" if limit else f"phycove_{split}.jsonl")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return out_path
