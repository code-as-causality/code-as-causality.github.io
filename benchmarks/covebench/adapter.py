"""Prepare CoVEBench inputs for both generators."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common.media import aligned_resolution, probe_video

COVEBENCH_HF_REPO = "NJU-LINK/CoVEBench"
COVEBENCH_HF_REV = "5770571e3673854fb8fc3c77ac7f99cc1e81f4c9"

DEFAULT_DATA_DIR = REPO_ROOT / "work/benchmarks/covebench/data"
DEFAULT_SRC_DIR = REPO_ROOT / "work/benchmarks/official/covebench"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "work/benchmarks/covebench/manifests"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results/benchmarks/covebench"


def _resolve_source_video(raw_path: str, data_dir: Path) -> Path | None:
    p = Path(raw_path)
    for cand in (
        p if p.is_absolute() else data_dir / p,
        data_dir / "data" / p.name,
        data_dir / p.name,
    ):
        if cand.is_file():
            return cand.resolve()
    return None


def setup_covebench(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    limit_videos: int = 0,
) -> dict[str, Any]:
    """Download the checklist and source clips at the pinned revision."""
    data_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download, snapshot_download

    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "work/hf"))
    checklist_path = data_dir / "checklist.json"
    if not checklist_path.is_file():
        hf_hub_download(
            COVEBENCH_HF_REPO,
            "checklist.json",
            repo_type="dataset",
            revision=COVEBENCH_HF_REV,
            local_dir=str(data_dir),
        )
    if limit_videos > 0:
        items = json.loads(checklist_path.read_text(encoding="utf-8"))[:limit_videos]
        needed = sorted({str(it["videoA_path"]) for it in items if it.get("videoA_path")})
        for rel in needed:
            if not (data_dir / rel).is_file():
                hf_hub_download(
                    COVEBENCH_HF_REPO,
                    rel,
                    repo_type="dataset",
                    revision=COVEBENCH_HF_REV,
                    local_dir=str(data_dir),
                )
    else:
        snapshot_download(
            COVEBENCH_HF_REPO,
            repo_type="dataset",
            revision=COVEBENCH_HF_REV,
            local_dir=str(data_dir),
            allow_patterns=["checklist.json", "data/*.mp4"],
            max_workers=6,
        )

    return {"benchmark": "covebench", "data_dir": str(data_dir)}


def build_covebench_manifest(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    manifest_out: Path | None = None,
    limit: int = 0,
    max_frames: int | None = None,
    require_sources: bool = False,
) -> Path:
    """Build a Code as Causality JSONL manifest from CoVEBench `checklist.json`."""
    checklist_path = data_dir / "checklist.json"
    if not checklist_path.is_file():
        raise FileNotFoundError(f"CoVEBench checklist not found: {checklist_path}. Run setup first.")

    items = json.loads(checklist_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for item in items:
        src = _resolve_source_video(str(item.get("videoA_path", "")), data_dir)
        if src is None:
            if require_sources:
                raise FileNotFoundError(f"Missing selected CoVEBench source: {item.get('videoA_path')}")
            continue
        meta = probe_video(src)
        w, h = aligned_resolution(meta.width, meta.height)
        tid = str(item["id"])
        rows.append(
            {
                "case": f"cove_{tid}",
                "task_id": tid,
                "video_id": tid,
                "benchmark": "CoVEBench",
                "track": "Compositional",
                "group": "CoVEBench",
                "subcategory": "MultiPoint",
                "video_path": str(src),
                "instruction": str(item.get("editing_instruction", "")).strip(),
                "start_offset": 0,
                "num_frames": min(max_frames, meta.num_frames) if max_frames is not None else None,
                "width": w,
                "height": h,
                "src_width": meta.width,
                "src_height": meta.height,
                "src_frames": meta.num_frames,
                "src_fps": round(meta.fps, 3),
            }
        )
        if limit > 0 and len(rows) >= limit:
            break

    if not rows:
        raise RuntimeError(f"No CoVEBench source videos resolved under {data_dir}")

    out_path = manifest_out or (
        DEFAULT_MANIFEST_DIR / (f"covebench_limit{limit}.jsonl" if limit else "covebench_full.jsonl")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return out_path
