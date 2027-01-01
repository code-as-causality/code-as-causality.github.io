"""Prepare Sci-VBench inputs for both generators."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common.media import aligned_resolution, t2v_canvas

SCIVBENCH_HF_REPO = "Sci-VBench/Sci-VBench"
SCIVBENCH_HF_REV = "9bbe38132bff1d65be94f0ca5c0a37ba6aff8ea2"
H3_SEED = 20260803
H3_STEPS = 50
DEFAULT_DATA_DIR = REPO_ROOT / "work/benchmarks/sci_vbench/data"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "work/benchmarks/sci_vbench/manifests"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results/benchmarks/sci_vbench"


def _split_filename(split: str) -> str:
    if split == "testmini":
        return "testmini.jsonl"
    if split == "full":
        return "test.jsonl"
    raise ValueError(f"Unsupported Sci-VBench split {split!r}; choose 'testmini' or 'full'.")


def setup_sci_vbench(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "testmini",
    limit_videos: int = 0,
) -> dict[str, Any]:
    """Download `testmini.jsonl` (150) or `test.jsonl` (1,253) from HF."""
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "work/hf"))
    data_dir.mkdir(parents=True, exist_ok=True)
    fname = _split_filename(split)
    dst = data_dir / fname
    if not dst.is_file() or dst.stat().st_size == 0:
        cached = Path(
            hf_hub_download(SCIVBENCH_HF_REPO, fname, repo_type="dataset", revision=SCIVBENCH_HF_REV)
        )
        dst.write_bytes(cached.read_bytes())
    n_rows = sum(1 for ln in dst.read_text(encoding="utf-8").splitlines() if ln.strip())
    return {
        "benchmark": "sci_vbench",
        "split": split,
        "jsonl": str(dst),
        "n_tasks": n_rows,
        "limit_videos": limit_videos,
    }


def _load_sci_vbench_tasks(data_dir: Path, split: str = "testmini", limit: int = 0) -> list[dict[str, Any]]:
    fname = _split_filename(split)
    src = data_dir / fname
    if not src.is_file():
        raise FileNotFoundError(f"Missing {src}. Run bash benchmarks/sci_vbench/setup.sh --split {split}")
    tasks: list[dict[str, Any]] = []
    for ln in src.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        raw_id = str(rec.get("id", len(tasks))).strip()
        tid = raw_id if raw_id.startswith("scivb_") else f"scivb_{raw_id}"
        tasks.append(
            {
                "task_id": tid,
                "raw_id": str(rec.get("id", tid)),
                "domain": str(rec.get("domain", "")),
                "subject": str(rec.get("subject", "")),
                "instruction": str(rec.get("posted_prompt") or rec.get("prompt") or "").strip(),
            }
        )
        if limit > 0 and len(tasks) >= limit:
            break
    return tasks


def build_sci_vbench_manifest(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "testmini",
    manifest_out: Path | None = None,
    limit: int = 0,
    width: int = 1344,  # Exact upstream MiniMax-H3 setting in Sci-VBench-Videos/settings/*/MiniMax-H3.json
    height: int = 768,  # short_edge=768, 16:9 native canvas
    target_frames: int = 362,  # 15 s @ 24 fps, exact MiniMax-H3 17*21+5
) -> Path:
    tasks = _load_sci_vbench_tasks(data_dir=data_dir, split=split, limit=limit)
    if not tasks:
        raise RuntimeError(f"No Sci-VBench tasks loaded from {data_dir}")
    width, height = aligned_resolution(width, height)
    placeholder = t2v_canvas(data_dir, width, height)
    rows: list[dict[str, Any]] = []
    for t in tasks:
        rows.append(
            {
                "case": t["task_id"],
                "task_id": t["task_id"],
                "video_id": t["raw_id"],
                "benchmark": "Sci-VBench",
                "track": t["domain"] or split,
                "subcategory": t["subject"],
                "task_mode": "t2v",
                "target_frames": int(target_frames),
                "video_path": str(placeholder.resolve()),
                "gen_prompt": t["instruction"],
                "instruction": t["instruction"],
                "vcap_edit_instruction": (
                    f"Preserve the laboratory/experimental scene setup and enforce scientifically accurate "
                    f"mechanisms, physical/chemical state changes, and spatiotemporal continuity for: {t['instruction']}"
                ),
                "start_offset": 0,
                "width": int(width),
                "height": int(height),
                "src_width": int(width),
                "src_height": int(height),
                "src_frames": int(target_frames),
                "src_fps": 24.0,
            }
        )
    out = manifest_out or (
        DEFAULT_MANIFEST_DIR / f"sci_vbench_{split}{f'_limit{limit}' if limit else ''}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return out
