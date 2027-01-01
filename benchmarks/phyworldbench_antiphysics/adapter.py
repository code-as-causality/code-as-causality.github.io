"""Prepare PhyWorldBench Anti-Physics inputs for both generators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common.media import aligned_resolution, t2v_canvas

DEFAULT_DATA_DIR = REPO_ROOT / "work/benchmarks/phyworldbench_antiphysics/data"
DEFAULT_SRC_DIR = REPO_ROOT / "work/benchmarks/official/phyworldbench_antiphysics"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "work/benchmarks/phyworldbench_antiphysics/manifests"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results/benchmarks/phyworldbench_antiphysics"

STYLE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Prompt", "Prompt_index", "simple"),
    ("Physics", "Physics_index", "physics"),
    ("Detailed", "Detailed_index", "detailed"),
)


def setup_phyworldbench_antiphysics(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    src_dir: Path = DEFAULT_SRC_DIR,
    limit_videos: int = 0,
) -> dict[str, Any]:
    """Extract the 105 `10. Anti-Physics` prompts + standards."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tasks_json = data_dir / "tasks.json"
    raw = json.loads((src_dir / "prompts-with-standard-and-index.json").read_text(encoding="utf-8"))
    anti = raw["10. Anti-Physics"]
    tasks: list[dict[str, Any]] = []
    for subcat, scenarios in anti.items():
        for sc in scenarios:
            basic = sc.get("Basic_Standards") or {}
            objs = basic.get("Objects") or []
            evt = str(basic.get("Event") or "")
            key_stds = list(sc.get("Key_Standards") or [])
            for text_key, idx_key, style_name in STYLE_PAIRS:
                pid = str(sc[idx_key])
                prompt_text = str(sc[text_key]).strip()
                tasks.append(
                    {
                        "task_id": f"pwb_anti_{pid.replace('-', '_')}",
                        "prompt_index": pid,
                        "subcategory": subcat,
                        "prompt_style": style_name,
                        "instruction": prompt_text,
                        "objects": objs,
                        "event": evt,
                        "key_standards": key_stds,
                    }
                )
    tasks_json.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "benchmark": "phyworldbench_antiphysics",
        "data_dir": str(data_dir),
        "src_dir": str(src_dir),
        "n_tasks": len(tasks),
        "limit_videos": limit_videos,
    }


def _load_pwb_tasks(data_dir: Path, split: str = "all", limit: int = 0) -> list[dict[str, Any]]:
    tasks_json = data_dir / "tasks.json"
    if not tasks_json.is_file():
        setup_phyworldbench_antiphysics(data_dir=data_dir)
    tasks: list[dict[str, Any]] = json.loads(tasks_json.read_text(encoding="utf-8"))
    sp = (split or "all").strip().lower()
    if sp not in ("all", "full"):
        tasks = [
            t
            for t in tasks
            if sp in (str(t.get("prompt_style", "")).lower(), str(t.get("subcategory", "")).lower())
            or sp in str(t.get("subcategory", "")).lower()
        ]
    if limit > 0:
        tasks = tasks[:limit]
    return tasks


def build_phyworldbench_antiphysics_manifest(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "all",
    manifest_out: Path | None = None,
    limit: int = 0,
    width: int = 1344,
    height: int = 768,
    target_frames: int = 124,  # 5 s @ 24 fps, exact MiniMax-H3 17*7+5 native HD
) -> Path:
    tasks = _load_pwb_tasks(data_dir=data_dir, split=split, limit=limit)
    if not tasks:
        raise RuntimeError(f"No PhyWorldBench Anti-Physics tasks found under {data_dir} (split={split!r}).")
    width, height = aligned_resolution(width, height)
    placeholder = t2v_canvas(data_dir, width, height)
    rows: list[dict[str, Any]] = []
    for t in tasks:
        rows.append(
            {
                "case": t["task_id"],
                "task_id": t["task_id"],
                "video_id": t["prompt_index"],
                "prompt_index": t["prompt_index"],
                "benchmark": "PhyWorldBench-AntiPhysics",
                "track": t["subcategory"],
                "subcategory": t["prompt_style"],
                "task_mode": "t2v",
                "target_frames": int(target_frames),
                "video_path": str(placeholder.resolve()),
                "gen_prompt": t["instruction"],
                "instruction": t["instruction"],
                "vcap_edit_instruction": (
                    "Preserve the visual scene setup and explicitly execute the anti-physics counterfactual "
                    f"phenomenon (overriding normal physical priors where instructed): {t['instruction']}"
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
        DEFAULT_MANIFEST_DIR / f"phyworldbench_antiphysics_{split}{f'_limit{limit}' if limit else ''}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return out
