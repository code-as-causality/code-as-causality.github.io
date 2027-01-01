"""Prepare the 198 switch-frame tasks and both 30 fps reference takes."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common.download import download
from benchmarks.common.media import aligned_resolution, probe_video
from benchmarks.common.native_eval import jsonl

PIQ_GCS_BASE = "https://storage.googleapis.com/physics-iq-benchmark"
DEFAULT_DATA_DIR = REPO_ROOT / "work/benchmarks/physics_iq/data"
DEFAULT_SRC_DIR = REPO_ROOT / "work/benchmarks/official/physics_iq"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results/benchmarks/physics_iq"


def descriptions(repo: Path) -> list[dict[str, str]]:
    with (repo / "descriptions/descriptions_original.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    views = [row["scenario"].split("_", 1)[1] for row in rows]
    first = {view for view in views if "_take-1_" in view}
    second = {view.replace("_take-2_", "_take-1_") for view in views if "_take-2_" in view}
    if len(rows) != 396 or len(first) != 198 or first != second:
        raise ValueError("Physics-IQ requires two reference takes for each of 198 views")
    return rows


def reference(scenario: str) -> Path:
    number, name = scenario.split("_", 1)
    return Path("split-videos/testing/30FPS") / f"{number}_testing-videos_30FPS_{name}"


def inputs(scenario: str) -> tuple[Path, Path]:
    number, name = scenario.split("_", 1)
    slug = Path(name).stem.replace("_take-1_", "_")
    video = Path("split-videos/conditioning/24FPS") / f"{number}_conditioning-videos_24FPS_{name}"
    image = Path("switch-frames") / f"{number}_switch-frames_anyFPS_{slug}.jpg"
    return video, image


def setup_physics_iq(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    src_dir: Path = DEFAULT_SRC_DIR,
    split: str = "full",
    limit_videos: int = 0,
) -> dict[str, Any]:
    if split != "full" or limit_videos:
        raise ValueError("Physics-IQ requires the full split without --limit")
    files = []
    for row in descriptions(src_dir):
        scenario = row["scenario"]
        files.append(reference(scenario))
        if "_take-1_" in scenario:
            files.extend(inputs(scenario))

    def fetch(rel: Path) -> bool:
        return download(f"{PIQ_GCS_BASE}/{rel}", data_dir / rel)

    with ThreadPoolExecutor(max_workers=8) as pool:
        count = sum(pool.map(fetch, files))
    return {"benchmark": "physics_iq", "data_dir": str(data_dir), "fetched_files": count}


def build_physics_iq_manifest(
    data_dir: Path, src_dir: Path, manifest_out: Path, split: str, limit: int
) -> Path:
    if split != "full" or limit:
        raise ValueError("Physics-IQ requires all 198 views without --limit")
    rows = []
    for record in descriptions(src_dir):
        scenario = record["scenario"]
        test = data_dir / reference(scenario)
        if not test.is_file():
            raise FileNotFoundError(test)
        if "_take-1_" not in scenario:
            continue
        video_id = scenario.split("_", 1)[0]
        task_id = f"piq_{Path(scenario).stem}"
        instruction = record["description"].strip()
        src, switch = (data_dir / name for name in inputs(scenario))
        if not switch.is_file():
            raise FileNotFoundError(switch)
        meta = probe_video(src)
        w, h = aligned_resolution(meta.width, meta.height)
        entry: dict[str, Any] = {
            "case": task_id,
            "task_id": task_id,
            "video_id": video_id,
            "external_candidates": [Path(record["generated_video_name"]).stem],
            "benchmark": "Physics-IQ",
            "track": "Physics-I2V",
            "task_mode": "i2v",
            "cond_use_last_frame": True,
            "target_frames": 120,
            "gen_prompt": instruction,
            "vcap_edit_instruction": (
                f"From frame 2 onwards (keeping the initial switch frame at t=0 and static camera framing unchanged), "
                f"enforce physically accurate real-world continuation, momentum, gravity, "
                f"collisions, and surface contact for: {instruction}"
            ),
            "group": record["category"],
            "subcategory": record["scenario"],
            "video_path": str(src.resolve()),
            "instruction": instruction,
            "start_offset": 0,
            "width": w,
            "height": h,
            "src_width": meta.width,
            "src_height": meta.height,
            "src_frames": meta.num_frames,
            "src_fps": round(meta.fps, 3),
        }
        entry["cond_image_path"] = str(switch.resolve())
        rows.append(entry)
    return jsonl(manifest_out, rows)
