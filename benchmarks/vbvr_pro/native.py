"""Run the pinned vbvr_pro evaluator and validate its reports."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from benchmarks.common.native_eval import (
    Evaluation,
    NativeSpec,
    check_ids,
    link,
    load,
)
from benchmarks.vbvr_pro.adapter import (
    DEFAULT_DATA_DIR,
    DEFAULT_H3_FRAMES,
    DEFAULT_RESULTS_DIR,
    build_vbvr_pro_manifest,
)


def evaluate(e: Evaluation) -> None:
    src = e.data / "VBVR-Pro-Bench-Video"
    for row in e.rows:
        rel = Path(row["external_candidates"][0])
        link(e.predictions[row["case"]], e.out / "model" / rel)
        slot = rel.with_suffix("")
        link(src / slot, e.out / "gt" / slot)
    e.run(
        "run_evaluation_video.py",
        "--model_path",
        e.out / "model",
        "--gt_base",
        e.out / "gt",
        "--output_dir",
        e.out,
        "--device",
        e.device,
    )
    samples = load(e.out / "model_vbvr_results.json")["samples"]
    check_ids(
        [r["external_candidates"][0] for r in e.rows],
        [f"{s['folder']}/{s['task_name']}/{s['video_file']}" for s in samples],
    )
    for sample in samples:
        if sample.get("error") or not sample["video_path"] or not math.isfinite(sample["score"]):
            raise RuntimeError(f"Invalid VBVR sample: {sample}")


def summarize(out: Path) -> dict[str, Any]:
    f = out / "all_models_summary.json"
    if not f.is_file():
        return {}
    data = load(f)
    return data.get("model", data)


SPEC = NativeSpec(
    key="vbvr_pro",
    expected_count=500,
    default_data_dir=DEFAULT_DATA_DIR,
    default_results_dir=DEFAULT_RESULTS_DIR,
    default_split="all",
    split_counts={"id": 250, "ood": 250},
    judge=None,
    build_manifest=lambda data, repo, out, split, limit, *, target_frames=DEFAULT_H3_FRAMES: (
        build_vbvr_pro_manifest(
            data_dir=data, manifest_out=out, split=split, limit=limit, target_frames=target_frames
        )
    ),
    evaluate=evaluate,
    summarize=summarize,
)
