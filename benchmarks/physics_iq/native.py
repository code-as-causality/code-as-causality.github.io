"""Run the pinned physics_iq evaluator and validate its reports."""

from __future__ import annotations

import csv
import math
import os
import subprocess
from pathlib import Path
from typing import Any

from benchmarks.common.native_eval import (
    Evaluation,
    NativeSpec,
    link,
    load,
)
from benchmarks.physics_iq.adapter import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    build_physics_iq_manifest,
    descriptions,
    reference,
)


def _preflight(repo: Path | None, data: Path, rows: list[dict[str, Any]], py: str) -> None:
    subprocess.run([py, Path(__file__).with_name("check_writer.py")], check=True)


def evaluate(e: Evaluation) -> None:
    pairs = descriptions(e.repo)
    master = e.out / "descriptions.csv"
    with master.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    for record in pairs:
        file = reference(record["scenario"])
        link(e.data / file, e.out / "physics-IQ-benchmark" / file)
    for task in e.rows:
        link(
            e.predictions[task["task_id"]],
            e.out / "generated" / (task["external_candidates"][0] + ".mp4"),
        )
    e.run(
        "-m",
        "physiq.run_physics_iq",
        "--input_folders",
        e.out / "generated",
        "--descriptions_file",
        master,
        "--output_folder",
        e.out / "reports",
        "--benchmark_base_folder",
        e.out,
        "--original_physics_iq",
        "--n_process",
        os.getenv("PHYSICS_IQ_WORKERS", "2"),
    )
    report = load(e.out / "reports/physics-IQ-benchmark/results/generated_metrics.json")
    if not math.isfinite(report["final_score_origround"]):
        raise ValueError("Invalid original Physics-IQ score")


def summarize(out: Path) -> dict[str, Any]:
    f = out / "reports/physics-IQ-benchmark/results/generated_metrics.json"
    return load(f) if f.is_file() else {}


SPEC = NativeSpec(
    key="physics_iq",
    expected_count=198,
    default_data_dir=DEFAULT_DATA_DIR,
    default_results_dir=DEFAULT_RESULTS_DIR,
    default_split="full",
    judge=None,
    build_manifest=build_physics_iq_manifest,
    preflight=_preflight,
    evaluate=evaluate,
    summarize=summarize,
)
