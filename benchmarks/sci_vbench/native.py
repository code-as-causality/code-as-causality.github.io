"""Run the pinned sci_vbench evaluator and validate its reports."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from statistics import mean
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common.native_eval import (
    Evaluation,
    NativeSpec,
    link,
    load,
    require,
    save,
)
from benchmarks.sci_vbench.adapter import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    _split_filename,
    build_sci_vbench_manifest,
)

DEFAULT_VT_WEIGHTS_DIR = REPO_ROOT / "work/benchmarks/sci_vbench/weights/vbench"


def _vt_env() -> dict[str, str]:
    if os.environ.get("SCIVBENCH_VT_WEIGHTS_DIR") or os.environ.get("VBENCH_CACHE_DIR"):
        return {}
    if DEFAULT_VT_WEIGHTS_DIR.is_dir():
        return {"SCIVBENCH_VT_WEIGHTS_DIR": str(DEFAULT_VT_WEIGHTS_DIR)}
    return {}


def science_summary(folder, ids):
    return aggregate(
        ids,
        lambda key, n: load(folder / "parsed/model" / f"{key}_round_{n}.json")["scores"],
        lambda key: load(folder / "vt/model" / f"{key}.json")["VT"],
    )


def aggregate(ids, judge_score, vt_score):
    def in_range(value, low, high):
        return type(value) in (int, float) and low <= value <= high

    scores = {}
    axes = ("pg", "scc", "sc")
    for key in ids:
        rounds = [judge_score(key, n) for n in (1, 2, 3)]
        if not all(isinstance(r, dict) and in_range(r.get(d), 1, 5) for d in axes for r in rounds):
            raise ValueError(f"Invalid judge response for {key}")
        dims = {d: mean(r[d] for r in rounds) for d in axes}
        vt = vt_score(key)
        if not in_range(vt, 0, 1):
            raise ValueError(f"Invalid VT for {key}")
        scores[key] = {
            **dims,
            "VT": vt,
            "VT_1_to_5": 1 + 4 * vt,
            "Overall": (sum(dims.values()) + 1 + 4 * vt) / 4,
        }
    if not scores:
        raise ValueError("No Sci-VBench scores to aggregate")
    return {
        "videos": scores,
        "mean": {d: mean(s[d] for s in scores.values()) for d in next(iter(scores.values()))},
    }


def _preflight(repo: Path | None, data: Path, rows: list[dict[str, Any]], py: str) -> None:
    assert repo is not None
    require("OPENAI_BASE_URL", "OPENAI_API_KEY")
    subprocess.run(
        [py, "-m", "scivbench_eval.vt.weights", "--check"],
        cwd=repo,
        env={**os.environ, **_vt_env()},
        check=True,
    )


def evaluate(e: Evaluation) -> None:
    require("OPENAI_BASE_URL", "OPENAI_API_KEY")
    extra_env = _vt_env()
    ids = [row["video_id"] for row in e.rows]
    for row in e.rows:
        link(
            e.predictions[row["case"]],
            e.out / "videos/model" / (row["video_id"] + ".mp4"),
        )
    base = "scivbench_eval."
    e.run(
        "-m",
        base + "vt.run_vt",
        "--video_dir",
        e.out / "videos",
        "--output_dir",
        e.out / "vt",
        "--device",
        e.device,
        "--batch-size",
        32,
        **extra_env,
    )
    e.run(
        "-m",
        base + "judge.run_scoring",
        "--model",
        SPEC.judge,
        "--video_dir",
        e.out / "videos",
        "--rubric_file",
        e.data / _split_filename(e.split),
        "--output_dir",
        e.out / "judge",
        "--dimensions",
        "pg,scc,sc",
        "--num_rounds",
        3,
        "--max_tokens",
        32768,
        "--video_input_mode",
        "base64",
    )
    e.run(
        "-m",
        base + "judge.process_scores",
        "--src",
        e.out / "judge",
        "--dst",
        e.out / "parsed",
    )
    save(e.out / "paper_scores.json", science_summary(e.out, ids))


def summarize(out: Path) -> dict[str, Any]:
    f = out / "paper_scores.json"
    if not f.is_file():
        return {}
    data = load(f)
    return {"n_videos": len(data.get("videos", {})), **data.get("mean", {})}


SPEC = NativeSpec(
    key="sci_vbench",
    expected_count=150,
    default_data_dir=DEFAULT_DATA_DIR,
    default_results_dir=DEFAULT_RESULTS_DIR,
    default_split="testmini",
    split_counts={"full": 1253},
    judge="Qwen3.5-397B-A17B-GPTQ-Int4",
    build_manifest=lambda data, repo, out, split, limit: build_sci_vbench_manifest(
        data_dir=data, manifest_out=out, split=split, limit=limit
    ),
    preflight=_preflight,
    evaluate=evaluate,
    summarize=summarize,
)
