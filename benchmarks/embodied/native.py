"""Run the two pinned manipulation benchmarks with the suite's paired evaluator."""

import os
from functools import partial
from pathlib import Path

from benchmarks import REPO_ROOT
from benchmarks.common.native_eval import (
    NativeSpec,
    _check_render,
    check_ids,
    jsonl,
    link,
    load,
    save,
)
from benchmarks.common.runner import physical_gpu
from benchmarks.embodied.checkpoint import REV, ROOT
from benchmarks.embodied.tasks import DEFAULT_RESOLUTION_MODE, REVISIONS, rows_for


def validate_clips(e):
    for row in e.rows:
        _check_render(row, e.predictions[row["case"]], e.generator)


def rbench(e, *, model):
    validate_clips(e)
    script = Path(__file__).with_name("rbench_score.py")
    save(
        e.out / "clips.json",
        {row["task_id"]: str(e.predictions[row["case"]].resolve()) for row in e.rows},
    )
    e.run(
        script,
        e.repo,
        e.data / REVISIONS[e.key][2],
        e.out,
        RBENCH_JUDGE_MODEL=model,
        PYTHONPATH=f"{REPO_ROOT}:{REPO_ROOT}/src",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    check_ids([r["task_id"] for r in e.rows], load(e.out / "scores.json"))


def _checkpoint() -> Path:
    path = Path(os.environ.get("ROBOJUDGE_CKPT", ROOT)).resolve()
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Run bash benchmarks/robojudge/setup.sh to install {REV}")
    return path


def robojudge(e):
    validate_clips(e)
    script = e.repo / "code/evaluate_generation.py"
    videos = e.out / "videos"
    dest = e.out / "shared50"
    ckpt = _checkpoint()
    for row in e.rows:
        link(e.predictions[row["case"]].resolve(), videos / f"{row['task_id']}.mp4")
    partial = ["--allow-partial"] if len(e.rows) < 50 else []
    e.run(script, "prepare", "--videos-dir", videos, "--output", dest, *partial)
    env = {"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2", "FORCE_QWENVL_VIDEO_READER": "decord"}
    env["CUDA_VISIBLE_DEVICES"] = physical_gpu(e.device)
    e.run(script, "run", "--output", dest, "--ckpt", ckpt, *partial, **env)
    report = load(dest / "summary.json")
    check_ids([r["task_id"] for r in e.rows], [r["item_id"] for r in report["items"]])
    if report["parse_errors"] or report["valid_paired_count"] != len(e.rows):
        raise ValueError("Incomplete RoboJudge scores")
    save(e.out / "metrics.json", report["scores"])


def spec_for(key):
    def preflight(repo, data, rows, python):
        if key == "robojudge":
            _checkpoint()
        else:
            from vcap.codex import find_codex_binary

            find_codex_binary()

    def build(data, repo, path, split, limit):
        if split not in ("full", "pilot"):
            raise ValueError("Use full or pilot")
        tasks = rows_for(key, data, pilot=split == "pilot")
        return jsonl(path, tasks[:limit] if limit else tasks)

    judge_model = os.getenv("RBENCH_JUDGE_MODEL") or "gpt-6.1-sol"
    return NativeSpec(
        key=key,
        expected_count=50,
        default_resolution_mode=DEFAULT_RESOLUTION_MODE,
        preflight=preflight,
        default_split="full",
        split_counts={"pilot": 10},
        default_data_dir=REPO_ROOT / "work/benchmarks" / key / "data",
        default_results_dir=REPO_ROOT / "results/benchmarks" / key,
        evaluate=partial(rbench, model=judge_model) if key == "rbench" else robojudge,
        build_manifest=build,
        judge=f"{judge_model} (local ReVidgen rubric)"
        if key == "rbench"
        else f"HuggingFriends/RoboJudge-9B@{REV}",
        summarize=lambda out: load(out / "metrics.json"),
    )
