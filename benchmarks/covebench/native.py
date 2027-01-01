"""Run the released CoVEBench evaluators on a complete selection of task IDs."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common.native_eval import Evaluation, NativeSpec, evaluator_python
from benchmarks.common.runner import gpu_ids, physical_gpu
from benchmarks.covebench.adapter import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    build_covebench_manifest,
)


def _auto_tp() -> str:
    n_gpus = len(gpu_ids())
    for cand in (8, 4, 2, 1):
        if n_gpus >= cand:
            return str(cand)
    return "1"


def _resolve_judge_path(repo: Path) -> str | None:
    if os.environ.get("COVEBENCH_JUDGE_PATH"):
        return os.environ["COVEBENCH_JUDGE_PATH"]
    for cand in (
        REPO_ROOT / "work/benchmarks/covebench/weights/hf/subjective_judge",
        repo / "weights/hf/subjective_judge",
    ):
        if cand.is_dir():
            return str(cand)
    return None


def _judge_python() -> str:
    default = REPO_ROOT / "work/benchmarks/covebench/judge-env/bin/python"
    return os.getenv("COVEBENCH_JUDGE_PYTHON", str(default))


def _preflight(repo, data, rows, python):
    checkpoint = repo / "weights/dover/DOVER_plus_plus_state_dict.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError("Run bash benchmarks/covebench/setup.sh to install DOVER++")
    if not Path(_judge_python()).is_file():
        raise FileNotFoundError("Run bash benchmarks/covebench/setup.sh to install the vLLM judge")
    custom = os.getenv("COVEBENCH_JUDGE_PATH")
    if custom and not Path(custom).is_dir():
        raise FileNotFoundError(custom)


def evaluate(e: Evaluation) -> None:
    data_dir, repo, results_dir, device = e.data, e.repo, e.out, e.device
    predictions = e.predictions
    items = json.loads((data_dir / "checklist.json").read_text(encoding="utf-8"))
    by_id = {str(item["id"]): item for item in items}
    selected = [by_id[row["task_id"]] for row in e.rows]
    results_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="official-", dir=results_dir)).resolve()
    edited = work / "edited"
    edited.mkdir()
    for item in selected:
        tid = str(item["id"])
        pred = predictions[f"cove_{tid}"]
        if not pred or not Path(pred).is_file() or not (data_dir / item["videoA_path"]).is_file():
            raise ValueError(f"Missing CoVEBench source or prediction for task {tid}")
        (edited / f"{tid}.mp4").symlink_to(Path(pred).resolve())
    checklist = work / "checklist.json"
    checklist.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
    python = evaluator_python("covebench")
    if not Path(python).is_file():
        raise FileNotFoundError(
            f"Set COVEBENCH_PYTHON to the official evaluator interpreter or run bash benchmarks/covebench/setup.sh ({python})"
        )
    args = [
        "--source-dir",
        str(data_dir.resolve()),
        "--edited-dir",
        str(edited),
        "--checklist",
        str(checklist),
    ]
    metrics = ["AES", "TQ", "MSM", "SSIM", "MF", "VQR"]
    mask_root = os.environ.get("COVEBENCH_SOURCE_MASK_ROOT")
    mask_args = []
    if mask_root:
        metrics.append("SRC")
        mask_args = ["--source-mask-root", str(Path(mask_root).resolve())]
    filters = {"MF": "mf_ssim_exclude_indices.txt", "SSIM": "ssim_exclude_indices.txt"}
    exclusions = {
        m: set((repo / "configs/filters" / f).read_text(encoding="utf-8").split())
        for m, f in filters.items()
    }
    ids = {str(i["id"]) for i in selected}
    enabled = [m for m in metrics if not ids.issubset(exclusions.get(m, set()))]
    subprocess.run(
        [
            python,
            Path(__file__).with_name("objective.py"),
            "cuda:" + physical_gpu(device),
            *args,
            "--metrics",
            ",".join(enabled),
            "--device",
            device,
            "--output-csv",
            str(work / "objective.csv"),
            *mask_args,
        ],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo / "src")},
        check=True,
    )
    judge_args = ["--tensor-parallel-size", os.environ.get("COVEBENCH_TP") or _auto_tp()]
    judge_path = _resolve_judge_path(repo)
    if judge_path:
        judge_args += ["--model-path", judge_path]
    subprocess.run(
        [
            _judge_python(),
            "scripts/run_subjective.py",
            *args,
            *judge_args,
            "--output-csv",
            str(work / "subjective.csv"),
        ],
        cwd=repo,
        check=True,
    )
    with (work / "subjective.csv").open(encoding="utf-8") as fh:
        summary = {k: float(v) if v else None for k, v in next(csv.DictReader(fh)).items()}
    judged = json.loads((work / "subjective_work/checklist_evaluated.json").read_text(encoding="utf-8"))
    if (
        len(judged) != len(selected)
        or {str(item["id"]) for item in judged} != {str(item["id"]) for item in selected}
        or any(
            q.get("model_answer") is None
            for item in judged
            for g in item["evaluation_groups"]
            for q in g["questions"]
        )
    ):
        raise ValueError(f"Incomplete CoVEBench checklist answers in {work}")
    with (work / "objective_with_task_id.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != len(selected) or {r["task_id"] for r in rows} != {str(i["id"]) for i in selected}:
        raise ValueError(f"Incomplete objective task coverage in {work}")
    for metric in enabled:
        excluded = exclusions.get(metric, set())
        for row in rows:
            if not row.get(metric) and row["task_id"] in excluded:
                continue
            if not row.get(metric) or not math.isfinite(float(row[metric])):
                raise ValueError(f"Missing {metric} for task {row['task_id']} in {work}")
    if not summary or any(v is not None and not math.isfinite(v) for v in summary.values()):
        raise ValueError(f"Invalid subjective scores in {work}")


def summarize(out: Path) -> dict[str, Any]:
    dirs = sorted(out.glob("official-*"))
    if not dirs:
        return {}
    work = dirs[-1]
    res: dict[str, Any] = {"report_dir": str(work)}
    for name in ("objective", "subjective"):
        csv_p = work / f"{name}.csv"
        if csv_p.is_file():
            with csv_p.open(encoding="utf-8-sig") as fh:
                rows = list(csv.DictReader(fh))
            # Upstream writes one objective row per task, but one subjective row
            # per model. Filtered objective cells are blank, not zero.
            if not rows or (name == "subjective" and len(rows) != 1):
                raise ValueError(f"Unexpected row count in {csv_p}")
            parsed: dict[str, float | None] = {}
            counts = {}
            for k in rows[0]:
                values = [float(r[k]) for r in rows if r[k] not in (None, "")]
                parsed[k] = mean(values) if values else None
                counts[k] = len(values)
            if name == "objective":
                res["objective_counts"] = counts
            res[name] = parsed
    return res


SPEC = NativeSpec(
    key="covebench",
    expected_count=626,
    default_data_dir=DEFAULT_DATA_DIR,
    default_results_dir=DEFAULT_RESULTS_DIR,
    default_split="all",
    judge="Qwen/Qwen3.5-122B-A10B",
    build_manifest=lambda data, repo, out, split, limit: build_covebench_manifest(
        data_dir=data, manifest_out=out, limit=limit, require_sources=True
    ),
    validate_selection=lambda data, rows, limit: (
        None if os.getenv("COVEBENCH_SOURCE_MASK_ROOT") else ["SRC"]
    ),
    preflight=_preflight,
    evaluate=evaluate,
    summarize=summarize,
)
