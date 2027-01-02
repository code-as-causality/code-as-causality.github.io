"""Run the pinned phycove evaluator and validate its reports."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import REPO_ROOT
from benchmarks.common.native_eval import (
    Evaluation,
    NativeSpec,
    check_ids,
    link,
    load,
    require,
    save,
)
from benchmarks.phycove.adapter import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    _load_phycove_tasks,
    build_phycove_manifest,
)

JUDGE_MODEL = os.getenv("PHYCOVE_JUDGE_MODEL") or "gpt-6-astra"
DEFAULT_I3D_CKPT = REPO_ROOT / "work/benchmarks/phycove/weights/i3d_torchscript.pt"


def _resolve_i3d_ckpt() -> str:
    explicit = os.environ.get("I3D_CKPT")
    if explicit:
        if not Path(explicit).is_file():
            raise FileNotFoundError(f"Missing I3D checkpoint for PhyCoVE: {explicit}")
        return explicit
    if DEFAULT_I3D_CKPT.is_file():
        return str(DEFAULT_I3D_CKPT)
    require("I3D_CKPT")
    return ""


def validate_metadata(data, rows):
    data = data.resolve()
    for split in {row["track"] for row in rows}:
        root = data / "real" if split == "real" else data
        with (root / "metadata.jsonl").open(encoding="utf-8") as stream:
            records = {r["id"]: r for r in map(json.loads, stream)}
        for row in rows:
            if row["track"] != split:
                continue
            entry = records[row["global_id"]]
            if (
                entry["prompt_quantitative_en"].strip() != row["instruction"]
                or (root / entry["source_file_name"]).resolve(strict=True) != Path(row["video_path"])
                or not (root / entry["file_name"]).is_file()
            ):
                raise ValueError(f"PhyCoVE judge metadata disagrees with {row['case']}")


def stage_inventory(e: Evaluation):
    assert e.repo is not None
    data = e.data.resolve()
    for split in ("sim", "real"):
        root = Path("real") if split == "real" else Path()
        release = e.out / "releases/PhyCoVE" / root
        release.mkdir(parents=True, exist_ok=True)
        if not any(row["track"] == split for row in e.rows):
            (release / "metadata.jsonl").touch()
            continue
        for name in ("scenes", "metadata.jsonl"):
            link(data / root / name, release / name)
    for task in _load_phycove_tasks(data, e.split, e.limit, require_sources=True):
        root = e.out / "predictions/PhyCoVE"
        if task["split"] == "real":
            root /= "real"
        link(
            e.predictions[task["task_id"]],
            root / "quantitative_en" / e.generator / "videos" / (task["global_id"] + ".mp4"),
        )
    judge = e.repo / "eval/judge"
    run = e.out / "run"
    run.mkdir()
    with (run / "manifest.json").open("w", encoding="utf-8") as fh:
        e.run(judge / "inventory.py", cwd=e.out, stdout=fh)
    rows = load(run / "manifest.json")
    check_ids(e.predictions, ["__".join([r["split"], r["scene"], r["case"]]) for r in rows])
    return rows


def _validate_selection(data: Path, rows: list[dict[str, Any]], limit: int) -> list[str]:
    validate_metadata(data, rows)
    excluded = ["CF", "Mask IoU"] + (["FVD"] if len(rows) == 1 else [])
    print("PhyCoVE unavailable metrics:", excluded, flush=True)
    return excluded


def _preflight(repo: Path | None, data: Path, rows: list[dict[str, Any]], py: str) -> None:
    require("OPENAI_API_KEY")
    _resolve_i3d_ckpt()


def evaluate(e: Evaluation) -> None:
    assert e.repo is not None
    require("OPENAI_API_KEY")
    i3d_ckpt = _resolve_i3d_ckpt()
    rows = stage_inventory(e)
    judge = e.repo / "eval/judge"
    run = e.out / "run"
    visual = e.repo / "eval/metrics/visual_fidelity"
    e.run(
        visual / "visual_fidelity.py",
        run,
        0,
        1,
        cwd=e.out,
        I3D_CKPT=i3d_ckpt,
        ONLY=",".join(e.predictions),
        PHYCOVE_ROOT=str(e.out / "releases/PhyCoVE"),
        PRED_ROOT="predictions/PhyCoVE/quantitative_en",
        PRED_ROOT_REAL="predictions/PhyCoVE/real/quantitative_en",
        EXTRA_MODELS="" if e.generator == "minimax_h3" else e.generator,
        OUTSUF="",
    )
    check_ids(
        e.predictions,
        [p.stem for p in (run / "quality_out").glob("*.json") if e.generator in load(p)],
    )
    if len(rows) > 1:
        e.run(visual / "visual_fidelity_agg.py", run, cwd=e.out)
    e.run(
        judge / "evaluate.py",
        "run/manifest.json",
        ".",
        "run/results",
        "--workers",
        3,
        cwd=e.out,
        PHYCOVE_JUDGE_MODEL=JUDGE_MODEL,
        PHYCOVE_JUDGE_EFFORT="medium",
    )
    e.run(judge / "merge_results.py", run, cwd=e.out)
    if load(run / "all_results.json")["completed_scores"] != 2 * len(rows):
        raise ValueError("Incomplete PhyCoVE PC or EA ratings")
    if len({r["split"] for r in rows}) == 2:
        e.run(judge / "aggregate_results.py", run, cwd=e.out)
    else:
        import runpy

        metrics = runpy.run_path(str(judge / "aggregate_results.py"))["detailed_metrics"]
        save(
            run / "split_metrics.json",
            metrics(load(run / "all_results.json")["videos"]),
        )


def summarize(out: Path) -> dict[str, Any]:
    run = out / "run"
    res: dict[str, Any] = {}
    if (run / "model_performance.json").is_file():
        perf = load(run / "model_performance.json").get("all_available", {})
        if perf:
            model = next(iter(perf))
            m = perf[model]
            res["judge"] = {
                "videos": m.get("videos"),
                "PC_mean": m.get("PC", {}).get("mean"),
                "EA_mean": m.get("EA", {}).get("mean"),
                "joint_pass_rate": m.get("joint", {}).get("pass_rate"),
            }
    elif (run / "split_metrics.json").is_file():
        m = load(run / "split_metrics.json")
        res["judge"] = {
            "videos": m.get("videos"),
            "PC_mean": m.get("PC", {}).get("mean"),
            "EA_mean": m.get("EA", {}).get("mean"),
            "joint_pass_rate": m.get("joint", {}).get("pass_rate"),
        }
    if (run / "quality_summary.json").is_file():
        q = load(run / "quality_summary.json")
        vids = q.get("videos") or []
        if vids:
            model = vids[0].get("model")
            mv = [r for r in vids if r.get("model") == model]
            res["visual"] = {
                "PSNR": float(np.nanmean([r["psnr"] for r in mv])),
                "SSIM": float(np.mean([r["ssim"] for r in mv])),
                "LPIPS": float(np.mean([r["lpips"] for r in mv])),
                "FVD": q.get("fvd", {}).get(model, {}).get("fvd"),
            }
    elif (run / "quality_out").is_dir():
        qfiles = sorted((run / "quality_out").glob("*.json"))
        if qfiles:
            rec = load(qfiles[0])
            models = [k for k in rec if k != "source"]
            if models:
                v = rec[models[0]]
                res["visual"] = {
                    "PSNR": v.get("psnr"),
                    "SSIM": v.get("ssim"),
                    "LPIPS": v.get("lpips"),
                    "FVD": None,
                }
    return res


SPEC = NativeSpec(
    key="phycove",
    expected_count=25,
    default_data_dir=DEFAULT_DATA_DIR,
    default_results_dir=DEFAULT_RESULTS_DIR,
    default_split="real",
    split_counts={"sim": 508, "all": 533},
    judge=f"{JUDGE_MODEL}/medium",
    validate_selection=_validate_selection,
    build_manifest=lambda data, repo, out, split, limit: build_phycove_manifest(
        data_dir=data, manifest_out=out, split=split, limit=limit, require_sources=True
    ),
    preflight=_preflight,
    evaluate=evaluate,
    summarize=summarize,
)
