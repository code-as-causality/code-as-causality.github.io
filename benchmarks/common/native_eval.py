"""Stage predictions, run a pinned evaluator and check paired results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common import runner
from benchmarks.upstream import PINS, checkout


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load(path: Path) -> Any:
    return json.loads(read(path))


def save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def link(src: Path | str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(Path(src).resolve(strict=True))


def check_ids(expected: Any, actual: Any) -> None:
    expected_list, actual_list = list(expected), list(actual)
    if (
        not expected_list
        or len(set(expected_list)) != len(expected_list)
        or sorted(expected_list) != sorted(actual_list)
    ):
        raise ValueError(
            f"Duplicate or mismatched cases. Expected {len(expected_list)}, got {len(actual_list)}. "
            f"Missing {sorted(set(expected_list) - set(actual_list))[:5]}"
        )


def require(*names: str) -> None:
    missing = [k for k in names if not os.getenv(k)]
    if missing:
        raise ValueError(f"Missing evaluator settings: {', '.join(missing)}")


def evaluator_python(key: str) -> str:
    override = os.getenv(key.upper() + "_PYTHON")
    if override:
        return override
    env = REPO_ROOT / "work/benchmarks" / key / "env"
    return str(env / ("python" if (env / "python").is_file() else "bin/python"))


@dataclass
class Evaluation:
    key: str
    repo: Path
    out: Path
    data: Path
    split: str
    limit: int
    device: str
    rows: list[dict[str, Any]]
    predictions: dict[str, Path]
    generator: str = "external"

    def run(self, *args: Any, cwd: Path | None = None, stdout: Any = None, **env: str) -> None:
        python = evaluator_python(self.key)
        base_py_path = str(self.repo)
        subprocess.run(
            [python, *map(str, args)],
            check=True,
            cwd=cwd or self.repo,
            stdout=stdout,
            env={**os.environ, "PYTHONPATH": base_py_path, **env},
        )


def configured_script(source: Path, target: Path, substitutions: dict[str, str]) -> Path:
    """Apply checked substitutions in an isolated copy without mutating the pinned checkout."""
    code = read(source)
    for token, expression in substitutions.items():
        if token not in code:
            raise ValueError(f"{source} has no placeholder {token}")
        code = code.replace(token, expression)
    target.write_text(code, encoding="utf-8")
    return target


def verify_pair(
    left: Path, right: Path, *, allow_external: bool = False, selection_only: bool = False
) -> dict[str, Any]:
    """Compare inputs and protocol for completed runs or dry-run selections."""
    filename = "selection.json" if selection_only else "complete.json"
    reports = [load(d / filename) for d in (left, right)]
    generators = [r["generator"] for r in reports]
    if generators != ["minimax_h3", "vcap"] and not (
        allow_external and generators == ["external", "external"]
    ):
        raise ValueError("Expected MiniMax H3 followed by Code as Causality")
    for r in reports:
        if not r["cases"] or len(set(r["cases"])) != len(r["cases"]):
            raise ValueError("Empty or duplicate case IDs")
    for field in (
        "benchmark",
        "split",
        "cases",
        "revision",
        "judge",
        "seed",
        "steps",
        "scope",
        "excluded",
        "config",
        "config_sha256",
        "planner",
        "version",
        "h3_mode",
        "resolution_mode",
        "h3_prompt_mode",
    ):
        if reports[0].get(field) != reports[1].get(field):
            raise ValueError(f"Paired evaluations differ in {field}")
    if (left / "manifest.jsonl").read_bytes() != (right / "manifest.jsonl").read_bytes():
        raise ValueError("Paired inputs differ")
    return {
        "minimax_h3": str(left),
        "vcap": str(right),
        "cases": len(reports[0]["cases"]),
    }


def _check_render(row: dict[str, Any], prediction: Path, generator: str) -> None:
    """Check the actual encoded clip before paying for evaluation."""
    from benchmarks.common.media import probe_video
    from vcap.video_io import align_h3_frame_count

    meta = probe_video(prediction)
    if row.get("task_mode") in ("i2v", "t2v"):
        frames = row["target_frames"]
        fps = 24.0
    else:
        frames = row.get("num_frames") or row["src_frames"]
        fps = row["src_fps"]
        if generator == "minimax_h3" and row.get("h3_keep_model_length"):
            frames = align_h3_frame_count(frames)
    expected = (row["width"], row["height"], frames)
    if (meta.width, meta.height, meta.num_frames) != expected or abs(meta.fps - fps) >= 0.01:
        raise ValueError(f"{prediction}: expected {expected} at {fps} fps, got {meta}")


@dataclass
class NativeSpec:
    """Self-contained specification owned by a single benchmark package."""

    key: str
    expected_count: int
    default_data_dir: Path
    default_results_dir: Path
    evaluate: Callable[[Evaluation], None]
    build_manifest: Callable[[Path, Path, Path, str, int], Path]
    default_split: str = "all"
    default_resolution_mode: str = "native_768p"
    split_counts: dict[str, int] | None = None
    judge: str | None = None
    validate_selection: Callable[[Path, list[dict[str, Any]], int], list[str] | None] | None = None
    preflight: Callable[[Path, Path, list[dict[str, Any]], str], None] | None = None
    summarize: Callable[[Path], dict[str, Any]] | None = None


@dataclass(frozen=True)
class Selection:
    out: Path
    metadata: dict
    rows: list[dict]
    predictions: dict[str, Path] | None


def select(
    spec: NativeSpec, args: argparse.Namespace, repo: Path, arm: str, label: str, predictions: Path | None
) -> Selection:
    """Record exactly which inputs and settings will be scored before starting a GPU."""
    data = args.data_dir.resolve()
    parent = args.results_dir.resolve() / "upstream"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=label + "-", dir=parent))
    manifest = spec.build_manifest(data, repo, out / "manifest.jsonl", args.split, args.limit)
    rows = [json.loads(line) for line in read(manifest).splitlines() if line.strip()]
    ids = [r["case"] for r in rows]
    check_ids(ids, ids)
    counts = {spec.default_split: spec.expected_count, **(spec.split_counts or {})}
    expected = args.limit or counts.get(args.split)
    if expected and len(rows) != expected:
        raise ValueError(f"Incomplete {spec.key} {args.split} selection: {len(rows)} of {expected}")
    for case in ids:
        if not case or case in (".", "..") or Path(case).name != case:
            raise ValueError(f"Invalid case identifier {case!r}")

    metadata = {
        "benchmark": spec.key,
        "split": args.split,
        "cases": ids,
        "revision": PINS[spec.key]["commit"],
        "judge": spec.judge,
        "generator": "external" if predictions else arm,
        "run_label": label,
        "seed": None if predictions else args.seed,
        "steps": None if predictions else args.h3_steps,
        "config": None if predictions else "config.yaml",
        "scope": "full" if not args.limit and args.split in ("all", "full") else "selection",
    }
    if spec.validate_selection:
        excluded = spec.validate_selection(data, rows, args.limit)
        if excluded:
            metadata["excluded"] = excluded
    if not predictions:
        from vcap.config import load_config

        config = load_config()
        if config.fps != 24:
            raise ValueError("MiniMax H3 requires a 24 fps model clock")
        metadata.update(
            config_sha256=sha256(config.config_path.read_bytes()).hexdigest(),
            version=config.version,
            h3_prompt_mode=args.h3_prompt_mode,
            resolution_mode=(os.getenv("VCAP_RESOLUTION_MODE") or spec.default_resolution_mode).strip().lower(),
            planner={
                "model": config.codex_model,
                "effort": config.codex_effort,
                "perception_model": config.codex_perception_model or config.codex_model,
                "perception_effort": config.codex_perception_effort or config.codex_effort,
                "critic_model": config.codex_critic_model or config.codex_model,
                "critic_effort": config.codex_critic_effort or config.codex_effort,
            },
            h3_mode="auto",
        )
    save(out / "selection.json", metadata)
    print(
        f"{spec.key}: {len(ids)} cases, evaluator {metadata['revision']}, "
        f"judge {spec.judge}, seed {metadata['seed']}, H3 steps {metadata['steps']}, {out}",
        flush=True,
    )
    files = runner.external_predictions(rows, predictions) if predictions else None
    if files:
        save(out / "predictions.json", {case: str(file.resolve()) for case, file in files.items()})
    return Selection(out, metadata, rows, files)


def _evaluate(spec, args, repo, selection, pool, baseline=None, device=None):
    metadata, out, rows = selection.metadata, selection.out, selection.rows
    generator = metadata["generator"]
    if selection.predictions:
        predictions = selection.predictions
    else:
        predictions = runner.generate(rows, metadata["run_label"], generator, args, pool, baseline)
    check_ids(metadata["cases"], predictions)
    for row in rows:
        path = predictions[row["case"]]
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
        if not selection.predictions:
            _check_render(row, path, generator)

    spec.evaluate(
        Evaluation(
            spec.key,
            repo,
            out,
            args.data_dir.resolve(),
            args.split,
            args.limit,
            device or args.device,
            rows,
            predictions,
            generator,
        )
    )
    if spec.summarize:
        scores = spec.summarize(out)
        if not scores:
            raise ValueError(f"Missing {spec.key} summary in {out}")
        save(out / "summary_metrics.json", scores)
    save(out / "complete.json", metadata)
    print(f"Native results: {out}", flush=True)


def execute(spec: NativeSpec, args: argparse.Namespace) -> None:
    """Validate all requested selections before generation, then score in separate directories."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext

    repo = checkout(spec.key)
    tag = args.run_tag
    job = os.getenv("SLURM_JOB_ID") or f"local_{os.getpid()}"
    if args.paired:
        first = select(spec, args, repo, "minimax_h3", f"{tag}_h3_{spec.key}_{job}", args.h3_predictions)
        second = select(spec, args, repo, "vcap", f"{tag}_vcap_{spec.key}_{job}", args.vcap_predictions)
        verify_pair(first.out, second.out, allow_external=True, selection_only=True)
        if first.predictions and second.predictions:
            for case, file in first.predictions.items():
                if file.samefile(second.predictions[case]):
                    raise ValueError(f"Both methods point to the same prediction for {case}: {file}")
    else:
        first = select(spec, args, repo, args.generator, args.run_label, args.predictions_dir)
    if args.dry_run:
        print(
            "Verified paired selections." if args.paired else "Verified selection.",
            "Generation and scoring skipped.",
        )
        return

    interpreter = evaluator_python(spec.key)
    if not shutil.which(interpreter):
        raise FileNotFoundError(f"Missing evaluator Python. Run bash benchmarks/{spec.key}/setup.sh")
    if spec.preflight:
        spec.preflight(repo, args.data_dir.resolve(), first.rows, interpreter)
    if not first.predictions and (args.paired or args.generator == "vcap" or args.h3_prompt_mode != "raw"):
        from vcap.codex import find_codex_binary

        find_codex_binary()

    with nullcontext() if first.predictions else runner.workers() as pool:
        if args.paired_devices:
            with ThreadPoolExecutor(max_workers=2) as threads:
                jobs = [
                    threads.submit(_evaluate, spec, args, repo, selection, None, device=device)
                    for selection, device in zip((first, second), args.paired_devices, strict=True)
                ]
                for future in jobs:
                    future.result()
        else:
            _evaluate(spec, args, repo, first, pool, baseline=args.baseline_dir)
            if not args.paired:
                return
            baseline = REPO_ROOT / "work/runs" / first.metadata["run_label"] / "results"
            _evaluate(spec, args, repo, second, pool, baseline=baseline)

    pair = verify_pair(first.out, second.out, allow_external=True)
    if spec.summarize:
        pair["scores"] = {
            "minimax_h3": load(first.out / "summary_metrics.json"),
            "vcap": load(second.out / "summary_metrics.json"),
        }
    index = args.results_dir.resolve() / f"{spec.key}_paired_{tag}.json"
    save(index, pair)
    print(f"Paired index: {index}")
    print(json.dumps(pair, indent=2, ensure_ascii=False))
