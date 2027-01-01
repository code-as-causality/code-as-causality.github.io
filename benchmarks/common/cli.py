"""Command line shared by the nine independent benchmark packages."""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import replace
from functools import partial
from pathlib import Path

from benchmarks.common.native_eval import NativeSpec, execute
from benchmarks.upstream import checkout
from vcap.h3_pe import MODES, default_mode


def _label(value: str) -> str:
    if not re.fullmatch(r"[\w-][\w.-]*", value):
        raise argparse.ArgumentTypeError("Use a single name with letters, numbers, dots, - or _")
    return value


def parse_args(spec: NativeSpec, *, seed=7591, steps=20, device="cuda:0", frames=None, argv=None):
    parser = argparse.ArgumentParser(
        description=f"Evaluate {spec.key} with MiniMax H3 and Code as Causality.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    splits = [spec.default_split, *(spec.split_counts or {})]
    if spec.key == "phyworldbench_antiphysics":
        parser.add_argument("--split", default="all", help="All prompts, a style or a subcategory")
    else:
        parser.add_argument("--split", default=spec.default_split, choices=splits)
    parser.add_argument(
        "--limit", type=int, default=0, help="Use the first N cases, or 0 for the whole split"
    )
    parser.add_argument("--data-dir", type=Path, default=spec.default_data_dir)
    parser.add_argument("--results-dir", type=Path, default=spec.default_results_dir)
    parser.add_argument(
        "--setup", action="store_true", help="Fetch evaluator code and input data, then exit"
    )
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without generating or scoring")
    parser.add_argument(
        "--discard-render-cache",
        action="store_true",
        help="Remove temporary Code as Causality arrays after each successful batch to save disk space",
    )
    parser.add_argument("--device", default=device, help="Local scorer device")
    parser.add_argument("--seed", type=int, default=os.getenv("SEED") or seed)
    parser.add_argument("--h3-steps", type=int, default=os.getenv("H3_STEPS") or steps)
    parser.add_argument("--h3-prompt-mode", choices=MODES, default=default_mode())
    if frames:
        parser.add_argument(
            "--target-frames", type=int, default=frames, help="H3 rollout length before alignment"
        )

    paired = parser.add_argument_group("Paired evaluation (default in run.sh)")
    paired.add_argument(
        "--paired", action="store_true", help="Compare H3 with Code as Causality on identical cases"
    )
    paired.add_argument("--run-tag", type=_label, default="full", help="Name for the paired report")
    paired.add_argument("--h3-predictions", type=Path, help="Existing H3 videos for score-only mode")
    paired.add_argument(
        "--vcap-predictions", type=Path, help="Existing Code as Causality videos for score-only mode"
    )

    single = parser.add_argument_group("Single evaluation (python -m benchmarks.<name>.run)")
    single.add_argument("--generator", choices=["minimax_h3", "vcap", "external"])
    single.add_argument("--run-label", type=_label)
    single.add_argument("--predictions-dir", type=Path)
    single.add_argument(
        "--baseline-dir", type=Path, help="Use an existing H3 run as input to Code as Causality"
    )

    args = parser.parse_args(argv)
    if args.limit < 0 or args.seed < 0 or args.h3_steps <= 0 or getattr(args, "target_frames", 1) <= 0:
        parser.error("Use a nonnegative limit and seed, and positive step and frame counts")
    if args.paired:
        if args.generator or args.run_label or args.predictions_dir or args.baseline_dir:
            parser.error("Single-evaluation arguments cannot be used with --paired")
        if bool(args.h3_predictions) != bool(args.vcap_predictions):
            parser.error("Supply both --h3-predictions and --vcap-predictions to score existing videos")
        if args.h3_predictions and args.h3_predictions.resolve() == args.vcap_predictions.resolve():
            parser.error("Choose distinct prediction directories")
    else:
        if args.h3_predictions or args.vcap_predictions:
            parser.error("Use --paired for a pair of prediction directories")
        args.generator = args.generator or ("external" if args.predictions_dir else "vcap")
        if (args.generator == "external") != bool(args.predictions_dir):
            parser.error("Use --predictions-dir with --generator external")
        if args.baseline_dir and args.generator != "vcap":
            parser.error("--baseline-dir requires --generator vcap")
        args.run_label = args.run_label or f"{spec.key}_{args.generator}"

    if args.discard_render_cache and (args.h3_predictions or args.generator in {"external", "minimax_h3"}):
        parser.error("--discard-render-cache applies only when generating Code as Causality edits")

    args.paired_devices = None
    if spec.key == "robojudge" and os.getenv("ROBOJUDGE_PARALLEL") == "1" and args.h3_predictions:
        args.paired_devices = ("cuda:0", "cuda:1")
    return args


def main(spec: NativeSpec, setup_data, **defaults) -> None:
    args = parse_args(spec, **defaults)
    if args.setup:
        checkout(spec.key, clone=True)
        options = dict(data_dir=args.data_dir.resolve(), limit_videos=args.limit)
        if spec.key in {"phycove", "physics_iq", "sci_vbench"}:
            options["split"] = args.split
        print(setup_data(**options))
        return

    if hasattr(args, "target_frames"):
        build = partial(spec.build_manifest, target_frames=args.target_frames)
        spec = replace(spec, build_manifest=build)
    execute(spec, args)
