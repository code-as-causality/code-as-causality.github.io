"""Independent MiniMax-H3 and Code as Causality evaluations."""

from pathlib import Path

BENCHMARKS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS_ROOT.parent
BENCHMARK_NAMES = (
    "covebench",
    "phycove",
    "physics_iq",
    "vbvr_pro",
    "videoscience_bench",
    "sci_vbench",
    "robojudge",
    "rbench",
    "phyworldbench_antiphysics",
)
