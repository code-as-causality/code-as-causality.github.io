"""Download inputs or evaluate phyworldbench_antiphysics."""

from benchmarks.common.cli import main
from benchmarks.phyworldbench_antiphysics.adapter import setup_phyworldbench_antiphysics
from benchmarks.phyworldbench_antiphysics.native import SPEC

if __name__ == "__main__":
    main(SPEC, setup_phyworldbench_antiphysics)
