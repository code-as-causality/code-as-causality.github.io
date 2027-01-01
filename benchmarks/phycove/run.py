"""Download inputs or evaluate phycove."""

from benchmarks.common.cli import main
from benchmarks.phycove.adapter import setup_phycove
from benchmarks.phycove.native import SPEC

if __name__ == "__main__":
    main(SPEC, setup_phycove)
