"""Download inputs or evaluate covebench."""

from benchmarks.common.cli import main
from benchmarks.covebench.adapter import setup_covebench
from benchmarks.covebench.native import SPEC

if __name__ == "__main__":
    main(SPEC, setup_covebench)
