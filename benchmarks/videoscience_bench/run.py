"""Download inputs or evaluate videoscience_bench."""

from benchmarks.common.cli import main
from benchmarks.videoscience_bench.adapter import setup_videoscience_bench
from benchmarks.videoscience_bench.native import SPEC

if __name__ == "__main__":
    main(SPEC, setup_videoscience_bench)
