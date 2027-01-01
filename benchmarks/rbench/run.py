"""Download inputs or evaluate rbench."""

from benchmarks.common.cli import main
from benchmarks.rbench.adapter import H3_SEED, H3_STEPS, setup_rbench
from benchmarks.rbench.native import SPEC

if __name__ == "__main__":
    main(SPEC, setup_rbench, seed=H3_SEED, steps=H3_STEPS)
