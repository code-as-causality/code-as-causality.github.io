"""Download inputs or evaluate robojudge."""

from benchmarks.common.cli import main
from benchmarks.robojudge.adapter import H3_SEED, H3_STEPS, setup_robojudge
from benchmarks.robojudge.native import SPEC

if __name__ == "__main__":
    main(SPEC, setup_robojudge, seed=H3_SEED, steps=H3_STEPS)
