"""Download inputs or evaluate physics_iq."""

from benchmarks.common.cli import main
from benchmarks.physics_iq.adapter import setup_physics_iq
from benchmarks.physics_iq.native import SPEC

if __name__ == "__main__":
    main(SPEC, setup_physics_iq)
