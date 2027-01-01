"""Download inputs or evaluate sci_vbench."""

import os

from benchmarks.common.cli import main
from benchmarks.sci_vbench.adapter import H3_SEED, H3_STEPS, setup_sci_vbench
from benchmarks.sci_vbench.native import SPEC

if __name__ == "__main__":
    # A single 362-frame H3 graph can take several hours on a 24 GiB GPU.
    os.environ.setdefault("VCAP_COMFY_TIMEOUT_S", "28800")
    main(SPEC, setup_sci_vbench, seed=H3_SEED, steps=H3_STEPS)
