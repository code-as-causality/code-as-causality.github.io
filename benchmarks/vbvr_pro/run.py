"""Download inputs or evaluate vbvr_pro."""

from benchmarks.common.cli import main
from benchmarks.vbvr_pro.adapter import DEFAULT_H3_FRAMES, setup_vbvr_pro
from benchmarks.vbvr_pro.native import SPEC

if __name__ == "__main__":
    main(SPEC, setup_vbvr_pro, device="cpu", frames=DEFAULT_H3_FRAMES)
