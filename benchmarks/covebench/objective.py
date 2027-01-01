"""Pass DOVER++ the physical GPU ID it needs when it sets its own CUDA mask."""

import sys

if __name__ == "__main__":
    from covebench_eval import run_model

    # All other metrics take logical indices and inherit CUDA_VISIBLE_DEVICES.
    dover_device = sys.argv.pop(1)
    for name, _, _, args in run_model.METRICS:
        if name == "TQ":
            args[args.index("{device}")] = dover_device
    run_model.main()
