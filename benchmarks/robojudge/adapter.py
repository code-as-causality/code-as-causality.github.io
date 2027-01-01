from benchmarks.embodied.setup import setup

H3_STEPS = 50
H3_SEED = 7591


def setup_robojudge(*, data_dir=None, limit_videos=0):
    """Install all 50 initial frames even when scoring a subset."""
    return setup("robojudge", data_dir)
