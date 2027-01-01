"""Fetch the pinned RoboJudge model and verify the weights before inference."""

import hashlib
import os
from pathlib import Path

from benchmarks import REPO_ROOT

REV = "54b5fd7b93e0288bc91a8827af03b72eec7ffad1"
SHA256 = "34e17912b402182ab8588494d2715461c7120761e98f8b055b1adbbee400e103"
ROOT = REPO_ROOT / "work/benchmarks/robojudge/model"


def install():
    from huggingface_hub import snapshot_download

    root = Path(os.environ.get("ROBOJUDGE_CKPT", ROOT)).resolve()
    snapshot_download(
        "HuggingFriends/RoboJudge-9B",
        revision=REV,
        local_dir=root,
        allow_patterns=["*.json", "*.jinja", "model.safetensors"],
    )
    with (root / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected RoboJudge model hash")
    (root / "REVISION").write_text(REV)
    print(f"Verified RoboJudge at {root}")


if __name__ == "__main__":
    install()
