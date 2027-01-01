"""Install the six-metric Sci-VBench VT scorer from the pinned upstream manifest."""

import sys
from pathlib import Path

from benchmarks.common.download import download
from benchmarks.upstream import install_git, verify

DINO_COMMIT = "7c446df5b9f45747937fb0d72314eb9f7b66930a"
SHA256 = {
    "dino_vitb16": "bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e",
    "clip_vit_b32": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    "clip_vit_l14": "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836",
    "laion_aesthetic": "2cd4e60f4f24ae3bcd57b847b13c1f3ba27edc28cc1a7f9ce74ee9f421243cba",
    "amt_s": "07e7e03405c213fe4405678db9b42d05671e48c56faf6a441b99bb0047d3cf77",
    "raft_things": "fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1",
    "musiq_spaq": "358bb6af275e28ea56821d44fb55c6cb83645db11f394d3ad65b2d149965ab50",
}


def install(root: Path) -> None:
    from scivbench_eval.vt import weights

    for key, asset in weights.CHECKPOINTS.items():
        member = "models/raft-things.pth" if key == "raft_things" else None
        download(asset.url, weights.checkpoint_path(key, root), sha256=SHA256[key], member=member)
        print(f"Verified {key}", flush=True)
    dino = weights.dino_repository_path(root)
    if not dino.exists():
        install_git(dino, weights.DINO_REPOSITORY_URL, DINO_COMMIT)
    if (dino / ".git").exists():
        verify(dino, DINO_COMMIT)


if __name__ == "__main__":
    install(Path(sys.argv[1]).resolve())
