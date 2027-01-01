"""Install two dependencies that the upstream CoVEBench downloader leaves to runtime."""

import sys
from pathlib import Path

from benchmarks.common.download import download

DOVER_REV = "841d2f90f8ed5e30e7d60213fd6b4354fd56b06c"
DOVER_SHA256 = "7997cac660573daf54bd489cfc4d5d067ebd8bb32e68015e6ca155ae64972b9e"
SIGLIP_REV = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"


def install(repo: Path) -> None:
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    checkpoint = repo / "weights/dover/DOVER_plus_plus.pth"
    changed = download(
        f"https://huggingface.co/teowu/DOVER/resolve/{DOVER_REV}/{checkpoint.name}",
        checkpoint,
        sha256=DOVER_SHA256,
    )
    # DOVER++ contains NumPy scalars. Extract only the tensors used by the official scorer.
    state = checkpoint.with_name("DOVER_plus_plus_state_dict.pth")
    if changed or not state.is_file():
        scalar_types = [np.core.multiarray.scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType]
        with torch.serialization.safe_globals(scalar_types):
            data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        torch.save(data["state_dict"], state.with_suffix(".part"))
        state.with_suffix(".part").replace(state)
    snapshot_download(
        "google/siglip-so400m-patch14-384",
        revision=SIGLIP_REV,
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
    )


if __name__ == "__main__":
    install(Path(sys.argv[1]))
