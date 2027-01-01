#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

create_scorer_env --system-site-packages
VT_WEIGHTS_DIR="${SCIVBENCH_VT_WEIGHTS_DIR:-${VBENCH_CACHE_DIR:-$PWD/work/benchmarks/sci_vbench/weights/vbench}}"
"$ENV_DIR/bin/python" -m pip install -q -c "$ENV_DIR/torch-constraints.txt" \
  "setuptools==69.5.1" wheel "huggingface_hub>=0.28" "openai>=1.0.0" "requests>=2.31" \
  "pyyaml>=6.0" "tqdm>=4.65" "numpy>=1.24" "scipy>=1.10" "Pillow>=10.0" \
  "opencv-python-headless>=4.8" "decord>=0.6.0" "omegaconf>=2.3.0" \
  "ftfy" "regex" "timm>=0.9.12" "einops>=0.7.0" "addict" "yapf" "clip-anytorch" "imageio>=2.31"
"$ENV_DIR/bin/python" -m pip install -q --no-deps "vbench==0.1.5" "pyiqa==0.1.17"
"$ENV_DIR/bin/python" -m pip install -q --no-deps --no-build-isolation -e "$SCORER_DIR"

mkdir -p "$VT_WEIGHTS_DIR"
if (( SKIP_WEIGHTS == 0 )); then
  "$ENV_DIR/bin/python" -m benchmarks.sci_vbench.weights "$VT_WEIGHTS_DIR"
  SCIVBENCH_VT_WEIGHTS_DIR="$VT_WEIGHTS_DIR" "$ENV_DIR/bin/python" -m scivbench_eval.vt.weights --check
fi

"$ENV_DIR/bin/python" -c "
import torch, clip, decord, scivbench_eval
from vbench.third_party.amt.utils.build_utils import build_from_cfg
from vbench.third_party.amt.utils.utils import InputPadder, check_dim_and_resize, img2tensor, tensor2img
from vbench.third_party.RAFT.core.raft import RAFT
from pyiqa.archs.musiq_arch import MUSIQ
assert hasattr(torch.jit, 'load')
print('Sci-VBench Judge + 6-metric VT evaluator env OK:', torch.__version__)
"
