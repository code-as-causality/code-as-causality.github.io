#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

create_scorer_env --system-site-packages
uv pip install --no-cache --python "$ENV_DIR/bin/python" --no-deps \
  accelerate==1.11.0 av==16.0.0 decord==0.6.0 huggingface_hub==1.30.0 numpy==2.4.6 \
  qwen-vl-utils==0.0.14 safetensors==0.8.0 transformers==5.8.0
uv pip install --no-cache --python "$ENV_DIR/bin/python" "huggingface_hub==1.30.0" "transformers==5.8.0" "requests>=2.32" "pillow>=11" "psutil>=6" "numpy==2.4.6" "safetensors==0.8.0"
"$ENV_DIR/bin/python" -c 'import torch, torchvision, qwen_vl_utils, av, decord; from transformers import AutoModelForImageTextToText, AutoProcessor'
if [[ ${SKIP_WEIGHTS:-0} != 1 ]]; then
    "$PY" -m benchmarks.embodied.checkpoint
fi
