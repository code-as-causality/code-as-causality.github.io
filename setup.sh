#!/usr/bin/env bash
# Install the generation environment. Each benchmark has its own optional scorer.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

case "${1:-}" in
  --skip-weights|--data-only|"") ;;
  --help|-h) echo "Usage: bash setup.sh [--data-only | --skip-weights]"; exit ;;
  *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo "Use one setup mode at a time" >&2; exit 2; }
source benchmarks/common/runtime.sh
if [[ "${1:-}" == --data-only ]]; then exit 0; fi

install_source() {
  local dir=$1 url=$2 revision=$3
  if [[ ! -d "$dir/.git" ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
  fi
  if ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$dir" fetch --quiet --depth=1 origin "$revision"
    git -C "$dir" checkout --quiet --detach "$revision"
  fi
  if [[ "$(git -C "$dir" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected $dir at $revision. Move the existing checkout aside before retrying." >&2
    exit 1
  fi
}

if ! "$PY" -c 'import torch, torchvision; assert torch.version.cuda'; then
  echo "Install matching CUDA builds of torch and torchvision for $PY, then rerun setup." >&2
  echo "A nested virtual environment can miss packages installed in its parent venv." >&2
  exit 1
fi
install_source work/ComfyUI https://github.com/Comfy-Org/ComfyUI.git 96489a738aa2b10cf8505d63348543d5d9e0595a
install_source work/sam3/vendor/sam3 https://github.com/facebookresearch/sam3.git 8a0d491a3db545df8ef4a72893a01dbb5de8a33d
"$PY" -m pip install -q -r requirements.txt -r work/ComfyUI/requirements.txt \
  timm==1.0.32 transformers==5.27.0 einops==0.8.2 av==19.1.0 \
  ftfy==6.1.1 iopath==0.1.10 pycocotools==2.0.11 setuptools==80.10.2 pytest
mkdir -p work/ComfyUI/custom_nodes/video_cap_unified work/ComfyUI/input
ln -sfn "$PWD/custom_node/video_cap_unified/__init__.py" work/ComfyUI/custom_nodes/video_cap_unified/
PYTHONPATH="$PWD/work/sam3/vendor/sam3" "$PY" -c 'from sam3.model_builder import build_sam3_video_predictor'
"$PY" -m vcap.h3_pe
if [[ "${1:-}" != --skip-weights ]]; then
  "$PY" -m vcap.setup_models
fi
echo "Generation environment ready in work/venv"
