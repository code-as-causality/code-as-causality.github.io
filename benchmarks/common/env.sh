# shellcheck shell=bash
# Shared paths for data setup and paired runs. Invoke from the repository root.
export PYTHONPATH="$PWD/src:$PWD"
export HF_HOME="${HF_HOME:-$PWD/work/hf}"
export TORCH_HOME="${TORCH_HOME:-$PWD/work/torch}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PY="${PY:-$PWD/work/venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY="$(command -v python3)"; fi
