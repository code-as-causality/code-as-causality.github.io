#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

create_scorer_env
uv pip install --python "$ENV_DIR/bin/python" -q \
  "openai>=1.0.0" "requests>=2.31" "pyyaml>=6.0" \
  "opencv-python-headless>=4.8.0" "numpy>=1.24.0" "tqdm>=4.65.0"

"$ENV_DIR/bin/python" -c "from openai import AzureOpenAI; import cv2, tqdm; print('PhyWorldBench evaluator env OK')"
test -f "$SCORER_DIR/evaluate_videos.py" && test -f "$SCORER_DIR/prompts-with-standard-and-index.json"
