#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

create_scorer_env
uv pip install --python "$ENV_DIR/bin/python" -q \
  "openai>=1.0.0" "google-genai>=1.0.0" "anthropic>=0.39.0" "requests>=2.31" \
  "pyyaml>=6.0" "opencv-python-headless>=4.8.0" "Pillow>=10.0" \
  "numpy>=1.24.0" "huggingface_hub>=0.28.0"

"$ENV_DIR/bin/python" -c "import openai, google.genai, anthropic, cv2, PIL; print('VideoScience-Bench evaluator env OK')"
test -f "$SCORER_DIR/judge/vlm_as_a_judge.py"
