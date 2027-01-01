#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

create_scorer_env
uv pip install --python "$ENV_DIR/bin/python" numpy==2.4.6 opencv-python-headless==4.13.0.92 pillow pyyaml
