#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

create_scorer_env --system-site-packages
WEIGHTS_DIR="$PWD/work/benchmarks/phycove/weights"
I3D_DST="$WEIGHTS_DIR/i3d_torchscript.pt"
"$ENV_DIR/bin/python" -m pip install -q -c "$ENV_DIR/torch-constraints.txt" \
  "lpips>=0.1.4" "openai>=1.60" "opencv-python-headless>=4.8" "Pillow>=10.0" \
  "numpy>=1.24" "huggingface_hub>=0.28" "requests>=2.31" "pyyaml>=6.0"

mkdir -p "$WEIGHTS_DIR"
if (( SKIP_WEIGHTS == 0 )); then
  if [[ ! -f "$I3D_DST" ]]; then
    "$ENV_DIR/bin/python" - "$I3D_DST" <<'PYEOF'
import shutil, sys, urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download

dst = Path(sys.argv[1])
dst.parent.mkdir(parents=True, exist_ok=True)
try:
    src = Path(hf_hub_download(
        repo_id="LanguageBind/Open-Sora-Plan-v1.0.0",
        filename="opensora/eval/fvd/styleganv/i3d_torchscript.pt",
    ))
    shutil.copy2(src, dst)
except Exception:
    urllib.request.urlretrieve(
        "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1",
        dst,
    )
PYEOF
  fi
  "$ENV_DIR/bin/python" - "$I3D_DST" <<'PYEOF'
import sys, torch, lpips
m = torch.jit.load(sys.argv[1], map_location="cpu").eval()
lp = lpips.LPIPS(net="alex", verbose=False).eval()
print("Verified Kinetics-400 I3D TorchScript + LPIPS AlexNet:", sys.argv[1])
PYEOF
fi

"$ENV_DIR/bin/python" -c "import torch, lpips, openai, cv2; assert hasattr(torch.jit, 'load'); print('PhyCoVE evaluator env OK:', torch.__version__, openai.__version__)"
