#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

create_scorer_env --system-site-packages
# Norfair needs NumPy 1. The optics tasks also rely on OpenCV 4's (N, 1, 4) line arrays.
"$ENV_DIR/bin/python" -m pip install -q -c "$ENV_DIR/torch-constraints.txt" \
  "numpy>=1.24,<2" "opencv-python-headless>=4.8,<4.12" "Pillow>=10.0" "scipy>=1.10" \
  "scikit-image>=0.21" "tqdm>=4.65" "imageio-ffmpeg>=0.4" "huggingface_hub>=0.28" \
  "norfair==2.3.0" "easyocr==1.7.2" "filterpy==1.4.5" "ddddocr>=1.5.5"

SITE_DIR="$("$ENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cat > "$SITE_DIR/sitecustomize.py" <<'PYEOF'
try:
    from PIL import Image
    if not hasattr(Image, "ANTIALIAS") and hasattr(Image, "Resampling"):
        Image.ANTIALIAS = Image.Resampling.LANCZOS
except Exception:
    pass
PYEOF

if (( SKIP_WEIGHTS == 0 )); then
  "$ENV_DIR/bin/python" - <<'PYEOF'
import cv2, ddddocr, easyocr, numpy as np
img = np.full((64, 64, 3), 255, dtype=np.uint8)
cv2.putText(img, "5", (18, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
_, buf = cv2.imencode(".png", img)
ocr = ddddocr.DdddOcr(show_ad=False)
_ = ocr.classification(buf.tobytes())
reader = easyocr.Reader(["en"], gpu=False, verbose=False)
_ = reader.readtext(img)
print("Verified ddddocr + EasyOCR offline readiness.")
PYEOF
fi

PYTHONPATH="$SCORER_DIR" "$ENV_DIR/bin/python" - <<'PYEOF'
import cv2
import numpy as np
import vbvr_pro_bench, norfair, easyocr, ddddocr

# Exercise the line detector used by the refraction and reflection evaluators.
mask = np.zeros((96, 96), dtype=np.uint8)
cv2.line(mask, (8, 48), (88, 48), 255, 3)
lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=30, minLineLength=20, maxLineGap=10)
if lines is None or lines.shape[1:] != (1, 4):
    raise RuntimeError(f"VBVR-Pro requires OpenCV 4 line arrays, found OpenCV {cv2.__version__}")
print("VBVR-Pro evaluator env OK")
PYEOF
