#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

AVC_ROOT="$PWD/work/benchmarks/physics_iq/avc1"
mkdir -p "$AVC_ROOT"
if ! compgen -G "$AVC_ROOT/usrroot/usr/lib/python3/dist-packages/cv2*.so" >/dev/null && \
   ! compgen -G '/usr/lib/python3/dist-packages/cv2*.so' >/dev/null; then
  mkdir -p "$AVC_ROOT/debs/partial"
  apt-get -o Debug::NoLocking=true -y --no-install-recommends --download-only \
    -o "Dir::Cache::archives=$AVC_ROOT/debs" install python3-opencv
  for file in "$AVC_ROOT"/debs/*.deb; do
    dpkg-deb -x "$file" "$AVC_ROOT/usrroot"
  done
fi

[[ -x "$AVC_ROOT/env/bin/python" ]] || uv venv --python /usr/bin/python3 "$AVC_ROOT/env"
uv pip install --python "$AVC_ROOT/env/bin/python" -q \
  numpy==1.26.4 pandas==2.3.3 pytest matplotlib pillow scipy \
  pydantic joblib tqdm seaborn pyyaml scikit-learn plotly moviepy

cat > "$AVC_ROOT/python" <<'WRAPPER'
#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
if [[ -d "$root/usrroot/usr" ]]; then
  libs="$root/usrroot/usr/lib"
  export LD_LIBRARY_PATH="$libs/$(uname -m)-linux-gnu:$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  libs=/usr/lib
fi
export PYTHONPATH="$libs/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
exec "$root/env/bin/python" "$@"
WRAPPER
chmod +x "$AVC_ROOT/python"
ln -sfn "$AVC_ROOT" "$ENV_DIR"

"$ENV_DIR/python" "$PWD/benchmarks/physics_iq/check_writer.py"
PYTHONPATH="$SCORER_DIR" "$ENV_DIR/python" -c "import physiq.run_physics_iq, cv2; print('Physics-IQ avc1/mp4v env OK:', cv2.__version__)"
