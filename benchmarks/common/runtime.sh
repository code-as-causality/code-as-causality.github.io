# shellcheck shell=bash
# Sourced from the repository root by setup scripts.
source benchmarks/common/env.sh
# Scorers have independent dependencies. Keep the editable project's metadata out of their pip runs.
unset PYTHONPATH
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/work/uv-cache}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PWD/work/pip-cache}"
export BASE_PY="${BASE_PY:-$(command -v python3)}"

for command in git uv curl ffmpeg ffprobe; do
  command -v "$command" >/dev/null || { echo "Missing prerequisite: $command" >&2; exit 1; }
done

mkdir -p work/logs "$HF_HOME" "$TORCH_HOME"
PY="$PWD/work/venv/bin/python"
if [[ ! -x "$PY" ]]; then
  "$BASE_PY" -c 'import sys
if sys.version_info[:2] != (3, 12):
    sys.exit("Use Python 3.12. Set BASE_PY to the path of its interpreter and rerun setup.")'
  uv venv --python "$BASE_PY" --system-site-packages --seed work/venv
fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12 for all nine evaluators"'
if ! cmp -s requirements.txt work/venv/requirements.txt || ! cmp -s pyproject.toml work/venv/pyproject.toml; then
  "$PY" -m pip install -q --editable .
  cp requirements.txt pyproject.toml work/venv/
fi
