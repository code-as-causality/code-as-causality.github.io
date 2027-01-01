#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/setup.sh"

create_scorer_env --system-site-packages
printf 'numpy==1.26.4\ntorch>=2.6\n' >> "$ENV_DIR/torch-constraints.txt"
"$ENV_DIR/bin/python" -m pip install -q -c "$ENV_DIR/torch-constraints.txt" \
  "hatchling" "editables" "setuptools>=77.0.3,<81" wheel "numpy>=1.24,<2.0"
"$ENV_DIR/bin/python" -m pip install -q --no-build-isolation -c "$ENV_DIR/torch-constraints.txt" \
  -e "${SCORER_DIR}[cuda]" "scikit-video==1.1.11" "clip-anytorch"
"$ENV_DIR/bin/python" -m pip install -q --no-build-isolation -c "$ENV_DIR/torch-constraints.txt" \
  "git+https://github.com/facebookresearch/co-tracker.git@82e02e8029753ad4ef13cf06be7f4fc5facdda4d"

# Recent vLLM releases require NumPy 2. The objective metrics rely on NumPy 1.
if (( SKIP_VLLM == 0 )); then
  JUDGE_ENV="$PWD/work/benchmarks/covebench/judge-env"
  [[ -x "$JUDGE_ENV/bin/python" ]] || uv venv --python "$BASE_PY" "$JUDGE_ENV"
  uv pip install --python "$JUDGE_ENV/bin/python" "vllm==0.36.0"
  "$JUDGE_ENV/bin/python" -c 'from vllm import LLM, SamplingParams'
fi

if (( SKIP_WEIGHTS == 0 )); then
  judge=()
  if (( SKIP_VLLM == 0 )) && [[ -z "${COVEBENCH_JUDGE_PATH:-}" ]]; then
    judge+=(--include-subjective)
  fi
  (
    cd "$SCORER_DIR"
    export PATH="$ENV_DIR/bin:$PATH"
    "$ENV_DIR/bin/python" scripts/download_weights.py "${judge[@]}"
  )
  "$ENV_DIR/bin/python" -m benchmarks.covebench.weights "$SCORER_DIR"
fi

"$ENV_DIR/bin/python" -c "import covebench_eval, numpy, torch; assert int(numpy.__version__.split('.')[0]) < 2; print('CoVEBench evaluator env OK: numpy', numpy.__version__, 'torch', torch.__version__)"
