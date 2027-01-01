# shellcheck shell=bash
# shellcheck disable=SC2034  # Flags and paths are used by the script sourcing this file.
# Shared by benchmarks/<name>/setup.sh. Each caller installs its own scorer below.
BENCHMARK="$(basename "$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)")"
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit
SCORER_DIR="$PWD/work/benchmarks/official/$BENCHMARK"
ENV_DIR="$PWD/work/benchmarks/$BENCHMARK/env"
SKIP_WEIGHTS=0
SKIP_DATA=0
SKIP_VLLM=0
DATA_ONLY=0
DATA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-only) DATA_ONLY=1; shift ;;
    --skip-weights) SKIP_WEIGHTS=1; shift ;;
    --skip-data) SKIP_DATA=1; shift ;;
    --skip-vllm)
      [[ "$BENCHMARK" == covebench ]] || { echo "--skip-vllm only applies to CoVEBench" >&2; exit 2; }
      SKIP_VLLM=1
      shift ;;
    --limit|--split|--data-dir)
      [[ $# -ge 2 ]] || { echo "Missing argument to $1" >&2; exit 2; }
      DATA_ARGS+=("$1" "$2"); shift 2 ;;
    --help|-h)
      echo "bash benchmarks/$BENCHMARK/setup.sh [--data-only | --skip-data] [--skip-weights] [--split NAME] [--limit N] [--data-dir DIR]"
      if [[ "$BENCHMARK" == covebench ]]; then echo "Add --skip-vllm to install only the objective scorer."; fi
      exit ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
if (( SKIP_DATA && DATA_ONLY )); then
  echo "Choose --data-only or --skip-data" >&2
  exit 2
fi

source benchmarks/common/runtime.sh
if (( SKIP_DATA )); then
  "$PY" -m benchmarks.upstream --clone "$BENCHMARK"
else
  "$PY" -m "benchmarks.$BENCHMARK.run" --setup "${DATA_ARGS[@]}"
fi
if (( DATA_ONLY )); then exit 0; fi

# GPU scorers inherit the CUDA-enabled PyTorch from BASE_PY. CPU scorers are isolated.
create_scorer_env() {
  if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    uv venv --python "$BASE_PY" --seed "$@" "$ENV_DIR"
  fi
  printf 'torch>=2.4,<2.15\n' > "$ENV_DIR/torch-constraints.txt"
}
