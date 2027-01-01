#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMFY="${COMFY_ROOT:-$ROOT/work/ComfyUI}"
PY="${PY:-$ROOT/work/venv/bin/python}"
BASE_PORT="${VCAP_BASE_PORT:-18188}"
WORKER_ROOT="${VCAP_WORKER_ROOT:-$ROOT/work/comfy_workers/job_${SLURM_JOB_ID:-local}}"
INPUT_DIR="${VCAP_COMFY_INPUT:-$WORKER_ROOT/input}"

if [[ -n "${VCAP_GPUS:-}" ]]; then
  read -r -a GPU_LIST <<< "${VCAP_GPUS//,/ }"
elif [[ -v CUDA_VISIBLE_DEVICES ]]; then
  read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES//,/ }"
elif command -v nvidia-smi >/dev/null 2>&1; then
  mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
else
  echo "No GPUs found. Install the NVIDIA driver or set VCAP_GPUS." >&2
  exit 1
fi

if (( ! ${#GPU_LIST[@]} )) || [[ ${GPU_LIST[0]} == -1 ]]; then
  echo "No GPUs selected" >&2
  exit 1
fi
if [[ ! -x "$PY" || ! -f "$COMFY/main.py" ]]; then
  echo "ComfyUI environment missing. Run bash setup.sh first." >&2
  exit 1
fi

mkdir -p "$COMFY/custom_nodes/video_cap_unified" "$WORKER_ROOT" "$INPUT_DIR"
ln -sfn "$ROOT/custom_node/video_cap_unified/__init__.py" "$COMFY/custom_nodes/video_cap_unified/__init__.py"

PORTS=()
PIDS=()
stop_workers() {
  for pid in "${PIDS[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
}
trap stop_workers EXIT
: > "$WORKER_ROOT/worker_pids.txt"
for idx in "${!GPU_LIST[@]}"; do
  gpu="${GPU_LIST[$idx]}"
  port=$((BASE_PORT + idx))
  PORTS+=("$port")
  wdir="$WORKER_ROOT/gpu${idx}"
  mkdir -p "$wdir"/{user,temp,output}
  if curl -fsS "http://127.0.0.1:${port}/system_stats" >/dev/null 2>&1; then
    echo "Port $port already has a ComfyUI worker. Choose a different VCAP_BASE_PORT." >&2
    exit 1
  fi
  echo "[start_workers] Starting ComfyUI on GPU $gpu -> 127.0.0.1:$port (input=$INPUT_DIR)"
  (
    cd "$COMFY"
    export CUDA_VISIBLE_DEVICES="$gpu"
    exec setsid "$PY" main.py \
      --disable-auto-launch --disable-xformers --fast-disk --reserve-vram 1.5 \
      --listen 127.0.0.1 --port "$port" \
      --input-directory "$INPUT_DIR" \
      --user-directory "$wdir/user" \
      --temp-directory "$wdir/temp" \
      --output-directory "$wdir/output" \
      --database-url "sqlite:///$wdir/user/worker.db" \
      > "$wdir/worker.log" 2>&1 < /dev/null
  ) &
  pid=$!
  PIDS+=("$pid")
  echo "$pid" >> "$WORKER_ROOT/worker_pids.txt"
done

for idx in "${!PORTS[@]}"; do
  port="${PORTS[$idx]}"
  deadline=$((SECONDS + 120))
  until curl -fs --max-time 4 "http://127.0.0.1:$port/object_info/VideoCaPSpatialFlowRender" | grep '"progress_space_mask"' >/dev/null; do
    if ! kill -0 "${PIDS[$idx]}" 2>/dev/null || (( SECONDS >= deadline )); then
      echo "ComfyUI on port $port did not load the Code as Causality sampler." >&2
      tail -n 25 "$WORKER_ROOT/gpu$idx/worker.log" >&2
      exit 1
    fi
    sleep 2
  done
done
trap - EXIT
echo "[start_workers] Ready: ${#PORTS[@]} worker(s) on ports ${PORTS[*]}"
