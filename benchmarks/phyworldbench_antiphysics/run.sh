#!/usr/bin/env bash
#SBATCH --job-name=vcap_phyworldbench_antiphysics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --output=work/logs/slurm_%x_%j.out
#SBATCH --error=work/logs/slurm_%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/../..}"
source benchmarks/common/env.sh
exec "$PY" -u -m benchmarks.phyworldbench_antiphysics.run --paired "$@"
