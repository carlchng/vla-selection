#!/usr/bin/env bash
#SBATCH --job-name=vlasel_cpu
#SBATCH --partition=main
#SBATCH --account=biyik_2018
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
cd "${SLURM_SUBMIT_DIR:-.}"
source carc/env.sh   # before set -u: conda's shell hook references unset variables
set -uo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
NA=${SLURM_ARRAY_TASK_COUNT:-1}
AI=${SLURM_ARRAY_TASK_ID:-0}
python "$@" --shard "$AI/$NA"