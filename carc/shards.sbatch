#!/usr/bin/env bash
# Runs an episode script as (array tasks x PROCS) shards, PROCS processes per GPU.
#SBATCH --job-name=vlasel
#SBATCH --partition=gpu
#SBATCH --account=biyik_2018
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
cd "${SLURM_SUBMIT_DIR:-.}"
source carc/env.sh   # before set -u: conda's shell hook references unset variables
set -uo pipefail
PROCS=${PROCS:-4}
NA=${SLURM_ARRAY_TASK_COUNT:-1}
AI=${SLURM_ARRAY_TASK_ID:-0}
TOTAL=$((NA * PROCS))
PIDS=()
echo "node $(hostname)  gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader)  array $AI/$NA  shards $TOTAL"
for j in $(seq 0 $((PROCS - 1))); do
  S=$((AI * PROCS + j))
  python "$@" --shard "$S/$TOTAL" > "logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_shard${S}.log" 2>&1 &
  PIDS+=($!)
done
# Fail the Slurm task if any shard fails (otherwise a crash shows as COMPLETED in sacct).
FAILED=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAILED=$((FAILED + 1)); done
echo "done $(date)  failed shards: $FAILED/$PROCS"
[ "$FAILED" -eq 0 ]