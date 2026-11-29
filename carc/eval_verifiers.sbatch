#!/bin/bash
# One array task = one verifier evaluated on the 500 standard episodes on one A40 (PROCS processes).
#   VERIFIERS="a b c" K=16 sbatch --array=0-2 carc/eval_verifiers.sbatch
# TAG=_l40s (optional) suffixes the run dir and logs, e.g. for a copy on other hardware:
#   VERIFIERS="..." TAG=_l40s sbatch --gres=gpu:l40s:1 --job-name=evalver_l40s --array=... carc/eval_verifiers.sbatch
#SBATCH --job-name=evalver
#SBATCH --account=biyik_2018
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
cd "${SLURM_SUBMIT_DIR:-.}"
source carc/env.sh
set -uo pipefail
read -ra V <<< "$VERIFIERS"
NAME=${V[$SLURM_ARRAY_TASK_ID]}
PROCS=${PROCS:-4}
K=${K:-16}
TAG=${TAG:-}
echo "verifier=$NAME K=$K procs=$PROCS node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
if [ ! -f "runs/verifiers/$NAME/model.pt" ]; then echo "missing runs/verifiers/$NAME/model.pt (training failed?)"; exit 1; fi
PIDS=()
for j in $(seq 0 $((PROCS - 1))); do
  python scripts/eval_verifier.py --verifier "$NAME" --K "$K" --tag "$TAG" --shard "$j/$PROCS" \
    > "logs/evalver_${NAME}_K${K}${TAG}_shard${j}.log" 2>&1 &
  PIDS+=($!)
done
# Fail the array task if any shard fails (otherwise a crash shows as COMPLETED in sacct).
FAILED=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAILED=$((FAILED + 1)); done
echo "failed shards: $FAILED/$PROCS"
python scripts/eval_verifier.py --verifier "$NAME" --K "$K" --tag "$TAG" --summarize-only
[ "$FAILED" -eq 0 ]
