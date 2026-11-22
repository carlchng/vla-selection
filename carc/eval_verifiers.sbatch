#!/bin/bash
# One array task = one verifier evaluated on the 500 standard episodes on one A40 (PROCS processes).
#   VERIFIERS="a b c" K=16 sbatch --array=0-2 carc/eval_verifiers.sbatch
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
echo "verifier=$NAME K=$K procs=$PROCS node=$(hostname)"
for j in $(seq 0 $((PROCS - 1))); do
  python scripts/eval_verifier.py --verifier "$NAME" --K "$K" --shard "$j/$PROCS" \
    > "logs/evalver_${NAME}_K${K}_shard${j}.log" 2>&1 &
done
wait
python scripts/eval_verifier.py --verifier "$NAME" --K "$K" --summarize-only
