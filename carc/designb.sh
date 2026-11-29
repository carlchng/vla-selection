#!/bin/bash
# Design B fallback (proposal critic): train {sparse, dense, dense_outcome} x seeds {0, 1, 2} on a CPU node (no GPU
# queue). With EVAL=1, also evaluate the three seed-0 critics at K (default 16) on one A40 each.
#   bash carc/designb.sh [targets_job_id]               # train only
#   EVAL=1 bash carc/designb.sh [targets_job_id] [K]    # train, then evaluate (only if Design A needs the fallback)
# Seed 0 of every reward trains first. Training continues past failures; evals start after the training job ends
# (afterany), and an eval whose model.pt is missing fails at once.
set -euo pipefail
cd "$(dirname "$0")/.."
DEP=${1:+--dependency=afterok:$1}
K=${2:-16}
CMDS="F=0; "
for s in 0 1 2; do
  for r in sparse dense dense_outcome; do
    CMDS+="python scripts/train_critic.py --reward $r --seed $s || F=\$((F+1)); "
  done
done
T=$(sbatch --parsable $DEP --job-name=traincrit --account=biyik_2018 --partition=main --cpus-per-task=8 \
    --mem=32G --time=02:00:00 --output=logs/%x-%j.out \
    --wrap "source carc/env.sh && ${CMDS} echo \"failed training runs: \$F\"; [ \$F -eq 0 ]")
echo "train=$T"
if [ "${EVAL:-0}" = 1 ]; then
  NAMES="sparse_train_s0 dense_train_s0 dense_outcome_train_s0"
  E=$(CRITICS="$NAMES" K=$K sbatch --parsable --dependency=afterany:$T --array=0-2 carc/eval_critics.sbatch)
  echo "eval=$E (K=$K, in order: $NAMES)"
fi
