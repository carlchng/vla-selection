#!/bin/bash
# Week 3, Design A core: train {outcome, progress} x {uniform, criticality} x seeds {0,1,2} on a CPU node
# (no GPU queue), then evaluate each verifier at K (default 16) on the 500 standard episodes.
#   bash carc/week3.sh [targets_job_id] [K]          (no job id: data must already be in runs/train_rollouts)
#   EVAL_GPU="a40|l40s|a100" bash carc/week3.sh ...   (default a40: same hardware as the A40 baselines)
# Decisions behind these choices (primary comparison, K, seeds, budget): docs/VERIFIER_DECISIONS.md.
#
# Order = priority (training runs in this order; eval jobs are submitted in this order):
#   1. the headline pair: outcome (DiVeR reproduction) vs progress labels, criticality weighting, seed 0
#   2. seeds 1, 2 of that pair
#   3. uniform weighting, seeds 0-2
# Queue strategy: each verifier is evaluated as 4 short GPU tasks (125 episodes each, ~30 min, limit TL) so
# Slurm can backfill them into gaps. A failed training run does not block the others: training continues past
# failures, evals start when training ends (afterany), and an eval whose model.pt is missing fails at once.
# Afterwards, per verifier:  python scripts/eval_verifier.py --verifier NAME --K 16 --summarize-only
set -euo pipefail
cd "$(dirname "$0")/.."
DEP=${1:+--dependency=afterok:$1}
K=${2:-16}
EVAL_GPU=${EVAL_GPU:-a40}
TL=${TL:-01:15:00}
ORDER=""
for s in 0 1 2; do ORDER+="outcome:criticality:$s progress:criticality:$s "; done
for s in 0 1 2; do ORDER+="outcome:uniform:$s progress:uniform:$s "; done
NAMES=""
CMDS="F=0; "
for item in $ORDER; do
  IFS=: read -r label w s <<< "$item"
  NAMES+="${label}_${w}_train_s${s} "
  CMDS+="python scripts/train_verifier.py --label $label --weighting $w --seed $s || F=\$((F+1)); "
done
T=$(sbatch --parsable $DEP --job-name=trainver --account=biyik_2018 --partition=main --cpus-per-task=8 \
    --mem=32G --time=04:00:00 --output=logs/%x-%j.out \
    --wrap "source carc/env.sh && ${CMDS} echo \"failed training runs: \$F\"; [ \$F -eq 0 ]")
echo "train=$T"
i=0
for NAME in $NAMES; do
  E=$(sbatch --parsable --dependency=afterany:$T --gres=gpu:1 --constraint="$EVAL_GPU" --array=0-3 --time=$TL \
      --job-name="ev${i}_${NAME}" carc/shards.sbatch scripts/eval_verifier.py --verifier "$NAME" --K "$K")
  echo "eval $NAME: $E"
  i=$((i + 1))
done
