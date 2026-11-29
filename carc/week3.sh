#!/bin/bash
# Week 3, Design A core: train {outcome, progress} x {uniform, criticality} x seeds {0,1,2} on a CPU node
# (no GPU queue), then evaluate each verifier at K (default 16) on one A40 each.
#   bash carc/week3.sh [targets_job_id] [K]
# Decisions behind these choices (primary comparison, K, seeds, budget): docs/VERIFIER_DECISIONS.md.
#
# Order = priority (array tasks are dispatched roughly in index order, training runs in this order):
#   1. the headline pair: outcome (DiVeR reproduction) vs progress labels, criticality weighting, seed 0
#   2. seeds 1, 2 of that pair
#   3. uniform weighting, seeds 0-2
# A failed training run does not block the others: training continues past failures, evals start after the
# training job ends (afterany), and an eval whose model.pt is missing fails at once.
set -euo pipefail
cd "$(dirname "$0")/.."
DEP=${1:+--dependency=afterok:$1}
K=${2:-16}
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
N=$(echo $NAMES | wc -w)
E=$(VERIFIERS="$NAMES" K=$K sbatch --parsable --dependency=afterany:$T --array=0-$((N - 1)) \
    carc/eval_verifiers.sbatch)
echo "train=$T eval=$E (K=$K, $N verifiers, in order: $NAMES)"
