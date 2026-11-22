#!/bin/bash
# Week 3, Design A core: train {outcome, progress} x {uniform, criticality} x seeds {0,1,2} on a CPU node
# (no GPU queue), then evaluate each verifier at K (default 16) on one A40 each.
#   bash carc/week3.sh [targets_job_id] [K]
# Decisions behind these choices (primary comparison, K, seeds, budget): docs/VERIFIER_DECISIONS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
DEP=${1:+--dependency=afterok:$1}
K=${2:-16}
NAMES=""
CMDS=""
for label in outcome progress; do for w in uniform criticality; do for s in 0 1 2; do
  NAMES+="${label}_${w}_train_s${s} "
  CMDS+="python scripts/train_verifier.py --label $label --weighting $w --seed $s && "
done; done; done
T=$(sbatch --parsable $DEP --job-name=trainver --account=biyik_2018 --partition=main --cpus-per-task=8 \
    --mem=32G --time=04:00:00 --output=logs/%x-%j.out --wrap "source carc/env.sh && ${CMDS} echo done")
N=$(echo $NAMES | wc -w)
E=$(VERIFIERS="$NAMES" K=$K sbatch --parsable --dependency=afterok:$T --array=0-$((N - 1)) carc/eval_verifiers.sbatch)
echo "train=$T eval=$E (K=$K, $N verifiers)"
