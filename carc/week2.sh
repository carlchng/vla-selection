#!/bin/bash
# Week 2 (Phase 2 steps 8-11) as one Slurm dependency chain. Run from the repo root on a login node:
#   bash carc/week2.sh [job_id_that_must_finish_first]
# collection (8 A40s x 4 procs) -> Robometer labeling (4 A40s x 2 procs) -> targets + splits (CPU node).
# Each step starts only if the previous one succeeded (shards.sbatch fails if any shard fails). Every step is
# resumable: if a job dies or times out, rerun this script and finished episodes are skipped.
# Disk/time estimate (step 8a) after the first ~50 episodes:  python scripts/collect_rollouts.py --summarize-only
# GPU types: evaluation jobs stay on A40 (all compared methods on the same hardware). Data jobs accept other
# types to skip the A40 queue: collection A40/L40S/A100; Robometer labeling A40/L40S. NOT V100/P100: our torch
# 2.15+cu132 has no kernels for them (sm_70/sm_60).
# (bf16 is slow on V100/P100).
set -euo pipefail
cd "$(dirname "$0")/.."
DEP=${1:+--dependency=afterok:$1}
C=$(sbatch --parsable $DEP --gres=gpu:1 --constraint="a40|l40s|a100" --array=0-7 --time=12:00:00 --job-name=collect carc/shards.sbatch scripts/collect_rollouts.py)
L=$(PROCS=2 sbatch --parsable --dependency=afterok:$C --gres=gpu:1 --constraint="a40|l40s" --array=0-3 --time=12:00:00 --job-name=label \
    carc/shards.sbatch scripts/label_robometer.py)
T=$(sbatch --parsable --dependency=afterok:$L --job-name=targets --account=biyik_2018 --partition=main \
    --cpus-per-task=4 --mem=32G --time=01:00:00 --output=logs/%x-%j.out \
    --wrap "source carc/env.sh && python scripts/derive_targets.py && python scripts/make_splits.py")
echo "collect=$C label=$L targets=$T"
