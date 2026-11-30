#!/bin/bash
# Week 2 (Phase 2 steps 8-11) as one Slurm dependency chain. Run from the repo root on a login node:
#   bash carc/week2.sh [job_id_that_must_finish_first]
# collection (16 GPU tasks x 4 procs) -> Robometer labeling (8 GPU tasks x 2 procs) -> targets + splits (CPU).
# Queue strategy: many short tasks with tight time limits (Slurm backfills short jobs into gaps; a 12 h limit
# waits for a 12 h gap). Each step is resumable: a task that times out loses nothing; rerun this script and
# finished episodes are skipped. Label and targets start after the previous step ends either way (afterany),
# and targets refuses to build unless every episode is collected and labeled, so a partial run cannot slip
# into training. Disk/time estimate after ~50 episodes:  python scripts/collect_rollouts.py --summarize-only
# GPU types: evaluation jobs stay on one type (A40) so compared methods share hardware. Data jobs accept other
# types to skip the A40 queue: collection A40/L40S/A100; Robometer labeling A40/L40S/A100 (needs bf16).
# NOT V100/P100: our torch 2.15+cu132 has no kernels for them (sm_70/sm_60).
set -euo pipefail
cd "$(dirname "$0")/.."
DEP=${1:+--dependency=afterok:$1}
TL=${TL:-01:15:00}
C=$(sbatch --parsable $DEP --gres=gpu:1 --constraint="a40|l40s|a100" --array=0-15 --time=$TL --job-name=collect \
    carc/shards.sbatch scripts/collect_rollouts.py)
L=$(PROCS=2 sbatch --parsable --dependency=afterany:$C --gres=gpu:1 --constraint="a40|l40s|a100" --array=0-7 \
    --time=$TL --job-name=label carc/shards.sbatch scripts/label_robometer.py)
CHECK='N=$(python -c "import yaml; c=yaml.safe_load(open(\"config.yaml\")); print(10*c[\"train_data\"][\"episodes_per_task\"])");
E=$(ls runs/train_rollouts/episodes | wc -l); R=$(ls runs/train_rollouts/robometer/t*.npz | wc -l);
echo "episodes $E/$N labeled $R/$N"; [ "$E" -ge "$N" ] && [ "$R" -ge "$N" ] || { echo "incomplete: rerun carc/week2.sh"; exit 1; }'
T=$(sbatch --parsable --dependency=afterany:$L --job-name=targets --account=biyik_2018 --partition=main \
    --cpus-per-task=4 --mem=32G --time=01:00:00 --output=logs/%x-%j.out \
    --wrap "source carc/env.sh && $CHECK && python scripts/derive_targets.py && python scripts/make_splits.py")
echo "collect=$C label=$L targets=$T"
