#!/bin/bash
# One-off: rerun the shards that lost the run_config.json race (headroom 11/16, hsweep 14/16), finish the
# training states (tasks 3-9), then re-summarize. Three processes share one A40.
#SBATCH --job-name=fixup
#SBATCH --account=biyik_2018
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
source carc/env.sh
set -o pipefail
python scripts/headroom.py --states-per-task 5 --shard 11/16 > logs/fixup_headroom.log 2>&1 &
python scripts/h_sweep.py --hs 10,5,1 --shard 14/16 > logs/fixup_hsweep.log 2>&1 &
python scripts/gen_train_states.py > logs/fixup_trainstates.log 2>&1 &
wait
python scripts/headroom.py --states-per-task 5 --summarize-only > logs/fixup_headroom_summary.log 2>&1
python scripts/h_sweep.py --hs 10,5,1 --summarize-only > logs/fixup_hsweep_summary.log 2>&1
echo "done $(date)"
