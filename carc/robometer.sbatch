#!/usr/bin/env bash
# Robometer-4B agreement check on saved baseline rollouts.
#SBATCH --job-name=robometer
#SBATCH --partition=gpu
#SBATCH --account=biyik_2018
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
source carc/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/robometer_check.py "$@"