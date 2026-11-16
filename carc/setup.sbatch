#!/bin/bash
# Phase 0: build the env + prefetch models on a CPU compute node (not the login node). Submit from the repo root.
#SBATCH --job-name=vlasel-setup
#SBATCH --account=biyik_2018
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
source carc/env.sh
set -eo pipefail
echo "host=$(hostname) start=$(date)"
bash setup_env.sh vlasel
echo "end=$(date)"
