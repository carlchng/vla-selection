#!/bin/bash
# Step 1: GPU + EGL check and one smoke-test episode with video.
#SBATCH --job-name=vlasel-smoke
#SBATCH --account=biyik_2018
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
source carc/env.sh
set -eo pipefail
echo "host=$(hostname) start=$(date)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import mujoco; c = mujoco.GLContext(64, 64); c.make_current(); print('EGL ok, mujoco', mujoco.__version__); c.free()"
python scripts/smoke_test.py
echo "end=$(date)"
