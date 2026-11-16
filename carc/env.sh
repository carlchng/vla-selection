#!/usr/bin/env bash
# Source this on CARC before anything else:  source carc/env.sh
export VLASEL_ROOT=${VLASEL_ROOT:-/scratch1/$USER/vla-selection}
export HF_HOME=${HF_HOME:-/scratch1/$USER/hf_cache}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
module purge >/dev/null 2>&1 || true
module load conda >/dev/null 2>&1 || true
eval "$(conda shell.bash hook)"
conda activate vlasel
cd "$VLASEL_ROOT"