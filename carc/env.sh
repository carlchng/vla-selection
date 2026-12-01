#!/usr/bin/env bash
# Source this on CARC before anything else:  source carc/env.sh
export VLASEL_ROOT=${VLASEL_ROOT:-/scratch1/$USER/vla-selection}
export HF_HOME=${HF_HOME:-/scratch1/$USER/hf_cache}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
# batch shells submitted from a non-login shell lack the Lmod `module` function
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module purge >/dev/null 2>&1 || true
module load conda >/dev/null 2>&1 || true
eval "$(conda shell.bash hook)"
conda activate vlasel 2>/dev/null || echo "carc/env.sh: conda env vlasel not built yet (sbatch carc/setup.sbatch)"
export PATH="$CONDA_PREFIX/bin:$PATH"
mkdir -p "$VLASEL_ROOT/logs"
cd "$VLASEL_ROOT"