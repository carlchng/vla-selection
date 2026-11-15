#!/usr/bin/env bash
# Create the environment, pin it, initialise LIBERO non-interactively, prefetch all models.
# Usage: bash setup_env.sh [env_name]      (needs conda; Linux+CUDA is the target, macOS works for dev)
set -euo pipefail
ENV=${1:-vlasel}
conda create -y -q -n "$ENV" python=3.12
PY=$(conda run -n "$ENV" which python)
PIP="$PY -m pip"

if [[ -f requirements.lock ]]; then
  # Exact pins. hf-libero/robomimic are installed --no-deps because their egl_probe dep does not build
  # on macOS; on Linux we add the EGL probe back explicitly.
  grep -viE "^(hf-libero|robomimic)==" requirements.lock > /tmp/vlasel_req.txt
  $PIP install -q -r /tmp/vlasel_req.txt
else
  $PIP install -q "lerobot[smolvla,robometer,libero,dataset,matplotlib-dep]==0.7.0"
fi
$PIP install -q --no-deps "hf-libero==0.1.4" "robomimic==0.2.0"
if [[ "$(uname)" == "Linux" ]]; then $PIP install -q "hf-egl-probe>=1.0.1"; fi

# LIBERO asks interactively for a dataset path on first import; answer "n" (defaults).
echo n | $PY -c "import libero.libero" >/dev/null 2>&1 || true
test -f ~/.libero/config.yaml && echo "LIBERO config: ~/.libero/config.yaml"

# Prefetch every model once; scripts then run with HF_HUB_OFFLINE=1 (set in vlasel/common.py).
HF_HUB_OFFLINE=0 $PY - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("HuggingFaceVLA/smolvla_libero", revision="6721902bc4d61e50a3bfdb11dfb4cb626f05d102")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Instruct")
snapshot_download("lerobot/Robometer-4B", revision="d909dc9caf341cfbe72c77d65acb6c13cd932d1a")
snapshot_download("Qwen/Qwen3-VL-4B-Instruct", allow_patterns=["*.json", "*.txt", "*.jinja", "tokenizer*", "*.model"])
from libero.libero import get_assets_path; get_assets_path()  # LIBERO scene assets
from lerobot.sim.integrations.libero import _get_suite
print("tasks:", len(_get_suite("libero_10").tasks))
EOF
echo "Done. Run scripts with: MUJOCO_GL=egl $PY scripts/<name>.py   (macOS: MUJOCO_GL=cgl)"
