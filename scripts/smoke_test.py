"""Phase 1.1: environment report + one plain-policy episode with saved video."""

import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import PolicyBundle, out_dir, standard_init_states, write_json  # noqa: E402
from vlasel.runner import run_set  # noqa: E402

p = parser(__doc__)
p.add_argument("--h", type=int, default=10)
args = p.parse_args()
cfg = setup(args)

info = dict(python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
            cuda=torch.cuda.is_available(), mps=torch.backends.mps.is_available())
for pkg in ["lerobot", "transformers", "mujoco", "robosuite", "hf-libero", "numpy", "qwen-vl-utils", "peft"]:
    try:
        info[pkg] = version(pkg)
    except Exception:
        info[pkg] = None
try:
    info["nvidia_smi"] = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
except FileNotFoundError:
    info["nvidia_smi"] = "nvidia-smi not found"
if torch.cuda.is_available():
    info["gpu"] = torch.cuda.get_device_name(0)
print(json.dumps({k: v for k, v in info.items() if k != "nvidia_smi"}, indent=1))
print(info["nvidia_smi"])

bundle = PolicyBundle(cfg)
info["device"] = str(bundle.device)
info["weights_digest"] = bundle.weights_digest()
run = f"smoke{args.tag}"
write_json(out_dir(cfg, run) / "env_info.json", info)
spec = [dict(task_id=0, init_key="eval0", init_state=standard_init_states(cfg, 0)[0])]
rd = run_set(cfg, bundle, run, spec, h=args.h, mode="plain")
ep = json.load(open(rd / "episodes" / "t0_eval0.json"))
print("smoke episode:", ep)
assert bundle.weights_digest() == info["weights_digest"], "policy weights changed!"
