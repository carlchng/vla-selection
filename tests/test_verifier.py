"""Synthetic end-to-end check of train_verifier.py + the verifier scorer (no simulator needed).

Builds runs/train_rollouts_vtest/{dataset.npz, splits.json} in the derive_targets/make_splits format, with a
planted signal: successful episodes' reps are shifted along a fixed direction. A working trainer must reach a
high validation AUROC; a broken one (labels misaligned, weights ignored, split leakage) will not.
    python tests/test_verifier.py --config tests/mac_config.yaml
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import out_dir  # noqa: E402
from vlasel.verifier import auroc, make_verifier_scorer  # noqa: E402

args = parser(__doc__).parse_args()
cfg = setup(args)
rng = np.random.default_rng(0)
n_ep, n_dec, d = 60, 20, 480
direction = rng.normal(size=d)
direction /= np.linalg.norm(direction)
rows, names, ztab = {k: [] for k in ["episode", "exec_rep", "y_outcome", "y_progress", "y_video", "w_diver"]}, [], []
for e in range(n_ep):
    z = float(e % 3 == 0)
    x = rng.normal(size=(n_dec, d)) + 3.0 * z * direction  # Bayes-optimal row AUROC ~0.98
    rows["episode"].append(np.full(n_dec, e, np.int32))
    rows["exec_rep"].append(x.astype(np.float16))
    rows["y_outcome"].append(np.full(n_dec, z, np.float32))
    rows["y_progress"].append(np.maximum(z, np.arange(n_dec) < 8).astype(np.float32))
    rows["y_video"].append(np.full(n_dec, z, np.float32))
    rows["w_diver"].append(np.clip(np.exp(0.5 * rng.normal(size=n_dec)), 0.4, 2.5).astype(np.float32))
    names.append(f"t{e % 10}_s{e}")
    ztab.append(z)
D = {k: np.concatenate(v) for k, v in rows.items()}
rd = out_dir(cfg, "train_rollouts_vtest")
np.savez(rd / "dataset.npz", **D, episode_names=np.array(names))
val = names[1::5]  # mixes successes (e % 3 == 0) and failures
train = [n for n in names if n not in val]
(rd / "splits.json").write_text(json.dumps(dict(val=val, train=train, train_500=train[:20], train_1000=train[:40])))

py = sys.executable
for label, wt in [("outcome", "criticality"), ("progress", "uniform")]:
    subprocess.run([py, str(ROOT / "scripts/train_verifier.py"), "--config", args.config or "config.yaml",
                    "--run", "train_rollouts_vtest", "--label", label, "--weighting", wt, "--epochs", "30",
                    "--tag", "_vtest"], check=True)
    vd = out_dir(cfg, "verifiers", f"{label}_{wt}_train_s0_vtest")
    m = json.loads((vd / "metrics.json").read_text())
    a = m["final"]["val_auroc_outcome"]
    print(f"{label}/{wt}: val AUROC vs outcome = {a:.3f}")
    # outcome labels match the planted signal exactly; synthetic progress labels also mark the first 8 decisions
    # of failures positive regardless of x, so they only partly agree with it.
    assert a > (0.9 if label == "outcome" else 0.7), "verifier failed to learn the planted signal"


class FakeCands:  # the scorer only reads .reps
    def __init__(self, reps):
        self.reps = reps


sc = make_verifier_scorer(out_dir(cfg, "verifiers", "outcome_criticality_train_s0_vtest") / "model.pt")
reps = rng.normal(size=(8, d)).astype(np.float32)
reps[5] += 3.0 * direction  # one "successful-looking" candidate
s = sc(FakeCands(reps), None)
assert s.shape == (8,) and int(np.argmax(s)) == 5, s
print("scorer picks the planted candidate:", int(np.argmax(s)), "| auroc self-test:", auroc([0.1, 0.9], [0, 1]))
print("VERIFIER TEST OK")
