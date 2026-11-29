"""Synthetic end-to-end check of train_critic.py + the critic scorer (no simulator needed).

Builds runs/train_rollouts_ctest/{dataset.npz, splits.json} in the derive_targets/make_splits format, with returns
defined as in derive_targets.episode_targets and a planted signal: successful episodes' executed actions are shifted
along a fixed direction, while VLM features and state are pure noise. A working critic must rank held-out
successes above failures for every reward and pick the planted candidate at test time; a broken one (features
misaligned, wrong target column, split leakage, state or actions dropped from the scorer input) will not.
    python tests/test_critic.py --config tests/mac_config.yaml
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import out_dir, require_h  # noqa: E402
from vlasel.critic import RETURNS, make_critic_scorer  # noqa: E402


def returns(z: float, p: np.ndarray, gamma: float) -> dict:
    """G_sparse / G_dense / G_dense_outcome as in derive_targets.episode_targets (not imported: it needs lerobot)."""
    r_sparse = np.zeros(len(p) - 1)
    r_sparse[-1] = z
    r_dense = np.diff(p)
    out = {}
    for k, r in [("G_sparse", r_sparse), ("G_dense", r_dense), ("G_dense_outcome", r_dense + r_sparse)]:
        G, acc = np.zeros(len(r), np.float32), 0.0
        for i in range(len(r) - 1, -1, -1):
            acc = r[i] + gamma * acc
            G[i] = acc
        out[k] = G
    return out


args = parser(__doc__).parse_args()
cfg = setup(args)
h = require_h(cfg)
rng = np.random.default_rng(0)
n_ep, n_dec, d_vlm, d_state, a_dim = 150, 20, 960, 8, 7  # 3000 rows: a 1038-d input overfits on fewer
direction = rng.normal(size=h * a_dim)
direction /= np.linalg.norm(direction)
cols = ["episode", "vlm_feat", "state", "actions", "y_outcome", *RETURNS.values()]
rows, names = {k: [] for k in cols}, []
for e in range(n_ep):
    z = float(e % 3 == 0)
    acts = rng.normal(size=(n_dec, h * a_dim)) + 3.0 * z * direction
    # progress: successes climb to 1; failures peak at 0.4 halfway and fall back to 0.1
    p = (np.linspace(0, 1, n_dec + 1) if z else
         np.concatenate([np.linspace(0, 0.4, n_dec // 2 + 1), np.linspace(0.4, 0.1, n_dec - n_dec // 2 + 1)[1:]]))
    T = dict(y_outcome=np.full(n_dec, z, np.float32), **returns(z, p, cfg["targets"]["gamma"]))
    rows["episode"].append(np.full(n_dec, e, np.int32))
    rows["vlm_feat"].append(rng.normal(size=(n_dec, d_vlm)).astype(np.float16))
    rows["state"].append(rng.normal(size=(n_dec, d_state)).astype(np.float32))
    rows["actions"].append(acts.reshape(n_dec, h, a_dim).astype(np.float32))
    for k in ["y_outcome", *RETURNS.values()]:
        rows[k].append(T[k])
    names.append(f"t{e % 10}_s{e}")
D = {k: np.concatenate(v) for k, v in rows.items()}
rd = out_dir(cfg, "train_rollouts_ctest")
np.savez(rd / "dataset.npz", **D, episode_names=np.array(names))
val = names[1::5]  # mixes successes (e % 3 == 0) and failures
train = [n for n in names if n not in val]
(rd / "splits.json").write_text(json.dumps(dict(val=val, train=train, train_500=train[:20], train_1000=train[:40])))

py = sys.executable
for reward in RETURNS:
    subprocess.run([py, str(ROOT / "scripts/train_critic.py"), "--config", args.config or "config.yaml",
                    "--run", "train_rollouts_ctest", "--reward", reward, "--epochs", "30", "--tag", "_ctest"],
                   check=True)
    m = json.loads((out_dir(cfg, "critics", f"{reward}_train_s0_ctest") / "metrics.json").read_text())
    f = m["final"]
    print(f"{reward}: val AUROC vs outcome = {f['val_auroc_outcome']:.3f}, val Spearman = {f['val_spearman']:.3f}, "
          f"val MSE = {f['val_mse']:.4f} (predicting the mean: {m['meta']['val_mse_mean_prediction']:.4f})")
    assert f["val_auroc_outcome"] > 0.9, "critic failed to learn the planted signal"
    assert f["val_mse"] < m["meta"]["val_mse_mean_prediction"], "critic is no better than predicting the mean"


class FakeCands:  # the scorer reads .actions, .vlm_feat and .state
    def __init__(self, actions, vlm_feat, state):
        self.actions, self.vlm_feat, self.state = actions, vlm_feat, state


acts = rng.normal(size=(8, 50, a_dim)).astype(np.float32)  # full 50-action chunks; the scorer keeps the first h
acts[5, :h] += 3.0 * direction.reshape(h, a_dim)  # one "successful-looking" candidate
vlm, state = rng.normal(size=d_vlm).astype(np.float32), rng.normal(size=d_state).astype(np.float32)
for reward in RETURNS:
    sc = make_critic_scorer(out_dir(cfg, "critics", f"{reward}_train_s0_ctest") / "model.pt")
    s = sc(FakeCands(acts, vlm, state), None)
    assert s.shape == (8,) and int(np.argmax(s)) == 5, (reward, s)
    print(f"{reward}: scorer picks the planted candidate ({int(np.argmax(s))})")
try:
    sc(FakeCands(acts, vlm, None), None)
    raise AssertionError("scorer accepted candidates without a robot state")
except RuntimeError:
    pass
print("CRITIC TEST OK")
