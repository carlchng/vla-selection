"""Design B: train the proposal's chunk critic on the labeled training rollouts (CPU is enough, ~100K rows).

    python scripts/train_critic.py --reward sparse --seed 0
    python scripts/train_critic.py --reward dense_outcome --split train_500 --seed 1

Inputs: runs/train_rollouts/dataset.npz (derive_targets.py) and splits.json (make_splits.py).
Rows = decision points; x = [vlm_feat, state, executed actions] (vlasel/critic.py), y = G_<reward>, the discounted
return of the executed chunk under the base policy (proposal Table 1: sparse = z at the final step, dense =
Robometer progress gained per chunk, dense_outcome = both). Loss = MSE, every row weighted equally, uniform
sampling (no classes to balance). Validation = the 10% held-out training episodes; the 500 evaluation states are
never touched here.
Output: runs/critics/<reward>_<split>_s<seed>/{model.pt, metrics.json}

Hyperparameters come from config.yaml `critic:` (copied from `verifier:`). Tune only on validation metrics.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import derive_seed, out_dir, write_json  # noqa: E402
from vlasel.critic import RETURNS, critic_features  # noqa: E402
from vlasel.verifier import VerifierMLP, auroc, save_verifier  # noqa: E402

p = parser(__doc__)
p.add_argument("--reward", choices=sorted(RETURNS), required=True)
p.add_argument("--split", default="train", help="train | train_500 | train_1000 (splits.json keys)")
p.add_argument("--seed", type=int, default=0, help="training seed")
p.add_argument("--run", default=None, help="rollout run (default train_rollouts{tag})")
p.add_argument("--epochs", type=int, default=None, help="override config (tuning on val only)")
p.add_argument("--lr", type=float, default=None, help="override config (tuning on val only)")
args = p.parse_args()
cfg = setup(args)
cc = cfg["critic"]
epochs = args.epochs or cc["epochs"]
lr = args.lr or cc["lr"]
run = args.run or f"train_rollouts{args.tag}"
rd = out_dir(cfg, run)
D = np.load(rd / "dataset.npz")
splits = json.load(open(rd / "splits.json"))

ep_name = D["episode_names"][D["episode"]]
tr = np.isin(ep_name, splits[args.split])
va = np.isin(ep_name, splits["val"])
X = critic_features(D["vlm_feat"], D["state"], D["actions"])
Y = D[RETURNS[args.reward]].astype(np.float32)
Z = D["y_outcome"].astype(np.float32)  # episode success, for a reward-independent val metric
assert tr.any() and va.any() and not (tr & va).any()

name = f"{args.reward}_{args.split}_s{args.seed}{args.tag}"
torch.manual_seed(derive_seed(cfg["seed"], "critic", name))
gen = torch.Generator().manual_seed(derive_seed(cfg["seed"], "critic-sampler", name))

model = VerifierMLP(X.shape[1], cc["hidden"], cc["n_hidden_layers"], cc["dropout"], cc["activation"])
model.set_normalization(X[tr], cc["normalize_input"])
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cc["weight_decay"])

Xt, Yt = torch.as_tensor(X[tr]), torch.as_tensor(Y[tr])
Xv, Yv = torch.as_tensor(X[va]), Y[va]
mse_mean_pred = float(np.mean((Yv - Y[tr].mean()) ** 2))  # val MSE of always predicting the train mean


@torch.no_grad()
def evaluate() -> dict:
    model.eval()
    q = model(Xv).numpy()
    model.train()
    rho = spearmanr(q, Yv)[0] if q.std() > 0 and Yv.std() > 0 else float("nan")
    return dict(val_mse=float(np.mean((q - Yv) ** 2)), val_spearman=float(rho), val_auroc_outcome=auroc(q, Z[va]))


hist, t0 = [], time.time()
bs = cc["batch_size"]
for ep in range(epochs):
    idx = torch.randperm(len(Yt), generator=gen)
    tot = 0.0
    for i in range(0, len(idx), bs):
        b = idx[i: i + bs]
        loss = F.mse_loss(model(Xt[b]), Yt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(b)
    hist.append(dict(epoch=ep + 1, train_mse=tot / len(idx), **evaluate()))
    print(f"[{name}] epoch {ep + 1}/{epochs} " + " ".join(f"{k}={v:.4f}" for k, v in hist[-1].items()
                                                         if k != "epoch"), flush=True)

# Same checkpoint rule as the verifier: last epoch; the best epoch by val Spearman is only reported.
best = max(hist, key=lambda r: -np.inf if np.isnan(r["val_spearman"]) else r["val_spearman"])
vd = out_dir(cfg, "critics", name)
meta = dict(name=name, reward=args.reward, target=RETURNS[args.reward], gamma=cfg["targets"]["gamma"],
            split=args.split, seed=args.seed, run=run, input=["vlm_feat", "state", "actions"],
            h=int(D["actions"].shape[1]), epochs=epochs, lr=lr,
            arch=dict(d_in=int(X.shape[1]), hidden=cc["hidden"], n_hidden_layers=cc["n_hidden_layers"],
                      dropout=cc["dropout"], activation=cc["activation"]),
            n_train_rows=int(tr.sum()), n_val_rows=int(va.sum()), n_train_episodes=len(splits[args.split]),
            train_target_mean=float(Y[tr].mean()), train_target_std=float(Y[tr].std()),
            val_mse_mean_prediction=mse_mean_pred, checkpoint="last")
save_verifier(vd / "model.pt", model, meta)
write_json(vd / "metrics.json", dict(meta=meta, final=hist[-1], best_epoch_by_val_spearman=best, history=hist,
                                     train_s=time.time() - t0))
print(f"saved {vd / 'model.pt'}  final: {hist[-1]}  (val MSE of predicting the mean: {mse_mean_pred:.4f}; "
      f"best val Spearman at epoch {best['epoch']})")
