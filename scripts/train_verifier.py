"""Design A: train a DiVeR-style verifier on the labeled training rollouts (CPU is enough, ~100K rows).

    python scripts/train_verifier.py --label outcome --weighting criticality --seed 0
    python scripts/train_verifier.py --label progress --weighting uniform --split train_500 --seed 1

Inputs: runs/train_rollouts/dataset.npz (derive_targets.py) and splits.json (make_splits.py).
Rows = decision points; x = executed chunk's action-expert rep (exec_rep), y = y_<label>,
w = w_diver (criticality) or 1 (uniform). Validation = the 10% held-out training episodes; the 500
evaluation states are never touched here.
Output: runs/verifiers/<label>_<weighting>_<split>_s<seed>/{model.pt, metrics.json}

Hyperparameters come from config.yaml `verifier:` (paper values, docs/DIVER.md). Which ones are
open decisions or tunable: docs/VERIFIER_DECISIONS.md. Tune only on validation metrics.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import derive_seed, out_dir, write_json  # noqa: E402
from vlasel.verifier import VerifierMLP, auroc, save_verifier  # noqa: E402

LABELS = {"outcome": "y_outcome", "progress": "y_progress", "video": "y_video"}

p = parser(__doc__)
p.add_argument("--label", choices=sorted(LABELS), required=True)
p.add_argument("--weighting", choices=["uniform", "criticality"], required=True)
p.add_argument("--split", default="train", help="train | train_500 | train_1000 (splits.json keys)")
p.add_argument("--seed", type=int, default=0, help="training seed (paper averages 3)")
p.add_argument("--run", default=None, help="rollout run (default train_rollouts{tag})")
p.add_argument("--epochs", type=int, default=None, help="override config (tuning on val only)")
p.add_argument("--lr", type=float, default=None, help="override config (tuning on val only)")
args = p.parse_args()
cfg = setup(args)
vc = cfg["verifier"]
epochs = args.epochs or vc["epochs"]
lr = args.lr or vc["lr"]
run = args.run or f"train_rollouts{args.tag}"
rd = out_dir(cfg, run)
D = np.load(rd / "dataset.npz")
splits = __import__("json").load(open(rd / "splits.json"))

ep_name = D["episode_names"][D["episode"]]
tr = np.isin(ep_name, splits[args.split])
va = np.isin(ep_name, splits["val"])
X = D[vc["input"]].astype(np.float32)
Y = D[LABELS[args.label]].astype(np.float32)
W = D["w_diver"].astype(np.float32) if args.weighting == "criticality" else np.ones(len(Y), np.float32)
Z = D["y_outcome"].astype(np.float32)  # episode success, for a label-independent val metric
assert tr.any() and va.any() and not (tr & va).any()

name = f"{args.label}_{args.weighting}_{args.split}_s{args.seed}{args.tag}"
torch.manual_seed(derive_seed(cfg["seed"], "verifier", name))
gen = torch.Generator().manual_seed(derive_seed(cfg["seed"], "verifier-sampler", name))

model = VerifierMLP(X.shape[1], vc["hidden"], vc["n_hidden_layers"], vc["dropout"], vc["activation"])
model.set_normalization(X[tr], vc["normalize_input"])
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=vc["weight_decay"])

Xt, Yt, Wt = (torch.as_tensor(a[tr]) for a in (X, Y, W))
Xv = torch.as_tensor(X[va])
# Class-balanced sampling [paper]: each class drawn with equal total probability (with replacement).
n_pos, n_neg = float(Yt.sum()), float(len(Yt) - Yt.sum())
if vc["class_balanced"] and n_pos > 0 and n_neg > 0:
    p_row = torch.where(Yt > 0.5, 0.5 / n_pos, 0.5 / n_neg)
else:
    p_row = torch.full((len(Yt),), 1.0 / len(Yt))


def weighted_bce(logit, y, w):
    l = F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w
    # DECIDE: paper Eq. 11 is an expectation of w*BCE -> batch mean (default); "normalized" = sum/sum(w).
    return l.mean() if vc["loss_reduction"] == "mean" else l.sum() / w.sum()


@torch.no_grad()
def evaluate() -> dict:
    model.eval()
    s = model(Xv).numpy()
    model.train()
    lv = weighted_bce(torch.as_tensor(s), torch.as_tensor(Y[va]), torch.as_tensor(W[va])).item()
    return dict(val_loss=lv, val_auroc_label=auroc(s, Y[va]), val_auroc_outcome=auroc(s, Z[va]))


hist, t0 = [], time.time()
bs = vc["batch_size"]
for ep in range(epochs):
    idx = torch.multinomial(p_row, len(Yt), replacement=True, generator=gen)  # one epoch = |train| draws
    tot = 0.0
    for i in range(0, len(idx), bs):
        b = idx[i: i + bs]
        loss = weighted_bce(model(Xt[b]), Yt[b], Wt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(b)
    hist.append(dict(epoch=ep + 1, train_loss=tot / len(idx), **evaluate()))
    print(f"[{name}] epoch {ep + 1}/{epochs} " + " ".join(f"{k}={v:.4f}" for k, v in hist[-1].items()
                                                         if k != "epoch"), flush=True)

# DECIDE: checkpoint = last epoch (paper trains a fixed 30 epochs; it states no early stopping).
best = max(hist, key=lambda r: -np.inf if np.isnan(r["val_auroc_label"]) else r["val_auroc_label"])
vd = out_dir(cfg, "verifiers", name)
meta = dict(name=name, label=args.label, weighting=args.weighting, split=args.split, seed=args.seed, run=run,
            input=vc["input"], epochs=epochs, lr=lr,
            arch=dict(d_in=int(X.shape[1]), hidden=vc["hidden"], n_hidden_layers=vc["n_hidden_layers"],
                      dropout=vc["dropout"], activation=vc["activation"]),
            n_train_rows=int(tr.sum()), n_val_rows=int(va.sum()),
            n_train_episodes=len(splits[args.split]), train_pos_frac=n_pos / len(Yt),
            mean_weight=float(Wt.mean()), checkpoint="last")
save_verifier(vd / "model.pt", model, meta)
write_json(vd / "metrics.json", dict(meta=meta, final=hist[-1], best_epoch_by_val_auroc=best, history=hist,
                                     train_s=time.time() - t0))
print(f"saved {vd / 'model.pt'}  final: {hist[-1]}  (best val AUROC at epoch {best['epoch']})")
