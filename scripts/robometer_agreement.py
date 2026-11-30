"""How well does Robometer's judgment agree with the simulator's success signal on the training rollouts?

Reads runs/<run>/robometer/*.npz (z = simulator success, s = Robometer success prob, p = progress, per boundary)
and reports: confusion matrix of z_hat = 1[s_final >= threshold] vs z, accuracy / precision / recall,
AUROC of s_final and p_final for predicting z, the accuracy-maximizing threshold (for reference only),
and per-task accuracy. CPU only, seconds.
    python scripts/robometer_agreement.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import out_dir, write_json  # noqa: E402


### Mann-Whitney AUROC (ties get average ranks); nan if a class is missing
def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n_pos, n_neg = label.sum(), (~label).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


p = parser(__doc__)
p.add_argument("--run", default=None)
args = p.parse_args()
cfg = setup(args)
run = args.run or f"train_rollouts{args.tag}"
files = sorted(out_dir(cfg, run, "robometer").glob("t*.npz"))
if not files:
    raise SystemExit("no Robometer label files found")

### one row per episode: task, simulator outcome, final Robometer success prob and progress
task, z, s_fin, p_fin = [], [], [], []
for f in files:
    d = np.load(f)
    task.append(int(f.stem.split("_")[0][1:]))  # names look like t3_s1030012
    z.append(bool(d["z"]))
    s_fin.append(float(d["s"][-1]))
    p_fin.append(float(d["p"][-1]))
task, z, s_fin, p_fin = map(np.array, (task, z, s_fin, p_fin))

thr = cfg["robometer"]["success_threshold"]
zh = s_fin >= thr
tp, fp = int((zh & z).sum()), int((zh & ~z).sum())
fn, tn = int((~zh & z).sum()), int((~zh & ~z).sum())
grid = np.linspace(0, 1, 101)
acc_grid = [float(((s_fin >= t) == z).mean()) for t in grid]
best = int(np.argmax(acc_grid))

res = dict(
    n_episodes=len(z), threshold=thr,
    sim_success_rate=float(z.mean()), robometer_success_rate=float(zh.mean()),
    confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn),
    accuracy=float((zh == z).mean()),
    precision=tp / (tp + fp) if tp + fp else float("nan"),  # of Robometer "successes", share that really succeeded
    recall=tp / (tp + fn) if tp + fn else float("nan"),     # of real successes, share Robometer caught
    false_success_rate_on_failures=fp / (fp + tn) if fp + tn else float("nan"),
    auroc_s_final=auroc(s_fin, z), auroc_p_final=auroc(p_fin, z),
    best_threshold_for_reference=float(grid[best]), best_accuracy_for_reference=acc_grid[best],
    per_task={int(t): dict(n=int((task == t).sum()), sim_success=float(z[task == t].mean()),
                           accuracy=float((zh[task == t] == z[task == t]).mean()))
              for t in np.unique(task)},
)
write_json(out_dir(cfg, run) / "robometer_agreement.json", res)

print(f"Robometer vs simulator on {res['n_episodes']} episodes (threshold {thr})")
print(f"  success rate: simulator {res['sim_success_rate']:.1%}, Robometer {res['robometer_success_rate']:.1%}")
print(f"  accuracy {res['accuracy']:.1%}  precision {res['precision']:.1%}  recall {res['recall']:.1%}  "
      f"false 'success' on failures {res['false_success_rate_on_failures']:.1%}")
print(f"  confusion: TP {tp}  FP {fp}  FN {fn}  TN {tn}")
print(f"  AUROC (predicting sim success): final success prob {res['auroc_s_final']:.3f}, "
      f"final progress {res['auroc_p_final']:.3f}")
print(f"  (reference only, not for tuning: best threshold {grid[best]:.2f} -> accuracy {acc_grid[best]:.1%})")
print("  per task accuracy: " + "  ".join(f"t{t} {v['accuracy']:.0%}" for t, v in res["per_task"].items()))
