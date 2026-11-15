"""Phase 1.6: does Robometer agree with simulator success on saved baseline rollouts?

Picks 50 baseline episodes (>= 20 failures when available, rest successes, chosen with a fixed seed),
queries progress p and success prob s at every chunk boundary (video truncated there, uniformly
subsampled to the frame budget), and reports accuracy/AUROC of final progress and of the success
prediction vs. simulator success, seconds per query, and progress plots (3 successes, 3 failures).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import out_dir, read_video, require_h, save_npz_atomic, task_language, write_json  # noqa: E402
from vlasel.robometer import RobometerLabeler, plain_boundaries  # noqa: E402
from vlasel.runner import load_run  # noqa: E402


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


p = parser(__doc__)
p.add_argument("--run", default=None, help="run to label (default: baseline_h{h}{tag})")
p.add_argument("--n", type=int, default=None)
args = p.parse_args()
cfg = setup(args)
h = require_h(cfg)
rc = cfg["robometer"]
run = args.run or f"baseline_h{h}{args.tag}"
N = args.n or rc["check_episodes"]
eps = [e for e in load_run(cfg, run) if "video" in e]
rng = np.random.default_rng(cfg["seed"])
fails = [e for e in eps if not e["success"]]
succs = [e for e in eps if e["success"]]
rng.shuffle(fails), rng.shuffle(succs)
n_fail = min(len(fails), max(rc["check_min_failures"], N - len(succs)))
chosen = fails[:n_fail] + succs[: N - n_fail]
print(f"{run}: {len(eps)} episodes with video; using {n_fail} failures + {len(chosen) - n_fail} successes")

od = out_dir(cfg, f"robometer_check{args.tag}")
lab = None
rows = []
for e in chosen:
    name = f"t{e['task_id']}_{e['init_key']}"
    f = od / f"{name}.npz"
    if not f.exists():
        lab = lab or RobometerLabeler(cfg)
        frames = read_video(out_dir(cfg, run) / e["video"])
        b = plain_boundaries(e["length"], e["h"])
        assert len(frames) == e["length"] + 1, (len(frames), e["length"])
        pr, sp = lab.label(frames, task_language(cfg, e["task_id"]), b)
        save_npz_atomic(f, p=pr, s=sp, boundaries=np.array(b), z=np.array(e["success"]))
        print(f"{name} z={e['success']} p_final={pr[-1]:.2f} s_final={sp[-1]:.2f} "
              f"({len(b)} queries, {lab.sec_per_query:.2f} s/query)", flush=True)
    d = np.load(f)
    rows.append(dict(name=name, task=e["task_id"], z=bool(d["z"]), p=d["p"], s=d["s"], b=d["boundaries"]))

z = np.array([r["z"] for r in rows])
pf = np.array([r["p"][-1] for r in rows])
sf = np.array([r["s"][-1] for r in rows])
pmax = np.array([r["p"][1:].max() for r in rows])
thr = rc["success_threshold"]
res = dict(
    run=run, n=len(rows), n_success=int(z.sum()), n_failure=int((~z).sum()), frame_budget=rc["frame_budget"],
    final_progress=dict(auroc=auroc(pf, z), acc_at_0p5=float(((pf >= 0.5) == z).mean()),
                        mean_success=float(pf[z].mean()) if z.any() else None,
                        mean_failure=float(pf[~z].mean()) if (~z).any() else None),
    success_pred=dict(auroc=auroc(sf, z), acc_at_thr=float(((sf >= thr) == z).mean()), threshold=thr,
                      false_pos=int(((sf >= thr) & ~z).sum()), false_neg=int(((sf < thr) & z).sum())),
    max_progress_auroc=auroc(pmax, z),
    frac_failures_peak_at_last_chunk=float(np.mean([np.argmax(r["p"][1:]) == len(r["p"]) - 2
                                                    for r in rows if not r["z"]])) if (~z).any() else None,
)
if lab is not None:
    res["sec_per_query"] = lab.sec_per_query
    res["device"] = str(lab.device)
    res["queries_timed"] = lab.n_queries
print(res)
write_json(od / "summary.json", res)

# plots: 3 successes + 3 failures, peak (earliest argmax over chunk-end progress) marked
pick = [r for r in rows if r["z"]][:3] + [r for r in rows if not r["z"]][:3]
fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
for ax, r in zip(axes.flat, pick):
    ax.plot(r["b"], r["p"], "-o", ms=3, label="progress p")
    ax.plot(r["b"], r["s"], "--", alpha=0.6, label="success prob")
    i_star = int(np.argmax(r["p"][1:])) + 1
    ax.axvline(r["b"][i_star], color="k", ls=":", lw=1)
    ax.plot(r["b"][i_star], r["p"][i_star], "r*", ms=14, label=f"peak (chunk {i_star - 1})")
    ax.set(title=f"{r['name']}  z={int(r['z'])}", xlabel="env step", ylim=(-0.05, 1.05))
    ax.legend(fontsize=7)
for ax in list(axes.flat)[len(pick):]:
    ax.axis("off")
fig.suptitle(f"Robometer progress on baseline rollouts (top: successes, bottom: failures), budget={rc['frame_budget']} frames")
fig.tight_layout()
fig.savefig(od / "progress_examples.png", dpi=110)
print("plot:", od / "progress_examples.png")
