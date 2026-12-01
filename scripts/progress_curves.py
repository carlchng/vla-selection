"""Why Robometer progress labels don't help: progress curves of successful vs failed training rollouts.

Reads runs/train_rollouts/robometer/*.npz (p = progress at each decision boundary, z = simulator success),
puts every episode on a 0-1 time axis, and plots (a) median progress over the episode with the 25-75% band
for successes and failures, and (b) the highest progress each failed episode reached.
CPU only, seconds.
    python scripts/progress_curves.py        # writes results/progress_curves.png + .json
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/train_rollouts")
ap.add_argument("--out", default="results")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

grid = np.linspace(0, 1, 41)
curves, z, peak, peak_t, final = [], [], [], [], []
for f in sorted(Path(args.run, "robometer").glob("t*.npz")):
    d = np.load(f)
    p, b = np.asarray(d["p"], float), np.asarray(d["boundaries"], float)
    t = b / b[-1] if b[-1] > 0 else np.linspace(0, 1, len(p))
    curves.append(np.interp(grid, t, p))
    z.append(bool(d["z"]))
    peak.append(p.max())
    peak_t.append(t[int(np.argmax(p))])
    final.append(p[-1])
curves, z = np.array(curves), np.array(z)
peak, peak_t, final = map(np.array, (peak, peak_t, final))
fail = ~z

stats = dict(
    n_success=int(z.sum()), n_failure=int(fail.sum()),
    failure_peak_progress_median=float(np.median(peak[fail])),
    failure_frac_peak_ge_0_5=float((peak[fail] >= 0.5).mean()),
    failure_frac_peak_ge_0_8=float((peak[fail] >= 0.8).mean()),
    failure_peak_time_median=float(np.median(peak_t[fail])),
    failure_final_progress_median=float(np.median(final[fail])),
    success_final_progress_median=float(np.median(final[z])),
)
json.dump(stats, open(OUT / "progress_curves.json", "w"), indent=1)
print(f"{stats['n_success']} successful, {stats['n_failure']} failed training rollouts")
print(f"failed episodes: median peak progress {stats['failure_peak_progress_median']:.2f}, "
      f"{stats['failure_frac_peak_ge_0_5']:.0%} reach >= 0.5, {stats['failure_frac_peak_ge_0_8']:.0%} reach >= 0.8, "
      f"peak at {stats['failure_peak_time_median']:.0%} of the episode (median)")
print(f"final progress (median): successes {stats['success_final_progress_median']:.2f}, "
      f"failures {stats['failure_final_progress_median']:.2f}")

### chart (palette slots 1-2 of the validated default palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_S, C_F = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
for mask, col, lab in [(z, C_S, "Successful episodes"), (fail, C_F, "Failed episodes")]:
    q25, q50, q75 = np.quantile(curves[mask], [0.25, 0.5, 0.75], axis=0)
    a1.fill_between(grid, q25, q75, color=col, alpha=0.15, lw=0)
    a1.plot(grid, q50, color=col, lw=2)
    a1.text(1.02, q50[-1], f"{lab}\n(n = {int(mask.sum())})", color=INK, va="center", fontsize=9)
a1.set_xlim(0, 1.32)
a1.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "end"])
a1.set_ylim(0, 1.02)
a1.set_xlabel("Time in episode")
a1.set_ylabel("Robometer progress (median, 25-75% band)")
a1.grid(axis="y", color=GRID)
a1.set_title("(a) Progress over the episode", loc="left", fontsize=10, color=INK2)

a2.hist(peak[fail], bins=np.linspace(0, 1, 21), color=C_F, edgecolor="white", linewidth=2)
a2.axvline(0.5, color=INK2, lw=1, ls="--")
a2.text(0.52, a2.get_ylim()[1] * 0.92, f"{stats['failure_frac_peak_ge_0_5']:.0%} of failures\nreach >= 0.5",
        color=INK, fontsize=9, va="top")
a2.set_xlabel("Highest progress reached by a failed episode")
a2.set_ylabel("Failed episodes")
a2.grid(axis="y", color=GRID)
a2.set_title("(b) How far failures get before failing", loc="left", fontsize=10, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "progress_curves.png", dpi=200)
print(f"wrote {OUT}/progress_curves.png, progress_curves.json")
