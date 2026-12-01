"""Seed-pooled results + slide charts.

For each verifier variant evaluated with 3 training seeds, reports the per-seed success, the mean +- std over
seeds, and paired comparisons in which each eval episode's outcome is averaged over the 3 seeds (so an episode
counts 0, 1/3, 2/3 or 1). CIs come from a paired bootstrap over eval episodes, resampled within task; the
two-sided p-value is the bootstrap tail probability. Note: this CI covers episode-to-episode variation with
the 3 seeds fixed; the per-seed numbers show the seed-to-seed spread.

Also draws the slide charts: main result (one bar per method), K sweep, and training-data size.
CPU only, reads runs/*/episodes/*.json, needs numpy + matplotlib.
    python scripts/pooled_results.py            # writes results/pooled_results.{md,json} + 3 png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs")
p.add_argument("--out", default="results")
p.add_argument("--n-boot", type=int, default=10000)
args = p.parse_args()
R, OUT = Path(args.runs), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

BASE, MEDOID, RANDOM = "baseline_h10", "sel_medoid_K16_s0_h10", "sel_random_K16_s0_h10"
VARIANTS = {  # label -> verifier name prefix (seeds 0-2 appended)
    "Outcome + uniform": "outcome_uniform",
    "Outcome + criticality (DiVeR)": "outcome_criticality",
    "Progress + uniform": "progress_uniform",
    "Progress + criticality": "progress_criticality",
}
SINGLE = {
    "Video-only (Robometer)": "sel_ver_video_criticality_train_s0_K16_s0_h10",
    "Design B critic": "sel_crit_sparse_train_s0_K16_s0_h10",
}


def load(run):
    eps = [json.load(open(f)) for f in sorted((R / run / "episodes").glob("*.json"))]
    if len(eps) != 500:
        raise SystemExit(f"{run}: {len(eps)} episodes, expected 500")
    return {(e["task_id"], e["init_key"]): float(e["success"]) for e in eps}


def seeds(prefix, K=16):
    return [f"sel_ver_{prefix}_train_s{s}_K{K}_s0_h10" for s in range(3)]


ref = load(BASE)
keys = sorted(ref)
task = np.array([k[0] for k in keys])
vec = lambda d: np.array([d[k] for k in keys])  # noqa: E731


def boot(x):
    """Bootstrap means of per-episode values x, resampled within task."""
    sums = np.zeros(args.n_boot)
    for t in np.unique(task):
        xt = x[task == t]
        sums += xt[rng.integers(0, len(xt), size=(args.n_boot, len(xt)))].sum(1)
    return sums / len(x)


def ci(x):
    b = boot(x)
    return 100 * x.mean(), 100 * np.quantile(b, 0.025), 100 * np.quantile(b, 0.975)


def paired(a, b):
    """B - A in points, 95% CI, two-sided bootstrap p."""
    d = b - a
    bd = boot(d)
    p_two = min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))
    return dict(diff=100 * d.mean(), lo=100 * np.quantile(bd, 0.025), hi=100 * np.quantile(bd, 0.975), p=p_two)


policy, medoid, random_ = vec(ref), vec(load(MEDOID)), vec(load(RANDOM))
res = {"methods": {}, "comparisons": {}}
pooled = {}
for label, prefix in VARIANTS.items():
    per = [vec(load(r)) for r in seeds(prefix)]
    pooled[label] = np.mean(per, axis=0)
    rates = [100 * x.mean() for x in per]
    m, lo, hi = ci(pooled[label])
    res["methods"][label] = dict(seeds=rates, mean=float(np.mean(rates)), std=float(np.std(rates, ddof=1)),
                                 lo=lo, hi=hi, vs_policy_per_seed=[100 * (x - policy).mean() for x in per],
                                 vs_medoid_per_seed=[100 * (x - medoid).mean() for x in per])
single = {lab: vec(load(run)) for lab, run in SINGLE.items()}
for lab, x in [("Policy alone", policy), ("Random-of-16", random_), ("Medoid-of-16", medoid), *single.items()]:
    m, lo, hi = ci(x)
    res["methods"][lab] = dict(mean=m, lo=lo, hi=hi)

comps = []
for lab in VARIANTS:
    comps += [(f"{lab} vs policy alone", policy, pooled[lab]), (f"{lab} vs medoid-of-16", medoid, pooled[lab])]
comps += [
    ("Outcome vs progress labels (uniform)", pooled["Progress + uniform"], pooled["Outcome + uniform"]),
    ("Outcome vs progress labels (criticality)", pooled["Progress + criticality"],
     pooled["Outcome + criticality (DiVeR)"]),
    ("Uniform vs criticality weighting (outcome)", pooled["Outcome + criticality (DiVeR)"],
     pooled["Outcome + uniform"]),
    ("Uniform vs criticality weighting (progress)", pooled["Progress + criticality"], pooled["Progress + uniform"]),
]
for name, a, b in comps:
    res["comparisons"][name] = paired(a, b)

def fmt_p(x):
    return "< 0.001" if x < 0.001 else f"{x:.3g}"


### markdown report
L = ["# Seed-pooled results (K = 16, 500 eval episodes, 3 training seeds)", "",
     "Paired comparisons average each eval episode over the 3 seeds; 95% CI from a paired bootstrap over "
     "episodes (resampled within task); p is two-sided. The CI covers episode variation with the 3 seeds fixed; "
     "the seed columns show the seed-to-seed spread.", "",
     "## Success by method", "", "| Method | Seed 0 | Seed 1 | Seed 2 | Mean +- std | 95% CI (pooled) |",
     "|---|---|---|---|---|---|"]
for lab, r in res["methods"].items():
    if "seeds" in r:
        s0, s1, s2 = r["seeds"]
        L.append(f"| {lab} | {s0:.1f} | {s1:.1f} | {s2:.1f} | **{r['mean']:.1f} +- {r['std']:.1f}** | "
                 f"[{r['lo']:.1f}, {r['hi']:.1f}] |")
    else:
        L.append(f"| {lab} | | | | {r['mean']:.1f} (1 run) | [{r['lo']:.1f}, {r['hi']:.1f}] |")
L += ["", "## Paired comparisons (seed-pooled)", "", "| Comparison | Difference (pts) | 95% CI | p | Per seed |",
      "|---|---|---|---|---|"]
for name, c in res["comparisons"].items():
    per = ""
    for lab, r in res["methods"].items():
        if name == f"{lab} vs policy alone":
            per = ", ".join(f"{v:+.1f}" for v in r["vs_policy_per_seed"])
        if name == f"{lab} vs medoid-of-16":
            per = ", ".join(f"{v:+.1f}" for v in r["vs_medoid_per_seed"])
    L.append(f"| {name} | {c['diff']:+.1f} | [{c['lo']:+.1f}, {c['hi']:+.1f}] | {fmt_p(c['p'])} | {per} |")
(OUT / "pooled_results.md").write_text("\n".join(L) + "\n")
json.dump(res, open(OUT / "pooled_results.json", "w"), indent=1)
print("\n".join(L))

### charts (light, slide-sized; palette validated with the dataviz validator: slots 1-4 pass CVD checks)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_FREE, C_OUT, C_PROG, C_B, C_POL = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def policy_line(ax, horizontal=False):
    v = res["methods"]["Policy alone"]["mean"]
    (ax.axvline if horizontal else ax.axhline)(v, color=INK2, lw=1, ls="--", zorder=1)
    return v


### 1. main result
order = [("Policy alone", C_POL), ("Random-of-16", C_FREE), ("Medoid-of-16", C_FREE),
         ("Design B critic", C_B), ("Video-only (Robometer)", C_PROG), ("Progress + criticality", C_PROG),
         ("Progress + uniform", C_PROG), ("Outcome + criticality (DiVeR)", C_OUT), ("Outcome + uniform", C_OUT)]
fig, ax = plt.subplots(figsize=(11, 4.8))
for i, (lab, col) in enumerate(order):
    r = res["methods"][lab]
    ### dot + CI (not bars: the axis does not start at 0)
    ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt="none", ecolor=col,
                elinewidth=2.5, capsize=0, zorder=2)
    if "seeds" in r:
        ax.scatter(r["seeds"], [i + 0.28] * 3, s=22, color="white", edgecolor=INK, linewidth=0.8, zorder=4)
    ax.scatter([r["mean"]], [i], s=110, color=col, edgecolor="white", linewidth=2, zorder=5)
    ax.text(r["hi"] + 0.6, i, f"{r['mean']:.1f}%", va="center", color=INK, fontsize=10)
pv = policy_line(ax, horizontal=True)
ax.set_yticks(range(len(order)), [o[0] for o in order])
ax.set_xlim(25, 50)
ax.set_xlabel("LIBERO-Long success (%), K = 16, 500 eval episodes")
ax.grid(axis="x", color=GRID, zorder=0)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ax.legend(handles=[Patch(color=C_POL, label="Policy alone"), Patch(color=C_FREE, label="Training-free selection"),
                   Patch(color=C_OUT, label="Verifier, outcome labels"),
                   Patch(color=C_PROG, label="Verifier, Robometer labels"), Patch(color=C_B, label="Design B critic"),
                   Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK,
                          label="individual training seeds")],
          loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
ax.set_title("Dot: success (mean over 3 training seeds where small circles show each seed); line: 95% CI", fontsize=10, color=INK2,
             loc="left")
fig.tight_layout()
fig.savefig(OUT / "main_results.png", dpi=200)

### 2. K sweep
Ks = [4, 8, 16]
div = [100 * vec(load(f"sel_ver_outcome_criticality_train_s0_K{k}_s0_h10")).mean() for k in Ks]
med = [100 * vec(load(f"sel_medoid_K{k}_s0_h10")).mean() for k in Ks]
fig, ax = plt.subplots(figsize=(6, 4))
for ys, col, lab in [(div, C_OUT, "DiVeR verifier (seed 0)"), (med, C_FREE, "Medoid")]:
    ax.plot(Ks, ys, color=col, lw=2, marker="o", ms=8, zorder=3)
    ax.text(16.4, ys[-1], lab, color=INK, va="center", fontsize=10)
pv = policy_line(ax)
ax.text(4, pv - 1.2, f"Policy alone {pv:.1f}%", color=INK2, fontsize=9)
ax.set_xticks(Ks)
ax.set_xlim(3, 22)
ax.set_ylim(30, 46)
ax.set_xlabel("Candidates per decision (K)")
ax.set_ylabel("Success (%)")
ax.grid(axis="y", color=GRID, zorder=0)
fig.tight_layout()
fig.savefig(OUT / "k_sweep.png", dpi=200)

### 3. training-data size
ns = [500, 1000, 1800]
runs = ["sel_ver_outcome_criticality_train_500_s0_K16_s0_h10",
        "sel_ver_outcome_criticality_train_1000_s0_K16_s0_h10", "sel_ver_outcome_criticality_train_s0_K16_s0_h10"]
cis = [ci(vec(load(r))) for r in runs]
fig, ax = plt.subplots(figsize=(6, 4))
ax.fill_between(ns, [c[1] for c in cis], [c[2] for c in cis], color=C_OUT, alpha=0.15, lw=0)
ax.plot(ns, [c[0] for c in cis], color=C_OUT, lw=2, marker="o", ms=8, zorder=3)
for n, c in zip(ns, cis):
    ax.text(n, c[0] + 0.8, f"{c[0]:.1f}%", ha="center", color=INK, fontsize=10)
pv = policy_line(ax)
ax.text(500, pv - 1.2, f"Policy alone {pv:.1f}%", color=INK2, fontsize=9)
ax.set_xticks(ns)
ax.set_ylim(30, 48)
ax.set_xlabel("Training episodes (DiVeR verifier, seed 0)")
ax.set_ylabel("Success (%), band = 95% CI")
ax.grid(axis="y", color=GRID, zorder=0)
fig.tight_layout()
fig.savefig(OUT / "data_size.png", dpi=200)
print(f"\nwrote {OUT}/pooled_results.md, pooled_results.json, main_results.png, k_sweep.png, data_size.png")
