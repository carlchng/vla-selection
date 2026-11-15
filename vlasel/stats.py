"""Bootstrap CIs, per-task tables, paired comparison of two runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def bootstrap_ci(x, n_resamples=10000, ci=0.95, seed=0, strata=None):
    """Percentile bootstrap CI of the mean. With `strata`, resample within each stratum (task)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.integers(0, len(x), size=(n_resamples, len(x)))
        means = x[idx].mean(1)
    else:
        strata = np.asarray(strata)
        sums = np.zeros(n_resamples)
        for s in np.unique(strata):
            xs = x[strata == s]
            sums += xs[rng.integers(0, len(xs), size=(n_resamples, len(xs)))].sum(1)
        means = sums / len(x)
    a = (1 - ci) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def success_table(episodes: list[dict], n_resamples=10000, ci=0.95, seed=0) -> dict:
    """episodes: dicts with task_id, success. Returns per-task and overall mean + CI (in %)."""
    tasks = np.array([e["task_id"] for e in episodes])
    z = np.array([float(e["success"]) for e in episodes])
    out = {"per_task": {}, "n": int(len(z))}
    for t in sorted(set(tasks.tolist())):
        m, lo, hi = bootstrap_ci(z[tasks == t], n_resamples, ci, seed)
        out["per_task"][int(t)] = dict(n=int((tasks == t).sum()), success=100 * m, lo=100 * lo, hi=100 * hi)
    m, lo, hi = bootstrap_ci(z, n_resamples, ci, seed, strata=tasks)
    out["overall"] = dict(success=100 * m, lo=100 * lo, hi=100 * hi)
    return out


def format_table(tab: dict, title: str = "") -> str:
    lines = [f"### {title}" if title else "", "| task | n | success % | 95% CI |", "|---|---|---|---|"]
    for t, r in tab["per_task"].items():
        lines.append(f"| {t} | {r['n']} | {r['success']:.1f} | [{r['lo']:.1f}, {r['hi']:.1f}] |")
    o = tab["overall"]
    lines.append(f"| **all** | {tab['n']} | **{o['success']:.1f}** | [{o['lo']:.1f}, {o['hi']:.1f}] |")
    return "\n".join(lines)


def load_episodes(run_dir: Path) -> list[dict]:
    """Every run directory holds episodes/*.json, one per finished episode."""
    eps = [json.load(open(p)) for p in sorted(Path(run_dir, "episodes").glob("*.json"))]
    return eps


def paired_compare(a: list[dict], b: list[dict], n_resamples=10000, ci=0.95, seed=0) -> dict:
    """Pair episodes by (task_id, init key); report B - A with paired bootstrap CI and exact McNemar."""
    from scipy.stats import binomtest

    ka = {(e["task_id"], e["init_key"]): float(e["success"]) for e in a}
    kb = {(e["task_id"], e["init_key"]): float(e["success"]) for e in b}
    keys = sorted(set(ka) & set(kb))
    if not keys:
        raise ValueError("no paired episodes")
    za, zb = np.array([ka[k] for k in keys]), np.array([kb[k] for k in keys])
    tasks = np.array([k[0] for k in keys])
    m, lo, hi = bootstrap_ci(zb - za, n_resamples, ci, seed, strata=tasks)
    n01 = int(((za == 0) & (zb == 1)).sum())  # B fixes A's failure
    n10 = int(((za == 1) & (zb == 0)).sum())  # B breaks A's success
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
    per_task = {}
    for t in sorted(set(tasks.tolist())):
        sel = tasks == t
        per_task[int(t)] = dict(a=100 * za[sel].mean(), b=100 * zb[sel].mean(), diff=100 * (zb[sel] - za[sel]).mean())
    return dict(n_pairs=len(keys), a=100 * za.mean(), b=100 * zb.mean(), diff=100 * m, lo=100 * lo, hi=100 * hi,
                b_wins=n01, a_wins=n10, mcnemar_p=float(p), per_task=per_task)
