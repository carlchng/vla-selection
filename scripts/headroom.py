"""Phase 1.5: headroom (pass@1 vs pass@8) and criticality u.

10 standard states per task x 8 attempts with different noise seeds (namespace headroom_a{a}).
Every attempt executes the policy's own sample (first candidate). Attempt 0 draws K=32 candidates per
decision point and logs them, to measure criticality u (its trajectory is identical to K=1 because
candidate noises do not depend on K).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import PolicyBundle, out_dir, require_h, write_json  # noqa: E402
from vlasel.runner import eval_episode_specs, load_run, run_set  # noqa: E402
from vlasel.stats import bootstrap_ci  # noqa: E402

p = parser(__doc__)
p.add_argument("--attempts", type=int, default=None)
args = p.parse_args()
cfg = setup(args)
h = require_h(cfg)
hc = cfg["headroom"]
A = args.attempts or hc["attempts"]
n = args.states_per_task or hc["states_per_task"]
specs = eval_episode_specs(cfg, n, args.task_list)
runs = [f"headroom_h{h}_a{a}{args.tag}" for a in range(A)]

if not args.summarize_only:
    bundle = PolicyBundle(cfg)
    for a in range(A):
        run_set(cfg, bundle, runs[a], specs, h=h, mode="select", K=hc["k_criticality"] if a == 0 else 1,
                scorer="first", noise_ns=f"headroom_a{a}", log_decisions=(a == 0), shard=args.shard,
                save_video=(a == 0) and not args.no_video)

# ---------------- pass@k
succ = {}  # (task, key) -> list of attempt outcomes
for a in range(A):
    for e in load_run(cfg, runs[a]):
        succ.setdefault((e["task_id"], e["init_key"]), {})[a] = float(e["success"])
keys = sorted(k for k, v in succ.items() if len(v) == A)
Z = np.array([[succ[k][a] for a in range(A)] for k in keys])
tasks = np.array([k[0] for k in keys])
p1, pA = Z.mean(1), Z.max(1)
out = {"n_states": len(keys), "attempts": A, "per_task": {}}
print(f"\n| task | states | pass@1 % | pass@{A} % | gap |\n|---|---|---|---|---|")
for t in sorted(set(tasks.tolist())):
    s = tasks == t
    out["per_task"][t] = dict(pass1=100 * p1[s].mean(), passA=100 * pA[s].mean())
    print(f"| {t} | {s.sum()} | {100 * p1[s].mean():.1f} | {100 * pA[s].mean():.1f} | "
          f"{100 * (pA[s].mean() - p1[s].mean()):.1f} |")
b = cfg["bootstrap"]
gm, glo, ghi = bootstrap_ci(pA - p1, b["n_resamples"], b["ci"], cfg["seed"], strata=tasks)
out["overall"] = dict(pass1=100 * p1.mean(), passA=100 * pA.mean(), gap=100 * gm, gap_lo=100 * glo, gap_hi=100 * ghi)
print(f"| **all** | {len(keys)} | {100 * p1.mean():.1f} | {100 * pA.mean():.1f} | "
      f"**{100 * gm:.1f}** [{100 * glo:.1f}, {100 * ghi:.1f}] |")

# ---------------- criticality from attempt 0
rd0 = out_dir(cfg, runs[0])
U, rel_t, ep_succ, per_ep = [], [], [], []
for f in sorted((rd0 / "decisions").glob("*.npz")):
    d = np.load(f)
    u = d["u"].astype(np.float64)
    if len(u) == 0:
        continue
    U.append(u), rel_t.append(np.linspace(0, 1, len(u))), ep_succ.append(np.full(len(u), bool(d["success"])))
    per_ep.append(dict(name=f.stem, success=bool(d["success"]), u=u))
if U:
    allu, allt, alls = np.concatenate(U), np.concatenate(rel_t), np.concatenate(ep_succ)
    ep_means = np.array([e["u"].mean() for e in per_ep])
    within_var = np.mean([e["u"].var() for e in per_ep])
    crit = dict(
        n_decisions=int(len(allu)), n_episodes=len(per_ep),
        quantiles={q: float(np.quantile(allu, q)) for q in [0.05, 0.25, 0.5, 0.75, 0.95]},
        mean=float(allu.mean()), std=float(allu.std()),
        frac_variance_within_episode=float(within_var / allu.var()) if allu.var() > 0 else None,
        mean_within_episode_cv=float(np.mean([e["u"].std() / e["u"].mean() for e in per_ep if e["u"].mean() > 0])),
        u_by_time_decile=[float(allu[(allt >= q / 10) & (allt < (q + 1) / 10 + (q == 9))].mean()) for q in range(10)],
        u_success_eps=float(allu[alls].mean()) if alls.any() else None,
        u_failure_eps=float(allu[~alls].mean()) if (~alls).any() else None,
        episode_mean_u_spread=dict(min=float(ep_means.min()), max=float(ep_means.max())),
    )
    out["criticality"] = crit
    print("\ncriticality u:", {k: v for k, v in crit.items()})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(allu, bins=50)
    ax[0].set(title=f"u over {len(allu)} decision points", xlabel="u", ylabel="count")
    for e in per_ep[:: max(1, len(per_ep) // 12)]:
        ax[1].plot(e["u"], color="tab:green" if e["success"] else "tab:red", alpha=0.6, lw=1)
    ax[1].set(title="u within episodes (green=success, red=failure)", xlabel=f"decision index (h={h})", ylabel="u")
    ax[2].plot(np.arange(10) / 10 + 0.05, crit["u_by_time_decile"], "o-")
    ax[2].set(title="mean u by normalized episode time", xlabel="fraction of episode", ylabel="mean u")
    fig.tight_layout()
    fig.savefig(out_dir(cfg) / f"headroom_criticality{args.tag}.png", dpi=110)

gate = out["overall"]["gap"] >= 5.0
out["gate_a_pass"] = bool(gate)
print(f"\nGATE (a): pass@{A} - pass@1 = {out['overall']['gap']:.1f} pts  ->  {'PASS' if gate else 'FAIL'} (need >= 5)")
write_json(out_dir(cfg) / f"headroom_summary{args.tag}.json", out)
