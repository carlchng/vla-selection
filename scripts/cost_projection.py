"""Phase 2.13: compute used so far and projected cost of the remaining evaluations, from measured timings.

Per-episode cost model for a K-candidate selection eval (all terms measured on this machine):
  episode_s(K) = steps * env_step_s + decisions * (obs_prep_s + prefix_s + denoise_s(K)) + scorer
with denoise_s(K) a linear fit to the K = 1, 8, 32 timings of verify_sampling.json, env_step_s and
obs_prep_s from the baseline run, and steps/decisions per episode from the baseline run (selection
runs have similar lengths; measured selection runs, when present, are reported next to the model).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import out_dir, require_h, write_json  # noqa: E402
from vlasel.runner import load_run  # noqa: E402

p = parser(__doc__)
args = p.parse_args()
cfg = setup(args)
h = require_h(cfg)
root = out_dir(cfg)
tag = args.tag

# ---------------- measured pieces
vs = json.load(open(root / f"verify_sampling{tag}.json"))["timing"]
Ks = np.array([int(k) for k in vs])
den = np.array([vs[k]["denoise_s"] for k in vs])
pre = float(np.mean([v["prefix_s"] for v in vs.values()]))
slope, icpt = np.polyfit(Ks, den, 1)
base = load_run(cfg, f"baseline_h{h}{tag}") or load_run(cfg, f"hsweep_h{h}{tag}")
steps = float(np.mean([e["length"] for e in base]))
decs = float(np.mean([e["n_decisions"] for e in base]))
env_s = float(np.mean([(e["wall_s"] - e["policy_s"]) / max(e["length"], 1) for e in base]))
# obs preprocessing per decision: measured selection runs give policy_s = decisions * (prep + prefix +
# denoise(K)); fall back to the plain run, which preprocesses every env step (h times per decision).
sel_eps = [e for d in root.glob(f"sel_*_h{h}{tag}") for e in load_run(cfg, d.name)]
if sel_eps:
    prep = float(np.mean([e["policy_s"] / max(e["n_decisions"], 1) - pre - icpt - slope * e["K"] for e in sel_eps]))
else:
    plain_pol = float(np.mean([e["policy_s"] / max(e["n_decisions"], 1) for e in base]))
    prep = (plain_pol - pre - icpt - slope) / h
prep = max(prep, 0.0)


def ep_s(K):
    return steps * env_s + decs * (prep + pre + icpt + slope * K)


proj = {K: dict(episode_s=ep_s(K), eval500_h=500 * ep_s(K) / 3600) for K in [1, 4, 8, 16, 32]}
measured = {}
for d in sorted(root.glob(f"sel_*_h{h}{tag}")):
    eps = load_run(cfg, d.name)
    if eps:
        measured[d.name] = dict(n=len(eps), episode_s=float(np.mean([e["wall_s"] for e in eps])))

# Robometer
rq = []
for f in list(root.glob("robometer_check*/summary.json")) + list(root.glob("train_rollouts*/robometer/timing_shard*.json")):
    j = json.load(open(f))
    if "sec_per_query" in j:
        rq.append(j["sec_per_query"])
sec_q = float(np.mean(rq)) if rq else None

# ---------------- used so far: every episode JSON + Robometer queries actually run
used_s = 0.0
for f in root.glob("*/episodes/*.json"):
    used_s += json.load(open(f))["wall_s"]
n_rm = sum(len(list(d.glob("*.npz"))) for d in root.glob("*/robometer")) + \
    sum(len(list(d.glob("t*.npz"))) for d in root.glob("robometer_check*"))
used = dict(episode_hours=used_s / 3600, robometer_episodes_labeled=n_rm)

# ---------------- remaining plan (edit counts here when the fork is decided)
plan = {
    "baselines: random-of-8 (500 eps), medoid-of-4, medoid-of-16": [8, 4, 16],
    "Fork A (DiVeR verifier): labels {outcome, progress, video} at K=8": [8, 8, 8],
    "Fork A: K sweep {4, 16} for best label": [4, 16],
    "Fork A: data-size sweep {500, 1000} at K=8": [8, 8],
    "Fork B (critic): returns {sparse, dense, dense+outcome} at K=8": [8, 8, 8],
    "Fork B: K sweep {4, 16} for best return": [4, 16],
    "Fork B: data-size sweep {500, 1000} at K=8": [8, 8],
}
plan_h = {k: sum(500 * ep_s(K) / 3600 for K in v) for k, v in plan.items()}
out = dict(device_note="timings measured on the machine that produced the runs (dev box = Apple M5/MPS)",
           h=h, steps_per_episode=steps, decisions_per_episode=decs, env_step_s=env_s, obs_prep_s=prep,
           prefix_s=pre, denoise_s_fit=dict(intercept=icpt, per_candidate=slope), projection=proj,
           measured_selection_runs=measured, robometer_sec_per_query=sec_q, used=used, plan_hours=plan_h,
           plan_total_hours_one_branch=dict(
               A=plan_h[list(plan)[0]] + sum(v for k, v in plan_h.items() if k.startswith("Fork A")),
               B=plan_h[list(plan)[0]] + sum(v for k, v in plan_h.items() if k.startswith("Fork B"))))
if sec_q:
    q_per_ep = decs + 1
    out["robometer_label_2000_eps_hours"] = 2000 * q_per_ep * sec_q / 3600
print(json.dumps(out, indent=1, default=float))
write_json(root / f"cost_projection{tag}.json", out)
