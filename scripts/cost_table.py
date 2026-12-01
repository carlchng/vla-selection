"""What selection costs at test time: wall-clock per episode and policy time per decision, from the eval runs.

Every eval episode records wall_s (whole episode: simulation, rendering, policy) and policy_s (time inside the
policy step: sampling the candidates and scoring them). Per-decision policy time = policy_s / n_decisions.
Caveat: runs used different GPU types (A40 / A100 / L40S) with 4 processes sharing a GPU, so compare
the numbers roughly, not to the millisecond.
    python scripts/cost_table.py              # writes results/cost_table.md
"""

import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--out", default="results")
args = ap.parse_args()
R, OUT = Path(args.runs), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

ROWS = [
    ("Policy alone (1 sample)", "baseline_h10"),
    ("Random-of-16", "sel_random_K16_s0_h10"),
    ("Medoid-of-4", "sel_medoid_K4_s0_h10"),
    ("Medoid-of-8", "sel_medoid_K8_s0_h10"),
    ("Medoid-of-16", "sel_medoid_K16_s0_h10"),
    ("DiVeR verifier, K = 4", "sel_ver_outcome_criticality_train_s0_K4_s0_h10"),
    ("DiVeR verifier, K = 8", "sel_ver_outcome_criticality_train_s0_K8_s0_h10"),
    ("DiVeR verifier, K = 16", "sel_ver_outcome_criticality_train_s0_K16_s0_h10"),
    ("Outcome + uniform verifier, K = 16", "sel_ver_outcome_uniform_train_s0_K16_s0_h10"),
    ("Design B critic, K = 16", "sel_crit_sparse_train_s0_K16_s0_h10"),
]
L = ["# Test-time cost of selection", "",
     "Per-decision policy time = sampling all K candidates + scoring them. Runs used different GPU types with "
     "4 processes per GPU, so differences of a few tens of ms are noise.", "",
     "| Method | Success % | Wall time per episode (s) | Policy time per decision (ms) | Decisions per episode |",
     "|---|---|---|---|---|"]
res = {}
for lab, run in ROWS:
    eps = [json.load(open(f)) for f in sorted((R / run / "episodes").glob("*.json"))]
    if not eps:
        print(f"skip {run}: not found")
        continue
    wall = np.array([e["wall_s"] for e in eps])
    nd = np.array([max(e["n_decisions"], 1) for e in eps])
    pol = np.array([e["policy_s"] for e in eps])
    succ = 100 * np.mean([e["success"] for e in eps])
    per_dec = 1000 * pol.sum() / nd.sum()
    res[lab] = dict(run=run, success=succ, wall_s=float(wall.mean()), policy_ms_per_decision=float(per_dec),
                    decisions=float(nd.mean()))
    L.append(f"| {lab} | {succ:.1f} | {wall.mean():.1f} | {per_dec:.0f} | {nd.mean():.1f} |")
(OUT / "cost_table.md").write_text("\n".join(L) + "\n")
json.dump(res, open(OUT / "cost_table.json", "w"), indent=1)
print("\n".join(L))
print(f"\nwrote {OUT}/cost_table.md, cost_table.json")
