"""Paired comparison of two evaluation runs (B minus A) over the episodes both contain.

    python scripts/compare_runs.py baseline_h10 sel_medoid_K8_s0_h10

Pairs by (task, init state); reports success of each, paired difference with stratified bootstrap CI,
discordant counts and exact McNemar p-value, and per-task differences.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse  # noqa: E402

from vlasel.common import load_config, out_dir, write_json  # noqa: E402
from vlasel.runner import load_run  # noqa: E402
from vlasel.stats import paired_compare  # noqa: E402

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("run_a")
p.add_argument("run_b")
p.add_argument("--config", default=None)
args = p.parse_args()
cfg = load_config(args.config)
b = cfg["bootstrap"]
r = paired_compare(load_run(cfg, args.run_a), load_run(cfg, args.run_b), b["n_resamples"], b["ci"], cfg["seed"])
print(f"A = {args.run_a}: {r['a']:.1f}%   B = {args.run_b}: {r['b']:.1f}%   (n = {r['n_pairs']} paired episodes)")
print(f"B - A = {r['diff']:+.1f} pts, 95% CI [{r['lo']:+.1f}, {r['hi']:+.1f}]; B fixes {r['b_wins']}, "
      f"breaks {r['a_wins']}; McNemar exact p = {r['mcnemar_p']:.3g}")
print("| task | A % | B % | B - A |\n|---|---|---|---|")
for t, x in r["per_task"].items():
    print(f"| {t} | {x['a']:.1f} | {x['b']:.1f} | {x['diff']:+.1f} |")
write_json(out_dir(cfg, "comparisons") / f"{args.run_a}__vs__{args.run_b}.json", r)
