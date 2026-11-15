"""Phase 1.2: plain policy at each h in config h.candidates on 10 standard states per task.

Picks the LARGEST h whose overall success is within `h.tolerance_points` of the best h, and prints it.
Set config.yaml h.chosen to that value by hand (it is recorded in NOTES.md with the reasoning).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlasel.cli import parser, setup, summarize  # noqa: E402
from vlasel.common import PolicyBundle, out_dir, write_json  # noqa: E402
from vlasel.runner import eval_episode_specs, load_run, run_set  # noqa: E402

p = parser(__doc__)
p.add_argument("--hs", type=str, default=None, help="comma list overriding config h.candidates")
args = p.parse_args()
cfg = setup(args)
hs = [int(x) for x in args.hs.split(",")] if args.hs else cfg["h"]["candidates"]
n = args.states_per_task or 10
specs = eval_episode_specs(cfg, n, args.task_list)

if not args.summarize_only:
    bundle = PolicyBundle(cfg)
    for h in hs:
        run_set(cfg, bundle, f"hsweep_h{h}{args.tag}", specs, h=h, mode="plain", shard=args.shard,
                save_video=not args.no_video)

res = {}
for h in hs:
    eps = load_run(cfg, f"hsweep_h{h}{args.tag}")
    if eps:
        tab = summarize(cfg, f"hsweep_h{h}{args.tag}", eps, f"h = {h}")
        res[h] = dict(success=tab["overall"]["success"], lo=tab["overall"]["lo"], hi=tab["overall"]["hi"],
                      n=tab["n"], mean_wall_s=sum(e["wall_s"] for e in eps) / len(eps),
                      mean_decisions=sum(e["n_decisions"] for e in eps) / len(eps))
if res:
    best = max(r["success"] for r in res.values())
    ok = [h for h, r in res.items() if r["success"] >= best - cfg["h"]["tolerance_points"]]
    choice = max(ok)
    print("\n| h | n | success % | 95% CI | decisions/ep | wall s/ep |\n|---|---|---|---|---|---|")
    for h, r in res.items():
        print(f"| {h} | {r['n']} | {r['success']:.1f} | [{r['lo']:.1f}, {r['hi']:.1f}] | "
              f"{r['mean_decisions']:.1f} | {r['mean_wall_s']:.0f} |")
    print(f"\nbest = {best:.1f}%; within {cfg['h']['tolerance_points']} pts: {ok}; CHOOSE h = {choice}")
    write_json(out_dir(cfg) / f"hsweep_summary{args.tag}.json", dict(results=res, best=best, choice=choice))
