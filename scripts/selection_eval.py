"""Phase 2.12: selection harness on the 500 standard evaluation episodes.

    run_selection_eval(scorer, K, seed)  ->  per-episode JSONs, per-task success, 95% bootstrap CIs

`scorer(cands, rng) -> scores (K,)`; the harness executes the argmax's first h actions. Every method
run with the same (K, seed) sees the same initial states, env seeds and per-decision candidate noises
(namespace sel{seed}), so runs are paired episode by episode (see compare_runs.py).

CLI: python scripts/selection_eval.py --scorer medoid --K 8      (training-free scorers: random, medoid,
first). A learned scorer is a Python callable passed to run_selection_eval from its own script.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlasel.cli import parser, setup, summarize  # noqa: E402
from vlasel.common import PolicyBundle, require_h  # noqa: E402
from vlasel.rollout import SCORERS  # noqa: E402
from vlasel.runner import eval_episode_specs, load_run, run_set  # noqa: E402


def run_selection_eval(scorer, K: int, seed: int = 0, *, cfg: dict, bundle: PolicyBundle | None = None,
                       name: str | None = None, states_per_task: int | None = None, tasks=None,
                       shard: str | None = None, save_video: bool = False, tag: str = "") -> dict:
    h = require_h(cfg)
    if callable(scorer):
        sname = name or getattr(scorer, "__name__", "custom")
        SCORERS[sname] = scorer
    else:
        sname = scorer
    run = f"sel_{sname}_K{K}_s{seed}_h{h}{tag}"
    bundle = bundle or PolicyBundle(cfg)
    run_set(cfg, bundle, run, eval_episode_specs(cfg, states_per_task, tasks), h=h, mode="select", K=K,
            scorer=sname, noise_ns=f"sel{seed}", shard=shard, save_video=save_video)
    return summarize(cfg, run, load_run(cfg, run), f"{sname}-of-{K} (seed {seed}, h={h})")


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--scorer", default="medoid", choices=sorted(SCORERS))
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    cfg = setup(args)
    if args.summarize_only:
        h = require_h(cfg)
        run = f"sel_{args.scorer}_K{args.K}_s{args.seed}_h{h}{args.tag}"
        summarize(cfg, run, load_run(cfg, run))
    else:
        run_selection_eval(args.scorer, args.K, args.seed, cfg=cfg, states_per_task=args.states_per_task,
                           tasks=args.task_list, shard=args.shard, save_video=args.video, tag=args.tag)
