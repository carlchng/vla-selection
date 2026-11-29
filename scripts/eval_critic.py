"""Design B: evaluate a trained critic with the selection harness on the 500 standard episodes.

    python scripts/eval_critic.py --critic dense_outcome_train_s0 --K 16 [--shard i/n]

At each decision point: K candidates (noise namespace sel{seed}, identical for every method at the same K and
seed), score = critic's predicted return of [VLM features, state, candidate's first h actions], execute the
argmax's first h actions. Run name: sel_crit_<critic>_K<K>_s<seed>_h<h>; compare with compare_runs.py against
baseline_h10, sel_random_K<K>_s0_h10, sel_medoid_K<K>_s0_h10 (same K and seed).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_eval import run_selection_eval  # noqa: E402  (scripts/selection_eval.py; main is guarded)

from vlasel.cli import parser, setup, summarize  # noqa: E402
from vlasel.common import out_dir, require_h  # noqa: E402
from vlasel.critic import make_critic_scorer  # noqa: E402
from vlasel.runner import load_run  # noqa: E402

p = parser(__doc__)
p.add_argument("--critic", required=True, help="directory name under runs/critics/")
p.add_argument("--K", type=int, default=16, help="candidates per decision (same K as the baselines it pairs with)")
p.add_argument("--seed", type=int, default=0, help="evaluation noise seed (keep 0 to pair with baselines)")
p.add_argument("--video", action="store_true")
args = p.parse_args()
cfg = setup(args)
sname = f"crit_{args.critic}"
if args.summarize_only:
    run = f"sel_{sname}_K{args.K}_s{args.seed}_h{require_h(cfg)}{args.tag}"
    summarize(cfg, run, load_run(cfg, run))
else:
    scorer = make_critic_scorer(out_dir(cfg, "critics", args.critic) / "model.pt", sname)
    run_selection_eval(scorer, args.K, args.seed, cfg=cfg, name=sname, states_per_task=args.states_per_task,
                       tasks=args.task_list, shard=args.shard, save_video=args.video, tag=args.tag)
