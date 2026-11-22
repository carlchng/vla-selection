"""Design A: evaluate a trained verifier with the selection harness on the 500 standard episodes.

    python scripts/eval_verifier.py --verifier outcome_criticality_train_s0 --K 16 [--shard i/n]

At each decision point: K candidates (noise namespace sel{seed}, identical for every method at the same K
and seed), score = verifier logit of each candidate's action-expert rep, execute the argmax's first h
actions. Run name: sel_ver_<verifier>_K<K>_s<seed>_h<h>; compare with compare_runs.py against
baseline_h10, sel_random_K<K>_s0_h10, sel_medoid_K<K>_s0_h10 (same K and seed).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_eval import run_selection_eval  # noqa: E402  (scripts/selection_eval.py; main is guarded)

from vlasel.cli import parser, setup, summarize  # noqa: E402
from vlasel.common import out_dir, require_h  # noqa: E402
from vlasel.runner import load_run  # noqa: E402
from vlasel.verifier import make_verifier_scorer  # noqa: E402

p = parser(__doc__)
p.add_argument("--verifier", required=True, help="directory name under runs/verifiers/")
p.add_argument("--K", type=int, default=16, help="candidates per decision (paper default 16)")
p.add_argument("--seed", type=int, default=0, help="evaluation noise seed (keep 0 to pair with baselines)")
p.add_argument("--video", action="store_true")
args = p.parse_args()
cfg = setup(args)
sname = f"ver_{args.verifier}"
if args.summarize_only:
    run = f"sel_{sname}_K{args.K}_s{args.seed}_h{require_h(cfg)}{args.tag}"
    summarize(cfg, run, load_run(cfg, run))
else:
    scorer = make_verifier_scorer(out_dir(cfg, "verifiers", args.verifier) / "model.pt", sname)
    run_selection_eval(scorer, args.K, args.seed, cfg=cfg, name=sname, states_per_task=args.states_per_task,
                       tasks=args.task_list, shard=args.shard, save_video=args.video, tag=args.tag)
