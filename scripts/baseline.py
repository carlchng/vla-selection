"""Phase 1.3: frozen SmolVLA (LeRobot select_action, n_action_steps = h) on the 500 standard episodes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlasel.cli import parser, setup, summarize  # noqa: E402
from vlasel.common import PolicyBundle, require_h  # noqa: E402
from vlasel.runner import eval_episode_specs, load_run, run_set  # noqa: E402

args = parser(__doc__).parse_args()
cfg = setup(args)
h = require_h(cfg)
run = f"baseline_h{h}{args.tag}"
if not args.summarize_only:
    bundle = PolicyBundle(cfg)
    run_set(cfg, bundle, run, eval_episode_specs(cfg, args.states_per_task, args.task_list), h=h,
            mode="plain", shard=args.shard, save_video=not args.no_video)
eps = load_run(cfg, run)
summarize(cfg, run, eps, f"Baseline (plain SmolVLA, h={h})")
print(f"mean episode wall time {sum(e['wall_s'] for e in eps) / len(eps):.1f}s, "
      f"policy time {sum(e['policy_s'] for e in eps) / len(eps):.1f}s")
