"""Phase 2.8: training rollouts from the generated (non-eval) init states.

At every decision point: draw K=32 candidates, execute the FIRST (= the policy's own sample).
Logged per decision (runs/train_rollouts/decisions/*.npz): executed actions (zero-padded past n_exec),
executed chunk's action-expert rep, all K candidate reps (fp16), all K candidate action chunks (fp16),
criticality u, pooled VLM prefix features (fp16), robot state, step index.
Per episode (episodes/*.json + videos/*.mp4): success z, task id, init seed, length.

Resumable (finished episodes are skipped) and shardable (--shard i/n). `--estimate` runs the first 50
episodes (5 per task) and extrapolates disk and time to the full run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import PolicyBundle, out_dir, require_h, write_json  # noqa: E402
from vlasel.runner import load_run, run_set  # noqa: E402

p = parser(__doc__)
p.add_argument("--estimate", type=int, default=0, help="run only the first N episodes and extrapolate")
p.add_argument("--per-task", type=int, default=None)
args = p.parse_args()
cfg = setup(args)
h = require_h(cfg)
tc = cfg["train_data"]
n_per = args.per_task or tc["episodes_per_task"]
K = cfg["sampling"]["k_train"]
sd = out_dir(cfg, f"train_states{args.tag}")
states = {t: np.load(sd / f"task{t}.npz") for t in args.task_list}
# interleave tasks so any prefix / shard is task-balanced
specs = [dict(task_id=t, init_key=f"s{int(states[t]['seeds'][j])}", init_state=states[t]["states"][j],
              meta=dict(init_seed=int(states[t]["seeds"][j])))
         for j in range(n_per) for t in args.task_list]
run = f"train_rollouts{args.tag}"
if args.estimate:
    specs = specs[: args.estimate]

if not args.summarize_only:
    bundle = PolicyBundle(cfg)
    run_set(cfg, bundle, run, specs, h=h, mode="select", K=K, scorer="first", noise_ns="train",
            log_decisions=True, shard=args.shard, save_video=True)

rd = out_dir(cfg, run)
eps = load_run(cfg, run)
if eps:
    size = sum(f.stat().st_size for f in rd.rglob("*") if f.is_file())
    vid = sum(f.stat().st_size for f in (rd / "videos").glob("*.mp4"))
    wall = sum(e["wall_s"] for e in eps)
    n_full = n_per * len(args.task_list) if not args.estimate else tc["episodes_per_task"] * 10
    est = dict(n_done=len(eps), success_rate=float(np.mean([e["success"] for e in eps])),
               mean_len=float(np.mean([e["length"] for e in eps])),
               mean_decisions=float(np.mean([e["n_decisions"] for e in eps])),
               bytes_per_episode=size / len(eps), video_bytes_per_episode=vid / len(eps),
               wall_s_per_episode=wall / len(eps), policy_s_per_episode=float(np.mean([e["policy_s"] for e in eps])),
               projected_total_GB=size / len(eps) * n_full / 1e9,
               projected_total_hours_single_process=wall / len(eps) * n_full / 3600, n_full=n_full)
    print(est)
    write_json(rd / ("estimate.json" if args.estimate else "collection_summary.json"), est)
