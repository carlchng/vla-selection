"""Phase 2.9: Robometer progress at every chunk boundary of every training rollout (offline).

Writes runs/train_rollouts/robometer/<episode>.npz with p (N+1,), s (N+1,), boundaries (N+1,):
index 0 = initial frame, index i+1 = end of decision i's executed chunk. z_hat = s[-1].
Batched (config robometer.batch_size), resumable, shardable.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import out_dir, read_video, save_npz_atomic, task_language, write_json  # noqa: E402
from vlasel.robometer import RobometerLabeler, chunk_boundaries  # noqa: E402
from vlasel.runner import load_run, parse_shard  # noqa: E402

p = parser(__doc__)
p.add_argument("--run", default=None)
args = p.parse_args()
cfg = setup(args)
run = args.run or f"train_rollouts{args.tag}"
rd = out_dir(cfg, run)
od = out_dir(cfg, run, "robometer")
si, sn = parse_shard(args.shard)
eps = [e for j, e in enumerate(load_run(cfg, run)) if j % sn == si]
lab = None
for k, e in enumerate(eps):
    name = f"t{e['task_id']}_{e['init_key']}"
    f = od / f"{name}.npz"
    if f.exists():
        continue
    lab = lab or RobometerLabeler(cfg)
    dec = np.load(rd / e["decisions"])
    b = chunk_boundaries(dec["n_exec"].tolist())
    assert b[-1] == e["length"], (b[-1], e["length"])
    frames = read_video(rd / e["video"])
    pr, sp = lab.label(frames, task_language(cfg, e["task_id"]), b)
    save_npz_atomic(f, p=pr, s=sp, boundaries=np.array(b), z=np.array(e["success"]))
    print(f"[{k + 1}/{len(eps)}] {name} z={e['success']} p_end={pr[-1]:.2f} z_hat={sp[-1]:.2f} "
          f"{len(b)} q, {lab.sec_per_query:.2f} s/q", flush=True)
if lab is not None:
    write_json(od / f"timing_shard{si}.json", dict(n_queries=lab.n_queries, sec_per_query=lab.sec_per_query,
                                                    device=str(lab.device)))
print(f"labeled {len(list(od.glob('*.npz')))} / {len(load_run(cfg, run))} episodes")
