"""Phase 2.11: episode-level train/val split stratified by task, plus nested training subsets.

Within each task, episodes are shuffled once with the global seed; the first ceil(10%) go to validation,
the rest to train. Nested subsets of sizes config train_data.nested_sizes (500, 1000) take the same
number of episodes from each task as prefixes of that task's train order, so 500 ⊂ 1000 ⊂ full train.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import derive_seed, out_dir, write_json  # noqa: E402
from vlasel.runner import load_run  # noqa: E402

p = parser(__doc__)
p.add_argument("--run", default=None)
args = p.parse_args()
cfg = setup(args)
tc = cfg["train_data"]
run = args.run or f"train_rollouts{args.tag}"
eps = load_run(cfg, run)
by_task: dict[int, list[str]] = {}
for e in eps:
    by_task.setdefault(e["task_id"], []).append(f"t{e['task_id']}_{e['init_key']}")
val, train_order = [], {}
for t, names in sorted(by_task.items()):
    names = sorted(names)
    rng = np.random.default_rng(derive_seed(cfg["seed"], "split", t))
    names = [names[i] for i in rng.permutation(len(names))]
    n_val = int(np.ceil(tc["val_frac"] * len(names)))
    val += names[:n_val]
    train_order[t] = names[n_val:]
splits = dict(val=sorted(val), train=sorted(sum(train_order.values(), [])))
n_tasks = len(train_order)
for size in tc["nested_sizes"]:
    per = size // max(n_tasks, 1)
    sub = sum((v[:per] for v in train_order.values()), [])
    if per > min(len(v) for v in train_order.values()):
        print(f"WARNING: subset {size} needs {per}/task but some task has fewer train episodes")
    splits[f"train_{size}"] = sorted(sub)
for a, b in zip(tc["nested_sizes"], tc["nested_sizes"][1:]):
    assert set(splits[f"train_{a}"]) <= set(splits[f"train_{b}"])
assert not set(splits["val"]) & set(splits["train"])
write_json(out_dir(cfg, run) / "splits.json", splits)
print({k: len(v) for k, v in splits.items()})
