"""Diagnose why gen_train_states.py's reproducibility check fails (task 3: max |diff| 0.0172).

Mirrors the generator loop for one task, then re-seeds the first seed and reports:
  * which entries of the 123-d sim state differ, mapped to MuJoCo joint names (qpos / qvel),
  * whether the global numpy RNG consumed the same draws (RNG fingerprint after reset),
  * whether fixture body positions (set in the *model*, not in the saved sim state) differ,
  * whether the mismatch already appears for two back-to-back resets with the same seed.
    python scripts/diag_state_repro.py --task 3 --n 200 [--config tests/mac_config.yaml]
Output: runs/diag_state_repro/task<T>[_raw].json
Finding (2026-11-28): LIBERO appends a duplicate articulation sampler on every hard reset (see
vlasel.common.seeded_placement_reset); --raw shows the drift, the default (fixed) path should give 0.
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import make_env, out_dir, seeded_placement_reset, write_json  # noqa: E402

p = parser(__doc__)
p.add_argument("--task", type=int, default=3)
p.add_argument("--n", type=int, default=200, help="seeds to step through before re-seeding (generator uses 200)")
p.add_argument("--raw", action="store_true", help="plain E.seed + E.reset (shows the LIBERO bug)")
args = p.parse_args()
cfg = setup(args)
tc = cfg["train_data"]
t = args.task

env = make_env(cfg, t)
env._ensure_env()
E = env._env          # LIBERO OffScreenRenderEnv
D = E.env             # bddl domain (robosuite env): .sim, .fixtures_dict


def rng_fp() -> str:
    st = np.random.get_state()
    return hashlib.md5(st[1].tobytes() + str(st[2]).encode()).hexdigest()[:10]


def fixture_pos() -> dict:
    m = D.sim.model
    out = {}
    for name, obj in getattr(D, "fixtures_dict", {}).items():
        try:
            bid = m.body_name2id(obj.root_body)
            out[name] = np.concatenate([m.body_pos[bid], m.body_quat[bid]]).round(6).tolist()
        except Exception as e:  # noqa: BLE001
            out[name] = f"n/a ({e})"
    return out


def one(seed: int, *, mirror: bool = True):
    if args.raw:
        E.seed(seed)
        E.reset()
    else:
        seeded_placement_reset(E, seed)
    fp = rng_fp()
    st = E.get_sim_state().copy()
    fx = fixture_pos()
    if mirror:  # same calls as the generator loop
        E.set_init_state(st)
        E.check_success()
    return st, fp, fx


def state_labels() -> list[str]:
    """Flattened MjSimState = [time, qpos(nq), qvel(nv), ...]; name each index by its joint."""
    m = D.sim.model
    nq, nv = m.nq, m.nv
    lab = ["time"]
    qn, vn = [None] * nq, [None] * nv
    for j in range(m.njnt):
        name = m.joint_id2name(j)
        qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
        jt = m.jnt_type[j]  # 0 free, 1 ball, 2 slide, 3 hinge
        nqj, nvj = {0: (7, 6), 1: (4, 3)}.get(int(jt), (1, 1))
        for k in range(nqj):
            qn[qa + k] = f"qpos:{name}[{k}]"
        for k in range(nvj):
            vn[va + k] = f"qvel:{name}[{k}]"
    lab += [x or f"qpos[{i}]" for i, x in enumerate(qn)] + [x or f"qvel[{i}]" for i, x in enumerate(vn)]
    return lab


def diff_report(a, b, labels, top=12):
    d = np.abs(a - b)
    idx = np.argsort(-d)[:top]
    return dict(max_abs=float(d.max()), n_differ=int((d > 1e-9).sum()),
                top=[dict(i=int(i), name=labels[i] if i < len(labels) else f"[{i}]", a=float(a[i]), b=float(b[i]),
                          diff=float(d[i])) for i in idx if d[i] > 1e-9])


labels = state_labels()
s0 = tc["state_seed_offset"] + t * 10000
rep = dict(task=t, raw=args.raw, state_dim=len(E.get_sim_state()), nq=int(D.sim.model.nq), nv=int(D.sim.model.nv),
           hard_reset=bool(getattr(D, "hard_reset", None)))

# A/B: same seed twice in a row on a fresh env
a, fa, xa = one(s0)
b, fb, xb = one(s0)
rep["back_to_back"] = dict(state=diff_report(a, b, labels), rng_same=fa == fb, fixtures_same=xa == xb)

# generator loop, then re-seed the first seed
first = None
for j in range(args.n):
    st, fp, fx = one(s0 + j)
    if j == 0:
        first = (st, fp, fx)
c, fc, xc = one(s0)
rep["after_loop"] = dict(n=args.n, state=diff_report(first[0], c, labels), rng_same=first[1] == fc,
                         fixtures_same=first[2] == xc,
                         fixtures_first=first[2], fixtures_again=xc)
env.close()
od = out_dir(cfg, "diag_state_repro")
write_json(od / f"task{t}{'_raw' if args.raw else ''}.json", rep)
for k in ("back_to_back", "after_loop"):
    r = rep[k]
    print(f"{k}: max|diff|={r['state']['max_abs']:.4g} n_differ={r['state']['n_differ']} "
          f"rng_same={r['rng_same']} fixtures_same={r['fixtures_same']}")
    for x in r["state"]["top"][:8]:
        print(f"    {x['name']:40s} {x['a']:+.5f} -> {x['b']:+.5f}  (|d| {x['diff']:.4g})")
print("saved", od / f"task{t}.json")
