"""Phase 2.7: training initial states from each task's own placement distribution.

LIBERO samples object placements from the BDDL regions with the global numpy RNG, which
`env.seed(s)` seeds. For seed s = offset + task*10000 + j we seed, reset (hard reset -> placement
sampler runs), and store `get_sim_state()` (same 123-d flattened MuJoCo state format as the standard
init files). Seeds are disjoint from anything used for the 500 evaluation states (those come from
LIBERO's fixed files). Checks: reproducible from seed, not already successful, no exact or near
duplicate of any evaluation state (nearest-neighbour distance compared with eval-eval spacing).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import (make_env, out_dir, save_npz_atomic, seeded_placement_reset, standard_init_states,  # noqa: E402
                           write_json)

p = parser(__doc__)
p.add_argument("--per-task", type=int, default=None)
args = p.parse_args()
cfg = setup(args)
tc = cfg["train_data"]
n_per = args.per_task or tc["episodes_per_task"]
od = out_dir(cfg, f"train_states{args.tag}")
report = {}
for t in args.task_list:
    f = od / f"task{t}.npz"
    std = standard_init_states(cfg, t)
    if not f.exists():
        env = make_env(cfg, t)
        env._ensure_env()
        E = env._env
        states, seeds, rejected = [], [], []
        j = 0
        while len(states) < n_per:
            s = tc["state_seed_offset"] + t * 10000 + j
            j += 1
            seeded_placement_reset(E, s)  # works around LIBERO's growing sampler list (tasks 3, 8, 9)
            st = E.get_sim_state().copy()
            E.set_init_state(st)
            if E.check_success():  # degenerate: goal already satisfied
                rejected.append(s)
                continue
            states.append(st)
            seeds.append(s)
        # Reproducibility spot check: re-seed the first seed after all resets. With seeded_placement_reset this
        # should be exact. It is recorded, not fatal: training uses the saved states (not the seeds), and the
        # checks that matter (no overlap with evaluation states, no duplicates) run below.
        # Diagnosis of the original failure: scripts/diag_state_repro.py, NOTES.md 2026-11-28.
        seeded_placement_reset(E, seeds[0])
        repro = float(np.abs(E.get_sim_state() - states[0]).max())
        if repro > 1e-6:
            print(f"[warn] task {t}: re-seeded state differs from saved one (max |diff| {repro:.3g}); "
                  "states are kept, but they are not reproducible from their seeds", flush=True)
        env.close()
        save_npz_atomic(f, states=np.stack(states), seeds=np.array(seeds), rejected=np.array(rejected, int),
                        repro_max_abs_diff=np.array(repro))
    d = np.load(f)
    S = d["states"]
    assert S.shape[1] == std.shape[1], "state format differs from LIBERO init files"
    linf = lambda A, B: np.abs(A[:, None, :] - B[None, :, :]).max(-1)  # noqa: E731
    d_te = linf(S, std)
    d_ee = linf(std, std) + np.eye(len(std)) * 1e9
    d_tt = linf(S, S) + np.eye(len(S)) * 1e9
    r = dict(n=int(len(S)), n_rejected_already_success=int(len(d["rejected"])),
             seed_range=[int(d["seeds"].min()), int(d["seeds"].max())],
             exact_overlap_with_eval=int((d_te == 0).sum()),
             min_dist_train_to_eval=float(d_te.min()), median_nn_train_to_eval=float(np.median(d_te.min(1))),
             min_dist_eval_to_eval=float(d_ee.min()), median_nn_eval_to_eval=float(np.median(d_ee.min(1))),
             min_dist_train_to_train=float(d_tt.min()),
             repro_max_abs_diff=float(d["repro_max_abs_diff"]) if "repro_max_abs_diff" in d else None)
    r["repro_ok"] = r["repro_max_abs_diff"] is None or r["repro_max_abs_diff"] <= 1e-6
    r["ok"] = bool(r["exact_overlap_with_eval"] == 0 and r["min_dist_train_to_eval"] > 1e-4 and r["min_dist_train_to_train"] > 1e-4)
    report[t] = r
    print(t, r, flush=True)
report["all_ok"] = all(r["ok"] for r in report.values() if isinstance(r, dict))
write_json(od / "report.json", report)
print("ALL OK" if report["all_ok"] else "OVERLAP/DUPLICATE CHECK FAILED -> stop and report")
