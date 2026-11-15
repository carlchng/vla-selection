"""Phase 2.10: all derived targets (computed, not chosen between) + label statistics.

Per decision point i = 0..N-1 of each training episode (p has N+1 entries: p[0] initial, p[i+1] end of
chunk i):
  y_outcome  = z
  i*         = earliest argmax over chunk-end progress p[1:]
  y_progress = max(z, 1[i <= i*])
  y_video    = max(z_hat, 1[i <= i*]),  z_hat = 1[s_final >= threshold]
  w (DiVeR)  = clip(exp(0.5 * u_tilde), 1/2.5, 2.5), u_tilde = u standardized within the trajectory
               (std < 1e-8 -> u_tilde = 0, i.e. w = 1)
  returns (gamma) G_i = sum_{k>=i} gamma^(k-i) r_k with
      sparse:          r_k = z * 1[k = N-1]
      dense:           r_k = p[k+1] - p[k]
      dense_outcome:   dense + sparse
Writes runs/<run>/dataset.npz: one row per decision point with features shared by fork A and B
(exec_rep, vlm_feat, state, executed actions, u, step) and every target; candidate reps stay in the
per-episode decision files.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from vlasel.cli import parser, setup  # noqa: E402
from vlasel.common import out_dir, write_json  # noqa: E402
from vlasel.runner import load_run  # noqa: E402


def discounted(r: np.ndarray, gamma: float) -> np.ndarray:
    G = np.zeros_like(r, dtype=np.float64)
    acc = 0.0
    for k in range(len(r) - 1, -1, -1):
        acc = r[k] + gamma * acc
        G[k] = acc
    return G


def diver_weights(u: np.ndarray, temp: float, clip: float) -> np.ndarray:
    sd = u.std()
    ut = (u - u.mean()) / sd if sd > 1e-8 else np.zeros_like(u)
    return np.clip(np.exp(temp * ut), 1.0 / clip, clip)


def episode_targets(z: float, p: np.ndarray, s: np.ndarray, u: np.ndarray, cfg: dict) -> dict:
    tc = cfg["targets"]
    N = len(u)
    assert len(p) == N + 1, (len(p), N)
    i = np.arange(N)
    i_star = int(np.argmax(p[1:]))  # np.argmax returns the earliest maximum
    z_hat = float(s[-1] >= cfg["robometer"]["success_threshold"])
    r_sparse = np.zeros(N)
    r_sparse[-1] = z
    r_dense = np.diff(p).astype(np.float64)
    return dict(
        y_outcome=np.full(N, z, np.float32),
        y_progress=np.maximum(z, (i <= i_star)).astype(np.float32),
        y_video=np.maximum(z_hat, (i <= i_star)).astype(np.float32),
        w_diver=diver_weights(u.astype(np.float64), tc["diver_temp"], tc["diver_clip"]).astype(np.float32),
        G_sparse=discounted(r_sparse, tc["gamma"]).astype(np.float32),
        G_dense=discounted(r_dense, tc["gamma"]).astype(np.float32),
        G_dense_outcome=discounted(r_dense + r_sparse, tc["gamma"]).astype(np.float32),
        r_dense=r_dense.astype(np.float32),
        p_end=p[1:].astype(np.float32),
        i_star=i_star, z_hat=z_hat,
    )


if __name__ == "__main__":
    p_ = parser(__doc__)
    p_.add_argument("--run", default=None)
    args = p_.parse_args()
    cfg = setup(args)
    run = args.run or f"train_rollouts{args.tag}"
    rd = out_dir(cfg, run)
    rows: dict[str, list] = {}
    ep_rows = []
    for e in load_run(cfg, run):
        name = f"t{e['task_id']}_{e['init_key']}"
        rf = rd / "robometer" / f"{name}.npz"
        if not rf.exists():
            continue
        d, r = np.load(rd / e["decisions"]), np.load(rf)
        N = len(d["u"])
        if N == 0:
            continue
        z = float(e["success"])
        T = episode_targets(z, r["p"], r["s"], d["u"], cfg)
        cols = dict(
            episode=np.full(N, len(ep_rows), np.int32), task_id=np.full(N, e["task_id"], np.int16),
            dec_idx=np.arange(N, dtype=np.int16), step=d["step"], n_exec=d["n_exec"], u=d["u"],
            exec_rep=d["exec_rep"], vlm_feat=d["vlm_feat"], state=d["state"], actions=d["actions"],
            **{k: v for k, v in T.items() if isinstance(v, np.ndarray)},
        )
        for k, v in cols.items():
            rows.setdefault(k, []).append(v)
        ep_rows.append(dict(name=name, task_id=e["task_id"], init_seed=e.get("init_seed"), z=z,
                            z_hat=T["z_hat"], i_star=T["i_star"], N=N, length=e["length"]))
    if not ep_rows:
        raise SystemExit("no labeled episodes")
    D = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez(rd / "dataset.npz", **D, episode_names=np.array([r["name"] for r in ep_rows]),
             episode_task=np.array([r["task_id"] for r in ep_rows]), episode_z=np.array([r["z"] for r in ep_rows]),
             episode_z_hat=np.array([r["z_hat"] for r in ep_rows]), episode_i_star=np.array([r["i_star"] for r in ep_rows]))

    # ---------------- statistics
    tasks = D["task_id"]
    diff = D["y_progress"] != D["y_outcome"]
    stats = dict(n_episodes=len(ep_rows), n_decisions=int(len(diff)),
                 success_rate=float(np.mean([r["z"] for r in ep_rows])),
                 frac_progress_ne_outcome=dict(overall=float(diff.mean()),
                                               per_task={int(t): float(diff[tasks == t].mean()) for t in np.unique(tasks)}))
    fails = [r for r in ep_rows if r["z"] == 0]
    stats["n_failed_episodes"] = len(fails)
    stats["frac_failed_peak_at_last_chunk"] = (float(np.mean([r["i_star"] == r["N"] - 1 for r in fails]))
                                               if fails else None)
    stats["frac_failed_peak_in_first_chunk"] = (float(np.mean([r["i_star"] == 0 for r in fails])) if fails else None)
    zz = np.array([r["z"] for r in ep_rows])
    zh = np.array([r["z_hat"] for r in ep_rows])
    stats["z_hat_accuracy"] = float((zz == zh).mean())
    stats["frac_video_ne_outcome"] = float((D["y_video"] != D["y_outcome"]).mean())
    stats["frac_video_ne_progress"] = float((D["y_video"] != D["y_progress"]).mean())
    absdp = np.abs(D["r_dense"])
    stats["corr_u_absdp"] = dict(pearson=float(pearsonr(D["u"], absdp)[0]), spearman=float(spearmanr(D["u"], absdp)[0]))
    per_ep = []
    for k in range(len(ep_rows)):
        m = D["episode"] == k
        if m.sum() > 3 and D["u"][m].std() > 0 and absdp[m].std() > 0:
            per_ep.append(spearmanr(D["u"][m], absdp[m])[0])
    stats["corr_u_absdp"]["mean_within_episode_spearman"] = float(np.mean(per_ep)) if per_ep else None
    stats["w_diver"] = dict(mean=float(D["w_diver"].mean()), frac_at_upper_clip=float((D["w_diver"] >= 2.5 - 1e-6).mean()),
                            frac_at_lower_clip=float((D["w_diver"] <= 1 / 2.5 + 1e-6).mean()))
    for g in ["G_sparse", "G_dense", "G_dense_outcome"]:
        stats[g] = dict(mean=float(D[g].mean()), std=float(D[g].std()), min=float(D[g].min()), max=float(D[g].max()))
    print(stats)
    write_json(rd / "label_stats.json", stats)
