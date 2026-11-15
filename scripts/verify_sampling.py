"""Phase 1.4: verify sample_candidates.

(a) exact equivalence to LeRobot's predict_action_chunk for the same noise (K=1 and candidate 0 of K)
(b) candidates differ (actions and representations)
(c) the VL prefix runs once per call (forward-call counter) + timing for K = 1, 8, 32, vs. a naive
    batched call that recomputes the prefix K times
(d) executing the first of K matches the plain policy within CI on 10 states per task
    (compared against the h-sweep run at the chosen h, which used the same states)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from vlasel.cli import parser, setup, summarize  # noqa: E402
from vlasel.common import (PolicyBundle, Timer, make_env, out_dir, require_h, reset_env,  # noqa: E402
                           standard_init_states, task_language, write_json)
from vlasel.runner import eval_episode_specs, load_run, run_set  # noqa: E402
from vlasel.sampling import criticality, make_noise, sample_candidates  # noqa: E402
from vlasel.stats import paired_compare  # noqa: E402

p = parser(__doc__)
p.add_argument("--k-episodes", type=int, default=8, help="K used for the first-of-K episode check")
p.add_argument("--n-timing", type=int, default=5)
p.add_argument("--skip-episodes", action="store_true")
args = p.parse_args()
cfg = setup(args)
h = require_h(cfg)
bundle = PolicyBundle(cfg)
dev = bundle.device
report = {}

# ---- counter on the VLM+expert forward: prefix calls are the ones with a prefix embedding
calls = {"prefix": 0, "suffix": 0}
_orig = bundle.policy.model.vlm_with_expert.forward


def counting_forward(*a, **kw):
    emb = kw.get("inputs_embeds")
    calls["prefix" if emb[0] is not None else "suffix"] += 1
    return _orig(*a, **kw)


bundle.policy.model.vlm_with_expert.forward = counting_forward

# observations from 3 different tasks, after a few no-op steps
obs_batches = []
for t in [0, 4, 9]:
    env = make_env(cfg, t)
    obs = reset_env(env, standard_init_states(cfg, t)[0], 0)
    obs_batches.append(bundle.obs_to_batch(obs, task_language(cfg, t)))
    env.close()

# (a) equivalence
eq = []
for b in obs_batches:
    n = make_noise(bundle, 8, 7)
    ref = bundle.policy.predict_action_chunk(dict(b), noise=n[:1].to(dev)).float().cpu()
    c8 = sample_candidates(bundle, b, 8, noise=n)
    c1 = sample_candidates(bundle, b, 1, noise=n[:1])
    eq.append(dict(ref_vs_K1=float((ref - c1.actions_norm.cpu()).abs().max()),
                   K1_vs_K8_first=float((c1.actions_norm.cpu() - c8.actions_norm[:1].cpu()).abs().max())))
report["equivalence_max_abs"] = eq
print("equivalence:", eq)

# (b) diversity
div = []
for b in obs_batches:
    c = sample_candidates(bundle, b, 32, seed=11)
    a = c.actions.reshape(32, -1)
    d = np.sqrt(((a[:, None] - a[None]) ** 2).sum(-1))
    div.append(dict(n_unique_chunks=int(len({x.tobytes() for x in c.actions})),
                    mean_pairwise_action_l2=float(d[np.triu_indices(32, 1)].mean()),
                    min_pairwise_action_l2=float(d[np.triu_indices(32, 1)].min()),
                    u=criticality(c.reps), rep_dim=int(c.reps.shape[1]), vlm_dim=int(c.vlm_feat.shape[0])))
report["diversity_K32"] = div
print("diversity:", div)

# (c) prefix once + timing
timing = {}
b = obs_batches[0]
for K in [1, 8, 32]:
    sample_candidates(bundle, b, K, seed=0)  # warmup
    calls.update(prefix=0, suffix=0)
    tp, td, tt = [], [], []
    for r in range(args.n_timing):
        with Timer(dev) as T:
            c = sample_candidates(bundle, b, K, seed=r, timed=True)
        tp.append(c.t_prefix), td.append(c.t_denoise), tt.append(T.t)
    timing[K] = dict(prefix_calls_per_sample=calls["prefix"] / args.n_timing,
                     denoise_calls_per_sample=calls["suffix"] / args.n_timing,
                     prefix_s=float(np.mean(tp)), denoise_s=float(np.mean(td)), total_s=float(np.mean(tt)))
    # naive: replicate the observation K times -> the prefix is recomputed for every candidate
    if K > 1:
        bk = {k: (v.repeat(K, *[1] * (v.ndim - 1)) if torch.is_tensor(v) else v) for k, v in b.items()}
        bundle.policy.predict_action_chunk(dict(bk))
        with Timer(dev) as T:
            for _ in range(args.n_timing):
                bundle.policy.predict_action_chunk(dict(bk))
        timing[K]["naive_batched_total_s"] = T.t / args.n_timing
    print(f"K={K}: {timing[K]}")
report["timing"] = timing
assert all(t["prefix_calls_per_sample"] == 1 for t in timing.values()), "prefix computed more than once!"
bundle.policy.model.vlm_with_expert.forward = _orig

# (d) first-of-K vs plain policy on the h-sweep states
if not args.skip_episodes:
    n = args.states_per_task or 10
    run = f"verify_first_of_K{args.k_episodes}_h{h}{args.tag}"
    run_set(cfg, bundle, run, eval_episode_specs(cfg, n, args.task_list), h=h, mode="select",
            K=args.k_episodes, scorer="first", shard=args.shard, save_video=not args.no_video)
    eps = load_run(cfg, run)
    tab = summarize(cfg, run, eps, f"first of K={args.k_episodes}")
    plain = load_run(cfg, f"hsweep_h{h}{args.tag}")
    if plain:
        summarize(cfg, f"hsweep_h{h}{args.tag}", plain, f"plain policy h={h}")
        cmp = paired_compare(plain, eps, cfg["bootstrap"]["n_resamples"], cfg["bootstrap"]["ci"], cfg["seed"])
        report["first_of_K_vs_plain"] = cmp
        print(f"first-of-K minus plain: {cmp['diff']:.1f} pts [{cmp['lo']:.1f}, {cmp['hi']:.1f}], "
              f"McNemar p={cmp['mcnemar_p']:.3f} (n={cmp['n_pairs']})")
write_json(out_dir(cfg) / f"verify_sampling{args.tag}.json", report)
