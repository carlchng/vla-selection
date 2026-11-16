# REPORT — shared infrastructure up to the verifier/critic fork

**Status (2026-11-15).** All 13 steps are implemented, committed, and exercised end to end at tiny
scale (`tests/mac_smoke.sh`, 2 tasks × 1–4 episodes). **No experimental results exist yet.** The only
machine available was an Apple M5 laptop with no NVIDIA GPU (`nvidia-smi`: not found). With the user's
agreement, the code was built and tested here and the real runs were deferred to a CUDA box
(`README.md` has the commands). Every number marked **[mac-test]** below is a code-path check on a
handful of episodes, not a result. **[pending GPU]** marks what the GPU runs will fill in. The Phase 1
gate has **not** been evaluated.

| Step | Code | Mac test | Real result |
|---|---|---|---|
| 1 environment + smoke video | ✓ | ✓ | pending GPU (nvidia-smi report) |
| 2 h sweep | ✓ | ✓ | pending GPU |
| 3 baseline 500 eps | ✓ | ✓ | pending GPU |
| 4 sample_candidates + checks | ✓ | ✓ (equivalence, diversity, prefix-once, timing) | first-of-K episodes pending GPU |
| 5 headroom + criticality | ✓ | ✓ | pending GPU (**gate a**) |
| 6 Robometer check | ✓ | ✓ | pending GPU |
| GATE | — | — | pending GPU (needs 3, 5) |
| 7 training init states | ✓ | ✓ (format, reproducibility, no overlap) | pending GPU (cheap, CPU only) |
| 8 2,000 training rollouts | ✓ | ✓ | pending GPU |
| 9 Robometer labeling | ✓ | ✓ | pending GPU |
| 10 derived targets + stats | ✓ | ✓ | pending GPU |
| 11 splits | ✓ | ✓ | pending GPU |
| 12 selection harness, random, medoid-of-8 | ✓ | ✓ | pending GPU |
| 13 cost projection | ✓ | ✓ (Mac timings) | re-run on GPU |

## 1. Environment and versions
- Dev box: Apple M5, 32 GB unified memory, macOS 26.5, PyTorch MPS. **No CUDA.**
- Python 3.12.16; `lerobot==0.7.0` (SmolVLA, LIBERO via `hf-libero==0.1.4`, Robometer via `lerobot.rewards`),
  torch 2.15.0, transformers 5.22.2, mujoco 3.8.1, robosuite 1.4.0. Pinned in `requirements.lock`;
  `setup_env.sh` rebuilds the environment, initializes LIBERO, and prefetches all models.
- Policy `HuggingFaceVLA/smolvla_libero` @ `6721902b` (the brief's first choice). Action-expert hidden size 480,
  VLM hidden size 960, chunk 50, 10 Euler steps. Weights are frozen and fingerprinted in every run's `run_config.json`.
- Reward model `lerobot/Robometer-4B` @ `d909dc9c` (Qwen3-VL-4B, bf16). Used offline only.
- Rendering: `MUJOCO_GL=egl` on Linux; `cgl` on macOS (EGL does not exist there).

## 2. Evaluation protocol (fixed)
LeRobot's `LiberoEnv` with `lerobot-eval` defaults:
- 360×360 observations, 10 settle steps after reset, relative control, max 520 steps.
- Success from `check_success`.
- Observation path identical to `lerobot-eval`.

Evaluation set: 10 tasks × LIBERO standard init states 0–49. Seeds are deterministic hashes:
- env seed = f(seed, task, state);
- selection noise = f(namespace, seed, task, state, decision, candidate).

Candidate k's noise therefore does not depend on K. First-of-K reproduces the K=1 policy, and the
K=8 pool is a prefix of the K=16 pool.

## 3. h sweep and choice — h = 10 fixed without a sweep (deviation, see §12.8)
`scripts/h_sweep.py` runs h ∈ {1, 5, 10} on 10 states per task and picks the largest h within 5 points of
the best. [mac-test]: tasks 0 and 5, 1 state each. Task 0 failed and task 5 succeeded at every h.
Decisions per episode were 355 / 75 / 37 for h = 1 / 5 / 10. This is a code check only. `config.yaml h.chosen`
was then set to 10 by team decision on 2026-11-15, without running the sweep (§12.8). A small sweep
(`scripts/h_sweep.py --states-per-task 3`) can still be run later to check the choice.

## 4. Baseline — [pending GPU]
`scripts/baseline.py` runs LeRobot's own `select_action` with `n_action_steps = h` on 500 episodes, saving
videos and per-task and overall success with stratified 95% bootstrap CIs (10,000 resamples). References:
the paper reports 71%; reproductions report 41–43%. Nothing is tuned.

## 5. Candidate sampling (step 4) — verified [mac-test, exact]
`vlasel/sampling.py::sample_candidates(bundle, batch, K)` encodes the vision-language prefix once at batch 1,
repeats its KV cache K times, and denoises K noises in one batch. It returns, per candidate:
- the actions;
- the action-expert representation: final-layer hidden states of the 50 action tokens at the last
  denoising step, mean-pooled, 480-d.

It also returns the pooled VLM prefix features (960-d).

Checks on observations from tasks 0, 4 and 9:
- **Equivalence:** matches LeRobot's `predict_action_chunk` with the same noise exactly (max |Δ| = 0.0);
  candidate 0 of K=8 equals K=1 exactly.
- **Candidates differ:** 32/32 distinct chunks; mean pairwise action L2 is 2.5–3.9 (minimum ≈ 1.0).
- **Prefix once:** 1 prefix forward and 10 denoise forwards per call, for every K.

MPS timings, seconds per decision:

| K | prefix | denoise | total | naive (prefix recomputed K times) |
|---|---|---|---|---|
| 1 | 0.10 | 0.17 | 0.27 | — |
| 8 | 0.11 | 0.62 | 0.73 | 1.43 |
| 32 | 0.12 | 2.51 | 2.63 | 5.79 |

- **First-of-K vs plain policy:** on 2 test episodes, first-of-8 matched the plain policy (task 0 failed,
  task 5 succeeded). The 10-per-task CI comparison is pending GPU.

## 6. Headroom and criticality — [pending GPU]
`scripts/headroom.py` runs 8 attempts on 5 states per task (reduced from 10, §12.8) with different noise namespaces and reports pass@1 (mean
over attempts) and pass@8. Attempt 0 draws K=32 candidates at every decision to log u (its trajectory is
the policy's own, because candidate noises do not depend on K). It reports the distribution of u, within- vs
between-episode variance, u by normalized episode time, and u in successful vs failed episodes.
[mac-test]: 1 state; u ranged 0.008–0.028 and rose late in the episode. With n = 1 this means nothing.

## 7. Robometer agreement — [pending GPU]
`scripts/robometer_check.py` labels 50 baseline rollouts (≥ 20 failures). At each chunk boundary it
queries the video truncated there, uniformly subsampled to 8 frames (first and last frame kept). It reports
AUROC and accuracy of final progress and of the success prediction against simulator success, seconds per
query, and plots of 3 successes and 3 failures with the progress peak marked
(`runs/robometer_check/progress_examples.png`).
[mac-test], 4 episodes:
- success prediction 4/4 correct;
- final progress 3/4 correct at 0.5 (one failure scored 0.74);
- 2.3 s per query on MPS;
- labeling is batch-size invariant (max |Δ| = 0.0).

## 8. Data format and disk use (step 8)
Training rollouts start from generated init states. LIBERO's own placement sampler is seeded with
1,000,000 + 10,000·task + j. The states use the same 123-d MuJoCo format as the standard files and reproduce
exactly from their seed. Checks: zero exact overlaps with the 500 evaluation states, nearest-neighbour
distance on the same scale as eval-to-eval spacing, no duplicates, and states that already satisfy the goal
are rejected.

At every decision point K = 32 candidates are drawn and the **first** is executed (on-policy data).
`runs/train_rollouts/decisions/<ep>.npz` holds, per decision point:

| field | shape / dtype | notes |
|---|---|---|
| `actions` | (h, 7) f32 | executed actions, zero-padded past `n_exec` |
| `n_exec`, `step`, `chosen` | int | `chosen` is always 0 here |
| `exec_rep` | (480,) f16 | executed chunk's action-expert representation |
| `cand_reps` | (32, 480) f16 | all candidates, so u can be recomputed |
| `cand_actions` | (32, 50, 7) f16 | all candidate chunks (extra; enables action-space baselines) |
| `u` | f32 | criticality |
| `vlm_feat` | (960,) f16 | pooled VLM prefix features |
| `state` | (8,) f32 | robot state |

Each episode also has a JSON (z, task, init seed, length, timings) and an mp4.

[mac-test] disk: about 2.7 MB per episode (1.9 MB npz + 0.74 MB video), so **about 5.4 GB for 2,000
episodes**. The time estimate from the first 50 episodes comes from `collect_rollouts.py --estimate 50` on the GPU.

## 9. Label statistics (step 10) — [pending GPU]
`scripts/derive_targets.py` writes `dataset.npz`: one row per decision point with every feature and target.
- **Labels:** y_outcome, y_progress, y_video.
- **DiVeR weights:** w, with u standardized within each trajectory and a zero-std guard.
- **Returns (γ = 0.99):** G_sparse, G_dense, G_dense_outcome.

It reports:
- the fraction of decision points where y_progress ≠ y_outcome, per task and overall;
- the fraction of failed episodes whose peak is in the last chunk (and in the first);
- z_hat accuracy;
- the correlation of u with |Δp| (Pearson, Spearman, and mean within-episode Spearman);
- DiVeR weight clipping rates and return statistics.

[mac-test], 2 episodes: in the one failed episode the progress peak came at about 2/3 of the episode,
so y_progress ≠ y_outcome on 67% of its decision points.

## 10. Medoid-of-8 vs baseline (paired) — [pending GPU]
`run_selection_eval(scorer, K, seed)` lives in `scripts/selection_eval.py`, and `scripts/compare_runs.py`
does the paired comparison. That script reports the paired difference with a task-stratified bootstrap CI,
discordant counts, an exact McNemar test, and per-task deltas. [mac-test]: random-of-8 and medoid-of-8 each
ran 2 episodes; the comparison against the baseline gave +0.0 (n = 2), which shows only that the code runs.

## 11. Cost projections and compute used
Measured on the Mac, single process, h = 10. **Re-run `scripts/cost_projection.py` on the GPU before planning.**

| eval (500 episodes) | K=4 | K=8 | K=16 |
|---|---|---|---|
| Mac hours (modelled; measured K=8 episodes: 36–44 s vs 41 s modelled) | 4.0 | 5.8 | 9.2 |

Shared phases at Mac speed, about 130 hours in total:

| item | Mac hours |
|---|---|
| h sweep | ≈ 5.5 |
| baseline | ≈ 3.8 |
| first-of-K check | ≈ 1.1 |
| headroom | ≈ 7 |
| Robometer check | ≈ 1.2 |
| 2,000 K=32 rollouts | ≈ 59 |
| Robometer labeling (2.3 s/query × ~37 queries/episode) | ≈ 47 |
| random + medoid evals | ≈ 7 |

That total exceeds the brief's 60-hour cap. On a 24 GB CUDA GPU, with 3–4 shards per GPU to overlap CPU
simulation, it should drop by a large factor, but that has to be measured, not assumed. The estimate
step (8a) exists for exactly this. The planned post-fork evals (`cost_projection.py` plan table) come to
about 61 Mac hours per branch at K ≤ 16.

**Compute used so far:** 0 NVIDIA GPU-hours; about 0.5 Mac-hours of rollouts and labeling.

## 12. Surprises and deviations
1. **No GPU** (above). Nothing in the brief was run at full scale; the gate is unevaluated.
2. **Silent h = 1 bug (fixed).** SmolVLA's action queue length is fixed at `policy.reset()`, so setting
   `n_action_steps = h` after the reset silently re-queries every step. Any LeRobot-based baseline that sets h
   this way is really an h = 1 baseline.
3. **Robometer frame selection.** LeRobot's Robometer processor keeps the *last* `max_frames` frames rather
   than subsampling. We pass uniformly subsampled frames (budget 8, first and last kept) as the brief asks.
   LeRobot's batched path also requires equal frame counts per batch, so queries are grouped by frame count.
4. transformers 5.22 warns on every Robometer query that processor kwargs should be passed inside
   `processor_kwargs`. The cause is inside LeRobot's encoder (most likely its `fps` argument, which only
   matters for video input). We feed frames as images, so this is probably harmless, but it is unverified.
   Worth one check against the upstream `robometer` repo on the GPU box.
5. **Observation size.** We use `lerobot-eval`'s default 360×360. The checkpoint's metadata says 256×256,
   but SmolVLA resizes and pads every image to 512 either way. Kept as the "standard protocol"; changing it
   would be a protocol change.
6. **Baseline vs selection noise.** The baseline uses LeRobot's path (global torch RNG), while selection runs
   use explicit per-decision noises. Baseline and selection runs are paired by initial state and env seed, not
   by noise. A noise-paired control is first-of-K in the same namespace (`--scorer first`): it costs one
   extra eval but makes method comparisons tighter.
7. **Setup friction.**
   - LIBERO prompts interactively on first import; `setup_env.sh` handles this.
   - Hub HEAD requests stalled every process start by about 11 minutes on this network. Scripts default to
     `HF_HUB_OFFLINE=1` after the prefetch.
   - `egl_probe` does not build on macOS.
   - The `imageio` v2 mp4 reader failed.
   - The laptop slept on 3% battery mid-run.
8. **Time-saving cuts for the CARC runs (team decision, 2026-11-15).**
   - **h = 10 fixed without the h sweep** (saves about 5 GPU-hours). h = 10 means 37 decisions per
     episode instead of 355 at h = 1, and selection cost scales with decisions. The brief's rule (largest h
     within 5 points of the best) was not applied, so h = 10 may cost some baseline success.
   - **Headroom on 5 states per task** (400 episodes) instead of 10 (800). pass@1/pass@8 CIs are wider.
   - **Baseline may drop to 20 states per task** (200 episodes) if the queue or episodes are slow. If so,
     this is stated next to the baseline number.

## 13. THE FORK — decisions now needed
Everything above is shared. These decisions need the GPU numbers. For each, the measurements that bear on
it and where they come from:

1. **Verifier input: action-expert representation (A) vs VLM features + state + actions (B).**
   At a decision point, the VLM features and robot state are *identical* for all K candidates. Under B the
   scores can differ only through the executed-action input, and the 960-d context mainly shifts all scores
   together. A's 480-d input differs per candidate by construction.
   - Bears on it: candidate diversity (step 4: pairwise action L2, distinct chunks); spread of u (step 5); how
     much the K representations differ at decision points where outcomes split (headroom attempt 0 logs all 32).
   - Both inputs are already logged for every decision point, so either branch can be trained from the same data.
2. **Objective: criticality-weighted BCE (A) vs discounted-return regression (B).**
   - corr(u, |p_{i+1} − p_i|) (step 10). If u does not track where progress changes, DiVeR's weighting has
     less support on this policy.
   - u within- vs between-episode variance and u over episode time (step 5).
   - Fraction of DiVeR weights at the clip bounds (step 10).
   - Return statistics (step 10): dense returns can be negative, and sparse returns are 0 for every
     decision of a failed episode. With baseline success near 40%, more than half the episodes carry no
     sparse signal.
3. **Labels: episode outcome vs Robometer progress-peak vs video (z_hat).**
   - Robometer AUROC and accuracy against simulator success (step 6). Progress labels are only as good as this.
   - Fraction of decision points where y_progress ≠ y_outcome (step 10). This is how much the label choice
     changes the training set (67% in the single Mac-test failure).
   - Fraction of failed episodes whose peak is in the last chunk (step 10). If high, y_progress labels almost
     all of a failed episode positive.
   - z_hat accuracy (step 10), which decides whether y_video is usable.
4. **Baselines every learned scorer is compared against (all paired, same states, noises and K):**
   - plain policy (step 3);
   - first-of-K (noise-paired control);
   - random-of-K (step 12);
   - medoid-of-K (step 12; the strongest training-free baseline here);
   - pass@8 as the oracle ceiling (step 5).
   - Bears on it: the headroom gap (step 5) and medoid-of-8 vs baseline (§10 above). If medoid already
     captures most of the gap, a learned scorer has little room left.
5. **K and budget.** Per-K cost (step 13) against the 60-hour cap. Post-fork data-size sweeps use the nested
   500 ⊂ 1,000 ⊂ 1,800 training splits (step 11; validation is 10% by episode, task-stratified).

**Next action:** on a CUDA box, follow `README.md` Phase 1 (smoke, h sweep, set h, baseline, verify,
headroom, Robometer check). Evaluate the gate, and continue to Phase 2 only if it passes. Then refresh this
report's pending sections and make the fork decision.
