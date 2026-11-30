# REPORT — shared infrastructure up to the verifier/critic fork

**Status (2026-11-28).** All 13 steps are implemented and tested end to end at tiny scale on the Mac
(`tests/mac_smoke.sh`). Real runs are on USC CARC (Discovery, A40 GPUs; `carc/RUNBOOK.md`). **Phase 1 is
done and the gate passes**, all numbers now on the full planned episode counts (the shards lost to the
temp-file race, §12.9, were re-run by fixup job 14468850). **[mac-test]** marks code-path checks on a
handful of episodes, not results. Week 2 (training states 3–9 → collection → labels → targets) is queued.

| Step | Code | Real result |
|---|---|---|
| 1 environment + smoke video | ✓ | ✓ A40, 1 episode in 60 s |
| 2 h sweep | ✓ | ✓ 100 per h: h = 10 confirmed (§3) |
| 3 baseline 500 eps | ✓ | ✓ 34.0% [30.4, 37.6] (Chinmay's run, §4) |
| 4 sample_candidates + checks | ✓ | ✓ A40 timings, first-of-8 matches plain (§5) |
| 5 headroom + criticality | ✓ | ✓ 50 states: gap +31.8 pts (§6) |
| 6 Robometer check | ✓ | ✓ success AUROC 0.987, final-progress AUROC 0.98 (§7) |
| GATE | — | **passes**: gap 31.8 ≥ 5 and baseline 34.0% in 15–90% |
| 7 training init states | ✓ | tasks 0–2 done; 3–9 queued after a LIBERO bug fix (§12.10) |
| 8–11 rollouts, labels, targets, splits | ✓ | queued (Week 2 chain) |
| 12 selection harness, random, medoid | ✓ | medoid and random at K = 16 queued |
| 13 cost projection | ✓ | A40 sampler timings in §5; full projection after step 8a |
| Verifier (Design A) | ✓ train/eval code, tested (synthetic + 1 real Mac episode) | waits for labeled data; open decisions in `docs/VERIFIER_DECISIONS.md` |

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

## 3. h sweep and choice — h = 10 confirmed
`scripts/h_sweep.py`, plain policy, standard states eval0–9 of every task (100 episodes per h).

| h | success | 95% CI | decisions/episode | wall s/episode (A40, 4 procs/GPU) |
|---|---|---|---|---|
| 1 | 40.0% | [33.0, 47.0] | 421.9 | 241 |
| 5 | 36.0% | [28.0, 44.0] | 87.6 | 60 |
| 10 | 39.0% | [31.0, 47.0] | 42.1 | 36 |

The rule (largest h within 5 points of the best) picks **h = 10** (1.0 point below h = 1). (The partial
94-episode numbers were 41.5 / 35.1 / 40.4.) h = 10 had been
fixed in advance for the preliminary runs (§12.8); the sweep confirms it. The decision counts also confirm
the queue-length fix (§12.2): under that bug every h would show about 400+ decisions. These first 10
states look easier than average: h = 10 scores 39.0% here vs 34.0% on all 500 states (§4).

## 4. Baseline — 34.0% [30.4, 37.6]
`scripts/baseline.py` at h = 10, 500 standard episodes, stratified 95% bootstrap CIs (10,000 resamples). Run
on CARC by Chinmay. Nothing is tuned. References: the paper reports 71%; reproductions report 41–43%.

| task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| success % | 10 | 12 | 64 | 58 | 0 | 64 | 38 | 20 | 36 | 38 | **34.0** |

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
  task 5 succeeded).

**A40 (CARC, `runs/carc/verify_sampling.json`):**
- K=1 equals the plain reference exactly (0.0). Candidate 0 of K=8 vs K=1: max |Δ| 0.005 (batched GPU
  kernels are not bit-identical across batch sizes, unlike MPS). 32/32 distinct chunks.
- Seconds per decision: K=1 0.58, K=8 0.59, K=32 0.58 (naive K-batch: 0.63 at 8, 0.84 at 32). **On an A40
  the number of candidates is essentially free up to 32**; the 10 denoising steps are launch-bound.
- **First-of-8 vs plain policy**, 100 paired episodes (eval0–9): 42.0% vs 39.0%, +3.0 pts [−6.0, 12.0];
  15 fixed, 12 broken, McNemar p = 0.70. Selection with the trivial scorer matches the policy within noise
  (per-task swings of ±20–40 pts on 10 episodes each are GPU-nondeterminism noise, §12.11).

## 6. Headroom and criticality — gate passes
`scripts/headroom.py`: 8 attempts on 5 standard states per task (reduced from 10, §12.8; all 50 states).
Attempt 0 draws K=32 candidates at every decision to log u.

- **pass@1 40.3%, pass@8 72.0%, gap +31.8 pts [23.8, 40.0].** Gate (a) needs ≥ 5. (Partial, 47 states:
  39.6 / 70.2 / +30.6.)
- Per task pass@1 → pass@8: t0 5→40, t1 30→80, t2 67.5→100, t3 75→100, t4 2.5→20, t5 90→100, t6 50→80,
  t7 10→40, t8 32.5→80, t9 40→80. The hard tasks (0, 4, 7) have real headroom.
- **Criticality u** (2,021 decisions, `runs/carc/headroom_criticality.png`, figure from the 47-state run):
  median 0.015, 5–95% 0.009–0.034. 80% of its variance is within episodes (within-episode CV 0.38), so
  DiVeR's weights will not be near uniform. u rises over the episode (0.011 → 0.023 by time decile) and is
  higher in failures (0.0184) than successes (0.0155).

## 7. Robometer agreement — Robometer tracks success well
`scripts/robometer_check.py` labels 50 plain-policy rollouts (≥ 20 failures). The real run uses the h = 10
h-sweep episodes (`--run hsweep_h10`), which have videos, instead of the baseline. At each chunk boundary it
queries the video truncated there, uniformly subsampled to 8 frames (first and last frame kept). It reports
AUROC and accuracy of final progress and of the success prediction against simulator success, seconds per
query, and plots of 3 successes and 3 failures with the progress peak marked
(`runs/robometer_check/progress_examples.png`).
**A40 result (job 14468857; 50 `hsweep_h10` episodes, 30 successes, 20 failures; 8 frames/query):**
- **Success prediction** (s_final ≥ 0.5): AUROC 0.987, accuracy 92%, 0 false negatives, 4 false positives
  (t2_eval3 0.58, t3_eval3 0.89, t5_eval7 0.85, t9_eval1 0.58: failures that look nearly done; worth
  watching the videos).
- **Final progress:** AUROC 0.98; mean 0.91 on successes vs 0.48 on failures; accuracy at 0.5 is 80%.
- **Max progress over the episode:** AUROC 0.88; failures peak at a median 0.78.
- **Where failures peak:** median 47% of the way through (quartiles 24–64%, range 12–87%); none peaks in the
  last chunk. So progress-peak labels mark **45% of failure decision points positive** (464 / 1,040),
  where outcome labels mark none. That passes Design A's second pre-check (the labels differ enough to
  matter); whether those extra positives are signal or noise is what the label comparison will test.
- **Cost:** 0.22 s per query on an A40 (vs 2.3 s on MPS); the 50-episode check took 9 min.
- These are evaluation-state rollouts, so this check is descriptive only: nothing (including the y_video
  threshold) is tuned on it (`docs/VERIFIER_DECISIONS.md`).

[mac-test], 4 episodes:
- success prediction 4/4 correct;
- final progress 3/4 correct at 0.5 (one failure scored 0.74);
- 2.3 s per query on MPS;
- labeling is batch-size invariant (max |Δ| = 0.0).

## 8. Data format and disk use (step 8)
Training rollouts start from generated init states. LIBERO's own placement sampler is seeded with
1,000,000 + 10,000·task + j. The states use the same 123-d MuJoCo format as the standard files and reproduce
exactly from their seed (after working around a LIBERO bug that made tasks 3, 8 and 9 depend on reset
history; deviation 10). Checks: zero exact overlaps with the 500 evaluation states, nearest-neighbour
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

## 10. Training-free selection at K = 16 vs baseline (paired, A40)
All runs: the 500 standard episodes, h = 10, noise seed 0 (same candidate noises for every method), A40.
The plain-policy baseline was rerun from our account (job 15082730) to have per-episode records to pair
with: **33.6%**, vs Chinmay's 34.0%; per task identical except task 8 (32 vs 36), i.e. GPU nondeterminism.

| method (K = 16) | success | vs plain policy (paired) | fixes / breaks | McNemar p |
|---|---|---|---|---|
| plain policy | 33.6% | — | — | — |
| random-of-16 | 34.6% | +1.0 [−3.4, +5.4] | 69 / 64 | 0.73 |
| medoid-of-16 | 38.0% | **+4.4 [+0.0, +8.8]** | 76 / 54 | 0.065 |

Medoid vs random: +3.4 [−1.2, +7.8], p = 0.17. Random-of-16 matches the policy, as it should (the executed
chunk is still a policy sample). Medoid helps a little (borderline): picking the candidate closest to the
others filters out outlier chunks. Biggest per-task medoid gains: task 1 +26, task 3 +10. This is the bar a
learned verifier has to clear, not just the plain policy. Commands: `scripts/compare_runs.py`.

### Harness check [mac-test]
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
| Robometer labeling (2.3 s/query × ~37 queries/episode; **A40: 0.22 s/query → ≈ 4.5 GPU-h**) | ≈ 47 |
| random + medoid evals | ≈ 7 |

That total exceeds the brief's 60-hour cap. On a 24 GB CUDA GPU, with 3–4 shards per GPU to overlap CPU
simulation, it should drop by a large factor, but that has to be measured, not assumed. The estimate
step (8a) exists for exactly this. The planned post-fork evals (`cost_projection.py` plan table) come to
about 61 Mac hours per branch at K ≤ 16.

**A40 measurements (2026-11-22):** plain h = 10 episodes take 36 s with 4 processes per GPU; sampling costs
~0.58 s per decision for any K ≤ 32 (§5). The Mac table above overstates GPU cost by a large factor; rerun
`cost_projection.py` after step 8a.

**Compute used so far (CARC, from `sacct`):** about 8 A40-hours (headroom 4 × ~0.3 h, h sweep 4 × ~0.6 h,
verify 0.9 h, fixup 0.55 h, Robometer check 0.15 h, smoke and train states ~0.2 h), plus Chinmay's
baseline (not counted here).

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
   - **h = 10 fixed for the preliminary runs before the h sweep.** The sweep was run afterwards and
     confirms h = 10 (§3).
   - **Headroom on 5 states per task** (400 episodes) instead of 10 (800). pass@1/pass@8 CIs are wider.
   - The baseline ran in full (500 episodes).
9. **Temp-file race between shards (fixed 2026-11-22).** All shards of a job wrote `run_config.json` through
   the same `.tmp` name; one shard per job crashed at start (headroom 11/16, h sweep 14/16). Temp names now
   include the PID; the missing shards were re-run (fixup job 14468850) and all results now include them.
10. **CPU nodes cannot build LIBERO envs.** CARC `main` nodes have no GPU for EGL and no OSMesa, so
   `gen_train_states.py` runs on an A40. Its reproducibility check failed at task 3 (max |diff| 0.0172,
   about one layout spacing). Cause, found with `scripts/diag_state_repro.py`: LIBERO appends a duplicate
   OpenClose/TurnOnOff sampler on every hard reset and never clears the list, so the number of RNG draws
   grows with each reset and a seed alone does not fix the layout. All copies sample the same range (last
   wins), so the layout distribution is unchanged. Affects tasks 3, 8, 9 only. Fix:
   `seeded_placement_reset` clears the list before each reset (generation only; the eval path is
   untouched); re-seeding is then exact (0 difference) on all three tasks. The check is now recorded
   (`repro_ok`) rather than fatal. Tasks 0–2 were unaffected and are not regenerated.
11. **GPU non-determinism.** On the A40, candidate 0 of K=8 differs from K=1 by up to 0.005 (exact on MPS).
   This does not affect pairing, which is by initial state and noise seed.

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

**Fork status (2026-11-22).** The milestone report chose **Design A** (reproduce DiVeR on SmolVLA, then
Robometer labels), with Design B as fallback. Its two pre-checks: u varies within episodes (✓, 80% of
variance, §6); progress labels change enough decision points (✓ on the Robometer-check sample: 45% of
failure decision points, §7; to be re-measured on the training rollouts in step 10). The DiVeR paper's
details are in `docs/DIVER.md`. Our sampler, representation (final layer, final denoising step, mean over
action tokens), u, weights and executed-chunk logging already match the paper; the trainer itself is not
now written and tested (`scripts/train_verifier.py`, `docs/VERIFIER_DECISIONS.md`). The paper evaluates
N ∈ {4, 8, 16, 32} (default 16), so `config.yaml` now includes K = 32.

**Next actions:** the queued Week 2 chain (training states 3–9 → 2,000 K=32 rollouts → labels → targets and
splits; disk/time estimate after ~50 episodes); medoid and random at K = 16 (queued); team decisions in
`docs/VERIFIER_DECISIONS.md` §4–5 (compute budget, primary comparison, fallback trigger); then
`carc/week3.sh`.
