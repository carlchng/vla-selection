# NOTES — running log (commands, decisions, numbers)

## 2026-11-13/14 — environment (dev box, NOT the target GPU)

- `nvidia-smi`: **not found**. Machine is an Apple M5 laptop, 32 GB unified memory, macOS 26.5, no CUDA.
  The brief assumes one ~24 GB NVIDIA GPU. Decision (user): build + verify everything here at tiny
  scale, run the full experiments later on a GPU box. All numbers below marked `[mac]` are from tiny
  smoke runs on MPS and are NOT results.
- Env: conda `vlasel`, Python 3.12.16, `lerobot==0.7.0` (extras smolvla, robometer, libero, dataset),
  torch 2.15.0, transformers 5.22.2, mujoco 3.8.1, robosuite 1.4.0, hf-libero 0.1.4. Pinned in
  `requirements.lock`; recreate with `bash setup_env.sh`.
- macOS deviations: `MUJOCO_GL=cgl` (EGL does not exist on macOS; use `egl` on Linux).
  `hf-libero`/`robomimic` installed with `--no-deps` because `egl_probe` does not build on macOS.
- LIBERO asks for a dataset path on first import (blocks non-interactive runs): `echo n | python -c "import libero.libero"`.
- Hugging Face Hub HEAD requests stalled process start by ~11 min on this network → `vlasel/common.py`
  sets `HF_HUB_OFFLINE=1` by default; `setup_env.sh` prefetches all models first.

## Checkpoints
- Policy: `HuggingFaceVLA/smolvla_libero` @ `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` (the brief's first choice).
  Differs from `lerobot/smolvla_libero` (VLM = SmolVLM2-500M-Instruct with all layers, expert width 0.5
  vs 16 layers/0.75); identical action/state normalization stats. Expert hidden = 480, VLM hidden = 960.
- Reward model: `lerobot/Robometer-4B` @ `d909dc9caf341cfbe72c77d65acb6c13cd932d1a` via `lerobot.rewards.robometer`.

## Protocol (fixed; mirrors `lerobot-eval` for LIBERO)
- `LiberoEnv` from `lerobot.sim.integrations.libero`: obs 360x360 (LiberoEnvConfig default), 10 no-op settle
  steps after reset, relative control, max 520 steps for libero_10, success = `env.check_success()`.
- Observation path identical to lerobot-eval: `canonical_observation` (180° flip, 8-D state) →
  `prepare_canonical_observation` → policy preprocessor; postprocessor unnormalizes actions.
- Eval set = task t ∈ 0..9 × LIBERO standard init state i ∈ 0..49 (`init_key = eval{i}`).
- Seeds: env reset seed = derive_seed(seed, "env", task, init_key) (sha256-based, machine independent).
  Plain policy: `torch.manual_seed(env seed)` at episode start. Selection: decision d uses noise seed
  derive_seed(noise_ns, seed, task, init_key, d); candidate k gets derive_seed(that, k), so candidate k's
  noise does not depend on K (first-of-K ≡ K=1 policy; the K=8 pool is a prefix of the K=16 pool).

## Bugs found while building
- SmolVLA's action queue maxlen is fixed in `policy.reset()`, so `n_action_steps = h` must be set before
  reset (otherwise h silently = 1). Fixed in `vlasel/rollout.py`; smoke run went from 520 to 52 decisions at h=10.
- `imageio.v2.get_reader` raised MemoryError reading mp4 on macOS → use `imageio.v3.imread(plugin="FFMPEG")`.

## Step 1 — smoke test `[mac]`
`MUJOCO_GL=cgl python scripts/smoke_test.py --tag _mac` → task 0 / eval0, h=10: fail (520 steps,
52 decisions), 36 s wall, 18.8 s policy (MPS). Video: `runs/smoke_mac/videos/t0_eval0.mp4` (checked: upright, robot moves).

## Step 4 (early) — sampler equivalence `[mac]`
`sample_candidates` with K=1 and the same noise reproduces `policy.predict_action_chunk` exactly
(max |Δ| = 0.0); candidate 0 of K=4 equals K=1 exactly. MPS timings per decision: prefix ≈ 0.09–0.12 s
(flat in K), denoise 0.16 / 0.58 / 2.47 s for K = 1 / 8 / 32.

## Mac end-to-end smoke chain (`tests/mac_smoke.sh`, tag `_mac`) — interrupted 2026-11-14 19:25
- Step 2 (h sweep, tasks 0 and 5, 1 state each, h ∈ {1,5,10}) completed: task 0 fails, task 5 succeeds at
  every h; decisions/episode 355 / 75 / 37 (h = 1 / 5 / 10). Code path OK; numbers meaningless at n=2.
- Step 3 started, then stopped by me: the laptop was on battery at **3%** with Low Power Mode on and
  kept entering sleep (pmset log), which produced 1.5–24 min gaps between episodes. Not a code hang.
  Timings from this Mac are therefore unreliable as cost inputs. `tests/mac_smoke.sh` now runs under
  `caffeinate -i`. Resume with: `PY=<env python> bash tests/mac_smoke.sh` (finished episodes are skipped).
- Not yet exercised end-to-end on the Mac: steps 3–13 (scripts written; sampler equivalence/timing,
  state generation format/reproducibility and LIBERO rendering were checked separately above).

## Mac end-to-end smoke chain — completed 2026-11-15 (`runs/mac_smoke3.log`, all 13 steps, EXIT 0)
- Fixed on the way: Robometer batches must hold equal frame counts (LeRobot stacks per-frame outputs);
  verified batch size 1 vs 3 gives identical p and s. Robometer on MPS: 95 s load, 2.3 s/query.
- Step 4 re-check: equivalence 0.0 on 3 observations; 32/32 distinct candidates; 1 prefix call per sample;
  K=8 0.73 s vs 1.43 s naive, K=32 2.63 s vs 5.79 s naive (MPS).
- Step 6 [4 eps]: success pred 4/4; final progress 3/4 at 0.5 (failure t0_eval0 scored 0.74).
- Step 7: generated states OK (no overlap/duplicates). Step 8: 2.7 MB/episode → ≈5.4 GB for 2,000.
- Step 10 [2 eps]: y_progress ≠ y_outcome on 67% of the failed episode's decisions.
- Cost model fixed (obs-prep term); K=8 modelled 41 s/episode vs measured 36–44 s on the Mac.
- Shared Phases 1–2 ≈ 130 Mac-hours single process → must measure on the GPU (60 h cap).
- Fixed: collection summary now extrapolates to the planned 2,000 episodes; Robometer plot hides empty panels.
- REPORT.md written (status, protocol, data format, cost, deviations, THE FORK). Stopped at the fork.

## 2026-11-15 — CARC (Discovery) setup and time-saving cuts
- Running on USC CARC, account `biyik_2018`; repo and heavy files on `/scratch1/$USER` (HF cache `hf_cache`).
  Installs and GPU work go in Slurm jobs (login-node banner forbids coding agents there).
- `carc/env.sh` (from teammate's runbook commit 11ea334) patched: batch jobs submitted from a non-login shell
  have no Lmod `module` function, so it now sources `/etc/profile.d/modules.sh` when needed.
- **Team decision:** follow `carc/RUNBOOK.md` cuts. h = 10 fixed without the sweep (`config.yaml h.chosen: 10`);
  headroom on 5 states/task; baseline may fall back to 20 states/task if slow. Recorded in REPORT.md §12.8.
- GPU jobs pinned to A40 (`--gres=gpu:a40:1`) so timings are comparable across runs.

## 2026-11-21 — CARC jobs (A40)
- Queued: headroom 14451379 (5 states/task x 8 attempts), h sweep 14451448 (h = 10,5,1, 10 states/task),
  verify_sampling 14451438, train states 14451526. Baseline 34.0% [30.4, 37.6] comes from Chinmay's run.
- CPU (`main`) nodes cannot build LIBERO envs: no GPU for EGL and no libOSMesa. gen_train_states failed on
  both (14451437 EGL, 14451453 osmesa); it now runs on an A40 (~15 min). `carc/cpu.sbatch` is unusable
  for anything that creates an env until OSMesa is installed.

## 2026-11-22 — first A40 results (partial: one shard per job lost a tmp-file race, fixup job 14468850)
- **Bug:** all shards wrote `run_config.json` via the same `.tmp` name; one shard per job crashed at start
  (headroom 11/16, hsweep 14/16). Fixed: tmp names include the PID. Missing shards re-run in `carc/fixup.sbatch`.
- **Bug:** gen_train_states' bit-exact reproducibility assert failed at task 3 after 200 resets. Now records
  max |diff| and fails only above 1e-3 (saved states, not seeds, are what training uses).
- **Headroom (47/50 states, 8 attempts):** pass@1 39.6%, pass@8 70.2%, gap +30.6 pts [22.6, 39.1].
  GATE (a) passes (>= 5 pts); baseline 34.0% is inside 15-90%.
  Per task pass@1/pass@8: t0 5/40, t1 30/80, t2 72/100, t3 75/100, t4 2.5/20, t5 97/100, t6 50/80,
  t7 10/40, t8 31/75, t9 40/80.
- **Criticality u (K=32, 1,923 decisions):** median 0.015, 5-95% 0.009-0.034. 80% of variance is within
  episodes; within-episode CV 0.38 -> DiVeR weights are not uniform. u rises over the episode (0.011 -> 0.023
  by time decile); failures 0.0186 vs successes 0.0155.
- **h sweep (94/100 per h, plain policy):** h=1 41.5% [35.1, 48.9], h=5 35.1% [27.7, 43.6],
  h=10 40.4% [31.9, 47.9]. Rule (largest h within 5 pts of best) -> **h = 10 confirmed.** Wall time per
  episode 242 s / 61 s / 36 s.
- **Note:** first 10 states/task look easier than all 50 (h=10: 40.4% here vs 34.0% on 500 in Chinmay's run).
- **Sampler on A40:** K=1 vs plain reference exact (0.0); K=1 vs first-of-K=8 max |diff| 0.005 (batched
  GPU kernels, not exact as on MPS); 32/32 distinct chunks. Per decision: K=1 0.58 s, K=8 0.59 s,
  K=32 0.58 s (naive K-batch 0.84 s at 32) -> **K up to 32 is essentially free on an A40.**
  First-of-8 vs plain (94 paired eps): +1.1 pts [-8.5, 11.7], McNemar p = 1.0 -> matches.
- Robometer check submitted on `hsweep_h10` videos (100 plain h=10 eps) instead of the baseline: job 14468857.

## 2026-11-22 — DiVeR paper read (arXiv 2610.04933v2) -> `docs/DIVER.md`
- Confirms our representation choice exactly: final action-expert layer, final denoising step, mean over
  action tokens (their ablation: average > first > last token; last layer best). No image/language input.
- Verifier: 2-layer MLP, hidden 64, dropout 0.3, sigmoid; AdamW 1e-3, wd 1e-4, batch 512, 30 epochs,
  class-balanced minibatches; one verifier shared across tasks; 3 seeds. Trained on the executed chunk's z
  only; K = 32 candidates used only for u. beta = 0.5, c = 2.5 confirmed.
- Not stated: activation, normalization, validation/early stopping, which candidate is executed during
  collection, action horizon. Our choices are in docs/DIVER.md.
- They train on 30 episodes/task; we plan 200/task. They evaluate N in {4, 8, 16, 32}, default 16 ->
  `config.yaml sampling.k_eval` now includes 32 (free on an A40).
- Milestone claims checked: 83.5 -> 89.3 (pi0, N = 1 vs N = 32) ✓; 19/300 pi0.5 failures ✓; beta/c ✓;
  "outperforms MG-Select and TACO" holds in 7 of 8 LIBERO-Long cells (TACO 84.2 vs 84.0 at pi0 N = 4).
- They also test Robometer as a zero-shot test-time verifier: 50.1 vs DiVeR 54.7 (RoboCasa pi0.5), 700x slower.

## 2026-11-22 — Week 2 queued (`carc/week2.sh`)
- Chain: fixup 14468850 (train states 3-9) -> collect 14469815 (8 A40 x 4 procs, 2,000 eps, K=32)
  -> label 14469816 (4 A40 x 2 procs, Robometer) -> targets 14469817 (CPU: derive_targets + make_splits).
- No separate estimate job (it would add a queue wait); step 8a's disk/time estimate comes from
  `collect_rollouts.py --summarize-only` once ~50 episodes exist (same episodes, resumable).
- Labeling runs regardless of the Robometer check (14468857); if Robometer disagrees with the simulator,
  y_progress / y_video are dropped and y_outcome (simulator only) is unaffected.

## 2026-11-22 — Week 3 code (Design A verifier)
- `vlasel/verifier.py` (MLP + scorer), `scripts/train_verifier.py` (CPU, weighted BCE, class-balanced
  sampling, val metrics per epoch), `scripts/eval_verifier.py` (selection harness), `carc/week3.sh` +
  `carc/eval_verifiers.sbatch` (train 2x2x3 on a CPU node, eval each on one A40). Not submitted.
- `config.yaml verifier:` holds the paper values; every entry tagged [P]/[D]/[T]. Open decisions, tuning
  rules and the compute budget (~70 A40-h for the full Design A grid, over the 60 h cap): docs/VERIFIER_DECISIONS.md.
- Tests: `tests/test_verifier.py` (planted signal: outcome val AUROC 0.94; scorer picks the planted
  candidate) and one real Mac selection episode with the verifier scorer (task 5, success, 36 decisions).

## 2026-11-28 — collection crash; LIBERO train-state bug
- My Week 2 chain (collect 14469815 → label 14469816 → targets 14469817) did nothing: all 32 collect shards
  died in ~20 s with FileNotFoundError runs/train_states/task3.npz; sacct still said COMPLETED because
  shards.sbatch exited 0. Label processed 0 episodes, targets failed. The fixup job's gen_train_states had
  stopped at task 3: re-seeded state differs by 0.0172 (2nd failure of this step -> stopped and reported).
- Saddy (khakimov) queued their own trainstates → collect → label → targets chain (15080376–15080379).
- Diagnosis (`scripts/diag_state_repro.py`, on the Mac): same seed back-to-back gives different layouts; the
  RNG trace diverges at the OpenCloseSampler, drawn 3 then 4 times. LIBERO's _setup_placement_initializer
  appends to object_property_initializers on every hard reset and never clears it (counts 3, 4, 5, 6 ...).
  Tasks 3, 8, 9 only (drawer/stove/cabinet); 0–2 and 4–7 have no such sampler.
- Fix: `vlasel.common.seeded_placement_reset` clears the list, then seeds and resets (one sampler per reset).
  Verified: max |diff| 0 back-to-back and after 30 resets on tasks 3, 8, 9. Repro check now records
  `repro_ok` instead of asserting. Only the generator uses it; eval is unchanged.
- carc/shards.sbatch now exits non-zero if any shard fails, so crashes show as FAILED in sacct.
- Queued medoid16 15082332 and random16 15082333 (K = 16, seed 0) from my account.
- Ran the Week 2 chain for the team from my account with the fixed generator: trainstates 15082402 (A40) ->
  collect 15082403 -> label 15082404 -> targets 15082405. week2.sh now uses afterok between steps. Saddy to
  cancel her chain (15080376-79) to avoid a duplicate ~8 A40-h collection.
- Catch-ups: REPORT refreshed with full headroom (gap +31.8 [23.8, 40.0]) and h sweep (39.0 / 36.0 / 40.0 at
  h = 10 / 5 / 1); first-of-8 vs plain on 100 paired: +3.0 [-6, 12], p = 0.70. Robometer check written up:
  success AUROC 0.987, 0 FN / 4 FP; failures peak at a median 47% of the episode, so progress-peak relabels
  45% of failure decisions. Check ran on eval-state rollouts -> descriptive only; y_video threshold stays 0.5.
- Team decision (2026-11-28): keep both Week 2 chains (mine 15082402-05, Saddy's 15080376-79). Cost: ~13 extra
  A40-h of the 60 h cap (running total if both finish: ~8 used + ~26 for two chains = ~34 before Week 3 evals).
  Same config -> same init states and noise seeds, so the second copy is a near-duplicate, not new data.
- Our scratch has no baseline_h10 (Chinmay's 34.0% run is in his unreadable scratch), so the paired comparisons
  had nothing to pair with. Reran it from my account: baseline 15082730 (array 0-3, ~1.4 A40-h). Small GPU
  nondeterminism means it may differ slightly from 34.0%; pairing is by state and noise seed, so still valid.
- 2026-11-29: the 60 GPU-h budget in the brief is a soft guideline, not a hard cap (team). Week 3+ is queued in
  priority order (core 2x2x3 at K=16 → video → K sweep → data-size sweep) instead of cut.
- 2026-11-29: A40 queue is long (24 running, 150 pending; no start estimate). Team choice: eval jobs stay on A40;
  data jobs may use other GPUs. Updated pending jobs in place (scontrol): trainstates 15082402 and collect
  15082403 -> any of a40|l40s|v100; label 15082404 -> a40|l40s. week2.sh does the same for future runs.
  shards.sbatch logs the GPU name per array task, so the hardware used is recorded.
- 2026-11-29: queued Week 3: trainver 15092878 (CPU, after targets 15082405) -> evalver 15092879 (12 verifiers, A40,
  headline pair first). Hedge against the A40 queue: full L40S copy of every eval, tagged _l40s (separate run
  dirs): baseline_l40s 15092881, medoid16_l40s 15092882, random16_l40s 15092883, evalver_l40s 15092884.
  Compare only within one hardware set (A40 runs with A40 runs, _l40s with _l40s). trainstates 15082402 started.

## 2026-11-29 — Design B critic (fallback if DiVeR does not beat the baseline)
- Proposal critic, file for file like Design A: `vlasel/critic.py`, `scripts/train_critic.py`,
  `scripts/eval_critic.py`, `carc/designb.sh` + `carc/eval_critics.sbatch`, `tests/test_critic.py`.
- x = [vlm_feat (960), state (8), executed actions (h x 7 = 70)] = 1038-d, standardized; y = G_sparse, G_dense or
  G_dense_outcome from dataset.npz; MSE, every row weighted equally, uniform sampling. Network, optimizer, epochs
  and checkpoint rule copy `verifier:` (config `critic:`, all [D]), so A and B differ in input, objective and labels
  only. Val metrics: MSE (and the MSE of predicting the train mean), Spearman with the target, AUROC vs success.
- At test time the K candidates share vlm_feat and state, so only their first h actions move the score. The
  scorer needs the robot state, which Candidates did not carry: `Candidates.state` (default None) is now set in
  the rollout loop. Nothing else reads it; Design A and the training-free scorers are unchanged.
- `bash carc/designb.sh <targets_job_id>` trains sparse/dense/dense_outcome x seeds 0-2 on a CPU node.
  `EVAL=1` also evaluates the three seed-0 critics at K = 16 on A40s (run names sel_crit_<name>_K16_s0_h10, pair
  with baseline_h10 and medoid16/random16). Train-only by default: evals cost A40 time and are only needed if
  Design A falls short.
- tests/test_critic.py (150 synthetic episodes, signal planted in successful episodes' actions, VLM features and
  state pure noise): val AUROC vs success 0.952 / 0.937 / 0.955 (sparse / dense / dense_outcome), val MSE below
  predicting the mean for all three, each scorer picks the planted candidate. Not yet run in the simulator.

## 2026-11-29 — K = 16 baselines; our collection failed on V100
- 2026-11-29: A40 baselines done (500 each). Plain rerun 33.6% (Chinmay 34.0%). Random-of-16 34.6% (+1.0
  [-3.4, 5.4], p 0.73). Medoid-of-16 38.0% (+4.4 [0.0, 8.8], p 0.065). REPORT §10.
- Our collect 15082403 failed on V100: torch 2.15+cu132 has no sm_70 kernels (arch list sm_75..sm_120).
  Allowed GPUs must be a40|l40s|a100 (L40S sm_89 runs the sm_86 kernels). Chain from label onward is stuck.
  Collection's 2nd failure -> stopped and reported. Saddy's collect 15080377 finished; her label is running.
- 2026-11-29: plan = use Saddy's Week 2 data (her collect done, label running) instead of re-collecting. Cancelled
  our broken chain: label 15082404, targets 15082405, trainver 15092878, evalver 15092879, evalver_l40s 15092884.
  Next: she copies dataset.npz + splits.json to /project2/biyik_2018/vlasel_shared/train_rollouts/; we copy to
  runs/train_rollouts and submit training + evals without dependency. L40S baseline copies kept as a hedge.
- 2026-11-29: queue is slow -> backfill-friendly resubmission (short tasks, 1h15 limits; L40S baseline copies cut to
  1h15). Hedge data chain: collect 15106079 (16 tasks) -> label 15106080 (8) -> targets 15106081 (completeness
  check). Week 3: trainver 15106110 (after targets) -> 12 eval jobs ev0..ev11 (4 short A40 tasks each, headline
  pair first): 15106111-13, 15106120-27. If Saddy's data lands first: copy it in, cancel this chain, rerun
  carc/week3.sh with no dependency.
- 2026-11-29 ~17:20: Saddy's 2,000 episodes collected (label 1/4 done). Cancelled our backup chain (collect 15106079
  had ~50 eps, label, targets, trainver 15106110, ev0-ev11) to save fairshare for the eval jobs. Plan: Saddy's
  labels -> targets -> copy dataset.npz + splits.json to /project2/biyik_2018/vlasel_shared/train_rollouts/ ->
  bash carc/week3.sh "" 16 (no dependency). Still queued: L40S baseline copies (hedge).
