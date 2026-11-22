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
