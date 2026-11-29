# vla-selection — test-time candidate selection for a frozen SmolVLA on LIBERO-Long

Shared infrastructure up to the verifier/critic fork. SmolVLA's weights are never updated; every run records a
weights digest.

**Status (2026-11-22):** Phase 1 done on CARC A40s except the Robometer check (running); the gate passes
(baseline 34.0%, pass@8 − pass@1 = +30.6 pts, h = 10 confirmed). Next: training states, the 2,000 K=32
rollouts, labeling, and the DiVeR verifier (Design A). Details and numbers: `REPORT.md`; lab notebook:
`NOTES.md`; DiVeR reimplementation spec: `docs/DIVER.md`; CARC how-to: `carc/RUNBOOK.md`.

## Layout
```
config.yaml            the single config (h, K, seeds, paths, Robometer, targets)
setup_env.sh           conda env from requirements.lock, LIBERO init, model prefetch
vlasel/common.py       config/seeds/env/policy/video plumbing
vlasel/sampling.py     sample_candidates(): shared VL prefix (KV cache) + K noises in one batch
vlasel/rollout.py      episode loop (plain LeRobot policy, or K-candidate selection) + training-free scorers
vlasel/runner.py       resumable/shardable episode sets -> runs/<run>/{episodes,videos,decisions}/
vlasel/robometer.py    offline Robometer-4B labeling at chunk boundaries
vlasel/stats.py        bootstrap CIs, paired comparison
vlasel/verifier.py     DiVeR-style MLP verifier, its scorer for the selection harness
vlasel/critic.py       Design B fallback: proposal critic (return regression), its scorer for the selection harness
scripts/               one script per step (below)
tests/mac_smoke.sh     tiny end-to-end run of every step (code-path check only)
carc/                  CARC (USC Discovery) env, setup, smoke and sharded Slurm scripts + RUNBOOK.md
docs/DIVER.md          DiVeR paper details vs our choices (verifier spec for Design A)
docs/VERIFIER_DECISIONS.md  every verifier parameter that is fixed, decided by us, or tunable + compute budget
```

## Running on the GPU box
On CARC use `carc/RUNBOOK.md` instead (Slurm scripts, A40s). CARC's CPU (`main`) nodes cannot build
LIBERO envs (no EGL device, no OSMesa), so anything that creates an env must run on a GPU node.
```bash
bash setup_env.sh vlasel && conda activate vlasel
export MUJOCO_GL=egl
# Phase 1
python scripts/smoke_test.py                       # 1: versions + nvidia-smi + 1 episode video
python scripts/h_sweep.py                          # 2: h in {1,5,10}, 10 states/task -> prints CHOOSE h
#   -> h.chosen = 10 in config.yaml (confirmed by the sweep, see REPORT.md section 3)
python scripts/baseline.py                         # 3: 500 standard episodes, videos, CIs
python scripts/verify_sampling.py                  # 4: equivalence, diversity, prefix-once timing, first-of-K check
python scripts/headroom.py                         # 5: pass@1 / pass@8, criticality u (prints GATE a)
python scripts/robometer_check.py                  # 6: Robometer vs simulator success on 50 baseline rollouts
# GATE: continue only if pass@8 - pass@1 >= 5 pts and 15% <= baseline <= 90%
# Phase 2
python scripts/gen_train_states.py                 # 7: 200 states/task from disjoint seeds + overlap check
python scripts/collect_rollouts.py --estimate 50   # 8a: disk/time estimate from the first 50 episodes
python scripts/collect_rollouts.py                 # 8b: 2,000 episodes, K=32 logged per decision point
python scripts/label_robometer.py                  # 9: progress at every chunk boundary
python scripts/derive_targets.py                   # 10: all targets + label statistics -> dataset.npz
python scripts/make_splits.py                      # 11: val 10% by episode (task-stratified), nested 500/1000
python scripts/selection_eval.py --scorer random --K 8 --states-per-task 10   # 12: harness check
python scripts/selection_eval.py --scorer medoid --K 8                        # 12: medoid-of-8, 500 eps
python scripts/compare_runs.py baseline_h<H> sel_medoid_K8_s0_h<H>
python scripts/cost_projection.py                  # 13
```
Every episode script is resumable (finished episodes are skipped) and takes `--shard i/n`, so several
processes can share one GPU (simulation is CPU-bound): e.g.
`for i in 0 1 2 3; do python scripts/baseline.py --shard $i/4 & done; wait; python scripts/baseline.py --summarize-only`.
`--tag _x` writes to separate run directories; `--tasks`/`--states-per-task` shrink a run for debugging.

## Outputs
`runs/<run>/episodes/*.json` (one per episode: task, init key, success, length, decisions, timings),
`videos/*.mp4` (agent view, upright, 20 fps), `decisions/*.npz` (training rollouts and headroom
attempt 0), `summary.json` (per-task success + 95% bootstrap CIs). `runs/` is git-ignored.
