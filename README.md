# vla-selection: should a VLA's verifier learn from success labels or a reward model?

CSCI 642 (Robot Learning, USC) final project by Chinmay Khanna, Sadokat Khakimova, Carl Cheng and Ruchir Bhatia.

**Test-time selection** improves a frozen vision-language-action (VLA) policy without retraining it: at every
decision, sample K candidate action chunks, score them with a small learned **verifier**, and execute the best one.
[DiVeR](https://arxiv.org/abs/2610.04933) trains that verifier by giving every step the success label of its
episode, which needs a ground-truth outcome for every training rollout. We ask whether a video reward model,
**Robometer-4B**, can supply those labels instead.

We keep everything fixed except the labels (frozen SmolVLA, LIBERO-Long, the same 2,000 training rollouts, the
same verifier and the same 500 paired evaluation episodes) and compare three label sources:

| Label | Where it comes from |
|---|---|
| Outcome (DiVeR) | simulator success or failure, given to every step of the episode |
| Progress | outcome, plus Robometer credit for every step of a failure up to its progress peak |
| Video-only | Robometer's own success estimate replaces the simulator (no simulator at all) |

The final report (`docs/final_report.pdf`) describes the whole project and is meant to be read on its own.

## Main results

LIBERO-Long, 500 evaluation episodes, K = 16 candidates, execution horizon h = 10. Verifiers with three training
seeds are averaged over seeds.

| Method | Success | vs policy alone |
|---|---|---|
| Policy alone | 33.6% | |
| Random-of-16 | 34.6% | +1.0 |
| Medoid-of-16 (training-free) | 38.0% | +4.4 |
| **Verifier, outcome labels, uniform weighting** | **41.9%** | **+8.3 (p < 0.001)** |
| Verifier, outcome labels, criticality weighting (DiVeR) | 39.9% | +6.3 (p = 0.001) |
| Verifier, progress labels, uniform | 38.3% | +4.7 |
| Verifier, progress labels, criticality | 37.9% | +4.3 |
| Verifier, video-only labels | 36.6% | +3.0 |
| Design B critic (sparse returns) | 37.0% | +3.4 |

- **Outcome labels win.** The best verifier beats the policy by 8.3 points and the best training-free selector
  (medoid) by 3.9 points (p = 0.042, seeds pooled).
- **Robometer labels don't help.** Progress labels are 3.5 points worse than outcome labels (p = 0.023) and only
  tie medoid, which needs no training; video-only labels are lowest.
- **Why:** 94% of failed episodes reach at least half progress, typically peaking midway before falling apart,
  so progress labels call the first half of most failures "good". Robometer also calls 1 in 5 failures a success.
- **Also:** DiVeR's criticality weighting did not help here, 4 candidates give most of the gain, 500 training
  episodes are nearly enough, and scoring costs nothing next to sampling the candidates.

Full numbers: `results/pooled_results.md` (seed-pooled comparisons), `results/results_table.md` (every run, with
paired tests and per-task success), `results/cost_table.md`, `results/robometer_agreement.json`,
`results/progress_curves.json`. Everything we ran, how, and what it told us: `docs/RUNS.md`.

## Example episodes

`media/` holds the three LIBERO-Long task 1 episodes shown in Figure 5 of the report ("put both the cream cheese
and the butter in the basket"):

| Video | Robometer labels | Episode |
|---|---|---|
| `success_t1_s1010115.mp4` | `t1_s1010115.npz` | Success: both items placed |
| `full_failure_t1_s1010086.mp4` | `t1_s1010086.npz` | Full failure: neither item placed, basket tipped |
| `partial_failure_t1_s1010031.mp4` | `t1_s1010031.npz` | Partial failure: cream cheese placed, butter never |

Each `.npz` holds Robometer-4B's output at every decision boundary: `p` (progress), `s` (success estimate),
`boundaries` (step index) and `z` (simulator outcome). The partial failure is the common case: Robometer's progress
peaks at 0.71 more than halfway through, so progress labels credit the first 30 of 52 steps of a failed episode.

## Repository layout

```
config.yaml               the single config (policy, h, K, seeds, Robometer, targets, verifier, critic)
setup_env.sh              conda env from requirements.lock, LIBERO init, model prefetch
vlasel/common.py          config, seeds, LIBERO env, SmolVLA loading, video
vlasel/sampling.py        sample_candidates(): shared vision-language prefix (KV cache) + K noises in one batch
vlasel/rollout.py         episode loop (plain policy or K-candidate selection) + training-free scorers
vlasel/runner.py          resumable, shardable episode sets -> runs/<run>/{episodes,videos,decisions}/
vlasel/robometer.py       offline Robometer-4B labeling at chunk boundaries
vlasel/verifier.py        Design A: DiVeR-style MLP verifier and its scorer
vlasel/critic.py          Design B: the proposal's return-regression critic and its scorer
vlasel/stats.py           bootstrap CIs and paired comparisons
scripts/                  one script per step (below)
tests/                    end-to-end smoke test, verifier and critic tests on synthetic data
carc/                     USC CARC (Discovery) env, Slurm scripts and RUNBOOK.md
docs/RUNS.md              every run: how it was run, where it lives, what it found; team contributions
docs/TROUBLESHOOTING.md   every problem we hit (CARC, Slurm, merging runs, git) and its fix
docs/DIVER.md             DiVeR paper details vs our choices
docs/VERIFIER_DECISIONS.md  every verifier parameter: fixed by the paper, decided by us, or tunable
docs/BASELINE_RESULTS.md  policy, random and medoid baselines
results/                  summary tables and figures (small; the raw runs stay on CARC)
media/                    example episode videos and their Robometer labels
```

## Reproducing the pipeline

On CARC use `carc/RUNBOOK.md` (Slurm scripts). CARC's CPU (`main`) nodes cannot build LIBERO environments (no
EGL device, no OSMesa), so anything that creates an environment must run on a GPU node; request A40, A100 or
L40S GPUs.

```bash
bash setup_env.sh vlasel && conda activate vlasel
export MUJOCO_GL=egl

# Phase 1: checks and baselines
python scripts/smoke_test.py                       # versions + nvidia-smi + 1 episode video
python scripts/h_sweep.py                          # h in {1,5,10} -> h = 10
python scripts/baseline.py                         # policy alone on the 500 standard episodes
python scripts/verify_sampling.py                  # sampler matches LeRobot, prefix computed once, timing
python scripts/headroom.py                         # pass@1 vs pass@8 (gate: room for a selector)
python scripts/robometer_check.py                  # Robometer vs simulator on 50 rollouts

# Phase 2: training data
python scripts/gen_train_states.py                 # 200 new initial states per task, disjoint from eval
python scripts/collect_rollouts.py                 # 2,000 rollouts, K = 32 candidates logged per decision
python scripts/label_robometer.py                  # Robometer progress at every chunk boundary
python scripts/derive_targets.py                   # all labels, weights and returns -> dataset.npz
python scripts/make_splits.py                      # 1,800 train / 200 val, nested 500 / 1,000 subsets

# Phase 3: train (CPU, ~30 s each) and evaluate
python scripts/train_verifier.py --label outcome --weighting uniform --seed 0      # also: progress, video; criticality
python scripts/eval_verifier.py --verifier outcome_uniform_train_s0 --K 16
python scripts/train_critic.py --reward sparse --seed 0                            # Design B
python scripts/eval_critic.py --critic sparse_train_s0 --K 16
python scripts/selection_eval.py --scorer medoid --K 16                            # training-free baselines
python scripts/compare_runs.py baseline_h10 sel_ver_outcome_uniform_train_s0_K16_s0_h10

# Phase 4: analysis (CPU, seconds; writes to results/)
python scripts/pooled_results.py                   # seed-pooled comparisons + charts
python scripts/progress_curves.py                  # why progress labels fail
python scripts/robometer_agreement.py              # Robometer vs simulator on all 2,000 rollouts
python scripts/cost_table.py                       # test-time cost per method
```

Every episode script is resumable (finished episodes are skipped) and takes `--shard i/n`, so several processes
can share one GPU (simulation is CPU-bound), e.g.
`for i in 0 1 2 3; do python scripts/baseline.py --shard $i/4 & done; wait; python scripts/baseline.py --summarize-only`.
`--tag _x` writes to separate run directories; `--tasks` / `--states-per-task` shrink a run for debugging.

If training rollouts were collected in more than one folder, run `scripts/check_provenance.py` and
`scripts/check_labels.py` before `derive_targets.py` (see `docs/TROUBLESHOOTING.md`, "Merging runs").

## Outputs

`runs/<run>/episodes/*.json` (one per episode: task, initial state, success, length, decisions, timings),
`videos/*.mp4` (agent view, 20 fps), `decisions/*.npz` (training rollouts), `robometer/*.npz` (labels),
`summary.json` (per-task success + 95% bootstrap CIs). `runs/` is git-ignored: the full data (2,000 training
rollouts, 23 evaluation runs of 500 episodes, trained models) is too large for GitHub and lives on CARC under
`/scratch1/khakimov/vla-selection/runs/`.

## Notes

- SmolVLA's weights are never updated; every run records a weights digest.
- SmolVLA fixes its action-queue length at `policy.reset()`, so setting the execution horizon after the reset
  silently replans every step (h = 1). Our runner sets it before the reset.
- Our policy-alone success (33.6%) is far below the 71% reported for SmolVLA on LIBERO-Long. We did not track
  down the gap; every comparison here is paired within our setup.