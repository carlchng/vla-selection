# Runs and results

Everything we ran for the project, in the order the pipeline uses it: what each step is, how it was run,
where the output lives, what came out, and what it told us. Results reported by teammates in the group chat
are included with the run they belong to. Contributions are listed at the end.

**Where things live.** All final runs are collected in `/scratch1/khakimov/vla-selection/runs/` on CARC
(runs made in other folders were copied there with `rsync --ignore-existing`; the originals are still in the
`/scratch1/<user>/vla-selection/runs/` folder they were made in). The data under `runs/` is too large for
GitHub; the repo keeps the code, these notes, and the summaries in `results/`.

**Common evaluation setting.** Unless stated otherwise: SmolVLA on LIBERO-Long, the 500 eval episodes
(10 tasks x 50 standard initial states), execution horizon h = 10, evaluation noise seed 0 (every method sees
the same start states and the same candidate noise), K = 16 candidates per decision. "Paired" comparisons match
episodes on (task, start state) and report the difference with a 95% bootstrap CI and an exact McNemar p-value.

---

## 1. Before the main pipeline (milestone and gating)

| Run | How | Result | What it told us |
|---|---|---|---|
| Policy-alone baseline (milestone) | `scripts/baseline.py`, 500 eval episodes | **34.0%** [30.4, 37.6]; per task 10, 12, 64, 58, 0, 64, 38, 20, 36, 38 | Plenty of room above the policy; task 4 is never solved. |
| Execution-horizon sweep | `scripts/h_sweep.py` | h = 10 kept | All later runs use h = 10. |
| Sampler check | `scripts/verify_sampling.py` on an A40 | ~0.58 s per decision for K = 1, 8 and 32 alike (`runs/carc/verify_sampling.json`) | Drawing more candidates is nearly free (the VLM prefix is computed once), so K = 16 costs the same as K = 8. |
| Headroom gate | `scripts/headroom.py`, pass@8 vs pass@1 on a subset of eval states | pass@8 **~70%** vs pass@1 **~40%** | Gate passed: a perfect selector among 8 samples would gain ~30 points, so selection is worth studying. |

## 2. Training data

| Step | How | Where | Result | What it told us |
|---|---|---|---|---|
| Training start states | `scripts/gen_train_states.py` on a GPU node | `runs/train_states/` | 200 per task (2,000), no overlap with the eval states (`report.json`) | Some tasks don't reproduce their layout from the seed (max diff up to 0.131, task 9): LIBERO's placement sampler list grows with every reset (tasks 3, 8, 9), fixed later in the repo with `seeded_placement_reset`. Harmless for our data: collection uses the saved states. |
| Training rollouts | `scripts/collect_rollouts.py`, K = 32 candidates logged per decision, first candidate executed; run as 32 pieces across the debug partition, the regular gpu partition and two team folders, then merged | `runs/train_rollouts/{episodes,decisions,videos}` | **2,000 rollouts**, 200 per task, 37.0% success; ~130 episodes per GPU-hour with 4 processes (~2 min per failed episode) | Training success is close to eval success (33.6-34%), so the data looks like what the verifier will face. |
| Merge check | `scripts/check_provenance.py` | | 516 episodes were collected in two folders; each final copy is entirely one run (115 + 401), 0 mixed | Every episode's video, decisions and label come from the same rollout. |
| Robometer labels | `scripts/label_robometer.py` (Robometer-4B, every decision boundary) | `runs/train_rollouts/robometer/` | All 2,000 labeled; 0.42 s per query, 53 queries per episode, ~380 episodes per GPU-hour with 2 processes | Labeling is much cheaper than collection. 63 labels that described the other folder's run of the same episode were found by `scripts/check_labels.py` and redone; final check: 0 mismatched. |
| Robometer vs simulator | `scripts/robometer_agreement.py` | `runs/train_rollouts/robometer_agreement.json`, `results/` | Accuracy **87.5%**, AUROC **0.959** (final success prob) / 0.936 (final progress), recall **99.7%** (misses 2 of 740 successes), but **19.6%** of failures called successes (predicted success 49.2% vs 37.0% true); weakest tasks t5 76%, t3 81% | Robometer ranks episodes well but is optimistic. Threshold kept at 0.5, fixed in advance (0.79 would give 90.1% but needs simulator labels, which the video-only variant must not use). |
| Training table + splits | `scripts/derive_targets.py` + `scripts/make_splits.py` | `runs/train_rollouts/dataset.npz`, `splits.json` | 2,000 episodes, 86,031 decision points; split 1,800 train / 200 val (task-stratified), nested 500 / 1,000 subsets | Progress labels differ from outcome labels on **43%** of decisions, so step 2 is a real test. Video-only differs from progress on only 3.3%. No failed episode peaks in its first chunk (0%), so no minimum-progress threshold was needed. Criticality u barely tracks progress changes (correlation ~ -0.1). Criticality weights: mean 1.10, 4.8% at the upper clip. |

## 3. Trained models

| Models | How | Where | Validation AUROC (vs real success) | What it told us |
|---|---|---|---|---|
| Code check before real data | `tests/test_verifier.py` (synthetic data with a planted signal) | | 0.942 outcome / 0.845 progress; the scorer picks the planted candidate | Training and scoring code work end to end on CARC. |
| 12 Design A verifiers: {outcome, progress} labels x {criticality, uniform} weighting x seeds 0-2 | `scripts/train_verifier.py`, DiVeR MLP (`n_hidden_layers: 1`, the paper's "two-layer MLP" / ~66K params on pi0's 1024-d features), 30 epochs, AdamW, class-balanced batches, CPU, ~30 s each | `runs/verifiers/` | outcome **~0.91**, progress ~0.80 (0.90 on its own labels); seeds agree within +-0.004 | The verifier learns real success well. Note: decision-level AUROC also reflects which tasks tend to succeed; only the selection evals measure ranking among candidates at the same state. |
| Video-only verifier (seed 0) | same, labels from Robometer only | `runs/verifiers/video_criticality_train_s0` | 0.81 | Close to the progress verifiers, as expected from the 3.3% label difference. |
| Data-size verifiers (seed 0) | same, trained on the nested 500 / 1,000-episode subsets | `runs/verifiers/outcome_criticality_train_{500,1000}_s0` | 0.887 / 0.901 (full 1,800: 0.906) | Diminishing returns from more data. |
| Design B critics: {sparse, dense, dense_outcome} returns x 3 seeds | `scripts/train_critic.py` (return regression, MSE, same MLP size) | `/scratch1/ruchirbh/vla-selection/runs/` | sparse ~0.91, dense_outcome ~0.90, dense (progress only) ~0.70 | Same pattern as Design A: targets built on real outcomes work, progress alone does worse. |

## 4. Selection evaluations (all 500/500 episodes)

Full table with CIs and per-task results: `results/results_table.md` (made by `scripts/results_report.py`).

### Baselines

| Run | Success | vs policy (paired) |
|---|---|---|
| `baseline_h10`: policy alone (rerun of the milestone baseline) | **33.6%** [30.0, 37.2] | reference |
| `sel_random_K16_s0_h10`: random-of-16 | 34.6% | +1.0 [-3.4, +5.4], p = 0.73 |
| `sel_medoid_K16_s0_h10`: medoid-of-16 (training-free) | **38.0%** | +4.4 [+0.0, +8.8], fixes 76 / breaks 54, p = 0.065 |

What it told us: random-of-16 matches the policy, so the harness is fair. Medoid gains ~4 points without
training, which sets the bar a learned verifier should clear.

### Design A verifiers by training seed (`sel_ver_<name>_K16_s0_h10`)

| Variant | Seed 0 | Seed 1 | Seed 2 | Mean | vs policy (paired, per seed) |
|---|---|---|---|---|---|
| Outcome + uniform | 43.6 | 40.2 | 41.8 | **41.9** | +10.0 (p < 0.001), +6.6 (p = 0.010), +8.2 (p < 0.001) |
| Outcome + criticality (DiVeR) | 41.2 | 37.2 | 41.4 | **39.9** | +7.6 (p = 0.004), +3.6 (p = 0.18), +7.8 (p = 0.001) |
| Progress + uniform | 38.2 | 39.0 | 37.8 | 38.3 | +4.6 (p = 0.077), +5.4 (p = 0.044), +4.2 (p = 0.11) |
| Progress + criticality | 38.2 | 37.2 | 38.2 | 37.9 | +4.6 (p = 0.088), +3.6 (p = 0.17), +4.6 (p = 0.071) |
| Video-only (criticality) | 36.6 | | | | +3.0 (p = 0.26) |

Other paired comparisons:

| Comparison | Seed 0 | Seed 2 |
|---|---|---|
| Outcome + uniform vs medoid | +5.6 [+1.0, +10.2], p = 0.021 | +3.8 [-0.4, +8.2], p = 0.11 |
| DiVeR vs medoid | +3.2 [-1.4, +7.6], p = 0.19 | +3.4 [-1.0, +8.0], p = 0.17 |
| Progress (crit / uniform) vs medoid | | +0.2 / -0.2, p >= 0.75 |
| Outcome vs progress labels (criticality) | +3.0 [-1.8, +7.8], p = 0.26 | +3.2 [-1.4, +7.8] |
| Outcome vs progress labels (uniform) | | +4.0 [-0.6, +8.4] |
| Video-only vs DiVeR | -4.6 [-9.4, +0.2], p = 0.077 | |

What it told us:
- **Step 1 (DiVeR reproduction) works.** Verifiers trained on real outcomes beat the policy in all 6 runs
  (+3.6 to +10.0 points, significant in 5).
- **Uniform weighting beat criticality weighting in all 3 seeds** (by 2.4, 3.0 and 0.4 points), the opposite
  of the DiVeR paper. Consistent with criticality u barely tracking where progress happens.
- **Step 2 (Robometer progress labels) does not help.** Progress verifiers land at medoid's level in every
  seed, about 3-4 points below outcome labels. Video-only is lowest. The ranking follows how closely the
  labels reflect the real outcome: outcome > progress > video-only. Section 5 explains why.
- Per seed, the edge over medoid is about 3-6 points and only sometimes significant; pooled over the 3 seeds
  (section 5) the outcome + uniform verifier beats medoid significantly.

### Design B

| Run | Success | vs policy | vs medoid |
|---|---|---|---|
| `sel_crit_sparse_train_s0_K16_s0_h10` | 37.0% | +3.4 [-1.6, +8.4], p = 0.22 | -1.0, p >= 0.75 |

What it told us: the critic is about level with medoid and below the outcome verifier, so DiVeR-style
verifiers with outcome labels are the best method we tested.

### K sweep (DiVeR verifier seed 0 vs medoid)

| K | DiVeR verifier | Medoid | Runs |
|---|---|---|---|
| 4 | 41.0% (+7.4, p = 0.003) | 37.2% (+3.6, p = 0.16) | `sel_ver_outcome_criticality_train_s0_K4_s0_h10`, `sel_medoid_K4_s0_h10` |
| 8 | 39.8% (+6.2, p = 0.019) | 38.8% (+5.2, p = 0.034) | `..._K8_s0_h10` |
| 16 | 41.2% (+7.6, p = 0.004) | 38.0% (+4.4, p = 0.065) | `..._K16_s0_h10` |

What it told us: most of the gain is already there with 4 candidates; going to 8 or 16 doesn't clearly add more.

### Training-data size (DiVeR verifier, seed 0)

| Training episodes | Success | vs policy | vs full |
|---|---|---|---|
| 500 | 39.4% | +5.8, p = 0.023 | |
| 1,000 | 40.0% | +6.4, p = 0.016 | -1.2 [-5.6, +3.4], p = 0.67 |
| 1,800 (full) | 41.2% | +7.6, p = 0.004 | |

What it told us: more data helps a little, with diminishing returns; 500 episodes (still more than DiVeR's
300) already gives most of the gain.

## 5. Pooled analyses and extra figures

All CPU-only, seconds each, from the runs above. Outputs in `results/`.

### Seeds pooled (`scripts/pooled_results.py` -> `results/pooled_results.md`, `main_results.png`, `k_sweep.png`, `data_size.png`)

How: each eval episode's outcome is averaged over the 3 training seeds (0, 1/3, 2/3 or 1), then compared
episode by episode; 95% CI from a paired bootstrap over episodes resampled within task, two-sided bootstrap p.
The CI covers variation across eval episodes with the 3 seeds fixed; the seed-to-seed spread is about +-2 points.

| Variant | Seeds 0 / 1 / 2 | Mean +- std | 95% CI |
|---|---|---|---|
| Outcome + uniform | 43.6 / 40.2 / 41.8 | **41.9 +- 1.7** | [39.1, 44.6] |
| Outcome + criticality (DiVeR) | 41.2 / 37.2 / 41.4 | **39.9 +- 2.4** | [37.2, 42.6] |
| Progress + uniform | 38.2 / 39.0 / 37.8 | 38.3 +- 0.6 | [35.7, 41.0] |
| Progress + criticality | 38.2 / 37.2 / 38.2 | 37.9 +- 0.6 | [35.1, 40.5] |

| Comparison (pooled) | Difference (pts) | 95% CI | p | Per seed |
|---|---|---|---|---|
| Outcome + uniform vs policy alone | +8.3 | [+4.3, +12.2] | < 0.001 | +10.0, +6.6, +8.2 |
| **Outcome + uniform vs medoid-of-16** | **+3.9** | [+0.2, +7.5] | **0.042** | +5.6, +2.2, +3.8 |
| DiVeR vs policy alone | +6.3 | [+2.5, +10.3] | 0.0014 | +7.6, +3.6, +7.8 |
| DiVeR vs medoid-of-16 | +1.9 | [-1.6, +5.5] | 0.29 | +3.2, -0.8, +3.4 |
| Progress + uniform vs policy alone | +4.7 | [+0.5, +8.7] | 0.028 | +4.6, +5.4, +4.2 |
| Progress + uniform vs medoid-of-16 | +0.3 | [-3.3, +4.1] | 0.87 | +0.2, +1.0, -0.2 |
| Progress + criticality vs policy alone | +4.3 | [+0.1, +8.3] | 0.045 | +4.6, +3.6, +4.6 |
| Progress + criticality vs medoid-of-16 | -0.1 | [-4.1, +3.7] | 0.92 | +0.2, -0.8, +0.2 |
| **Outcome vs progress labels (uniform)** | **+3.5** | [+0.5, +6.5] | **0.023** | |
| Outcome vs progress labels (criticality) | +2.1 | [-0.9, +5.0] | 0.17 | |
| Uniform vs criticality weighting (outcome) | +1.9 | [-0.7, +4.6] | 0.17 | |
| Uniform vs criticality weighting (progress) | +0.5 | [-2.3, +3.2] | 0.75 | |

What it told us:
- **A verifier trained on real outcomes beats both the policy (+8.3) and the best training-free method,
  medoid (+3.9), significantly** once the 3 seeds are pooled.
- **Robometer progress labels are significantly worse than real outcome labels** (+3.5 for outcome, uniform
  weighting). Progress verifiers still beat the policy (+4.3 to +4.7) but only match medoid, which needs no
  training.
- **DiVeR's criticality weighting did not help here**: uniform was better in every seed (+1.9 pooled, not
  significant), the opposite of the paper.

### Why progress labels don't help (`scripts/progress_curves.py` -> `results/progress_curves.png`, `.json`)

How: every training rollout's Robometer progress put on a 0-1 time axis; successes (740) vs failures (1,260).

| Measure | Value |
|---|---|
| Failed episodes reaching progress >= 0.5 | **94%** |
| Failed episodes reaching >= 0.8 | **40%** |
| Median peak progress of a failure | 0.75, reached at **56%** of the episode |
| Final progress (median): successes / failures | 0.91 / 0.46 |

What it told us: almost every failure makes real progress, usually most of the way, peaks around the middle of
the episode and then falls apart. Progress labels therefore mark the first half of a typical failure as good,
and early on successes and failures look alike; what separates them happens later. Outcome labels mark the
whole failed episode as bad, which is what teaches the verifier to avoid paths that end in failure. Together with
Robometer calling 1 in 5 failures a success, this explains outcome > progress > video-only.

### Test-time cost (`scripts/cost_table.py` -> `results/cost_table.md`, `.json`)

How: every eval episode records its wall-clock time and the time spent inside the policy step (sampling all K
candidates and scoring them).

| Method | Success % | Wall time per episode (s) | Policy time per decision (ms) |
|---|---|---|---|
| Policy alone (1 sample) | 33.6 | 35.3 | 610 |
| Medoid-of-4 / DiVeR verifier K = 4 | 37.2 / 41.0 | 30.2 / 29.3 | 523 / 524 |
| Medoid-of-8 / DiVeR verifier K = 8 | 38.8 / 39.8 | 21.4 / 24.5 | 357 / 413 |
| Medoid-of-16 / DiVeR verifier K = 16 | 38.0 / 41.2 | 50.2 / 51.9 | 948 / 1009 |
| Outcome + uniform verifier, K = 16 | 43.6 | 45.4 | 877 |
| Random-of-16 | 34.6 | 51.3 | 941 |
| Design B critic, K = 16 | 37.0 | 25.0 | 407 |

What it told us: timing depends mostly on which GPU a run landed on and how busy it was (the K = 8 runs were the
fastest overall), so only same-K comparisons are meaningful. At the same K the learned verifier costs the same as
medoid, so scoring is effectively free. The cost of selection is drawing the K candidates: on our shared GPUs
K = 16 took ~0.9-1.0 s per decision vs ~0.6 s for the policy alone (~1.5x, ~50 s vs ~35 s per episode), while the
isolated sampler check on a dedicated A40 found ~0.58 s per decision at any K.

---

## 6. Not used

- Carl's Nov 22 collection chain (jobs 14469815-17): stopped after ~20 s on missing train states, produced no
  data (see `docs/TROUBLESHOOTING.md`).
- The milestone baseline (34.0%) as a comparison reference: all paired comparisons use the rerun `baseline_h10` (33.6%) so every method is compared in one folder.
- Ruchir's per-task comparison JSONs (`/scratch1/ruchirbh/vla-selection/runs/comparisons/`): covered by
  `results/` and the pooled-seed analysis (section 5).

## Contributions

- **Carl:** core codebase (sampler, rollouts, selection harness, scripts), the DiVeR verifier code and the
  `DIVER.md` / `VERIFIER_DECISIONS.md` specs, the CARC setup scripts, the h sweep, sampler check and headroom
  gate, and the policy / random / medoid-16 baselines.
- **Chinmay:** the milestone baseline, part of the training-rollout collection and Robometer labeling, the
  results report script (`scripts/results_report.py`), and the K = 8 evaluations.
- **Ruchir:** the CARC PATH fix, Design B (critic code, 9 trained critics and the critic evaluation), the
  seed-2 verifier evaluations, and the paired comparisons against medoid.
- **Saddy:** getting the week-2 data pipeline running on CARC (train states, collection, labeling) and the
  data consistency checks, the Robometer agreement analysis, building the dataset, training the verifiers, the
  seed-0 / seed-1, K = 4 and data-size evaluations, and these notes.
