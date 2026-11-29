# Verifier (Design A): parameters to tune or decide

Code: `vlasel/verifier.py`, `scripts/train_verifier.py`, `scripts/eval_verifier.py`; values in `config.yaml`
(`verifier:`, `targets:`, `robometer:`, `sampling:`), tagged there as **[P]** paper value, **[D]** our decision
(paper silent), **[T]** tunable. Paper details and sources: `docs/DIVER.md`.

**Ground rule for anything tunable:** tune only on the **validation split** (10% of training episodes,
`splits.json`), using `val_auroc_outcome` / `val_auroc_label` / `val_loss` from `metrics.json`. Never on the
500 evaluation states, and never by looking at selection-eval success. Record every change in `NOTES.md`.

**Recommended policy:** run step 1 (the DiVeR reproduction) with the paper values unchanged. Only if its
validation AUROC is poor (say < 0.6 against episode outcome) run a small validation grid (lr, epochs, hidden),
then freeze those values for *all* variants so the label comparison stays controlled.

## 1. Fixed by the paper — keep unless the reproduction clearly fails
| Parameter | Value | Where |
|---|---|---|
| Verifier input | executed chunk's action-expert rep: final layer, final denoising step, mean over action tokens (480-d) | `verifier.input`, `vlasel/sampling.py` |
| Architecture | 2-layer MLP, hidden 64, dropout 0.3, sigmoid/logit output | `verifier.*` |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4, batch 512, 30 epochs | `verifier.*` |
| Class-balanced minibatches | yes | `verifier.class_balanced` |
| One verifier for all tasks | yes | (design) |
| Criticality u | mean per-dimension variance over K = 32 candidates | `sampling.k_train`, `sampling.py::criticality` |
| Weight | `clip(exp(beta * u_tilde), 1/c, c)`, beta 0.5, c 2.5, u standardized within each trajectory | `targets.diver_temp`, `targets.diver_clip` |
| Training seeds | 3 (results averaged) | `verifier.train_seeds` |

## 2. Paper is silent — our decision (state each in the report; revisit if the authors reply)
| Parameter | Our choice | Alternatives | Why it might matter |
|---|---|---|---|
| Activation | ReLU | GELU, tanh (`verifier.activation`) | small effect expected |
| Hidden layer widths | both 64 | 64 then smaller | small |
| Dropout placement | after every hidden activation | input dropout, last layer only | small |
| Input normalization | standardize with train mean/std | none | can matter: rep scales differ across dims |
| Loss reduction | batch mean of w·BCE | sum(w·BCE)/sum(w) (`verifier.loss_reduction: normalized`) | changes effective lr when weights shift |
| Checkpoint | last epoch | best val AUROC (`metrics.json` records `best_epoch_by_val_auroc`) | overfitting: we have ~7x the paper's data per epoch |
| Candidate executed during collection | first (= the policy's own sample) | random candidate | must match what the verifier sees at test time; first = unbiased policy sample |
| Steps executed before replanning | h = 10 (confirmed by our h sweep) | — | fixed for all methods |
| Sampler temperature / noise scale | SmolVLA default | — | fixed |
| Variance in u | population (ddof 0) | sample (ddof 1) | constant factor, cancels in standardization |
| Zero-variance trajectory | w = 1 | — | rare |
| Training device | CPU, float32 | — | determinism; ~100K rows trains in minutes |

## 3. Tunable (validation only)
| Parameter | Default | Paper grid | When to touch |
|---|---|---|---|
| `verifier.lr` | 1e-3 | {1e-2, 5e-3, 1e-3, 5e-4, 1e-4} | val loss diverging or flat |
| `verifier.epochs` | 30 | {10, 30, 50, 100} | val loss rising early (likely: our epochs are ~7x larger) |
| `verifier.hidden` | 64 | {64, 256, 512} | val AUROC well below train AUROC (underfit) |
| `verifier.dropout` | 0.3 | — | overfitting |
| `targets.diver_temp` (beta) | 0.5 | {0.1, 0.25, 0.5, 1, 2} | only as an ablation; changes the method |
| `targets.diver_clip` (c) | 2.5 | {1.5, 2, 2.5, 3, 5} | only as an ablation |
| `robometer.success_threshold` | 0.5 | — | y_video only. Keep 0.5: the Robometer check (AUROC 0.987, 0 FN / 4 FP at 0.5) ran on evaluation-state rollouts, so it must not be used to tune this. If changed, choose it on the training rollouts' validation split (true z is known there), before training |

## 4. Experiment-design decisions (team)
1. **Primary comparison (decide before seeing eval results).** Suggested: `progress` vs `outcome` labels under
   criticality weighting at **K = 16** (the paper's default), 3 training seeds each, paired on the same 500
   states and candidate noises. Everything else is secondary.
2. **Label variants:** outcome (DiVeR), progress-peak, video-only. The peak is the *earliest* argmax of raw
   Robometer progress; decide whether to smooth p first (no smoothing now).
3. **Weightings:** uniform and criticality for each label (the milestone's 2x2).
4. **K values:** {4, 8, 16, 32} (`sampling.k_eval`). On an A40 sampling costs the same for any K ≤ 32.
5. **Evaluation noise seeds:** 1 (seed 0, shared by every method) vs more. Training seeds already give 3 runs.
6. **Training-set size sweep:** nested 500 / 1,000 / all episodes (`--split train_500` etc.), week 4 if time.
7. **Fallback trigger to Design B:** step 1 does not beat the policy alone (34.0%) at K = 16. Decide whether
   "beat" means the paired CI excludes 0 or just a positive mean.
8. **Baselines every verifier is compared to:** plain policy (`baseline_h10`), random-of-K, medoid-of-K, same
   K and noise seed.

## 5. Compute budget (decide what to cut)
One 500-episode selection eval is about 1.4 A40-hours (≈ 40 s/episode, 4 processes per GPU; measured from
the h = 10 runs). Training is CPU-only and negligible.

| Block | Runs | ≈ A40-hours |
|---|---|---|
| Core 2x2 (outcome/progress x uniform/criticality) x 3 seeds at K = 16 | 12 | 17 |
| K sweep {4, 8, 32} for the 4 core variants, 1 seed | 12 | 17 |
| Random + medoid at K ∈ {4, 8, 16, 32} | 8 | 11 |
| Video-only label x 3 seeds at K = 16 | 3–6 | 4–8 |
| Data-size sweep (500, 1,000) x 2 labels x 3 seeds, criticality, K = 16 | 12 | 17 |
| **Total** | ~50 | **~70** |

Plus collection (≈ 2,000 × 60 s / 4 procs ≈ 8 A40-h) and Robometer labeling (to be measured by the
Robometer check). The brief's 60 GPU-hour figure is **a soft guideline, not a hard cap** (team, 2026-11-29),
so nothing has to be cut. Queue in priority order so the core result lands first: core 2x2 x 3 seeds at
K = 16 → video-only → K sweep (+ random/medoid at those K) → data-size sweep. If time or fairshare gets
tight, cut from the end of that list.
