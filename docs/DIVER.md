# DiVeR reimplementation spec (Design A, step 1)

Source: Park et al., "DiVeR: Decision-Critical Verifier Learning for VLA Test-Time Scaling",
arXiv 2610.04933v2 (read from the arXiv HTML, 2026-11-22). Section and appendix numbers refer to that version.
No code is released (the only link is a Microsoft Research project page with videos). We emailed the
authors about the unstated details and have no reply yet.

Legend: **paper** = stated in the paper; **ours** = our choice where the paper is silent; **match** = our
existing pipeline already does this.

## Verifier input
| Item | Value | Source |
|---|---|---|
| Representation | action-expert hidden states, **final layer**, **final denoising step**, **mean over action tokens** | paper, App. B.1 (match: `vlasel/sampling.py` reps, 480-d for SmolVLA) |
| Pooling ablation (RoboCasa, pi0.5) | average 54.7 > first token 53.6 > last token 51.5; last layer 54.7 > first 52.9 > middle 44.1 | paper, App. C.5 Table 14 |
| Image / language / state features | not used; adding image features "provides no further benefit" | paper, Sec. 5.3 Table 5 |
| Input normalization | not stated; **ours:** standardize with training-set mean/std | ours |
| Same z for u and for the verifier | yes | paper, App. B.1 |

## Architecture
| Item | Value | Source |
|---|---|---|
| Model | two-layer MLP, hidden 64, dropout 0.3, sigmoid output; score = logit | paper, App. B.1, Eq. 6 |
| Size | ~66K parameters | paper, Sec. 5.3 |
| Activation, dropout placement | not stated; **ours:** z -> Linear(d,64) -> ReLU -> Dropout(0.3) -> Linear(64,64) -> ReLU -> Dropout(0.3) -> Linear(64,1) | ours |
| Sharing | one verifier shared across all tasks of a benchmark | paper, Sec. 5.1 |

## Objective
| Item | Value | Source |
|---|---|---|
| Loss | weighted BCE, `L = -E[w_t (y log f + (1-y) log(1-f))]` | paper, Eq. 11 |
| Label | trajectory outcome propagated to every decision point (`y_outcome`) | paper, Eq. 10 (match: `derive_targets.py`) |
| Criticality | `u_t = (1/d) tr Cov_k[z_t^(k)]` over K = 32 candidates at the state | paper, Eq. 8, App. B.1 (match: `vlasel/sampling.py::criticality`, population variance) |
| Standardization | z-score of u within each trajectory | paper, Eq. 9 (match) |
| Weight | `w_t = clip(exp(beta * u_tilde), 1/c, c)`, beta = 0.5, c = 2.5 | paper, Eq. 9 + App. B.1 (match: `config.yaml targets`) |
| Zero-variance trajectory | not stated; **ours:** w = 1 (guard already in `derive_targets.py`) | ours |
| Uniform baseline | w = 1 (= beta 0); reported as "Uniform" | paper, Table 4 |

## Training data
| Item | Value | Source |
|---|---|---|
| Stored per decision point | only the **executed** chunk's z, plus y and w; the K candidates are used only for u | paper, Sec. 4.3, Alg. 1 (match: `exec_rep` in decisions npz) |
| Which candidate is executed during collection | not stated; **ours:** the first (= the policy's own sample) | ours |
| Rollouts | 30 per task for training (300 on LIBERO), 20 held out | paper, Sec. 5.1 |
| Ours | 200 per task (2,000) from generated non-eval initial states; data-size sweep uses nested 500 / 1,000 subsets | ours (deviation: more data) |
| Class balance | no balancing at collection; **class-balanced minibatches** in training | paper, App. B.1, B.3 |
| LIBERO counts | pi0: 249 success / 51 failure; pi0.5: 281 / 19 | paper, Table 8 |

## Optimization
| Item | Value | Source |
|---|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4, batch 512, 30 epochs, class-balanced sampling | paper, App. B.1 |
| Tuning | grid on RoboCasa with pi0.5, then fixed for everything (Table 7) | paper, App. B.2 |
| Validation / early stopping / checkpoint | not stated; **ours:** train the fixed 30 epochs (as the paper), report val AUROC/BCE on our 10% episode split, no checkpoint selection on eval states | ours |
| Seeds | results averaged over 3 seeds | paper, Sec. 5.1 (ours: 3 training seeds per variant) |

## Inference
| Item | Value | Source |
|---|---|---|
| Rule | sample N chunks (independent noise, VLM prefix KV-cached), execute the argmax of the verifier logit | paper, Eq. 2, Sec. 5.1 (match: `sample_candidates` + scorer argmax) |
| N | LIBERO table N in {4, 8, 16, 32}; **default N = 16** | paper, Table 1, App. C.3 |
| Action horizon / steps executed before replanning | not stated; **ours:** h = 10 (confirmed by our h sweep) | ours |
| Sampling temperature / noise scale | not stated; **ours:** SmolVLA default | ours |

## Reported results we compare against (context only)
- LIBERO-Long, Table 1: pi0 83.5 (N=1) -> 84.0 / 86.3 / 87.5 / 89.3 at N = 4 / 8 / 16 / 32;
  pi0.5 93.5 -> 94.8 / 96.0 / 97.0 / 97.5. TACO beats DiVeR at pi0 N=4 (84.2 vs 84.0); DiVeR leads the other 7 cells.
- Uniform vs criticality weighting (Table 4, RoboCasa N=16): uniform +2.7 / +7.5 over base, criticality
  adds +3.2 / +4.1 more (pi0 / pi0.5).
- **Robometer as a zero-shot verifier** (Table 6, RoboCasa pi0.5): 50.1 vs DiVeR 54.7, and 0.743 s vs 0.001 s
  per call. Note: we use Robometer offline for *labels*, never as the test-time scorer.
- Criticality K (Table 13): K = 4 / 16 / 32 / 64 -> 52.8 / 53.9 / 54.7 / 55.0.
- u vs rollout-based oracle criticality: Spearman 0.493 (App. C.1).

## What this means for our runs
- Our sampler, representation, u, weights, and executed-chunk logging already match the paper.
- Evaluate at N in {4, 8, 16, 32}. On an A40, sampling costs ~0.58 s per decision for K = 1, 8 and 32
  alike (`runs/carc/verify_sampling.json`), so N = 32 costs no more than N = 8.
- Variants for Design A: {outcome, progress-peak} labels x {uniform, criticality} weights (+ video-only),
  3 training seeds each.
