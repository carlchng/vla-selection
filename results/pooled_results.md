# Seed-pooled results (K = 16, 500 eval episodes, 3 training seeds)

Paired comparisons average each eval episode over the 3 seeds; 95% CI from a paired bootstrap over episodes (resampled within task); p is two-sided. The CI covers episode variation with the 3 seeds fixed; the seed columns show the seed-to-seed spread.

## Success by method

| Method | Seed 0 | Seed 1 | Seed 2 | Mean +- std | 95% CI (pooled) |
|---|---|---|---|---|---|
| Outcome + uniform | 43.6 | 40.2 | 41.8 | **41.9 +- 1.7** | [39.1, 44.6] |
| Outcome + criticality (DiVeR) | 41.2 | 37.2 | 41.4 | **39.9 +- 2.4** | [37.2, 42.6] |
| Progress + uniform | 38.2 | 39.0 | 37.8 | **38.3 +- 0.6** | [35.7, 41.0] |
| Progress + criticality | 38.2 | 37.2 | 38.2 | **37.9 +- 0.6** | [35.1, 40.5] |
| Policy alone | | | | 33.6 (1 run) | [30.0, 37.2] |
| Random-of-16 | | | | 34.6 (1 run) | [31.0, 38.2] |
| Medoid-of-16 | | | | 38.0 (1 run) | [34.4, 41.6] |
| Video-only (Robometer) | | | | 36.6 (1 run) | [33.0, 40.4] |
| Design B critic | | | | 37.0 (1 run) | [33.2, 40.8] |

## Paired comparisons (seed-pooled)

| Comparison | Difference (pts) | 95% CI | p | Per seed |
|---|---|---|---|---|
| Outcome + uniform vs policy alone | +8.3 | [+4.3, +12.2] | < 0.001 | +10.0, +6.6, +8.2 |
| Outcome + uniform vs medoid-of-16 | +3.9 | [+0.2, +7.5] | 0.042 | +5.6, +2.2, +3.8 |
| Outcome + criticality (DiVeR) vs policy alone | +6.3 | [+2.5, +10.3] | 0.0014 | +7.6, +3.6, +7.8 |
| Outcome + criticality (DiVeR) vs medoid-of-16 | +1.9 | [-1.6, +5.5] | 0.293 | +3.2, -0.8, +3.4 |
| Progress + uniform vs policy alone | +4.7 | [+0.5, +8.7] | 0.0284 | +4.6, +5.4, +4.2 |
| Progress + uniform vs medoid-of-16 | +0.3 | [-3.3, +4.1] | 0.873 | +0.2, +1.0, -0.2 |
| Progress + criticality vs policy alone | +4.3 | [+0.1, +8.3] | 0.045 | +4.6, +3.6, +4.6 |
| Progress + criticality vs medoid-of-16 | -0.1 | [-4.1, +3.7] | 0.918 | +0.2, -0.8, +0.2 |
| Outcome vs progress labels (uniform) | +3.5 | [+0.5, +6.5] | 0.0234 |  |
| Outcome vs progress labels (criticality) | +2.1 | [-0.9, +5.0] | 0.166 |  |
| Uniform vs criticality weighting (outcome) | +1.9 | [-0.7, +4.6] | 0.165 |  |
| Uniform vs criticality weighting (progress) | +0.5 | [-2.3, +3.2] | 0.749 |  |
