# Results

Source: `/scratch1/khakimov/vla-selection/runs`. Bootstrap: 10000 resamples within task, 95% CI. Reference run for paired comparisons: `baseline_h10`.

## Success by run

| run | n | success % | interval | spread |
|---|---|---|---|---|
| Policy alone | 500 | 33.6 | [30.0, 37.2] | 95% CI |
| Random-of-K (K=16) | 500 | 34.6 | [31.0, 38.2] | 95% CI |
| Medoid-of-K (K=4) | 500 | 37.2 | [33.4, 41.0] | 95% CI |
| Medoid-of-K (K=8) | 500 | 38.8 | [35.2, 42.4] | 95% CI |
| Medoid-of-K (K=16) | 500 | 38.0 | [34.2, 41.8] | 95% CI |
| crit_sparse_train_s0 (K=16) | 500 | 37.0 | [33.0, 41.0] | 95% CI |
| ver_outcome_criticality_train_1000_s0 (K=16) | 500 | 40.0 | [36.2, 43.8] | 95% CI |
| ver_outcome_criticality_train_500_s0 (K=16) | 500 | 39.4 | [35.6, 43.2] | 95% CI |
| ver_outcome_criticality_train_s0 (K=4) | 500 | 41.0 | [37.2, 44.6] | 95% CI |
| ver_outcome_criticality_train_s0 (K=8) | 500 | 39.8 | [35.8, 43.6] | 95% CI |
| ver_outcome_criticality_train_s0 (K=16) | 500 | 41.2 | [37.4, 45.0] | 95% CI |
| ver_outcome_criticality_train_s1 (K=16) | 500 | 37.2 | [33.4, 41.0] | 95% CI |
| ver_outcome_criticality_train_s2 (K=16) | 500 | 41.4 | [37.6, 45.2] | 95% CI |
| ver_outcome_uniform_train_s0 (K=16) | 500 | 43.6 | [39.8, 47.4] | 95% CI |
| ver_outcome_uniform_train_s1 (K=16) | 500 | 40.2 | [36.4, 44.0] | 95% CI |
| ver_outcome_uniform_train_s2 (K=16) | 500 | 41.8 | [38.0, 45.6] | 95% CI |
| ver_progress_criticality_train_s0 (K=16) | 500 | 38.2 | [34.4, 42.0] | 95% CI |
| ver_progress_criticality_train_s1 (K=16) | 500 | 37.2 | [33.6, 41.0] | 95% CI |
| ver_progress_criticality_train_s2 (K=16) | 500 | 38.2 | [34.6, 42.0] | 95% CI |
| ver_progress_uniform_train_s0 (K=16) | 500 | 38.2 | [34.6, 42.0] | 95% CI |
| ver_progress_uniform_train_s1 (K=16) | 500 | 39.0 | [35.2, 42.8] | 95% CI |
| ver_progress_uniform_train_s2 (K=16) | 500 | 37.8 | [34.2, 41.6] | 95% CI |
| ver_video_criticality_train_s0 (K=16) | 500 | 36.6 | [32.8, 40.2] | 95% CI |

Runs with a smaller n were evaluated on a subset of the start states, so compare methods with the paired table below, which uses matched episodes only.

## Paired vs `baseline_h10` (same task and start state)

| run | pairs | ref % | run % | diff (pts) | 95% CI | fixes | breaks | McNemar p |
|---|---|---|---|---|---|---|---|---|
| Random-of-K (K=16) (`sel_random_K16_s0_h10`) | 500 | 33.6 | 34.6 | +1.0 | [-3.4, +5.4] | 69 | 64 | 0.729 |
| Medoid-of-K (K=4) (`sel_medoid_K4_s0_h10`) | 500 | 33.6 | 37.2 | +3.6 | [-1.0, +8.2] | 81 | 63 | 0.156 |
| Medoid-of-K (K=8) (`sel_medoid_K8_s0_h10`) | 500 | 33.6 | 38.8 | +5.2 | [+0.6, +9.6] | 83 | 57 | 0.0342 |
| Medoid-of-K (K=16) (`sel_medoid_K16_s0_h10`) | 500 | 33.6 | 38.0 | +4.4 | [+0.0, +8.8] | 76 | 54 | 0.0651 |
| crit_sparse_train_s0 (K=16) (`sel_crit_sparse_train_s0_K16_s0_h10`) | 500 | 33.6 | 37.0 | +3.4 | [-1.6, +8.4] | 94 | 77 | 0.221 |
| ver_outcome_criticality_train_1000_s0 (K=16) (`sel_ver_outcome_criticality_train_1000_s0_K16_s0_h10`) | 500 | 33.6 | 40.0 | +6.4 | [+1.4, +11.4] | 99 | 67 | 0.0159 |
| ver_outcome_criticality_train_500_s0 (K=16) (`sel_ver_outcome_criticality_train_500_s0_K16_s0_h10`) | 500 | 33.6 | 39.4 | +5.8 | [+1.0, +10.4] | 91 | 62 | 0.0233 |
| ver_outcome_criticality_train_s0 (K=4) (`sel_ver_outcome_criticality_train_s0_K4_s0_h10`) | 500 | 33.6 | 41.0 | +7.4 | [+2.6, +12.0] | 94 | 57 | 0.00326 |
| ver_outcome_criticality_train_s0 (K=8) (`sel_ver_outcome_criticality_train_s0_K8_s0_h10`) | 500 | 33.6 | 39.8 | +6.2 | [+1.4, +11.2] | 98 | 67 | 0.0192 |
| ver_outcome_criticality_train_s0 (K=16) (`sel_ver_outcome_criticality_train_s0_K16_s0_h10`) | 500 | 33.6 | 41.2 | +7.6 | [+2.6, +12.4] | 100 | 62 | 0.00352 |
| ver_outcome_criticality_train_s1 (K=16) (`sel_ver_outcome_criticality_train_s1_K16_s0_h10`) | 500 | 33.6 | 37.2 | +3.6 | [-1.2, +8.6] | 88 | 70 | 0.176 |
| ver_outcome_criticality_train_s2 (K=16) (`sel_ver_outcome_criticality_train_s2_K16_s0_h10`) | 500 | 33.6 | 41.4 | +7.8 | [+3.4, +12.4] | 88 | 49 | 0.00109 |
| ver_outcome_uniform_train_s0 (K=16) (`sel_ver_outcome_uniform_train_s0_K16_s0_h10`) | 500 | 33.6 | 43.6 | +10.0 | [+5.2, +14.6] | 102 | 52 | 6.87e-05 |
| ver_outcome_uniform_train_s1 (K=16) (`sel_ver_outcome_uniform_train_s1_K16_s0_h10`) | 500 | 33.6 | 40.2 | +6.6 | [+1.6, +11.4] | 95 | 62 | 0.0104 |
| ver_outcome_uniform_train_s2 (K=16) (`sel_ver_outcome_uniform_train_s2_K16_s0_h10`) | 500 | 33.6 | 41.8 | +8.2 | [+3.6, +12.6] | 93 | 52 | 0.000833 |
| ver_progress_criticality_train_s0 (K=16) (`sel_ver_progress_criticality_train_s0_K16_s0_h10`) | 500 | 33.6 | 38.2 | +4.6 | [-0.4, +9.6] | 95 | 72 | 0.0884 |
| ver_progress_criticality_train_s1 (K=16) (`sel_ver_progress_criticality_train_s1_K16_s0_h10`) | 500 | 33.6 | 37.2 | +3.6 | [-1.2, +8.4] | 85 | 67 | 0.168 |
| ver_progress_criticality_train_s2 (K=16) (`sel_ver_progress_criticality_train_s2_K16_s0_h10`) | 500 | 33.6 | 38.2 | +4.6 | [-0.2, +9.4] | 86 | 63 | 0.0711 |
| ver_progress_uniform_train_s0 (K=16) (`sel_ver_progress_uniform_train_s0_K16_s0_h10`) | 500 | 33.6 | 38.2 | +4.6 | [-0.2, +9.4] | 89 | 66 | 0.0769 |
| ver_progress_uniform_train_s1 (K=16) (`sel_ver_progress_uniform_train_s1_K16_s0_h10`) | 500 | 33.6 | 39.0 | +5.4 | [+0.4, +10.6] | 97 | 70 | 0.0439 |
| ver_progress_uniform_train_s2 (K=16) (`sel_ver_progress_uniform_train_s2_K16_s0_h10`) | 500 | 33.6 | 37.8 | +4.2 | [-0.6, +9.0] | 88 | 67 | 0.108 |
| ver_video_criticality_train_s0 (K=16) (`sel_ver_video_criticality_train_s0_K16_s0_h10`) | 500 | 33.6 | 36.6 | +3.0 | [-1.8, +7.8] | 83 | 68 | 0.255 |

Pairs are matched on (task, start state), so the reference % is computed on the same episodes as the run.

## Success % per task

| run | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Policy alone | 10 | 12 | 64 | 58 | 0 | 64 | 38 | 20 | 32 | 38 |
| Random-of-K (K=16) | 8 | 32 | 60 | 78 | 0 | 52 | 40 | 8 | 36 | 32 |
| Medoid-of-K (K=4) | 10 | 26 | 62 | 72 | 0 | 58 | 38 | 18 | 42 | 46 |
| Medoid-of-K (K=8) | 8 | 26 | 76 | 64 | 0 | 68 | 42 | 14 | 38 | 52 |
| Medoid-of-K (K=16) | 6 | 38 | 70 | 68 | 2 | 70 | 38 | 16 | 32 | 40 |
| crit_sparse_train_s0 (K=16) | 16 | 52 | 40 | 54 | 4 | 64 | 32 | 44 | 20 | 44 |
| ver_outcome_criticality_train_1000_s0 (K=16) | 18 | 40 | 70 | 76 | 0 | 70 | 34 | 18 | 38 | 36 |
| ver_outcome_criticality_train_500_s0 (K=16) | 6 | 44 | 72 | 76 | 0 | 62 | 42 | 22 | 34 | 36 |
| ver_outcome_criticality_train_s0 (K=4) | 16 | 28 | 82 | 68 | 2 | 70 | 44 | 18 | 32 | 50 |
| ver_outcome_criticality_train_s0 (K=8) | 26 | 38 | 72 | 70 | 4 | 62 | 42 | 24 | 28 | 32 |
| ver_outcome_criticality_train_s0 (K=16) | 8 | 46 | 68 | 78 | 0 | 66 | 40 | 22 | 38 | 46 |
| ver_outcome_criticality_train_s1 (K=16) | 8 | 38 | 56 | 74 | 2 | 60 | 40 | 16 | 36 | 42 |
| ver_outcome_criticality_train_s2 (K=16) | 14 | 28 | 68 | 78 | 2 | 66 | 46 | 22 | 44 | 46 |
| ver_outcome_uniform_train_s0 (K=16) | 16 | 44 | 80 | 78 | 0 | 72 | 36 | 18 | 40 | 52 |
| ver_outcome_uniform_train_s1 (K=16) | 8 | 42 | 70 | 64 | 2 | 72 | 40 | 24 | 38 | 42 |
| ver_outcome_uniform_train_s2 (K=16) | 14 | 38 | 72 | 74 | 0 | 76 | 32 | 24 | 36 | 52 |
| ver_progress_criticality_train_s0 (K=16) | 4 | 28 | 62 | 78 | 0 | 64 | 38 | 32 | 28 | 48 |
| ver_progress_criticality_train_s1 (K=16) | 2 | 26 | 58 | 68 | 4 | 74 | 40 | 28 | 32 | 40 |
| ver_progress_criticality_train_s2 (K=16) | 4 | 28 | 60 | 76 | 2 | 70 | 42 | 32 | 22 | 46 |
| ver_progress_uniform_train_s0 (K=16) | 14 | 24 | 68 | 74 | 2 | 74 | 42 | 18 | 20 | 46 |
| ver_progress_uniform_train_s1 (K=16) | 10 | 38 | 66 | 76 | 2 | 70 | 38 | 22 | 34 | 34 |
| ver_progress_uniform_train_s2 (K=16) | 8 | 36 | 68 | 70 | 2 | 72 | 36 | 24 | 26 | 36 |
| ver_video_criticality_train_s0 (K=16) | 8 | 34 | 58 | 70 | 2 | 68 | 40 | 24 | 26 | 36 |
