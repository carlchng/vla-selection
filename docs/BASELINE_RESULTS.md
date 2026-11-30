# Baseline results (plain, random, medoid at K = 16)

Date: 2026-11-29

**Setup.** SmolVLA on LIBERO-Long, the 500 standard evaluation episodes (50 per task), h = 10, A40 GPUs.
At each decision the method sees K = 16 candidate action chunks and executes one. All three runs use the same
starting states and the same random candidates, so they are compared episode by episode (paired).

| Method | What it executes | Success |
|---|---|---|
| Plain policy | one policy sample (no selection) | **33.6%** |
| Random-of-16 | a random one of 16 samples | **34.6%** |
| Medoid-of-16 | the sample closest to the other 15 | **38.0%** |

**Compared with the plain policy:**

| Method | Difference | 95% CI | Episodes fixed / broken | p (McNemar) |
|---|---|---|---|---|
| Random-of-16 | +1.0 pts | −3.4 to +5.4 | 69 / 64 | 0.73 |
| Medoid-of-16 | +4.4 pts | 0.0 to +8.8 | 76 / 54 | 0.065 |

Medoid vs random: +3.4 pts (−1.2 to +7.8), p = 0.17.

**Per task (success %, 50 episodes each):**

| Task | Plain | Random-16 | Medoid-16 |
|---|---|---|---|
| 0 | 10 | 8 | 6 |
| 1 | 12 | 32 | 38 |
| 2 | 64 | 60 | 70 |
| 3 | 58 | 78 | 68 |
| 4 | 0 | 0 | 2 |
| 5 | 64 | 52 | 70 |
| 6 | 38 | 40 | 38 |
| 7 | 20 | 8 | 16 |
| 8 | 32 | 36 | 32 |
| 9 | 38 | 32 | 40 |

**What it means**
- The plain-policy number reproduces Chinmay's earlier run (34.0%); per task they match except task 8.
- Random-of-16 is the same as the policy, as expected: it still executes an ordinary policy sample.
- Medoid-of-16 gives a small, borderline gain (+4.4, CI touching 0), mostly from tasks 1 and 3.
- The best of 8 attempts succeeds 72% of the time (headroom run), so there is room for a better selector.
  A learned verifier has to beat medoid's 38.0%, not only the plain 33.6%.

**Where the data is**
- On CARC: `/scratch1/carlchen/vla-selection/runs/` → `baseline_h10/`, `sel_random_K16_s0_h10/`,
  `sel_medoid_K16_s0_h10/` (one JSON per episode in `episodes/`).
- Local copy (no videos): `runs/carc/runs/` in the repo (gitignored).
- Recompute any comparison: `python scripts/compare_runs.py baseline_h10 sel_medoid_K16_s0_h10`.

