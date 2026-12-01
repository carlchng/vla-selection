# Test-time cost of selection

Per-decision policy time = sampling all K candidates + scoring them. Runs used different GPU types with 4 processes per GPU, so differences of a few tens of ms are noise.

| Method | Success % | Wall time per episode (s) | Policy time per decision (ms) | Decisions per episode |
|---|---|---|---|---|
| Policy alone (1 sample) | 33.6 | 35.3 | 610 | 43.5 |
| Random-of-16 | 34.6 | 51.3 | 941 | 43.3 |
| Medoid-of-4 | 37.2 | 30.2 | 523 | 42.7 |
| Medoid-of-8 | 38.8 | 21.4 | 357 | 42.3 |
| Medoid-of-16 | 38.0 | 50.2 | 948 | 42.1 |
| DiVeR verifier, K = 4 | 41.0 | 29.3 | 524 | 41.4 |
| DiVeR verifier, K = 8 | 39.8 | 24.5 | 413 | 42.2 |
| DiVeR verifier, K = 16 | 41.2 | 51.9 | 1009 | 41.4 |
| Outcome + uniform verifier, K = 16 | 43.6 | 45.4 | 877 | 41.0 |
| Design B critic, K = 16 | 37.0 | 25.0 | 407 | 43.1 |
