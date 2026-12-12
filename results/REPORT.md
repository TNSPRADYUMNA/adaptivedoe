# Measured adaptive sampling results

Final mean ± between-seed standard deviation; all methods share the same LHS initial observations and total evaluation budget.

| Benchmark | Strategy | Simple regret | Test RMSE |
|---|---|---|---|
| branin | ei | 0.02062 ± 0.01338 | 4.61947 ± 1.72503 |
| branin | lhs | 0.74608 ± 0.19532 | 1.98755 ± 0.54068 |
| branin | random | 0.99374 ± 0.62330 | 1.97484 ± 1.05996 |
| branin | sobol | 1.29307 ± 1.47496 | 2.41122 ± 0.82429 |
| branin | uncertainty | 0.69009 ± 0.21633 | 0.62221 ± 0.14426 |
| engineering10 | ei | 1.33649 ± 0.14282 | 2.08260 ± 0.49783 |
| engineering10 | lhs | 2.23145 ± 0.74703 | 1.57219 ± 0.47224 |
| engineering10 | random | 2.31789 ± 0.88251 | 1.68958 ± 0.05796 |
| engineering10 | sobol | 1.80128 ± 0.35512 | 1.62268 ± 0.09516 |
| engineering10 | uncertainty | 2.31789 ± 0.88251 | 1.85659 ± 0.09485 |
| hartmann6 | ei | 1.16306 ± 0.48008 | 0.36248 ± 0.04973 |
| hartmann6 | lhs | 1.84421 ± 0.80987 | 0.37041 ± 0.03395 |
| hartmann6 | random | 1.84957 ± 0.78409 | 0.37008 ± 0.02094 |
| hartmann6 | sobol | 1.22360 ± 0.68233 | 0.37963 ± 0.02799 |
| hartmann6 | uncertainty | 1.64290 ± 0.56817 | 0.39361 ± 0.00996 |

Shading in the figure is ± one between-seed standard deviation, not a confidence interval. EI targets optimization while uncertainty sampling targets global learning; neither is guaranteed to win every metric. Simulation calls are deterministic and cheap: evaluation count is a surrogate budget, not measured expensive-solver savings. Independent held-out points are used only for reporting, never acquisition or hyperparameter tuning. The 10D objective is custom; Branin and Hartmann6 are established benchmarks.