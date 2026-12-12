# Validation record

- Executed on Python 3.11.14, Windows, with pinned core and advanced dependencies.
- Eight core tests passed: published-function optima, all three reproducible design generators, analytic EI checked against numerical quadrature, observed-point masking, equal budgets and monotone best values, shared initial data, and campaign restart/ID/budget/invalid-observation handling.
- Two advanced integration tests passed using real BoTorch/GPyTorch optimization and real SALib sensitivity computation.
- Complete core run: 3 functions × 3 seeds × 5 strategies = 45 campaigns, each with 16 identical initial observations and 16 additions. Reports contain 17 budget checkpoints per campaign (765 metric rows), and every campaign's 32 evaluations are committed.
- Full BoTorch run: 32 Branin evaluations, seed 11, continuous LogEI acquisition optimization, double precision CPU. The numerical nugget is explicitly scaled to observed target variance; no backend substitution is used.
- SALib sensitivity run: 512 base samples, 10 dimensions, no second-order indices, totaling 6,144 additional analytical evaluations.
- Inspected convergence and sampled-design figures. Static source checks pass; CI tests core and advanced backends separately on Linux.

The published data is synthetic analytical simulation output. Simple regret uses known benchmark optima. Held-out prediction errors and empirical interval coverage are recorded independently of acquisition. Three seeds and 32-call budgets are limited evidence: optimization gains, global accuracy and uncertainty calibration must be assessed separately. Local GP likelihood optimization does not guarantee a global optimum.

Exact sample fingerprints, seeds and core configuration are in `results/manifest.json`. BoTorch metadata and all its observations are in `results/botorch.json`.
