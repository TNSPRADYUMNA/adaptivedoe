# AdaptiveDOE

**Active learning and adaptive sampling for simulation optimization.** Start with a space-filling experimental design, fit a Gaussian Process, choose informative simulation inputs, and track the trade-off between finding an optimum and learning the whole response surface.

## Run locally

Python 3.11, Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m adoe.experiment
```

Windows PowerShell:

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
& .venv/Scripts/python.exe -m pytest -q
& .venv/Scripts/python.exe -m adoe.experiment
```

No Docker, credentials or external data download required. For heavily threaded BLAS libraries, set `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2` before running. Reproducibility covers seeds, configurations and saved observations; floating-point differences across platforms can alter sequential choices.

## Workflow

1. Generate 16 initial LHS points in a normalized design domain.
2. Fit a scaled ARD Matérn-5/2 Gaussian Process with a small numerical nugget and standardized targets.
3. Choose the next point using **Expected Improvement** for minimization (`xi=0.01`) or maximum posterior standard deviation for response-surface learning.
4. Evaluate the deterministic simulator and refit until the 32-call budget is spent. Already observed points are masked from acquisition.
5. Compare against LHS, scrambled Sobol and random additions, with identical initial observations and total evaluation counts.
6. Report best response, simple regret against known optima, independent-test RMSE, interval coverage and cumulative runtime at every iteration.

The core backend evaluates analytic EI over 2,048 Sobol candidates. It does not claim a globally optimized acquisition. The separately implemented **BoTorch/GPyTorch backend** uses continuous acquisition optimization with numerically robust LogExpectedImprovement, five restarts and 128 raw starts. It is a separate experiment, not a silent fallback or an equal-backend-performance claim.

## Benchmarks and measured results

Three repeated seeds (11, 22, 33): **Branin (2D)**, **Hartmann6 (6D)** and a **custom coupled anisotropic response (10D)** with known minimum zero. These are synthetic callable simulators, not real engineering measurements. The 10D function demonstrates mechanics at higher dimensionality; the small budget cannot establish general scalability. Real solver savings are not measured by these cheap functions.

Each benchmark uses 512 independent Sobol test points with seed 9001. Test labels are used only for reporting, never for acquisition or parameter selection. The surrogate is refit for every strategy at every budget step so global-learning metrics are comparable. Runtime includes monitoring and refitting, not just acquisition.

See the [measured report](results/REPORT.md), [iteration history](results/history.csv), [all evaluated points](results/samples.csv) and [manifest](results/manifest.json).

Measured Branin results after 32 evaluations, mean across three seeds:

| Strategy | Simple regret (lower is better) | Independent-test RMSE |
|---|---:|---:|
| Expected Improvement | 0.02062 | 4.61947 |
| Maximum uncertainty | 0.69009 | 0.62221 |
| LHS additions | 0.74608 | 1.98755 |
| Sobol additions | 1.29307 | 2.41122 |
| Random additions | 0.99374 | 1.97484 |

The separate, single-seed BoTorch LogEI run reached Branin response 0.420425 (simple regret 0.022537) at 32 evaluations. It is a functional backend demonstration, not a statistically controlled comparison with the repeated core experiment. SALib used 6,144 additional analytical evaluations for the 10D sensitivity study; the largest total-order index was for `x9` (approximately 0.239).

![Measured convergence and prediction error](results/convergence.png)

![Actual evaluated designs](results/sampling-designs.png)

Optimization and learning objectives can disagree: EI may find a good minimum while leaving large regions uncertain. Uncertainty sampling can improve global prediction while converging slowly to a minimum. The reports retain unfavorable outcomes too. Three seeds and short trajectories support exploratory comparisons, not broad superiority claims.

## Connect an external simulator: ask/tell

```bash
python -m adoe.campaign init campaign.json --dimension 2 --initial 4 --budget 8
python -m adoe.campaign ask campaign.json
# Output: an evaluation ID and normalized x coordinates.
# Run your simulator using those coordinates, then submit its scalar objective:
python -m adoe.campaign tell campaign.json --id 1 --value 12.5
python -m adoe.campaign ask campaign.json
```

Repeat `tell` then `ask` until the budget is exhausted. Lower objectives are better. Map normalized coordinates to physical engineering bounds in your solver adapter. The pending request is persisted: repeated `ask` calls return the same ID and point. Wrong IDs and non-finite measurements are rejected. A failed external simulation remains pending for retry. JSON updates use atomic replacement; this is a single-writer local campaign, not a concurrent job scheduler. Do not manually change state during a run.

## BoTorch and sensitivity analysis

Install the optional, separately pinned stack:

```bash
python -m pip install -r requirements-advanced.txt
python -m adoe.advanced botorch
python -m adoe.advanced sensitivity
```

BoTorch writes actual observations, convergence, dependency versions and its configuration to `results/botorch.json`. Its numerical observation variance is `1e-5` times the sample variance of observed targets, before outcome standardization. SALib runs a separate 512-base-sample Sobol sensitivity experiment on the custom 10D response, writing first/total-order indices and bootstrap confidence widths to `results/sensitivity.json`. Sensitivity calls are additional to the optimization budget and are reported explicitly. Optional packages are imported only by these explicit commands; missing packages raise an error, never substituted models. Advanced backend integration tests run with `python -m pytest -q advancedtests`.

## Structure and validation

| Path | Purpose |
|---|---|
| `adoe/core.py` | Objectives, DoE, GP and analytic EI |
| `adoe/experiment.py` | Paired repeated-budget comparisons and plots |
| `adoe/campaign.py` | Resumable external-simulator ask/tell interface |
| `adoe/advanced.py` | BoTorch LogEI and SALib sensitivity analysis |
| `tests/` | Known optima, EI quadrature, repeatability, masking and campaign tests |

Future engineering use needs physical constraints, solver failure policies, noise-aware likelihoods and a larger replicated budget. GP intervals depend on model assumptions and are not guaranteed calibrated. CPU double precision is used for BoTorch; no GPU result is claimed.

## References

- [SciPy Latin Hypercube and Sobol documentation](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html)
- [Branin benchmark, SFU](https://www.sfu.ca/~ssurjano/branin.html)
- [Hartmann6 benchmark, SFU](https://www.sfu.ca/~ssurjano/hart6.html)
- [BoTorch acquisition functions and LogEI](https://botorch.org/docs/acquisition)
- [SALib Sobol analysis](https://salib.readthedocs.io/en/latest/api/SALib.analyze.html#module-SALib.analyze.sobol)

License: MIT for this implementation; original benchmark sources are credited above.
