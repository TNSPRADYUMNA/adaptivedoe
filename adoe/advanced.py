"""Explicit optional BoTorch and SALib experiments; never silent fallbacks."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

from .core import DIMENSIONS, OPTIMA, design, objective


def botorch_run(
    name="branin", seed=11, initial=16, budget=32, output="results/botorch.json"
):
    import torch
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood

    if not 4 <= initial < budget:
        raise ValueError("Require 4 <= initial < budget")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    started = time.perf_counter()
    x = torch.tensor(design("lhs", initial, DIMENSIONS[name], seed), dtype=torch.double)
    y = torch.tensor(objective(name, x.numpy()), dtype=torch.double).unsqueeze(-1)
    history = []
    for count in range(initial, budget + 1):
        history.append(
            {
                "evaluations": count,
                "best": float(y.min()),
                "regret": max(0.0, float(y.min()) - OPTIMA[name]),
            }
        )
        if count == budget:
            break
        model = SingleTaskGP(
            x,
            -y,
            # Relative numerical nugget remains safely above GPyTorch's floor
            # after Standardize transforms the observation variance.
            train_Yvar=torch.full_like(y, 1e-5) * y.var().clamp_min(1e-6),
            outcome_transform=Standardize(m=1),
        )
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        acquisition = LogExpectedImprovement(model, best_f=(-y).max())
        candidate, _ = optimize_acqf(
            acquisition,
            bounds=torch.stack(
                [torch.zeros(x.shape[1]), torch.ones(x.shape[1])]
            ).double(),
            q=1,
            num_restarts=5,
            raw_samples=128,
        )
        candidate = candidate.detach()
        if torch.cdist(candidate, x).min() < 1e-8:
            raise RuntimeError("Acquisition proposed a previously evaluated point")
        x = torch.cat([x, candidate])
        y = torch.cat(
            [
                y,
                torch.tensor(
                    objective(name, candidate.numpy()), dtype=torch.double
                ).unsqueeze(-1),
            ]
        )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "benchmark": name,
                "seed": seed,
                "backend": "botorch-logei",
                "initial": initial,
                "budget": budget,
                "numerical_noise": "1e-5 * sample variance of observed targets",
                "num_restarts": 5,
                "raw_samples": 128,
                "dtype": "float64",
                "device": "cpu",
                "torch": version("torch"),
                "botorch": version("botorch"),
                "gpytorch": version("gpytorch"),
                "seconds": time.perf_counter() - started,
                "history": history,
                "x": x.tolist(),
                "y": y.flatten().tolist(),
            },
            indent=2,
        )
    )
    return history


def sensitivity(name="engineering10", seed=11, output="results/sensitivity.json"):
    from SALib.analyze.sobol import analyze
    from SALib.sample.sobol import sample

    dim = DIMENSIONS[name]
    problem = {
        "num_vars": dim,
        "names": [f"x{i}" for i in range(dim)],
        "bounds": [[0.0, 1.0]] * dim,
    }
    x = sample(problem, 512, calc_second_order=False, seed=seed)
    result = analyze(problem, objective(name, x), calc_second_order=False, seed=seed)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "benchmark": name,
                "seed": seed,
                "evaluations": len(x),
                "first_order": result["S1"].tolist(),
                "total_order": result["ST"].tolist(),
                "first_order_confidence": result["S1_conf"].tolist(),
                "total_order_confidence": result["ST_conf"].tolist(),
            },
            indent=2,
        )
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["botorch", "sensitivity"])
    args = parser.parse_args()
    print(botorch_run()[-1] if args.mode == "botorch" else sensitivity()["ST"])
