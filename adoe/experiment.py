"""Paired, fixed-budget sequential simulation experiments."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import DIMENSIONS, OPTIMA, choose_candidate, design, fit_gp, objective


def run(
    output="results",
    seeds=(11, 22, 33),
    benchmarks=None,
    initial=16,
    budget=32,
    pool_size=2048,
):
    if not 4 <= initial < budget or pool_size < budget:
        raise ValueError("Require 4 <= initial < budget <= pool_size")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    records, samples = [], []
    started = time.perf_counter()
    for name in benchmarks or DIMENSIONS:
        dimension = DIMENSIONS[name]
        test = design("sobol", 512, dimension, 9001)
        test_y = objective(name, test)
        for seed in seeds:
            pool = design("sobol", pool_size, dimension, seed + 1000)
            init = design("lhs", initial, dimension, seed)
            for strategy in ("ei", "uncertainty", "lhs", "sobol", "random"):
                x = init.copy()
                y = objective(name, x)
                static = (
                    design(strategy, budget - initial, dimension, seed + 2000)
                    if strategy in {"lhs", "sobol", "random"}
                    else None
                )
                tick = time.perf_counter()
                for count in range(initial, budget + 1):
                    model = fit_gp(x, y, seed)
                    pred, std = model.predict(test, return_std=True)
                    records.append(
                        {
                            "benchmark": name,
                            "seed": seed,
                            "strategy": strategy,
                            "evaluations": count,
                            "best": float(y.min()),
                            "regret": max(0.0, float(y.min() - OPTIMA[name])),
                            "rmse": float(np.sqrt(np.mean((pred - test_y) ** 2))),
                            "coverage95": float(
                                np.mean(np.abs(pred - test_y) <= 1.96 * std)
                            ),
                            "cumulative_seconds": time.perf_counter() - tick,
                        }
                    )
                    if count == budget:
                        break
                    nxt = (
                        choose_candidate(model, pool, x, strategy, y.min())
                        if static is None
                        else static[count - initial]
                    )
                    x = np.vstack([x, nxt])
                    y = np.append(y, objective(name, nxt[None])[0])
                for i, (point, value) in enumerate(zip(x, y)):
                    samples.append(
                        dict(
                            benchmark=name,
                            seed=seed,
                            strategy=strategy,
                            evaluation=i + 1,
                            **{f"x{j}": v for j, v in enumerate(point)},
                            y=value,
                        )
                    )
                print(
                    f"{name} seed={seed} {strategy}: regret={records[-1]['regret']:.5g}",
                    flush=True,
                )
    frame = pd.DataFrame(records)
    frame.to_csv(out / "history.csv", index=False)
    pd.DataFrame(samples).to_csv(out / "samples.csv", index=False)
    final = frame[frame.evaluations == budget]
    summary = final.groupby(["benchmark", "strategy"])[
        ["regret", "rmse", "coverage95", "cumulative_seconds"]
    ].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    names = frame.benchmark.unique()
    fig, axes = plt.subplots(2, len(names), figsize=(6 * len(names), 8), squeeze=False)
    for column, name in enumerate(names):
        for strategy in frame.strategy.unique():
            rows = frame[(frame.benchmark == name) & (frame.strategy == strategy)]
            for ax, metric in zip(axes[:, column], ["regret", "rmse"]):
                g = rows.groupby("evaluations")[metric].agg(["mean", "std"])
                ax.plot(g.index, g["mean"], label=strategy)
                ax.fill_between(
                    g.index,
                    np.maximum(0, g["mean"] - g["std"]),
                    g["mean"] + g["std"],
                    alpha=0.12,
                )
                ax.set(xlabel="Simulation evaluations", ylabel=metric, title=name)
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "seeds": list(seeds),
                "initial": initial,
                "budget": budget,
                "pool_size": pool_size,
                "benchmarks": list(benchmarks or DIMENSIONS),
                "test_seed": 9001,
                "test_count": 512,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "seconds": time.perf_counter() - started,
                "samples_sha256": hashlib.sha256(
                    (out / "samples.csv").read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
    )
    report = [
        "# Measured adaptive sampling results",
        "",
        "Final mean ± between-seed standard deviation; all methods share the same LHS initial observations and total evaluation budget.",
        "",
        "| Benchmark | Strategy | Simple regret | Test RMSE |",
        "|---|---|---|---|",
    ]
    for (name, strategy), rows in final.groupby(["benchmark", "strategy"]):
        report.append(
            f"| {name} | {strategy} | {rows.regret.mean():.5f} ± {rows.regret.std():.5f} | {rows.rmse.mean():.5f} ± {rows.rmse.std():.5f} |"
        )
    report += [
        "",
        "Shading in the figure is ± one between-seed standard deviation, not a confidence interval. EI targets optimization while uncertainty sampling targets global learning; neither is guaranteed to win every metric. Simulation calls are deterministic and cheap: evaluation count is a surrogate budget, not measured expensive-solver savings. Independent held-out points are used only for reporting, never acquisition or hyperparameter tuning. The 10D objective is custom; Branin and Hartmann6 are established benchmarks.",
    ]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    from .figures import plot_details

    plot_details(out)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--benchmarks", nargs="+", choices=list(DIMENSIONS))
    parser.add_argument("--initial", type=int, default=16)
    parser.add_argument("--budget", type=int, default=32)
    args = parser.parse_args()
    run(args.output, args.seeds, args.benchmarks, args.initial, args.budget)


if __name__ == "__main__":
    main()
