"""Plot saved experiment observations; no additional objective evaluations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_details(output="results"):
    out = Path(output)
    samples = pd.read_csv(out / "samples.csv")
    seed = int(samples.seed.iloc[0])
    rows = samples[(samples.benchmark == "branin") & (samples.seed == seed)]
    if rows.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for ax, strategy in zip(axes, ["ei", "uncertainty", "lhs"]):
        subset = rows[rows.strategy == strategy]
        dots = ax.scatter(
            subset.x0,
            subset.x1,
            c=subset.evaluation,
            vmin=1,
            vmax=int(samples.evaluation.max()),
            cmap="viridis",
            s=55,
        )
        best = subset.loc[subset.y.idxmin()]
        ax.scatter(
            [best.x0],
            [best.x1],
            marker="*",
            s=230,
            facecolors="none",
            edgecolors="red",
            label="Best observed",
        )
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Normalized x0",
            ylabel="Normalized x1",
            title=f"{strategy}; best={best.y:.3f}",
        )
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Branin evaluated designs, seed {seed}; color indicates evaluation order"
    )
    fig.tight_layout(rect=(0, 0, 0.92, 0.92))
    fig.colorbar(dots, ax=axes, label="Evaluation number", fraction=0.025, pad=0.03)
    fig.savefig(out / "sampling-designs.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_details()
