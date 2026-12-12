"""File-based ask/tell loop for connecting a real external simulator."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .core import choose_candidate, design, fit_gp


def save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(state, indent=2, allow_nan=False))
    os.replace(temp, path)


def create(path, dimension, initial=16, budget=32, seed=11):
    if Path(path).exists():
        raise ValueError("Campaign already exists; choose a new path")
    if dimension < 1 or not 4 <= initial < budget:
        raise ValueError("Require positive dimension and 4 <= initial < budget")
    state = {
        "dimension": dimension,
        "initial": initial,
        "budget": budget,
        "seed": seed,
        "initial_points": design("lhs", initial, dimension, seed).tolist(),
        "observations": [],
        "pending": None,
    }
    save(path, state)
    return state


def ask(path, strategy="ei"):
    state = json.loads(Path(path).read_text())
    if state["pending"] is not None:
        return state[
            "pending"
        ]  # Idempotent: restart does not silently spend another evaluation.
    observations = state["observations"]
    if len(observations) >= state["budget"]:
        raise ValueError("Evaluation budget exhausted")
    if len(observations) < state["initial"]:
        point = state["initial_points"][len(observations)]
    else:
        x = np.array([row["x"] for row in observations])
        y = np.array([row["y"] for row in observations])
        model = fit_gp(x, y, state["seed"])
        pool = design("sobol", 4096, state["dimension"], state["seed"] + 1000)
        point = choose_candidate(model, pool, x, strategy, y.min()).tolist()
    state["pending"] = {"id": len(observations) + 1, "x": point}
    save(path, state)
    return state["pending"]


def tell(path, evaluation_id, value):
    state = json.loads(Path(path).read_text())
    if state["pending"] is None or state["pending"]["id"] != evaluation_id:
        raise ValueError("Observation does not match pending evaluation ID")
    if not np.isfinite(value):
        raise ValueError(
            "Observation must be finite; failed simulations remain pending"
        )
    state["observations"].append({**state["pending"], "y": float(value)})
    state["pending"] = None
    save(path, state)
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("path")
    init.add_argument("--dimension", type=int, required=True)
    init.add_argument("--initial", type=int, default=16)
    init.add_argument("--budget", type=int, default=32)
    init.add_argument("--seed", type=int, default=11)
    query = sub.add_parser("ask")
    query.add_argument("path")
    query.add_argument("--strategy", choices=["ei", "uncertainty"], default="ei")
    observe = sub.add_parser("tell")
    observe.add_argument("path")
    observe.add_argument("--id", dest="evaluation_id", type=int, required=True)
    observe.add_argument("--value", type=float, required=True)
    args = vars(p.parse_args())
    command = args.pop("command")
    print(
        json.dumps(
            {"init": create, "ask": ask, "tell": tell}[command](**args), indent=2
        )
    )
