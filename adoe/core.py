"""Sampling, surrogate fitting and minimization acquisition functions."""

import warnings

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

DIMENSIONS = {"branin": 2, "hartmann6": 6, "engineering10": 10}
OPTIMA = {
    "branin": 0.397887357729738,
    "hartmann6": -3.322368011415515,
    "engineering10": 0.0,
}


def objective(name, x):
    x = np.asarray(x, float)
    if name not in DIMENSIONS or x.ndim != 2 or x.shape[1] != DIMENSIONS[name]:
        raise ValueError("Unknown objective or incorrect input shape")
    if not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
        raise ValueError("Inputs must be finite in [0, 1]")
    if name == "branin":
        a, b = -5 + 15 * x[:, 0], 15 * x[:, 1]
        return (
            (b - 5.1 * a * a / (4 * np.pi**2) + 5 * a / np.pi - 6) ** 2
            + 10 * (1 - 1 / (8 * np.pi)) * np.cos(a)
            + 10
        )
    if name == "engineering10":
        # Custom anisotropic coupled response; minimum exactly zero at .3.
        z = x - 0.3
        return (z * z * np.linspace(1, 10, 10)).sum(axis=1) + 2 * (
            (z[:, :-1] * z[:, 1:]) ** 2
        ).sum(axis=1)
    a = np.array(
        [
            [10, 3, 17, 3.5, 1.7, 8],
            [0.05, 10, 17, 0.1, 8, 14],
            [3, 3.5, 1.7, 10, 17, 8],
            [17, 8, 0.05, 10, 0.1, 14],
        ]
    )
    p = 1e-4 * np.array(
        [
            [1312, 1696, 5569, 124, 8283, 5886],
            [2329, 4135, 8307, 3736, 1004, 9991],
            [2348, 1451, 3522, 2883, 3047, 6650],
            [4047, 8828, 8732, 5743, 1091, 381],
        ]
    )
    return -(
        np.array([1, 1.2, 3, 3.2]) * np.exp(-(a * (x[:, None, :] - p) ** 2).sum(axis=2))
    ).sum(axis=1)


def design(method, n, dimension, seed):
    if n < 1 or dimension < 1:
        raise ValueError("Positive design size and dimension required")
    if method == "lhs":
        return qmc.LatinHypercube(dimension, seed=seed).random(n)
    if method == "sobol":
        return qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(
            int(np.ceil(np.log2(n)))
        )[:n]
    if method == "random":
        return np.random.default_rng(seed).random((n, dimension))
    raise ValueError("Unknown sampling method")


def fit_gp(x, y, seed):
    model = GaussianProcessRegressor(
        kernel=ConstantKernel(1, (0.01, 100))
        * Matern(np.ones(x.shape[1]), (0.02, 10), nu=2.5),
        normalize_y=True,
        alpha=1e-7,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(x, y)


def expected_improvement(mean, std, best, xi=0.01):
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    if (
        mean.shape != std.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std < 0).any()
    ):
        raise ValueError("Invalid predictive distribution")
    improvement = best - mean - xi
    safe = np.maximum(std, 1e-15)
    z = improvement / safe
    result = improvement * ndtr(z) + safe * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    return np.where(std > 1e-15, np.maximum(result, 0), np.maximum(improvement, 0))


def choose_candidate(model, candidates, observed, strategy, best):
    mean, std = model.predict(candidates, return_std=True)
    score = expected_improvement(mean, std, best) if strategy == "ei" else std
    if strategy not in {"ei", "uncertainty"}:
        raise ValueError("Unknown acquisition strategy")
    valid = (
        np.linalg.norm(candidates[:, None, :] - observed[None, :, :], axis=2).min(
            axis=1
        )
        > 1e-8
    )
    if not valid.any():
        raise ValueError("Candidate pool exhausted")
    score[~valid] = -np.inf
    return candidates[np.argmax(score)].copy()
