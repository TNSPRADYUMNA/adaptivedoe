import numpy as np
import pytest
from adoe.core import choose_candidate, design, expected_improvement, objective


def test_known_optima():
    assert objective("branin", [[(-np.pi + 5) / 15, 12.275 / 15]])[0] == pytest.approx(
        0.397887, abs=1e-5
    )
    assert objective("engineering10", np.full((1, 10), 0.3))[0] == 0
    assert objective(
        "hartmann6", [[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]]
    )[0] == pytest.approx(-3.322368, abs=1e-5)


@pytest.mark.parametrize("method", ["lhs", "sobol", "random"])
def test_reproducible_design(method):
    a = design(method, 16, 6, 11)
    assert np.array_equal(a, design(method, 16, 6, 11))
    assert ((a >= 0) & (a <= 1)).all()
    assert len(np.unique(a, axis=0)) == 16


def test_ei_matches_normal_integral():
    from scipy.integrate import quad
    from scipy.stats import norm

    actual = expected_improvement([0.2], [0.4], 0.5, xi=0)[0]
    integral = quad(lambda y: (0.5 - y) * norm.pdf(y, 0.2, 0.4), -np.inf, 0.5)[0]
    assert actual == pytest.approx(integral)
    assert expected_improvement([1], [0], 0.5)[0] == 0
    with pytest.raises(ValueError):
        expected_improvement([1], [-1], 0.5)


def test_acquisition_masks_observed_point():
    class Model:
        def predict(self, x, return_std):
            return np.zeros(len(x)), np.array([100.0, 1.0])

    assert (
        choose_candidate(
            Model(), np.array([[0.0], [1.0]]), np.array([[0.0]]), "uncertainty", 0
        )[0]
        == 1
    )


def test_experiment_budget_and_monotonicity(tmp_path):
    from adoe.experiment import run

    frame = run(tmp_path, [11], ["branin"], initial=4, budget=6, pool_size=16)
    for _, rows in frame.groupby("strategy"):
        assert rows.evaluations.tolist() == [4, 5, 6]
        assert (rows.best.diff().dropna() <= 0).all()
    import pandas as pd

    samples = pd.read_csv(tmp_path / "samples.csv")
    assert samples.groupby("strategy").size().eq(6).all()
    init = samples[samples.evaluation <= 4]
    assert init.groupby("strategy").y.apply(list).apply(tuple).nunique() == 1


def test_campaign_restart_and_budget(tmp_path):
    from adoe.campaign import ask, create, tell

    path = tmp_path / "campaign.json"
    create(path, 2, initial=4, budget=5)
    for i in range(1, 6):
        pending = ask(path)
        assert pending == ask(path)
        with pytest.raises(ValueError):
            tell(path, i + 1, 0)
        with pytest.raises(ValueError):
            tell(path, i, float("nan"))
        tell(path, i, sum(v * v for v in pending["x"]))
    with pytest.raises(ValueError, match="budget exhausted"):
        ask(path)
