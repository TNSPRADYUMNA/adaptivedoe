import json

import numpy as np
from adoe.advanced import botorch_run, sensitivity


def test_botorch_real_optimization(tmp_path):
    path = tmp_path / "botorch.json"
    history = botorch_run(initial=4, budget=5, output=path)
    assert [r["evaluations"] for r in history] == [4, 5]
    assert history[-1]["best"] <= history[0]["best"]
    artifact = json.loads(path.read_text())
    assert artifact["backend"] == "botorch-logei"
    assert len(artifact["x"]) == 5


def test_salib_real_sensitivity(tmp_path):
    result = sensitivity(output=tmp_path / "sensitivity.json")
    assert len(result["ST"]) == 10
    assert np.isfinite(result["ST"]).all()
    assert np.argmax(result["ST"]) == 9
