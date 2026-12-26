import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from jaxoplanet2.infer import optimize as optimize_module
from jaxoplanet2.infer.optimize import optimize
from tests.jaxoplanet2.synthetic import make_fit_dir


@pytest.mark.parametrize("method", ["differential_evolution", "dual_annealing"])
@pytest.mark.parametrize("seed", [5, 2**32 - 1])
def test_global_restarts_are_independent(tmp_path, monkeypatch, method, seed):
    fit_dir = make_fit_dir(tmp_path / "fit", start={"b_radius_ratio": 0.08})
    calls = []

    def fake_search(fun, bounds, **kwargs):
        np.random.RandomState(kwargs["seed"])  # validate the seed as SciPy does
        calls.append(kwargs)
        return OptimizeResult(x=kwargs["x0"])

    monkeypatch.setattr(optimize_module.scipy_optimize, method, fake_search)
    optimize(
        fit_dir, method=method, n_restarts=3, seed=seed, quiet=True, update_params=False
    )
    assert calls[0]["seed"] == seed  # a single run is unchanged
    assert len({c["seed"] for c in calls}) == 3
    assert not np.allclose(calls[0]["x0"], calls[1]["x0"])
