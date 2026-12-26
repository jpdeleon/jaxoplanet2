import shutil

import jax
import numpy as np
import pytest
from numpyro import handlers
from scipy.stats import norm, truncnorm, uniform

from jaxoplanet2.fitdir import load_fit_directory
from jaxoplanet2.io.priors import Normal, TruncNormal, Uniform
from jaxoplanet2.model.noise import gaussian_loglike, white_noise_sigma
from jaxoplanet2.model.numpyro_model import (
    build_model,
    initial_values,
    likelihood_site,
    log_prob_parts,
    mean_components,
)
from jaxoplanet2.model.photometry import flux_model
from jaxoplanet2.model.rv import rv_model
from jaxoplanet2.validate import validate
from tests.jaxoplanet2.native import native_golden
from tests.jaxoplanet2.synthetic import TRUTH, make_fit_dir

jax.config.update("jax_enable_x64", True)

GOLDEN = native_golden()  # golden cases converted to native parameters


def scipy_logpdf(prior, x):
    if isinstance(prior, Uniform):
        return uniform.logpdf(x, prior.lower, prior.upper - prior.lower)
    if isinstance(prior, Normal):
        return norm.logpdf(x, prior.mean, prior.sd)
    assert isinstance(prior, TruncNormal)
    a = (prior.lower - prior.mean) / prior.sd
    b = (prior.upper - prior.mean) / prior.sd
    return truncnorm.logpdf(x, a, b, prior.mean, prior.sd)


@pytest.fixture(scope="module")
def fit():
    return load_fit_directory(GOLDEN / "eccentric_rv_ellc")


def test_initial_values_are_the_free_params(fit):
    init = initial_values(fit)
    assert set(init) == {p.name for p in fit.params.free}
    assert init["b_radius_ratio"] == pytest.approx(0.1)


def test_log_prob_parts_match_independent_computation(fit):
    parts = log_prob_parts(fit, initial_values(fit))
    values = fit.params.values()

    expected_prior = sum(scipy_logpdf(p.prior, p.value) for p in fit.params.free)
    np.testing.assert_allclose(parts.log_prior, expected_prior, rtol=1e-10)

    expected_like = 0.0
    for inst, data in fit.data.items():
        model = flux_model if data.kind == "flux" else rv_model
        mu = model(values, fit.settings, inst, data.time)
        sigma = white_noise_sigma(values, fit.settings, data)
        expected_like += float(gaussian_loglike(data.y - mu, sigma))
    np.testing.assert_allclose(parts.log_likelihood, expected_like, rtol=1e-10)
    assert set(parts.per_instrument) == {"tess", "harps"}


def test_fixed_params_are_not_sampled(fit):
    tr = handlers.trace(handlers.seed(build_model(fit), 0)).get_trace()
    sampled = {
        k for k, v in tr.items() if v["type"] == "sample" and not v["is_observed"]
    }
    assert sampled == {p.name for p in fit.params.free}
    assert "b_f_c" not in tr


def test_log_density_is_differentiable(fit):
    from numpyro.infer.util import log_density

    model = build_model(fit)
    init = initial_values(fit)

    def f(params):
        return log_density(model, (), {}, params)[0]

    grads = jax.grad(f)(init)
    assert all(np.isfinite(float(g)) for g in grads.values())


def test_sample_offset_baseline_shifts_the_mean(tmp_path):
    shutil.copytree(GOLDEN / "circular_batman", tmp_path / "fit")
    settings = tmp_path / "fit" / "settings.csv"
    settings.write_text(
        settings.read_text().replace(
            "baseline_flux_tess,none", "baseline_flux_tess,sample_offset"
        )
    )
    with (tmp_path / "fit" / "params.csv").open("a") as f:
        f.write("baseline_offset_flux_tess,0.001,1,uniform -0.01 0.01,off,,\n")
    fit = load_fit_directory(tmp_path / "fit")
    data = fit.data["tess"]
    values = fit.params.values()
    mu, base, sigma = mean_components(values, fit.settings, data)
    np.testing.assert_allclose(base, 0.001)
    distribution, observed = likelihood_site(values, fit.settings, data)
    np.testing.assert_allclose(distribution.mean, np.asarray(mu) + 0.001)
    np.testing.assert_array_equal(observed, data.y)
    assert "baseline_offset_flux_tess" in initial_values(fit)


def test_gp_baseline_observes_the_residual(tmp_path):
    fit = load_fit_directory(GOLDEN / "gp_baselines")
    data = fit.data["ngts"]
    values = fit.params.values()
    distribution, observed = likelihood_site(values, fit.settings, data)
    mu = np.asarray(mean_components(values, fit.settings, data)[0])
    np.testing.assert_allclose(observed, data.y - mu)
    assert distribution.event_shape == (len(data),)


@pytest.mark.parametrize("cycles", [300, -300])
@pytest.mark.parametrize(
    "period_prior", ["normal 3.2 0.0001", "trunc_normal 3.19 3.21 3.2 0.0001"]
)
def test_shifted_uniform_epoch_preserves_the_joint_prior(tmp_path, cycles, period_prior):
    path = make_fit_dir(tmp_path / "fit", shift_epoch=True)
    epoch = TRUTH["b_time_transit"] - cycles * TRUTH["b_period"]
    rows = {
        "b_time_transit": f"{epoch!r},1,uniform {epoch - 0.01!r} {epoch + 0.01!r}",
        "b_period": f"3.2,1,{period_prior}",
    }
    params = path / "params.csv"
    params.write_text(
        "\n".join(
            f"{name},{rows[name]}" if (name := row.split(",")[0]) in rows else row
            for row in params.read_text().splitlines()
        )
        + "\n"
    )
    shifted = load_fit_directory(path)
    settings = path / "settings.csv"
    settings.write_text(
        settings.read_text().replace("shift_epoch,True", "shift_epoch,False")
    )
    unshifted = load_fit_directory(path)

    # A two-sigma change in period would have moved this epoch outside the old window.
    period = 3.2002
    shifted_point = {**initial_values(shifted), "b_period": period}
    unshifted_point = {**initial_values(unshifted), "b_period": period}
    shift = shifted.epoch_shifts["b"]
    assert abs(shift) >= 299
    centered = shifted.data_centered_values(shifted_point)
    assert centered["b_time_transit"] == pytest.approx(
        epoch + shift * period, rel=0, abs=1e-9
    )

    actual = log_prob_parts(shifted, shifted_point)
    expected = log_prob_parts(unshifted, unshifted_point)
    assert np.isfinite(actual.log_prior)
    assert actual.log_prior == pytest.approx(expected.log_prior)
    # Phase arithmetic at BJD-sized epochs differs slightly after shifting.
    assert actual.log_likelihood == pytest.approx(expected.log_likelihood, rel=2e-8)

    # The same map handles batches of posterior samples saved by both samplers.
    draws = shifted.data_centered_values(
        {name: np.array([[value, value]]) for name, value in shifted_point.items()}
    )
    np.testing.assert_allclose(
        draws["b_time_transit"] - shift * draws["b_period"], epoch, atol=1e-9, rtol=0
    )


def test_same_band_light_curves_share_one_pair_of_sample_sites(tmp_path):
    path = make_fit_dir(tmp_path / "fit")
    shutil.copyfile(path / "tess.csv", path / "tess_short.csv")
    settings = path / "settings.csv"
    settings.write_text(
        settings.read_text().replace(
            "inst_phot,tess\n",
            "inst_phot,tess tess_short\nhost_ld_band_tess,TESS\n"
            "host_ld_band_tess_short,TESS\n",
        )
    )
    params = path / "params.csv"
    params.write_text(
        params.read_text()
        .replace("host_ldc_q1_tess", "host_ldc_q1_TESS")
        .replace("host_ldc_q2_tess", "host_ldc_q2_TESS")
        + "ln_err_flux_tess_short,-7,1,uniform -15 0\n"
    )

    report = validate(path)
    assert report.ok, report.errors
    fit = load_fit_directory(path)
    initial = initial_values(fit)
    trace = handlers.trace(
        handlers.substitute(build_model(fit), data=initial)
    ).get_trace()
    ld_sites = {name for name in trace if name.startswith("host_ldc_")}
    assert ld_sites == {"host_ldc_q1_TESS", "host_ldc_q2_TESS"}

    base = log_prob_parts(fit, initial).per_instrument
    changed_ld = log_prob_parts(fit, {**initial, "host_ldc_q1_TESS": 0.6}).per_instrument
    for inst in ("tess", "tess_short"):
        assert not np.isclose(base[inst], changed_ld[inst])

    changed_noise = log_prob_parts(
        fit, {**initial, "ln_err_flux_tess_short": -6}
    ).per_instrument
    assert changed_noise["tess"] == base["tess"]
    assert not np.isclose(changed_noise["tess_short"], base["tess_short"])


def test_shared_band_rejects_leftover_instrument_limb_darkening_rows(tmp_path):
    path = make_fit_dir(tmp_path / "fit")
    settings = path / "settings.csv"
    settings.write_text(settings.read_text() + "host_ld_band_tess,TESS\n")

    report = validate(path)

    assert not report.ok
    errors = "\n".join(report.errors)
    assert "missing 'host_ldc_q1_TESS'" in errors
    assert "'host_ldc_q1_tess' is not supported" in errors
