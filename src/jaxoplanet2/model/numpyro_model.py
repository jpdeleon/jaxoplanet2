"""The full probabilistic model of a fit directory, as a numpyro model.

Free parameters are sampled from their params.csv priors, fixed ones enter as
constants. Every instrument contributes one observed site ``obs_<inst>`` whose
distribution is the white-noise Gaussian around model + baseline.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro import handlers

from jaxoplanet2.fitdir import FitDirectory
from jaxoplanet2.io.data import Dataset
from jaxoplanet2.io.priors import to_distribution
from jaxoplanet2.io.settings import Settings
from jaxoplanet2.model.baseline import deterministic_baseline, is_gp
from jaxoplanet2.model.external_priors import external_log_prior
from jaxoplanet2.model.gp import residual_process
from jaxoplanet2.model.noise import white_noise_sigma
from jaxoplanet2.model.photometry import flux_model
from jaxoplanet2.model.rv import rv_model

Values = Mapping[str, jax.Array | float]
OBS_PREFIX = "obs_"
EXTERNAL_PRIORS = "external_priors"


def signal(values: Values, settings: Settings, data: Dataset, ttv=None) -> jax.Array:
    """Astrophysical model at the data's time stamps (flux or RV)."""
    if data.kind == "flux":
        return flux_model(values, settings, data.inst, data.time, ttv)
    return rv_model(values, settings, data.inst, data.time)


def mean_components(
    values: Values, settings: Settings, data: Dataset, ttv=None
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(astrophysical signal, baseline, white-noise sigma) at the data.

    For a GP baseline, the baseline is the GP's conditional mean given the
    residuals, which is what allesfitter plots and subtracts.
    """
    mu = signal(values, settings, data, ttv)
    sigma = white_noise_sigma(values, settings, data)
    residual = data.y - mu
    if is_gp(settings.baseline[(data.kind, data.inst)]):
        gp = residual_process(values, settings, data, sigma)
        base = gp.condition(residual).gp.loc
    else:
        base = deterministic_baseline(values, settings, data, residual, sigma)
    return mu, base, sigma


def likelihood_site(
    values: Values, settings: Settings, data: Dataset, ttv=None
) -> tuple[dist.Distribution, jax.Array]:
    """(distribution, observed value) of one instrument's likelihood."""
    mu = signal(values, settings, data, ttv)
    sigma = white_noise_sigma(values, settings, data)
    residual = jnp.asarray(data.y) - mu
    if is_gp(settings.baseline[(data.kind, data.inst)]):
        gp = residual_process(values, settings, data, sigma)
        return gp.numpyro_dist(), residual
    base = deterministic_baseline(values, settings, data, residual, sigma)
    return dist.Normal(mu + base, sigma), jnp.asarray(data.y)


def sample_values(fit: FitDirectory) -> dict[str, jax.Array | float]:
    values: dict[str, jax.Array | float] = {p.name: p.value for p in fit.params.fixed}
    for p in fit.params.free:
        assert p.prior is not None
        values[p.name] = numpyro.sample(p.name, to_distribution(p.prior))
    return values


def build_model(fit: FitDirectory) -> Callable[[], None]:
    def model() -> None:
        values = fit.data_centered_values(sample_values(fit))
        for inst, data in fit.data.items():
            distribution, observed = likelihood_site(values, fit.settings, data, fit.ttv)
            numpyro.sample(OBS_PREFIX + inst, distribution, obs=observed)
        numpyro.factor(
            EXTERNAL_PRIORS,
            external_log_prior(values, fit.settings, fit.density_prior, fit.star),
        )

    return model


def initial_values(fit: FitDirectory) -> dict[str, float]:
    """Initial values in the model's sample-site coordinates."""
    return {p.name: p.value for p in fit.params.free}


@dataclass(frozen=True)
class LogProb:
    log_prior: float
    log_likelihood: float
    per_instrument: Mapping[str, float]

    @property
    def total(self) -> float:
        return self.log_prior + self.log_likelihood


def log_prob_parts(fit: FitDirectory, params: Mapping[str, float]) -> LogProb:
    """Decompose the log density at the model's sample-site values."""
    model = handlers.substitute(build_model(fit), data=dict(params))
    trace = handlers.trace(model).get_trace()
    prior, per_inst = 0.0, {}
    for name, site in trace.items():
        if site["type"] != "sample":
            continue
        lp = float(jnp.sum(site["fn"].log_prob(site["value"])))
        if name.startswith(OBS_PREFIX):
            per_inst[name.removeprefix(OBS_PREFIX)] = lp
        else:  # parameter priors and the external-prior factor
            prior += lp
    return LogProb(prior, sum(per_inst.values()), per_inst)
