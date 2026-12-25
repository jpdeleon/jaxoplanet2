import json

import numpy as np
import pytest
from typer.testing import CliRunner

from jaxoplanet2.cli import app
from jaxoplanet2.fitdir import load_fit_directory
from jaxoplanet2.infer.mcmc import META_KEY, SAMPLES_FILE, mcmc_fit
from jaxoplanet2.infer.mcmc_output import latex_row, mcmc_output, read_table
from jaxoplanet2.io.params import load_params
from tests.jaxoplanet2.infer.mcmc_test import TINY
from tests.jaxoplanet2.synthetic import TRUTH, make_fit_dir

runner = CliRunner()


@pytest.fixture(scope="module")
def sampled(tmp_path_factory):
    fit = make_fit_dir(tmp_path_factory.mktemp("out") / "fit", extra_settings=TINY)
    mcmc_fit(fit, quiet=True, progress_bar=False)
    return fit


def test_latex_row_formats_asymmetric_errors():
    x = np.concatenate(
        [np.full(16, 0.9), np.full(34, 1.0), np.full(34, 1.0), [1.2] * 16]
    )
    row = latex_row("$P$", x, "d")
    assert row.startswith("$P$ & $1.0")
    assert row.endswith("& d \\\\")


def test_writes_tables_and_figures(sampled):
    paths = mcmc_output(sampled, overwrite=True, file_extension="png")
    names = {p.name for p in paths}
    assert {"mcmc_table.csv", "mcmc_derived_table.csv", "mcmc_latex_table.txt",
            "mcmc_corner.png", "mcmc_fit_tess.png"} <= names  # fmt: skip
    table = read_table(sampled / "results" / "mcmc_table.csv")
    assert set(table) == {p.name for p in load_params(sampled).free}
    median, lower, upper = table["b_radius_ratio"]
    assert 0.05 < median < 0.15 and lower > 0 and upper > 0
    derived = (sampled / "results" / "mcmc_derived_table.csv").read_text()
    assert "b_T_tra_tot" in derived and "b_rsuma" in derived


def test_refuses_to_overwrite(sampled):
    mcmc_output(sampled, overwrite=True)
    with pytest.raises(FileExistsError, match="overwrite"):
        mcmc_output(sampled)


def test_cli_mcmc_output(sampled):
    result = runner.invoke(app, ["mcmc-output", str(sampled), "-o", "-e", ".png"])
    assert result.exit_code == 0, result.output
    assert "mcmc_corner.png" in result.output


def test_cli_without_samples(tmp_path):
    fit = make_fit_dir(tmp_path / "fit")
    result = runner.invoke(app, ["mcmc-output", str(fit)])
    assert result.exit_code == 1
    assert "mcmc-fit" in result.output


def fix_param(fit_dir, name, value=None):
    """Turn a params.csv row into a fixed one (added if it does not exist)."""
    path = fit_dir / "params.csv"
    rows = path.read_text().splitlines()
    kept = [ln for ln in rows if ln.split(",")[0] != name]
    value = TRUTH[name] if value is None else value
    path.write_text("\n".join([*kept, f"{name},{value!r},0,,,,"]) + "\n")


def write_samples(fit_dir, **meta):
    """Tight draws around params.csv, stored as mcmc_fit does: free params only."""
    fit = load_fit_directory(fit_dir)
    rng = np.random.default_rng(0)
    samples = {
        p.name: p.value + 1e-6 * rng.normal(size=(2, 200)) for p in fit.params.free
    }
    meta = {"fitkeys": list(samples), "epoch_shifts": dict(fit.epoch_shifts), **meta}
    fit.results.mkdir(exist_ok=True)
    np.savez(
        fit.results / SAMPLES_FILE, **samples, **{META_KEY: np.array(json.dumps(meta))}
    )


def derived_medians(fit_dir):
    mcmc_output(fit_dir, overwrite=True, file_extension="png")
    table = read_table(fit_dir / "results" / "mcmc_derived_table.csv")
    return {name: row[0] for name, row in table.items()}


@pytest.mark.parametrize(
    "name",
    ["b_radius_ratio", "b_duration", "b_impact_param", "b_period", "b_time_transit"],
)
def test_fixed_transit_parameters_enter_the_derived_table(tmp_path, name):
    fit = make_fit_dir(tmp_path / "fit")
    fix_param(fit, name)
    write_samples(fit)
    derived = derived_medians(fit)
    # the synthetic system has a/R* = 11 and cos i = 0.02
    assert derived["b_a/R_star"] == pytest.approx(11.0, abs=1e-3)
    assert derived["b_cosi"] == pytest.approx(0.02, abs=1e-4)


def test_fixed_eccentricity_enters_the_derived_table(tmp_path):
    fit = make_fit_dir(tmp_path / "fit")
    fix_param(fit, "b_f_c", 0.3)
    fix_param(fit, "b_f_s", 0.4)
    write_samples(fit)
    derived = derived_medians(fit)
    assert derived["b_e"] == pytest.approx(0.25)
    assert derived["b_w"] == pytest.approx(np.degrees(np.arctan2(0.4, 0.3)))


def test_latex_row_of_a_constant_has_no_errors():
    assert latex_row("$e$", np.full(100, 0.25), "") == "$e$ & $0.25$ &  \\\\"


def test_latex_row_of_an_undefined_quantity():
    # e.g. T23 of a grazing transit
    assert latex_row("$T$", np.full(100, np.nan), "h") == "$T$ & -- & h \\\\"


def test_samples_from_another_epoch_frame_are_rejected(tmp_path):
    fit = make_fit_dir(tmp_path / "fit")
    write_samples(fit, epoch_shifts={"b": 3})
    with pytest.raises(ValueError, match="shift_epoch"):
        mcmc_output(fit)


def test_samples_of_other_parameters_are_rejected(tmp_path):
    fit = make_fit_dir(tmp_path / "fit")
    write_samples(fit)
    fix_param(fit, "b_period")
    with pytest.raises(ValueError, match="b_period"):
        mcmc_output(fit)
