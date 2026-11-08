"""Tests for compute_mediation_effects, compute_exposure_linearity and plot_exposure_curves."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from eigenradiomics import (
    compute_exposure_linearity,
    compute_mediation_effects,
    plot_exposure_curves,
)
from eigenradiomics.linearity import restricted_cubic_spline


def _trial(n: int = 300, seed: int = 1):
    """Feature 'a' moves through the mediator and directly; 'b' only directly; 'c' not at all."""
    rng = np.random.default_rng(seed)
    index = pd.Index([f"p{i}" for i in range(n)])
    exposure = pd.Series(rng.integers(0, 2, n), index=index).astype(float)
    age = pd.Series(rng.normal(60, 6, n), index=index)
    mediator = 1.2 * exposure + 0.02 * age + rng.normal(0, 0.7, n)
    baseline = pd.DataFrame(rng.normal(size=(n, 3)), index=index, columns=["a", "b", "c"])
    followup = 0.7 * baseline + rng.normal(0, 0.5, (n, 3))
    followup["a"] += 0.5 * mediator + 0.3 * exposure
    followup["b"] += 0.4 * exposure
    return followup, exposure, mediator, baseline, pd.DataFrame({"age": age})


def test_mediation_matches_three_direct_fits():
    followup, exposure, mediator, baseline, covariates = _trial()
    followup.iloc[5, 2] = np.nan  # a missing value: that feature uses 299 patients
    result = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=200,
    )
    assert result.tiers == ["Total effect", "Direct effect", "Indirect effect"]
    table = result.table.set_index(["model", "feature"])
    for feature in ["a", "c"]:
        keep = followup[feature].notna()
        design = sm.add_constant(
            np.column_stack([exposure[keep], covariates["age"][keep], baseline[feature][keep]])
        )
        total = sm.OLS(followup[feature][keep], design).fit().params.iloc[1]
        a = sm.OLS(mediator[keep], design).fit().params.iloc[1]
        full = (
            sm.OLS(followup[feature][keep], np.column_stack([design, mediator[keep]])).fit().params
        )
        assert table.loc[("Total effect", feature), "effect"] == pytest.approx(total)
        assert table.loc[("Direct effect", feature), "effect"] == pytest.approx(full.iloc[1])
        assert table.loc[("Indirect effect", feature), "effect"] == pytest.approx(
            a * full.iloc[-1]
        )
        assert table.loc[("Indirect effect", feature), "exposure_to_mediator"] == pytest.approx(a)
    assert table.loc[("Total effect", "c"), "n"] == 299
    indirect = table.loc["Indirect effect"]
    assert indirect.loc["a", "p_fdr"] < 0.05 and indirect.loc["b", "ci_low"] < 0
    assert indirect.loc["a", "proportion_mediated"] == pytest.approx(
        indirect.loc["a", "effect"] / table.loc[("Total effect", "a"), "effect"]
    )
    assert (result.table["status"] == "ok").all()
    # the same seed gives the same intervals
    again = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=200,
    )
    assert np.allclose(again.table["ci_low"], result.table["ci_low"])


def test_mediation_errors():
    followup, exposure, mediator, _, covariates = _trial(n=40)
    with pytest.raises(ValueError, match="n_boot"):
        compute_mediation_effects(followup, exposure, mediator, n_boot=1)
    with pytest.raises(ValueError, match="ci_level"):
        compute_mediation_effects(followup, exposure, mediator, ci_level=1.5)
    with pytest.raises(ValueError, match="covariate_data"):
        compute_mediation_effects(followup, exposure, mediator, adjust_for=["age"])
    with pytest.raises(KeyError, match="not found"):
        compute_mediation_effects(
            followup, exposure, mediator, adjust_for=["bmi"], covariate_data=covariates
        )
    with pytest.raises(ValueError, match="baseline lacks"):
        compute_mediation_effects(followup, exposure, mediator, baseline=followup[["a"]])


def test_restricted_cubic_spline_is_linear_beyond_the_outer_knots():
    knots = [0.0, 1.0, 2.0]
    x = np.array([-2.0, -1.0, 0.0, 3.0, 4.0, 5.0])
    term = restricted_cubic_spline(x, knots)[:, 0]
    assert term[:3] == pytest.approx([0, 0, 0])  # zero below the first knot
    assert np.diff(term[3:]) == pytest.approx(
        [np.diff(term[3:])[0]] * 2
    )  # a straight line above the last
    with pytest.raises(ValueError, match="at least 3 knots"):
        restricted_cubic_spline(x, [0.0, 1.0])


def test_linearity_finds_a_bend_and_draws_curves(tmp_path):
    rng = np.random.default_rng(1)
    n = 300
    exposure = pd.Series(rng.normal(1, 1, n))
    followup = pd.DataFrame(
        {
            "bent": 0.4 * (exposure - 1) ** 2 + rng.normal(0, 0.5, n),
            "straight": 0.4 * exposure + rng.normal(0, 0.5, n),
        }
    )
    baseline = pd.DataFrame(rng.normal(size=(n, 2)), columns=["bent", "straight"])
    result = compute_exposure_linearity(followup, exposure, baseline=baseline, reference=0.0)
    table = result.table.set_index("feature")
    assert table.loc["bent", "p_nonlinear"] < 1e-6 and table.loc["straight", "p_nonlinear"] > 0.05
    assert table.loc["straight", "slope"] == pytest.approx(0.4, abs=0.1)
    assert len(result.knots) == 3 and result.reference == 0.0
    curve = result.curves[result.curves["feature"] == "straight"]
    at_zero = np.interp(0.0, curve["exposure"], curve["spline"])
    assert abs(at_zero) < 0.02  # every curve is 0 at the reference
    assert (curve["spline_low"] <= curve["spline"]).all()

    fig = plot_exposure_curves(
        result, label_by={"bent": "Bent"}, ncols=3, x_label="LDL-C fall", path=tmp_path / "c.png"
    )
    assert (tmp_path / "c.png").exists()
    assert fig.axes[0].get_title().startswith("Bent") and not fig.axes[2].get_visible()
    with pytest.raises(ValueError, match="not in the result"):
        plot_exposure_curves(result, features=["zz"])
    with pytest.raises(ValueError, match="n_knots"):
        compute_exposure_linearity(followup, exposure, n_knots=7)
    with pytest.raises(ValueError, match="distinct values"):
        compute_exposure_linearity(followup, pd.Series(np.r_[np.zeros(240), np.ones(60)]))
