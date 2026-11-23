"""Tests for compute_exposure_effects, grouped_summary and plot_forest."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from eigenradiomics import compute_exposure_effects, plot_forest


def _trial(
    n: int = 120, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    """Baseline and follow-up values of three features; the exposure moves only 'a'."""
    rng = np.random.default_rng(seed)
    index = pd.Index([f"p{i}" for i in range(n)], name="patient")
    exposure = pd.Series(rng.integers(0, 2, n), index=index, name="treated")
    age = pd.Series(rng.normal(60, 6, n), index=index)
    baseline = pd.DataFrame(rng.normal(size=(n, 3)), index=index, columns=["a", "b", "c"])
    followup = 0.7 * baseline + rng.normal(scale=0.5, size=(n, 3))
    followup["a"] += 0.8 * exposure
    return baseline, followup, exposure, pd.DataFrame({"age": age})


def _ols(y: pd.Series, columns: list[pd.Series]) -> sm.regression.linear_model.RegressionResults:
    design = sm.add_constant(pd.concat(columns, axis=1).to_numpy(dtype=float))
    return sm.OLS(y.to_numpy(dtype=float), design).fit(cov_type="HC3", use_t=True)


def test_ancova_matches_a_direct_statsmodels_fit():
    baseline, followup, exposure, covariates = _trial()
    result = compute_exposure_effects(
        followup, exposure, baseline=baseline, adjust_for=["age"], covariate_data=covariates
    )
    assert result.tiers == ["Univariable", "Adjusted"]
    row = result.table.set_index(["model", "feature"]).loc[("Adjusted", "a")]
    direct = _ols(followup["a"], [exposure, baseline["a"], covariates["age"]])
    assert row["effect"] == pytest.approx(direct.params[1])
    assert row["se"] == pytest.approx(direct.bse[1])
    assert row["p_value"] == pytest.approx(direct.pvalues[1])
    assert row["covariates"] == "baseline value, age"
    assert row["model_family"] == "ols_hc3" and row["n"] == 120
    assert result.table.set_index(["model", "feature"]).loc[("Adjusted", "a"), "p_fdr"] < 0.05


def test_change_and_followup_models():
    baseline, followup, exposure, _ = _trial()
    change = compute_exposure_effects(followup, exposure, baseline=baseline, model="change")
    direct = _ols(followup["b"] - baseline["b"], [exposure])
    row = change.table.set_index("feature").loc["b"]
    assert row["effect"] == pytest.approx(direct.params[1])
    assert row["covariates"] == "baseline value"
    only = compute_exposure_effects(followup, exposure, model="followup")
    assert only.table.set_index("feature").loc["c", "covariates"] == ""
    assert only.table.set_index("feature").loc["c", "effect"] == pytest.approx(
        _ols(followup["c"], [exposure]).params[1]
    )


def test_clusters_use_a_random_intercept():
    baseline, followup, exposure, _ = _trial(n=150, seed=2)
    patient = pd.Series(np.repeat(np.arange(50), 3), index=followup.index)
    result = compute_exposure_effects(followup, exposure, baseline=baseline, groups=patient)
    row = result.table.set_index("feature").loc["a"]
    assert row["model_family"] == "mixedlm"
    assert row["ci_low"] < 0.8 < row["ci_high"]


def test_missing_values_and_a_constant_exposure():
    baseline, followup, exposure, _ = _trial()
    followup.iloc[:5, 0] = np.nan
    result = compute_exposure_effects(followup, exposure, baseline=baseline)
    assert result.table.set_index("feature").loc["a", "n"] == 115
    flat = compute_exposure_effects(followup, exposure * 0, baseline=baseline)
    assert set(flat.table["status"]) == {"constant_exposure"}


def test_input_checks():
    baseline, followup, exposure, covariates = _trial()
    with pytest.raises(ValueError, match="model must be"):
        compute_exposure_effects(followup, exposure, baseline=baseline, model="delta")
    with pytest.raises(ValueError, match="needs the baseline"):
        compute_exposure_effects(followup, exposure)
    with pytest.raises(ValueError, match="baseline lacks"):
        compute_exposure_effects(followup, exposure, baseline=baseline.drop(columns="c"))
    with pytest.raises(ValueError, match="covariate_data"):
        compute_exposure_effects(followup, exposure, baseline=baseline, adjust_for=["age"])
    with pytest.raises(KeyError, match="not found"):
        compute_exposure_effects(
            followup, exposure, baseline=baseline, adjust_for=["bmi"], covariate_data=covariates
        )
    with pytest.raises(ValueError, match="does not cover"):
        compute_exposure_effects(followup, exposure.iloc[:10], baseline=baseline)


def test_grouped_summary_and_forest_plot(tmp_path):
    baseline, followup, exposure, _ = _trial()
    catalog = pd.DataFrame(
        {
            "config": ["x", "y", "x"],
            "feature_key": ["a", "b", "c"],
            "feature_name": ["f", "f", "g"],
            "family": ["glcm", "glcm", "ivh"],
        }
    )
    followup.columns = baseline.columns = ["x__a", "y__b", "x__c"]
    result = compute_exposure_effects(followup, exposure, baseline=baseline, catalog=catalog)
    summary = result.grouped_summary("family").set_index("family")
    assert summary.loc["glcm", "n_features"] == 2 and summary.loc["glcm", "n_significant"] == 1
    assert (
        summary.loc["glcm", "n_positive"] == 1 and summary.loc["glcm", "share_significant"] == 0.5
    )
    assert (
        result.grouped_summary("feature_name").loc[0, "feature_name"] == "f"
    )  # sorted by significance
    with pytest.raises(ValueError, match="not in the result"):
        result.grouped_summary("module")
    fig = plot_forest(result, top=2, path=tmp_path / "forest.png", title="Effects")
    assert (tmp_path / "forest.png").exists() and len(fig.axes[0].get_yticklabels()) == 2
    fig = plot_forest(result, features=["x__c", "x__a"], label_by="feature_name")
    labels = [label.get_text() for label in fig.axes[0].get_yticklabels()]
    assert labels == ["g", "f"]  # in the given order: the first feature is the top row
    with pytest.raises(ValueError, match="unknown tier"):
        plot_forest(result, tier="Adjusted")
    with pytest.raises(ValueError, match="no usable fit"):
        plot_forest(result, features=["x__zz"])


def test_forest_with_several_tiers_sections_and_one_row_per_base_feature():
    baseline, followup, exposure, covariates = _trial()
    followup.columns = baseline.columns = ["x__a", "y__b", "x__c"]
    catalog = pd.DataFrame(
        {
            "config": ["x", "y", "x"],
            "feature_key": ["a", "b", "c"],
            "feature_name": ["f", "g", "f"],
            "family": ["glcm", "intensity", "glcm"],
            "family_group": ["Texture", "Intensity", "Texture"],
        }
    )
    result = compute_exposure_effects(
        followup,
        exposure,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        catalog=catalog,
    )
    fig = plot_forest(
        result,
        tier="Adjusted",
        tiers=["Univariable", "Adjusted"],
        one_per="feature_name",
        label_by=lambda row: row["feature_name"].upper(),
        group_by="family_group",
        group_order=["Intensity", "Texture"],
        fontsize=12,
    )
    ticks = fig.axes[0].get_yticklabels()
    assert [tick.get_text() for tick in ticks] == ["Intensity", "G", "Texture", "F"]
    assert [tick.get_fontweight() for tick in ticks][::2] == [
        "bold",
        "bold",
    ]  # the section headings
    legend = fig.legends[0]
    assert [text.get_text() for text in legend.get_texts()] == ["Univariable", "Adjusted"]
    assert legend.get_title().get_text().startswith("Filled marker")
    with pytest.raises(ValueError, match="unknown tier"):
        plot_forest(result, tiers=["Univariable", "Model 9"])


def test_leave_out_influential_finds_the_unit_that_carries_the_effect():
    baseline, followup, exposure, covariates = _trial()
    rng = np.random.default_rng(7)
    followup["c"] = 0.7 * baseline["c"] + rng.normal(scale=0.5, size=len(baseline))  # no effect...
    followup.loc["p3", "c"] = 25.0 * exposure["p3"] + 25.0 * (1 - exposure["p3"]) * -1
    # ...except one extreme unit, which makes a large effect on its own
    result = compute_exposure_effects(
        followup,
        exposure,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        leave_out_influential=1,
    )
    table = result.table.set_index(["model", "feature"])
    row = table.loc[("Adjusted", "c")]
    assert row["left_out"] == "p3"
    assert abs(row["effect_without"]) < 0.05 and abs(row["effect"]) > 0.2
    # the true effect of 'a' barely moves without its most influential unit
    a = table.loc[("Adjusted", "a")]
    assert a["effect_without"] == pytest.approx(a["effect"], abs=0.1) and a["p_fdr_without"] < 0.05
    # the influence check equals a refit without that unit
    keep = followup.index != "p3"
    refit = _ols(
        followup.loc[keep, "c"], [exposure[keep], covariates["age"][keep], baseline.loc[keep, "c"]]
    )
    assert row["effect_without"] == pytest.approx(refit.params[1])
    assert row["p_without"] == pytest.approx(refit.pvalues[1])
    plain = compute_exposure_effects(followup, exposure, baseline=baseline)
    assert "left_out" not in plain.table.columns
    with pytest.raises(ValueError, match="OLS only"):
        compute_exposure_effects(
            followup, exposure, baseline=baseline, groups=exposure, leave_out_influential=1
        )
    with pytest.raises(ValueError, match="0 or more"):
        compute_exposure_effects(followup, exposure, baseline=baseline, leave_out_influential=-1)
