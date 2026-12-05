"""Tests for compute_mediation_effects, compute_exposure_linearity and plot_exposure_curves."""

from __future__ import annotations

import dataclasses

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from eigenradiomics import (
    compute_exposure_linearity,
    compute_mediation_effects,
    describe_mediator_overlap,
    plot_exposure_curves,
    plot_mediation_example,
    plot_mediation_groups,
    plot_mediation_qq,
    plot_mediation_summary,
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
        result, label_by={"bent": "Bent"}, ncols=3, x_label="Lab A fall", path=tmp_path / "c.png"
    )
    assert (tmp_path / "c.png").exists()
    assert fig.axes[0].get_title().startswith("Bent")
    assert len(fig.axes) == 2  # two features in three columns: no empty column
    with pytest.raises(ValueError, match="not in the result"):
        plot_exposure_curves(result, features=["zz"])
    with pytest.raises(ValueError, match="n_knots"):
        compute_exposure_linearity(followup, exposure, n_knots=7)
    with pytest.raises(ValueError, match="distinct values"):
        compute_exposure_linearity(followup, pd.Series(np.r_[np.zeros(240), np.ones(60)]))


def test_mediation_p_values_agree_with_the_intervals():
    followup, exposure, mediator, baseline, covariates = _trial()
    result = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=400,
    )
    table = result.table
    excludes_zero = (table["ci_low"] > 0) | (table["ci_high"] < 0)
    # the p-value comes from the same draws: below 0.05 exactly when the interval excludes 0,
    # up to the (count + 1) / (draws + 1) correction at the border
    clear = (table["p_value"] < 0.04) | (table["p_value"] > 0.06)
    assert (excludes_zero[clear] == (table.loc[clear, "p_value"] < 0.05)).all()
    assert table["p_value"].min() == pytest.approx(2 / 401)
    assert (table["n_boot_valid"] == 400).all()


def test_mediation_drops_rank_deficient_resamples():
    followup, exposure, mediator, baseline, covariates = _trial(n=60)
    covariates["rare"] = 0.0
    covariates.iloc[0, covariates.columns.get_loc("rare")] = (
        1.0  # one unit: absent in many resamples
    )
    result = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age", "rare"],
        covariate_data=covariates,
        n_boot=200,
        random_state=3,
    )
    valid = result.table["n_boot_valid"]
    assert (valid < 200).all() and (valid > 100).all()  # about 37% of resamples miss the unit
    assert result.table["ci_high"].abs().max() < 10  # no huge values from near-singular solves
    assert (result.table["status"] == "ok").all()


def test_linearity_leave_out_influential_equals_a_refit_without_the_unit():
    rng = np.random.default_rng(4)
    n = 200
    exposure = pd.Series(rng.normal(0, 1, n), index=[f"p{i}" for i in range(n)])
    exposure.iloc[0] = 2.5  # one unit at the end of the range...
    followup = pd.DataFrame({"f": 0.3 * exposure + rng.normal(0, 0.3, n)}, index=exposure.index)
    followup.iloc[0, 0] = 3.75  # ...far above the straight line
    result = compute_exposure_linearity(followup, exposure, leave_out_influential=1)
    row = result.table.iloc[0]
    assert row["left_out"] == "p0"
    keep = exposure.index != "p0"
    x = exposure[keep].to_numpy()
    design = sm.add_constant(np.column_stack([x, restricted_cubic_spline(x, result.knots)]))
    refit = sm.OLS(followup.loc[keep, "f"].to_numpy(), design).fit(cov_type="HC3", use_t=True)
    expected = float(refit.wald_test(np.eye(3)[[2]], scalar=True).pvalue)
    assert row["p_nonlinear_without"] == pytest.approx(expected)
    assert row["p_nonlinear_without"] > row["p_nonlinear"]  # the bend was partly that unit
    assert row["p_nonlinear_fdr_without"] == pytest.approx(row["p_nonlinear_without"])
    plain = compute_exposure_linearity(followup, exposure)
    assert "left_out" not in plain.table.columns
    with pytest.raises(ValueError, match="0 or more"):
        compute_exposure_linearity(followup, exposure, leave_out_influential=-1)


def test_mediation_hc3_tests_match_statsmodels():
    followup, exposure, mediator, baseline, covariates = _trial()
    result = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=50,
    )
    table = result.table.set_index(["model", "feature"])
    keep = ["a", "b", "c"]
    for feature in keep:
        X = sm.add_constant(np.column_stack([exposure, covariates["age"], baseline[feature]]))
        y, m = followup[feature].to_numpy(), mediator.to_numpy()
        fit = {"cov_type": "HC3", "use_t": True}
        total = sm.OLS(y, X).fit(**fit)
        full = sm.OLS(y, np.column_stack([X, m])).fit(**fit)
        path_a = sm.OLS(m, X).fit(**fit)
        centred = m - m.mean()
        inter = sm.OLS(y, np.column_stack([X, m, exposure.to_numpy() * centred])).fit(**fit)
        row = table.loc[("Indirect effect", feature)]
        assert table.loc[("Total effect", feature), "p_hc3"] == pytest.approx(total.pvalues[1])
        assert table.loc[("Direct effect", feature), "p_hc3"] == pytest.approx(full.pvalues[1])
        assert row["exposure_to_mediator_p"] == pytest.approx(path_a.pvalues[1])
        assert row["exposure_to_mediator_ci_low"] == pytest.approx(path_a.conf_int()[1, 0])
        assert row["mediator_to_feature_p"] == pytest.approx(full.pvalues[-1])
        assert row["mediator_to_feature_ci_high"] == pytest.approx(full.conf_int()[-1, 1])
        assert row["p_hc3"] == pytest.approx(max(path_a.pvalues[1], full.pvalues[-1]))
        assert row["interaction"] == pytest.approx(inter.params[-1])
        assert row["interaction_p"] == pytest.approx(inter.pvalues[-1])
    indirect = table.loc["Indirect effect"]
    assert indirect.loc["a", "p_fdr_hc3"] < 0.05 and indirect.loc["c", "p_fdr_hc3"] > 0.05
    assert indirect["interaction_p_fdr"].notna().all()


def test_mediation_summary_groups():
    followup, exposure, mediator, baseline, covariates = _trial()
    followup["d"] = -followup["a"]  # the same feature with the opposite sign
    baseline["d"] = -baseline["a"]
    result = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=300,
        summary_groups={"a and d": ["a", "d"], "b": ["b"]},
    )
    summary = result.summary.set_index("group")
    table = result.table.set_index(["model", "feature"])
    a_total = table.loc[("Total effect", "a"), "effect"]
    a_indirect = table.loc[("Indirect effect", "a"), "effect"]
    # aligned to the total effect, a and -a give the same values, so the median equals a's
    assert summary.loc["a and d", "total"] == pytest.approx(abs(a_total))
    assert summary.loc["a and d", "indirect"] == pytest.approx(a_indirect * np.sign(a_total))
    assert summary.loc["a and d", "share"] == pytest.approx(a_indirect / a_total)
    assert summary.loc["a and d", "share_pooled"] == pytest.approx(a_indirect / a_total)
    assert summary.loc["a and d", "n_features"] == 2
    for column in ["total", "direct", "indirect", "share", "share_pooled"]:
        assert summary.loc["a and d", f"{column}_ci_low"] <= summary.loc["a and d", column]
        assert summary.loc["a and d", column] <= summary.loc["a and d", f"{column}_ci_high"]
    assert summary.loc["b", "indirect_ci_low"] < 0 < summary.loc["b", "indirect_ci_high"]
    plain = compute_mediation_effects(followup, exposure, mediator, n_boot=20)
    assert plain.summary is None
    with pytest.raises(ValueError, match="unknown feature"):
        compute_mediation_effects(
            followup, exposure, mediator, n_boot=20, summary_groups={"x": ["zz"]}
        )


def test_describe_mediator_overlap():
    exposure = pd.Series([0] * 4 + [1] * 4)
    mediator = pd.Series([0.0, 1.0, 2.0, 3.5, 2.5, 3.5, 4.5, 5.5])
    overlap = describe_mediator_overlap(exposure, mediator, central=0.5).set_index("exposure")
    # middle halves: group 0 from 0.75 to 2.375, group 1 from 3.25 to 4.75
    assert overlap.loc[0, "range_low"] == pytest.approx(0.75)
    assert overlap.loc[1, "range_high"] == pytest.approx(4.75)
    assert overlap.loc[0, "inside_other_range"] == 1  # 3.5 lies in 3.25 to 4.75
    assert overlap.loc[1, "inside_other_range"] == 0  # no value of group 1 below 2.375
    assert overlap.loc[0, "share_inside_other_range"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="two values"):
        describe_mediator_overlap(pd.Series([0, 1, 2]), pd.Series([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="central"):
        describe_mediator_overlap(exposure, mediator, central=1.5)


def test_mediation_plots(tmp_path):
    followup, exposure, mediator, baseline, covariates = _trial(n=120)
    result = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=50,
        summary_groups={"all": ["a", "b", "c"], "a": ["a"]},
    )
    fig = plot_mediation_example(
        followup,
        baseline,
        exposure,
        mediator,
        result,
        "a",
        adjust_for=["age"],
        covariate_data=covariates,
        group_labels=("Control", "Treated"),
        feature_label="Feature a",
        path=tmp_path / "example.png",
    )
    assert (tmp_path / "example.png").exists() and len(fig.axes) == 3
    assert fig.axes[0].get_title(loc="left").startswith("A")
    fig = plot_mediation_summary(
        {"Set 1": result, "Set 2": result}, summary_group="all", path=tmp_path / "summary.png"
    )
    assert (tmp_path / "summary.png").exists() and len(fig.axes) == 4
    result.table["family_group"] = result.table["feature"].map({"a": "Texture", "b": "Shape"})
    fig = plot_mediation_summary({"Set 1": result}, summary_group="all")
    handles = {
        t.get_text(): h
        for t, h in zip(fig.legends[0].get_texts(), fig.legends[0].legend_handles, strict=True)
    }
    assert handles["Texture"].get_markerfacecolor() == "#5FECD4"  # the family-group colours
    assert handles["Shape"].get_markerfacecolor() == "#C9CA15"
    assert handles["Shape"].get_markeredgecolor() == "#6B6B06"  # a deeper shade of the fill
    fig = plot_mediation_groups({"Set 1": result}, path=tmp_path / "groups.png")
    assert (tmp_path / "groups.png").exists()
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["all", "a"]
    fig = plot_mediation_qq({"Set 1": result, "Set 2": result}, path=tmp_path / "qq.png")
    assert (tmp_path / "qq.png").exists() and len(fig.axes) == 2
    points = fig.axes[0].collections[-1].get_offsets()
    assert len(points) == 3  # one point per feature
    # A strong signal: the y-axis follows the observed values and keeps every point
    # in view, and a p of 0 (underflow) stays finite.
    strong = result.table.copy()
    strong.loc[strong["model"] == "Indirect effect", "mediator_to_feature_p"] = [1e-40, 1e-20, 0.0]
    fig = plot_mediation_qq({"Strong": dataclasses.replace(result, table=strong)})
    ax = fig.axes[0]
    observed = ax.collections[-1].get_offsets()[:, 1]
    assert np.isfinite(observed).all() and observed.max() <= ax.get_ylim()[1]
    assert ax.get_xlim()[1] < ax.get_ylim()[1]
    with pytest.raises(ValueError, match="no column"):
        plot_mediation_qq({"Set 1": result}, column="zz")
    with pytest.raises(TypeError, match="MediationResult"):
        plot_mediation_summary({"x": object()})
    with pytest.raises(ValueError, match="no summary"):
        plot_mediation_groups(
            {"x": compute_mediation_effects(followup, exposure, mediator, n_boot=20)}
        )
    with pytest.raises(ValueError, match="not a column"):
        plot_mediation_example(followup, baseline, exposure, mediator, result, "zz")


def test_plot_text_has_no_negative_zero():
    from eigenradiomics.mediation_plots import _format_ci, _percent

    assert _percent(-0.004) == "0%"
    assert _percent(-0.012) == "\u22121%"  # the true minus sign, as the ticks
    assert _percent(0.48) == "48%"
    assert _format_ci(-0.001, -0.02, 0.004) == "0.00 (\u22120.02 to 0.00)"
