"""An effect modifier in the exposure models: subgroup effects (synthetic data only)."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from eigenradiomics import (
    compare_subgroup_effects,
    compute_exposure_effects,
    joint_exposure_test,
    plot_forest,
    plot_volcano,
    plot_volcano_grid,
)
from eigenradiomics._stats import _fdr_correct
from tests.layout_checks import measure

LABELS = {0: "Level A", 1: "Level B"}
TIERS = {"Model": ["age"]}
#: The effect of the exposure in level 0 and the difference in level 1, for each outcome.
SLOPES = {"f1": (0.3, 0.6), "f2": (0.5, 0.0), "f3": (0.0, 0.0)}


def _trial(n: int = 300, seed: int = 0, continuous: bool = False):
    """Outcomes with a known interaction (f1), none (f2) and no effect (f3)."""
    rng = np.random.default_rng(seed)
    index = pd.Index([f"u{i}" for i in range(n)])
    level = pd.Series(rng.integers(0, 2, n), index=index, name="level")
    values = rng.normal(1.0, 0.5, n) if continuous else rng.integers(0, 2, n)
    exposure = pd.Series(values, index=index, dtype=float)
    covariates = pd.DataFrame({"age": rng.normal(60, 8, n)}, index=index)
    baseline = pd.DataFrame(rng.normal(size=(n, 3)), index=index, columns=list(SLOPES))
    followup = pd.DataFrame(
        {
            name: 0.6 * baseline[name] + a * exposure + d * exposure * level
            + 0.02 * covariates["age"] + rng.normal(0, 0.5, n)
            for name, (a, d) in SLOPES.items()
        }
    )  # fmt: skip
    return followup, baseline, exposure, level, covariates


def _fit(**options):
    followup, baseline, exposure, level, covariates = _trial(**options)
    return compute_exposure_effects(
        followup, exposure, baseline=baseline, model_tiers=TIERS, covariate_data=covariates,
        modifier=level, modifier_labels=LABELS,
    )  # fmt: skip


@pytest.mark.parametrize("continuous", [False, True])
def test_three_terms_come_from_one_fit_with_the_hc3_of_statsmodels(continuous) -> None:
    followup, baseline, exposure, level, covariates = _trial(continuous=continuous)
    result = _fit(continuous=continuous)
    table = result.table
    assert list(table.columns[:3]) == ["model", "feature", "term"]
    position = list(table.columns).index("n")
    assert list(table.columns[position : position + 3]) == ["n", "n_0", "n_1"]
    assert list(table["term"])[:3] == ["Level A", "Level B", "interaction"]
    rows = table[table["feature"] == "f1"].set_index("term")
    design = pd.DataFrame(
        {"const": 1.0, "x": exposure, "m": level, "xm": exposure * level,
         "baseline": baseline["f1"], "age": covariates["age"]}
    )  # fmt: skip
    fit = sm.OLS(followup["f1"], design).fit(cov_type="HC3", use_t=True)
    b, v = fit.params, fit.cov_params()
    contrasts = {
        "Level A": np.array([0, 1, 0, 0, 0, 0.0]),
        "Level B": np.array([0, 1, 0, 1, 0, 0.0]),
        "interaction": np.array([0, 0, 0, 1, 0, 0.0]),
    }
    df = len(design) - design.shape[1]
    for term, c in contrasts.items():
        effect, se = float(c @ b), float(np.sqrt(c @ v @ c))
        row = rows.loc[term]
        assert row["effect"] == pytest.approx(effect, rel=1e-9)
        assert row["se"] == pytest.approx(se, rel=1e-9)
        assert row["p_value"] == pytest.approx(2 * stats.t.sf(abs(effect / se), df), rel=1e-6)
        half = stats.t.ppf(0.975, df) * se
        assert [row["ci_low"], row["ci_high"]] == pytest.approx([effect - half, effect + half])
    difference = rows.loc["Level B", "effect"] - rows.loc["Level A", "effect"]
    assert rows.loc["interaction", "effect"] == pytest.approx(difference, rel=1e-10)
    assert rows.loc["interaction", "effect"] == pytest.approx(
        0.6, abs=4 * rows.loc["interaction", "se"]
    )
    assert rows.loc["interaction", "p_value"] < 0.01  # the known interaction
    assert (rows["n_0"] == int((level == 0).sum())).all() and (rows["n"] == 300).all()
    assert (rows["n_1"] == int((level == 1).sum())).all()
    assert (rows["covariates"] == "baseline value, level, exposure × level, age").all()
    for _, part in table.groupby(["model", "term"]):  # the FDR of each tier and term
        assert np.allclose(part["p_fdr"], _fdr_correct(part["p_value"].to_numpy()))


def test_without_a_modifier_the_table_keeps_its_columns() -> None:
    followup, baseline, exposure, _, covariates = _trial()
    plain = compute_exposure_effects(
        followup, exposure, baseline=baseline, model_tiers=TIERS, covariate_data=covariates
    )
    assert "term" not in plain.table and "n_0" not in plain.table
    assert len(plain.table) == 3


def test_the_influence_check_leaves_out_the_units_of_each_term() -> None:
    followup, baseline, exposure, level, covariates = _trial(n=120, seed=2, continuous=True)
    one = level[level == 1].index[0]  # a strong outlier in level 1
    exposure[one], followup.loc[one, "f2"] = 3.0, 12.0
    options = dict(
        baseline=baseline, model_tiers=TIERS, covariate_data=covariates, modifier=level,
        modifier_labels=LABELS,
    )  # fmt: skip
    result = compute_exposure_effects(followup, exposure, leave_out_influential=1, **options)
    rows = result.table[result.table["feature"] == "f2"].set_index("term")
    assert rows.loc["Level B", "left_out"] == one and rows.loc["interaction", "left_out"] == one
    assert rows.loc["Level A", "left_out"] != one  # level 0 does not rest on it
    keep = followup.index != one
    refit = compute_exposure_effects(
        followup[keep], exposure[keep], **{**options, "baseline": baseline[keep]}
    ).table.set_index(["feature", "term"])
    assert rows.loc["Level B", "effect_without"] == pytest.approx(
        refit.loc[("f2", "Level B"), "effect"]
    )
    for _, part in result.table.groupby(["model", "term"]):
        assert np.allclose(part["p_fdr_without"], _fdr_correct(part["p_without"].to_numpy()))


def test_modifier_input_errors_name_the_problem() -> None:
    followup, baseline, exposure, level, covariates = _trial(n=60)
    base = dict(baseline=baseline, modifier=level)
    with pytest.raises(ValueError, match="not with groups"):
        compute_exposure_effects(followup, exposure, groups=level.index.str[:2], **base)
    with pytest.raises(ValueError, match="0 or 1"):
        compute_exposure_effects(followup, exposure, baseline=baseline, modifier=level * 2)
    twin = covariates.assign(level=level, copy_of_level=level.to_numpy())
    for column in ("level", "copy_of_level"):  # by name, and by values
        with pytest.raises(ValueError, match="which is the modifier"):
            compute_exposure_effects(
                followup, exposure, model_tiers={"M": [column]}, covariate_data=twin, **base
            )
    with pytest.raises(ValueError, match="levels 0 and 1"):
        compute_exposure_effects(followup, exposure, modifier_labels={1: "B"}, **base)
    with pytest.raises(ValueError, match="other than 'interaction'"):
        compute_exposure_effects(
            followup, exposure, modifier_labels={0: "A", 1: "interaction"}, **base
        )
    gap = level.astype(float)
    gap.iloc[0] = np.nan  # a unit without a modifier leaves the fits
    result = compute_exposure_effects(followup, exposure, baseline=baseline, modifier=gap)
    assert (result.table["n"] == 59).all()
    assert list(dict.fromkeys(result.table["term"])) == ["level = 0", "level = 1", "interaction"]


def test_a_term_becomes_a_result_and_the_levels_become_tiers() -> None:
    result = _fit()
    level_b = result.for_term("Level B")
    assert list(level_b.table["term"].unique()) == ["Level B"] and level_b.tiers == ["Model"]
    pd.testing.assert_frame_equal(
        level_b.table, result.table[result.table["term"] == "Level B"].reset_index(drop=True)
    )
    fig = plot_volcano(level_b)
    plt.close(fig)
    with pytest.raises(ValueError, match="for_term"):
        plot_volcano(result)  # three terms in one table
    with pytest.raises(ValueError, match="for_term"):
        result.top_hits()
    as_tiers = result.terms_as_tiers("Model", ["Level A", "Level B"])
    assert as_tiers.tiers == ["Level A", "Level B"]
    assert list(as_tiers.table["model"]) == ["Level A"] * 3 + ["Level B"] * 3
    old = result.table.set_index(["term", "feature"])["p_fdr"]
    new = as_tiers.table.set_index(["model", "feature"])["p_fdr"]
    assert np.allclose(new, old.loc[new.index])  # the FDR of each term stays
    other = _fit(seed=1, continuous=True).terms_as_tiers("Model", ["Level A", "Level B"])
    grid = plot_volcano_grid({"First": as_tiers, "Second": other}, ["Level A", "Level B"])
    assert len([ax for ax in grid.axes if ax.collections]) == 4  # two levels x two results
    plt.close(grid)
    with pytest.raises(ValueError, match="unknown term"):
        result.for_term("Level C")
    followup, baseline, exposure, _, _ = _trial(n=60)
    plain = compute_exposure_effects(followup, exposure, baseline=baseline)
    for method in (plain.terms_as_tiers, lambda: plain.for_term("Level A")):
        with pytest.raises(ValueError, match="no terms"):
            method()


def test_the_joint_test_of_one_term_is_the_hc3_t_test_for_one_outcome() -> None:
    followup, baseline, exposure, level, covariates = _trial()
    result = _fit()
    options = dict(
        baseline=baseline, model_tiers=TIERS, covariate_data=covariates, modifier=level,
        modifier_labels=LABELS,
    )  # fmt: skip
    for term in ("Level A", "Level B", "interaction", None, 1):
        one = joint_exposure_test(followup[["f1"]], exposure, term=term, **options)
        label = one["term"].item()
        t = result.table[(result.table["feature"] == "f1") & (result.table["term"] == label)]
        assert one["statistic"].item() == pytest.approx(t["statistic"].item() ** 2, rel=1e-9)
    assert (
        joint_exposure_test(followup[["f1"]], exposure, **options)["term"].item() == "interaction"
    )
    joint = joint_exposure_test(followup, exposure, **options)
    assert joint["n_outcomes"].item() == 3 and joint["p_value"].item() < 0.05
    plain = joint_exposure_test(followup, exposure, baseline=baseline)
    assert "term" not in plain
    with pytest.raises(ValueError, match="unknown term"):
        joint_exposure_test(followup, exposure, term="Level C", **options)


def test_the_forest_draws_one_mark_per_level_and_the_p_for_interaction() -> None:
    results = {"First": _fit(), "Second": _fit(seed=1, continuous=True)}
    fig = plot_forest(
        results, panels="results", terms=["Level A", "Level B"], interaction_term="interaction"
    )
    panels = [ax for ax in fig.axes if ax.lines]
    assert len(panels) == 2
    for ax, result in zip(panels, results.values(), strict=True):
        table = result.table.set_index(["term", "feature"])
        for term, shape in (("Level A", "o"), ("Level B", "s")):
            marks = [line for line in ax.lines if line.get_marker() == shape]
            assert len(marks) == 3  # one mark of the level in each row
            filled = [line.get_markerfacecolor() != "white" for line in marks]
            expected = [table.loc[(term, f), "p_fdr"] < 0.05 for f in SLOPES]
            assert filled == expected
    assert {"p for\ninteraction", "p for interaction"} & {t.get_text() for t in fig.texts}
    fig.canvas.draw()
    for ax, result in zip(panels, results.values(), strict=True):  # the column right of a panel
        box, room = ax.get_window_extent(), 12 / 25.4 * fig.dpi
        side = sorted(
            (
                t
                for t in fig.texts
                if box.x1 < t.get_window_extent().x0 < box.x1 + room
                and box.y0 < t.get_window_extent().y0 < box.y1
            ),
            key=lambda t: -t.get_window_extent().y0,
        )
        rows = result.for_term("interaction").table.set_index("feature")
        expected = ["< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
                    for p in rows["p_value"]]  # fmt: skip
        assert [t.get_text() for t in side] == expected
        assert [t.get_fontweight() == "bold" for t in side] == list(rows["p_fdr"] < 0.05)
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"Level A", "Level B", "Bold p for interaction: FDR < 0.05"} <= set(legend)
    layout = measure(fig)
    assert not layout.overlaps and not layout.cut
    plt.close(fig)
    with pytest.raises(ValueError, match="goes with terms"):
        plot_forest(results, panels="results", interaction_term="interaction")
    with pytest.raises(ValueError, match="need a panel layout"):
        plot_forest(results["First"], terms=["Level A"])
    with pytest.raises(ValueError, match="for_term"):
        plot_forest(results, panels="results")  # three terms in each table


#: Long made-up subtitles, 65 to 70 mm wide at 7 pt.
LONG_SUBTITLES = [
    "higher: Mean absolute deviation of the made-up values (ABC)",
    "higher: Made-up regional texture measure of the core (DEF)",
    "higher: the third made-up feature of the texture (GHI, 2)",
    "higher: a fourth made-up feature with a long name (JKL, 4)",
    "higher: the fifth made-up feature of the region shape (MNO)",
    "higher: a sixth made-up feature name for the layout (PQR)",
]


@pytest.mark.parametrize("n_rows", [2, 3, 6])
def test_long_subtitles_wrap_so_that_three_panels_with_p_columns_fit_the_page(n_rows) -> None:
    rng = np.random.default_rng(n_rows)
    n, rows = 200, [f"M{i}" for i in range(1, n_rows + 1)]
    level = pd.Series(rng.integers(0, 2, n), name="level")
    baseline = pd.DataFrame(rng.normal(size=(n, n_rows)), columns=rows)
    results = {}
    for name in ("First comparison", "Second comparison", "Third comparison"):
        exposure = pd.Series(rng.integers(0, 2, n), dtype=float)
        followup = (
            0.6 * baseline + 0.3 * exposure.to_numpy()[:, None] + rng.normal(size=baseline.shape)
        )
        results[name] = compute_exposure_effects(
            followup, exposure, baseline=baseline, modifier=level, modifier_labels=LABELS
        )
    subtitles = dict(zip(rows, LONG_SUBTITLES, strict=False))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning that the figure grows past the page
        fig = plot_forest(
            results, panels="results", terms=["Level A", "Level B"],
            interaction_term="interaction", groups={row: row for row in rows}, subtitles=subtitles,
        )  # fmt: skip
    assert fig.get_size_inches()[0] * 25.4 <= 180.0 + 1e-6
    fig.canvas.draw()
    to_mm = 25.4 / fig.dpi
    panels = [ax for ax in fig.axes if ax.lines]
    assert min(ax.get_window_extent().width * to_mm for ax in panels) >= 20.0 - 1e-6
    left = min(ax.get_window_extent().x0 for ax in panels)
    labels = [t for t in fig.texts if t.get_window_extent().x1 < left]
    shown = " ".join(t.get_text() for t in labels)
    for subtitle in subtitles.values():  # each subtitle on balanced lines, in order
        assert " ".join(subtitle.split()) in " ".join(shown.split())
    assert len(labels) == n_rows * 3  # the name and two lines of each subtitle
    assert max(t.get_window_extent().width * to_mm for t in labels) <= 180 / 4
    layout = measure(fig)
    assert not layout.overlaps and not layout.cut
    plt.close(fig)


def test_two_independent_results_give_the_difference_of_their_effects() -> None:
    followup, baseline, exposure, level, covariates = _trial(n=400, seed=3)
    fits = {}
    for value in (0, 1):  # each level in its own model
        keep = level == value
        fits[value] = compute_exposure_effects(
            followup[keep], exposure[keep], baseline=baseline[keep], model_tiers=TIERS,
            covariate_data=covariates[keep],
        )  # fmt: skip
    compared = compare_subgroup_effects(fits[0], fits[1])
    assert compared.tiers == ["Model"] and list(compared.table["feature"]) == list(SLOPES)
    a, b = (fits[value].table.set_index("feature") for value in (0, 1))
    rows = compared.table.set_index("feature")
    assert np.allclose(rows["effect"], b["effect"] - a["effect"])
    assert np.allclose(rows["se"], np.hypot(a["se"], b["se"]))
    z = rows["effect"] / rows["se"]
    assert np.allclose(rows["statistic"], z)
    assert np.allclose(rows["p_value"], 2 * stats.norm.sf(z.abs()))
    assert np.allclose(rows["ci_high"] - rows["effect"], stats.norm.ppf(0.975) * rows["se"])
    assert np.allclose(rows["p_fdr"], _fdr_correct(rows["p_value"].to_numpy()))
    assert rows.loc["f1", "p_value"] < 1e-3 and rows.loc["f3", "p_value"] > 1e-3
    assert np.allclose(rows["effect_second"] - rows["effect_first"], rows["effect"])
    fig = plot_volcano(compared)
    plt.close(fig)
    one, zero = level == 1, level == 0
    no_fit = compute_exposure_effects(  # f3 without values: no fit
        followup[one].assign(f3=np.nan), exposure[one], baseline=baseline[one]
    )
    plain = compute_exposure_effects(followup[zero], exposure[zero], baseline=baseline[zero])
    rows = compare_subgroup_effects(plain, no_fit).table.set_index("feature")
    assert rows.loc["f1", "status"] == "ok" and rows.loc["f3", "status"] == "not_compared"
    assert np.isnan(rows.loc["f3", "p_value"])
    with pytest.raises(ValueError, match="for_term"):
        compare_subgroup_effects(_fit(), fits[1])
