"""Figures for a few outcomes, such as module scores (synthetic data only)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from eigenradiomics import (
    compute_exposure_effects,
    compute_mediation_effects,
    module_color_map,
    plot_effect_agreement,
    plot_forest,
    plot_mediation_forest,
    plot_mediation_map,
    plot_volcano,
)
from tests.layout_checks import measure
from tests.legend_cases import legend_cells

SCORES = [f"M{k}" for k in range(1, 7)]
GROUPS = pd.Series(SCORES, index=SCORES)


def _scores(seed: int = 21):
    """Six scores at baseline and follow-up; the first three move with the exposure."""
    rng = np.random.default_rng(seed)
    n = 200
    index = pd.Index([f"p{i}" for i in range(n)])
    treated = pd.Series(rng.integers(0, 2, n), index=index).astype(float)
    dose = pd.Series(rng.normal(1.0, 0.4, n), index=index)
    covariates = pd.DataFrame({"age": rng.normal(60, 8, n)}, index=index)
    baseline = pd.DataFrame(rng.normal(size=(n, 6)), index=index, columns=SCORES)
    effects = np.array([0.5, 0.35, -0.3, 0.05, 0.0, -0.02])
    noise = rng.normal(0, 0.7, (n, 6))
    followup = 0.6 * baseline + noise + np.outer(treated, effects) + np.outer(dose - 1, effects)
    return followup, treated, dose, baseline, covariates


def _panels(fig) -> list:
    return [ax for ax in fig.axes if ax.get_title()]


def _clean(fig) -> None:
    layout = measure(fig)
    assert layout.overlaps == [] and layout.cut == [] and layout.bands == []


def test_forest_draws_one_panel_per_tier_with_swatches_and_subtitles() -> None:
    followup, treated, _, baseline, covariates = _scores()
    tiers = {"Model 1": [], "Model 2": ["age"]}
    result = compute_exposure_effects(
        followup, treated, baseline=baseline, model_tiers=tiers, covariate_data=covariates
    )
    subtitles = {m: f"{10 + k} features" for k, m in enumerate(SCORES)}
    fig = plot_forest(result, panels="tiers", groups=GROUPS, subtitles=subtitles)
    width, height = (value * 25.4 for value in fig.get_size_inches())
    assert width == pytest.approx(180.0) and height <= 170.0
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["Model 1", "Model 2"]
    names = [t.get_text() for t in fig.texts if t.get_text() in SCORES]
    assert names == SCORES  # every outcome, in table order
    assert {t.get_text() for t in fig.texts} >= set(subtitles.values())
    colours = module_color_map(GROUPS)
    swatches = {to_hex(p.get_facecolor()) for p in fig.patches}
    assert {to_hex(colours[m]) for m in SCORES} <= swatches
    table = result.table.set_index(["model", "feature"])
    for ax, tier in zip(panels, tiers, strict=True):
        markers = [line for line in ax.get_lines() if line.get_marker() == "o"]
        assert len(markers) == len(SCORES)
        for line, outcome in zip(markers, SCORES, strict=True):
            assert line.get_xdata()[0] == pytest.approx(table.at[(tier, outcome), "effect"])
            filled = table.at[(tier, outcome), "p_fdr"] < 0.05
            face = to_hex(line.get_markerfacecolor())
            assert (face == to_hex(colours[outcome])) == filled and (face == "#ffffff") != filled
        assert any(line.get_linestyle() == "--" for line in ax.get_lines())  # the zero line
    _clean(fig)
    plt.close(fig)


def test_forest_draws_one_panel_per_result_with_its_own_x_label() -> None:
    followup, treated, dose, baseline, _ = _scores(seed=22)
    results = {
        "Treated": compute_exposure_effects(followup, treated, baseline=baseline),
        "Per 1 unit": compute_exposure_effects(followup, dose, baseline=baseline),
    }
    labels = {"Treated": "Difference (SD)", "Per 1 unit": "SD per 1 unit"}
    fig = plot_forest(results, groups=GROUPS, x_label=labels, features=SCORES[::-1])
    panels = _panels(fig)
    assert [ax.get_xlabel() for ax in panels] == list(labels.values())
    assert panels[0].get_xlim() != panels[1].get_xlim()  # each panel its own scale
    names = [t.get_text() for t in fig.texts if t.get_text() in SCORES]
    assert names == SCORES[::-1]  # the given order
    _clean(fig)
    plt.close(fig)
    long = "Difference at the second visit (SD per 1 made-up unit)"  # wider than a panel
    fig = plot_forest({f"Model {k}": results["Treated"] for k in (1, 2, 3)}, x_label=long)
    panels = _panels(fig)
    assert all(ax.get_xlabel().replace("\n", " ") == long for ax in panels)
    assert all("\n" in ax.get_xlabel() for ax in panels)  # wrapped to its panel
    _clean(fig)  # the three labels do not meet, and the last stays in the page
    plt.close(fig)
    with pytest.raises(ValueError, match="unknown tier"):
        plot_forest(results, tier="Nope")
    with pytest.raises(ValueError, match="empty"):
        plot_forest({})
    with pytest.raises(ValueError, match="panels"):
        plot_forest(results["Treated"], panels="results")


def _mediation(seed: int = 31, n_boot: int = 60):
    followup, treated, _, baseline, _ = _scores(seed)
    rng = np.random.default_rng(seed)
    mediator = pd.Series(1.0 * treated + rng.normal(0, 0.8, len(treated)), index=treated.index)
    followup = followup + np.outer(mediator, [0.5, 0.2, -0.25, 0.3, 0.0, 0.0])
    return compute_mediation_effects(followup, treated, mediator, baseline=baseline, n_boot=n_boot)


def test_mediation_forest_shows_three_effects_per_row_and_the_shares() -> None:
    result = _mediation()
    table = result.table.set_index(["model", "feature"])
    assert {"proportion_mediated_ci_low", "proportion_mediated_ci_high"} <= set(table.columns)
    fig = plot_mediation_forest({"Mediator": result}, groups=GROUPS, show_share=True)
    (ax,) = _panels(fig)
    shapes = [line.get_marker() for line in ax.get_lines() if line.get_marker() in "os^"]
    assert sorted(set(shapes)) == ["^", "o", "s"] and len(shapes) == 3 * len(SCORES)
    for outcome in SCORES:  # a share only where the total effect is clear
        clear = table.at[("Total effect", outcome), "p_fdr_hc3"] < 0.05
        texts = [t.get_text() for t in fig.texts if t.get_text().startswith("share")]
        share = table.at[("Indirect effect", outcome), "proportion_mediated"]
        written = any(t.startswith(f"share {share:.0%}".replace("-", "−")) for t in texts)
        assert written == clear or not clear
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"Total effect", "Direct effect", "Indirect effect"} <= set(legend)
    _clean(fig)
    plt.close(fig)
    with pytest.raises(ValueError, match="empty"):
        plot_mediation_forest({})


def _named(ax) -> set[str]:
    return {t.get_text() for t in ax.texts} & set(SCORES)


def test_few_points_get_names_that_never_meet() -> None:
    followup, treated, dose, baseline, _ = _scores(seed=23)
    result = compute_exposure_effects(followup, treated, baseline=baseline)
    fig = plot_volcano(result, color_by=GROUPS)
    ax = fig.axes[0]
    assert _named(ax) == set(SCORES)  # 6 points: each named
    _clean(fig)
    colours = {to_hex(c) for c in module_color_map(GROUPS).values()}
    filled = {
        to_hex(face)
        for collection in ax.collections
        for face in collection.get_facecolors()
        if face[3] > 0
    }
    assert filled <= colours  # the module colours of a group mapping
    plt.close(fig)
    off = plot_volcano(result, label_points=False)
    assert not _named(off.axes[0])
    plt.close(off)
    other = compute_exposure_effects(followup, dose, baseline=baseline)
    fig = plot_effect_agreement({"A": result, "B": other}, result.tiers, color_by=GROUPS)
    ax = fig.axes[0]
    assert _named(ax) == set(SCORES)
    crosses = [line for line in ax.get_lines() if len(line.get_xdata()) == 2]
    assert len(crosses) >= 2 * len(SCORES) - 2  # a CI cross for each point
    _clean(fig)
    plt.close(fig)
    fig = plot_mediation_map({"Mediator": _mediation(n_boot=30)}, GROUPS)
    (ax,) = _panels(fig)
    assert _named(ax) == set(SCORES)  # the points, not the groups
    _clean(fig)
    plt.close(fig)


def test_named_points_in_groups_of_their_own_need_no_group_key() -> None:
    """The legend lists no group, not only the groups of the filled points."""
    followup, treated, dose, baseline, _ = _scores(seed=23)
    two = ["M1", "M4"]  # the first moves with the exposure, the second does not
    results = {
        name: compute_exposure_effects(followup[two], exposure, baseline=baseline[two])
        for name, exposure in (("A", treated), ("B", dose))
    }
    tiers = results["A"].tiers
    fig = plot_effect_agreement(results, tiers, color_by=GROUPS)
    (ax,) = fig.axes
    assert _named(ax) == set(two)
    faces = [c.get_facecolors() for c in ax.collections if len(c.get_offsets())]
    filled = [face for face in faces if len(face) and face[0][3] > 0]
    assert filled  # M1 is filled: a group key would show M1 and not M4
    texts = {t.get_text() for t in fig.legends[0].get_texts()}
    assert not texts & set(SCORES) and {"FDR < 0.05 in both (filled)", "Otherwise (open)"} <= texts
    plt.close(fig)
    six = {
        name: compute_exposure_effects(followup, exposure, baseline=baseline)
        for name, exposure in (("A", treated), ("B", dose))
    }
    pairs = pd.Series(["G1", "G1", "G2", "G2", "G3", "G3"], index=SCORES)  # two scores each
    fig = plot_effect_agreement(six, tiers, color_by=pairs)
    assert "G1" in {t.get_text() for t in fig.legends[0].get_texts()}  # names do not key G1
    plt.close(fig)


def _three_exposures():
    """The six scores against three exposures: treatment, dose and age."""
    followup, treated, dose, baseline, covariates = _scores()
    exposures = {"Treated": treated, "Dose": dose, "Age (per year)": covariates["age"]}
    return {
        name: compute_exposure_effects(followup, exposure, baseline=baseline)
        for name, exposure in exposures.items()
    }


def _sides(fig) -> list[tuple[float, float]]:
    """The width and height (mm) of each panel."""
    fig.canvas.draw()
    boxes = [ax.get_window_extent() for ax in fig.axes]
    return [(b.width * 25.4 / fig.dpi, b.height * 25.4 / fig.dpi) for b in boxes]


def test_effect_agreement_lays_out_square_panels_on_the_page() -> None:
    results = _three_exposures()
    tier = next(iter(results.values())).tiers[:1]
    fig = plot_effect_agreement(results, tier, color_by=GROUPS)  # 3 pairs, named points
    width, height = fig.get_size_inches() * 25.4
    assert width <= 180.5 and height <= 170.5  # the "full" page; it was 229 mm wide
    sides = _sides(fig)
    assert len(sides) == 3 and all(abs(w - h) < 0.2 for w, h in sides)  # square
    assert max(w for w, _ in sides) - min(w for w, _ in sides) < 0.2  # of one size
    assert {row for _, row in legend_cells(fig).values()} == {0}  # the legend in one row
    _clean(fig)
    plt.close(fig)


def test_effect_agreement_puts_a_tier_in_each_row_and_warns_on_a_short_page() -> None:
    followup, treated, dose, baseline, covariates = _scores()
    tiers = {"Model 1": [], "Model 2": ["age"]}
    results = {
        name: compute_exposure_effects(
            followup, exposure, baseline=baseline, model_tiers=tiers, covariate_data=covariates
        )
        for name, exposure in (("Treated", treated), ("Dose", dose))
    }
    fig = plot_effect_agreement(results, list(tiers), page=120)
    top, bottom = fig.axes
    assert top.get_title() == "Model 1" and bottom.get_title() == "Model 2"
    assert top.get_xlabel() == "" and bottom.get_xlabel() == "Treated"  # under the last row
    assert fig.get_size_inches()[0] * 25.4 <= 120.5
    assert all(abs(w - h) < 0.2 for w, h in _sides(fig))
    _clean(fig)
    plt.close(fig)
    three = _three_exposures()
    with pytest.warns(UserWarning, match="more than the 50 mm of the page"):
        fig = plot_effect_agreement(three, next(iter(three.values())).tiers[:1], page=(180, 50))
    assert min(w for w, _ in _sides(fig)) >= 29.9  # the panels keep 30 mm
    plt.close(fig)


#: Long row subtitles leave little room for the panels and the shares (the code
#: before the fix cut four shares at the page edge).
LONG = "Module of the texture and intensity features of the whole region of interest"


def _shares(fig) -> list[str]:
    return [t.get_text() for t in fig.texts if t.get_text().startswith("share")]


def test_mediation_forest_keeps_the_shares_inside_the_page() -> None:
    results = {"First mediator": _mediation(31), "Second mediator": _mediation(32)}
    subtitles = dict.fromkeys(SCORES, LONG)
    fig = plot_mediation_forest(results, groups=GROUPS, subtitles=subtitles, show_share=True)
    assert fig.get_size_inches()[0] * 25.4 <= 180.5
    shares = _shares(fig)
    assert shares and all("\n(" in text for text in shares)  # short room: the CI under the share
    _clean(fig)  # no share past the page edge
    plt.close(fig)
    fig = plot_mediation_forest(results, groups=GROUPS, show_share=True)  # room enough
    assert _shares(fig) and not any("\n" in text for text in _shares(fig))
    plt.close(fig)
    subtitles = dict.fromkeys(SCORES, f"{LONG}, at the first visit")
    fig = plot_mediation_forest(results, groups=GROUPS, subtitles=subtitles, show_share=True)
    assert fig.get_size_inches()[0] * 25.4 <= 180.5  # the subtitles wrap: the page holds it
    lines = [
        t.get_text() for t in fig.texts if t.get_text() and t.get_text() in subtitles[SCORES[0]]
    ]
    assert len(lines) >= 2 * len(SCORES)  # each subtitle on two lines or more
    _clean(fig)
    plt.close(fig)
    with pytest.warns(UserWarning, match="width of the page"):  # too narrow even then
        fig = plot_mediation_forest(
            results, groups=GROUPS, subtitles=subtitles, show_share=True, page=110
        )
    assert fig.get_size_inches()[0] * 25.4 > 110.5
    _clean(fig)  # the figure grows: still nothing cut
    plt.close(fig)
