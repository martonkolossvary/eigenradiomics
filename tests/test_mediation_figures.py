"""plot_mediation_geometry, plot_miami and the neutral exposure colours (synthetic data only)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle

from eigenradiomics import (
    compute_mediation_effects,
    module_color_map,
    plot_mediation_example,
    plot_mediation_geometry,
    plot_miami,
)
from eigenradiomics._stats import _fdr_correct
from eigenradiomics.mediation_plots import _geometry


def _trial(n: int = 240, seed: int = 1):
    """'up' rises through the mediator and directly, 'down' falls, 'flat' does not move."""
    rng = np.random.default_rng(seed)
    index = pd.Index([f"p{i}" for i in range(n)])
    exposure = pd.Series(rng.integers(0, 2, n), index=index).astype(float)
    age = pd.Series(rng.normal(60, 6, n), index=index)
    mediator = 1.2 * exposure + 0.02 * age + rng.normal(0, 0.7, n)
    baseline = pd.DataFrame(rng.normal(size=(n, 3)), index=index, columns=["up", "down", "flat"])
    followup = 0.7 * baseline + rng.normal(0, 0.5, (n, 3))
    followup["up"] += 0.5 * mediator + 0.3 * exposure
    followup["down"] += -0.4 * mediator - 0.2 * exposure
    return followup, exposure, mediator, baseline, pd.DataFrame({"age": age})


def _panels(fig) -> list:
    return [ax for ax in fig.axes if ax.get_title()]


def test_the_geometry_adds_up_to_the_effects_of_compute_mediation_effects() -> None:
    followup, exposure, mediator, baseline, covariates = _trial()
    followup.iloc[3, 0] = np.nan  # a missing value: 'up' uses one patient less
    result = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=30,
    )
    effects = result.table.set_index(["feature", "model"])["effect"]
    for outcome in followup.columns:
        frame = pd.concat(
            [
                followup[outcome].rename("__y__"),
                exposure.rename("__x__"),
                mediator.rename("__m__"),
                covariates,
                baseline[outcome].rename("__baseline__"),
            ],
            axis=1,
        ).dropna()
        fit = _geometry(frame)
        for key, tier in (
            ("total", "Total effect"),
            ("direct", "Direct effect"),
            ("indirect", "Indirect effect"),
        ):
            assert fit[key] == pytest.approx(effects[(outcome, tier)], abs=1e-10)
        x, m, y = fit["x"], fit["m"], fit["y"]
        assert m[x == 1].mean() - m[x == 0].mean() == pytest.approx(fit["a"])  # a apart on x
        assert y[x == 1].mean() - y[x == 0].mean() == pytest.approx(fit["total"])  # total on y
        assert y[x == 0].mean() == pytest.approx(0.0, abs=1e-12)  # centred on the unexposed


def test_panels_bars_text_and_strips() -> None:
    followup, exposure, mediator, baseline, covariates = _trial()
    result = compute_mediation_effects(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=30,
    )
    colors = module_color_map(list(followup.columns))
    fig = plot_mediation_geometry(
        followup,
        exposure,
        mediator,
        baseline=baseline,
        adjust_for=["age"],
        covariate_data=covariates,
        result=result,
        panel_colors=colors,
        panel_titles={"up": "Rises"},
    )
    width, height = (value * 25.4 for value in fig.get_size_inches())
    assert width == pytest.approx(180.0) and height <= 170.0
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["Rises", "down", "flat"]
    assert (
        len({ax.get_xlim() for ax in panels}) == 1 and len({ax.get_ylim() for ax in panels}) == 1
    )
    effects = result.table.set_index(["feature", "model"])["effect"]
    for ax, outcome in zip(panels, followup.columns, strict=True):
        box = ax.get_window_extent()
        assert box.width == pytest.approx(box.height, rel=0.01)  # square
        bars = [p for p in ax.patches if isinstance(p, Rectangle)]
        hatched = next(p for p in bars if p.get_hatch())
        solid = next(p for p in bars if not p.get_hatch())
        assert hatched.get_height() == pytest.approx(abs(effects[(outcome, "Indirect effect")]))
        assert solid.get_height() == pytest.approx(abs(effects[(outcome, "Direct effect")]))
        assert to_hex(solid.get_facecolor()) == "#000000"
        text = next(t.get_text() for t in ax.texts if t.get_text().startswith("total"))
        assert " to " in text  # the bootstrap CIs of result
    strips = [
        ax
        for ax in fig.axes
        if ax.get_visible()
        and ax.axison
        and not ax.get_title()
        and to_hex(ax.get_facecolor()) in {to_hex(c) for c in colors.values()}
    ]
    assert len(strips) == 3
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "Through the mediator (a × b), hatched" in legend and "Direct effect, solid" in legend
    plt.close(fig)


def test_neutral_groups_one_panel_without_result_and_no_overlap() -> None:
    followup, exposure, mediator, baseline, _ = _trial()
    separated = mediator + 6 * exposure  # no overlap of the mediator between the groups
    fig = plot_mediation_geometry(followup, exposure, separated, outcomes=["down"])
    (ax,) = _panels(fig)
    unexposed, exposed = ax.collections[0], ax.collections[1]
    assert len(unexposed.get_facecolors()) == 0 or unexposed.get_facecolors()[0][3] == 0  # open
    assert to_hex(unexposed.get_edgecolors()[0], keep_alpha=False) == "#9a9a9a"
    assert to_hex(exposed.get_facecolors()[0], keep_alpha=False) == "#2b2b2b"
    text = next(t.get_text() for t in ax.texts if t.get_text().startswith("total"))
    assert " to " not in text and "through the mediator" in text  # no CIs without a result
    assert ax.get_window_extent().width * 25.4 / fig.dpi < 60  # the size of one of three
    plt.close(fig)


def test_many_outcomes_shrink_and_warn_and_errors() -> None:
    followup, exposure, mediator, baseline, _ = _trial(n=120)
    many = pd.concat({f"o{k}": followup["up"] + k for k in range(12)}, axis=1)
    with pytest.warns(UserWarning, match="more than the 170 mm"):
        fig = plot_mediation_geometry(many, exposure, mediator)
    plt.close(fig)
    with pytest.raises(ValueError, match="unknown"):
        plot_mediation_geometry(followup, exposure, mediator, outcomes=["zz"])
    with pytest.raises(ValueError, match="0 and 1"):
        plot_mediation_geometry(followup, exposure * 2, mediator)
    with pytest.raises(ValueError, match="max_columns"):
        plot_mediation_geometry(followup, exposure, mediator, max_columns=0)
    with pytest.raises(TypeError, match="MediationResult"):
        plot_mediation_geometry(followup, exposure, mediator, result=object())
    with pytest.raises(ValueError, match="covariate_data"):
        plot_mediation_geometry(followup, exposure, mediator, adjust_for=["age"])


def test_the_example_figure_uses_the_neutral_groups() -> None:
    followup, exposure, mediator, baseline, covariates = _trial(n=120)
    result = compute_mediation_effects(followup, exposure, mediator, n_boot=20)
    fig = plot_mediation_example(followup, None, exposure, mediator, result, "up")
    lines = fig.axes[1].get_lines()
    assert {to_hex(line.get_color()) for line in lines[:2]} == {"#9a9a9a", "#2b2b2b"}
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_miami
# ---------------------------------------------------------------------------


def _modules(seed: int = 0):
    rng = np.random.default_rng(seed)
    sizes = {"M1": 60, "M2": 40, "M3": 20, "grey": 15}
    groups = pd.Series([m for m, k in sizes.items() for _ in range(k)], name="module")
    groups.index = [f"f{i}" for i in range(len(groups))]
    kme = pd.Series(rng.uniform(0.3, 1.0, len(groups)), index=groups.index, name="|kME|")

    def track(strength: float) -> pd.DataFrame:
        signal = strength * kme.to_numpy() * (groups != "grey")
        p = 10 ** -np.clip(rng.normal(signal, 1.0), 0.01, None)
        return pd.DataFrame({"p_value": p, "p_fdr": _fdr_correct(p)}, index=groups.index)

    return groups, kme, track


def test_two_tracks_give_a_miami_plot() -> None:
    groups, kme, track = _modules()
    tracks = {"Total effect": track(6.0), "Path b": track(0.0)}
    fig = plot_miami(tracks, groups, order=kme)
    up, down = fig.axes
    assert up.get_ylim()[0] == 0 and down.get_ylim()[1] == 0 and down.get_ylim()[0] < 0
    assert up.get_ylim()[1] == pytest.approx(-down.get_ylim()[0])  # one scale
    fig.canvas.draw()
    assert all(not t.get_text().startswith(("-", "−")) for t in down.get_yticklabels())
    names = {t.get_text(): t for t in fig.texts}
    assert {"M1", "M2", "M3", "grey"} <= set(names)
    top = up.get_window_extent().y0
    bottom = down.get_window_extent().y1
    assert all(
        bottom <= names[g].get_window_extent().y0 and names[g].get_window_extent().y1 <= top
        for g in ("M1", "M2", "M3", "grey")
    )  # between the halves
    labels = [t.get_text() for ax in (up, down) for t in ax.texts]
    assert labels == ["FDR 0.05", "FDR 0.05 (none pass)"]
    level = down.get_lines()[0].get_ydata()[0]
    assert level == pytest.approx(np.log10(0.05 / len(groups)))  # alpha / m, mirrored
    plt.close(fig)
    # Within each group, the strongest members (|kME|) come first: with p falling as
    # |kME| rises, the heights fall from left to right inside each group.
    p = 10 ** -(5 * kme)
    ordered = pd.DataFrame({"p_value": p, "p_fdr": _fdr_correct(p.to_numpy())})
    fig = plot_miami({"Ordered": ordered}, groups, order=kme)
    (ax,) = fig.axes
    for passed, missed in zip(ax.collections[::2], ax.collections[1::2], strict=True):
        points = np.vstack([passed.get_offsets(), missed.get_offsets()])
        heights = points[np.argsort(points[:, 0]), 1]
        assert np.all(np.diff(heights) <= 1e-12)
    plt.close(fig)


def test_one_track_more_tracks_colours_and_errors() -> None:
    groups, kme, track = _modules(seed=1)
    fig = plot_miami({"Only": track(4.0)}, groups, group_colors={"M1": "#000000"})
    (ax,) = fig.axes
    filled = ax.collections[0]
    assert to_hex(filled.get_facecolors()[0], keep_alpha=False) == "#000000"
    assert len(ax.patches) == 4  # one tint band for each group
    plt.close(fig)
    fig = plot_miami({f"Track {k}": track(k) for k in range(4)}, groups.to_dict())
    assert len(fig.axes) == 4 and all(ax.get_ylim()[0] == 0 for ax in fig.axes)
    plt.close(fig)
    with pytest.raises(ValueError, match="p_fdr"):
        plot_miami({"Bad": pd.DataFrame({"p_value": [0.1]}, index=["f0"])}, groups)
    with pytest.raises(ValueError, match="one or more"):
        plot_miami({}, groups)


def test_long_group_names_take_a_second_row() -> None:
    groups, kme, track = _modules(seed=2)
    long = groups.map(
        {
            "M1": "M1",
            "M2": "A module with a very long name",
            "M3": "Another module with a long name",
            "grey": "grey",
        }
    )
    fig = plot_miami({"Only": track(3.0)}, long)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in fig.texts if t.get_text() in set(long)]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    plt.close(fig)


def test_fixed_sizes_narrow_pages_and_tall_stacks_warn() -> None:
    followup, exposure, mediator, _, _ = _trial(n=120)
    fig = plot_mediation_geometry(followup, exposure, mediator, figsize=(7.0, 4.0))
    assert [round(value, 1) for value in fig.get_size_inches()] == [7.0, 4.0]
    plt.close(fig)
    with pytest.warns(UserWarning, match="less than 30 mm"):
        fig = plot_mediation_geometry(followup, exposure, mediator, page=80)
    plt.close(fig)
    groups, kme, track = _modules(seed=3)
    fig = plot_miami({"Only": track(2.0)}, groups, figsize=(7.0, 3.0))
    assert [round(value, 1) for value in fig.get_size_inches()] == [7.0, 3.0]
    plt.close(fig)
    with pytest.warns(UserWarning, match="more than the 170 mm"):
        fig = plot_miami({f"T{k}": track(1.0) for k in range(9)}, groups)
    plt.close(fig)
    partial = {"All": track(2.0), "No M3": track(2.0).drop(index=groups.index[groups == "M3"])}
    fig = plot_miami(partial, groups)  # a track without the features of one group
    assert len(fig.axes[1].collections) == 2 * 3  # filled and open, for the three groups left
    plt.close(fig)
