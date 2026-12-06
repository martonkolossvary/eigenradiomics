"""plot_mediation_geometry, plot_miami, plot_mediation_map and the neutral exposure colours.

Synthetic data only.
"""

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
    plot_mediation_map,
    plot_mediation_summary,
    plot_miami,
)
from eigenradiomics._colors import luminance
from eigenradiomics._plotting import minus
from eigenradiomics._stats import _fdr_correct
from eigenradiomics.feature_models import _marker_map
from eigenradiomics.mediation_plots import _geometry


def _contrast(colour) -> float:
    """The contrast of a colour to white (WCAG)."""
    return 1.05 / (luminance(colour) + 0.05)


def _strip_of(fig, ax):
    """The strip of the effect bar next to the y-axis of a panel."""
    return next(a for a in fig.axes if a is not ax and a.get_shared_y_axes().joined(a, ax))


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
    fig.canvas.draw()
    for ax, outcome in zip(panels, followup.columns, strict=True):
        box = ax.get_window_extent()
        assert box.width == pytest.approx(box.height, rel=0.01)  # square
        assert not [p for p in ax.patches if isinstance(p, Rectangle)]  # no bar at the right edge
        strip = _strip_of(fig, ax)  # the bar stands next to the y-axis
        assert strip.get_window_extent().x1 <= box.x0 + 1
        bars = [p for p in strip.patches if isinstance(p, Rectangle)]
        hatched = next(p for p in bars if p.get_hatch())
        solid = next(p for p in bars if not p.get_hatch())
        assert hatched.get_height() == pytest.approx(abs(effects[(outcome, "Indirect effect")]))
        assert solid.get_height() == pytest.approx(abs(effects[(outcome, "Direct effect")]))
        assert to_hex(solid.get_facecolor()) == "#000000"
        assert min(hatched.get_y(), solid.get_y()) == pytest.approx(
            min(0.0, effects[(outcome, "Total effect")]), abs=1e-9
        )  # from the unexposed centre (0) to the exposed centre (the total effect)
        note = next(t for t in ax.texts if t.get_text().startswith("total"))
        text = " ".join(note.get_text().split())
        total = effects[(outcome, "Total effect")]
        assert minus(f"total {total:+.2f}") in text and " to " not in text  # CIs: in the table
        assert "-" not in text  # numbers take the true minus sign
        assert note.get_window_extent().y0 >= box.y1  # over the panel, out of the data
        assert ax.title.get_window_extent().y0 >= note.get_window_extent().y1 - 1  # under it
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
    assert "Indirect effect (hatched)" in legend and "Direct effect (solid)" in legend
    plt.close(fig)


def test_neutral_groups_one_panel_without_result_and_no_overlap() -> None:
    followup, exposure, mediator, baseline, _ = _trial()
    separated = mediator + 6 * exposure  # no overlap of the mediator between the groups
    fig = plot_mediation_geometry(followup, exposure, separated, outcomes=["down"])
    (ax,) = _panels(fig)
    unexposed, exposed = ax.collections[0], ax.collections[1]
    assert len(unexposed.get_facecolors()) == 0 or unexposed.get_facecolors()[0][3] == 0  # open
    grey = to_hex(unexposed.get_edgecolors()[0], keep_alpha=False)
    assert grey == "#767676" and _contrast(grey) >= 4.5  # 3:1 for graphics, with room
    assert to_hex(exposed.get_facecolors()[0], keep_alpha=False) == "#2b2b2b"
    text = next(t.get_text() for t in ax.texts if t.get_text().startswith("total"))
    assert " to " not in text and "indirect" in text  # one term: the indirect effect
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
    assert {to_hex(line.get_color()) for line in lines[:2]} == {"#767676", "#2b2b2b"}
    plt.close(fig)


def test_flags_the_full_mediation_line_the_bar_inside_and_a_pale_strip() -> None:
    followup, exposure, mediator, baseline, _ = _trial()
    colours = {"up": "#7B2CBF", "down": "#D6339F", "flat": "#DDDDDD"}  # the grey of no module
    fig = plot_mediation_geometry(
        followup, exposure, mediator, panel_colors=colours, significant={"flat": False}
    )
    panels = _panels(fig)
    for ax, outcome in zip(panels, followup.columns, strict=True):
        centres = [c for c in ax.collections if c.get_paths() and len(c.get_offsets()) == 1]
        faces = {to_hex(c.get_facecolors()[0], keep_alpha=False) for c in centres}
        note = next(t.get_text() for t in ax.texts if t.get_text().startswith(("total", "not")))
        if outcome == "flat":  # open diamonds, "not significant" and no share
            assert faces == {"#ffffff"} and note.startswith("not significant")
            assert "%" not in note
        else:
            assert "#ffffff" not in faces and note.startswith("total") and "%" in note
        dashed = next(line for line in ax.get_lines() if line.get_linestyle() == "--")
        m = mediator.loc[followup[outcome].dropna().index]
        low, high = np.quantile(m, [0.0, 1.0])
        assert low - 1e-9 <= min(dashed.get_xdata()) and max(dashed.get_xdata()) <= high + 1e-9
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "Group centre, not significant" in legend
    pale = [
        a
        for a in fig.axes
        if a.axison and to_hex(a.get_facecolor()) == "#dddddd" and not a.get_title()
    ]
    assert len(pale) == 1 and any(s.get_visible() for s in pale[0].spines.values())  # an edge
    plt.close(fig)
    fig = plot_mediation_geometry(followup, exposure, mediator, effect_bar="inside")
    for ax in _panels(fig):  # the bar at the right edge, as before
        bars = [p for p in ax.patches if isinstance(p, Rectangle)]
        assert len(bars) == 2 and min(p.get_x() for p in bars) > np.mean(ax.get_xlim())
    assert not [
        a
        for a in fig.axes
        if any(a is not p and a.get_shared_y_axes().joined(a, p) for p in _panels(fig))
    ]
    plt.close(fig)
    with pytest.raises(ValueError, match="effect_bar"):
        plot_mediation_geometry(followup, exposure, mediator, effect_bar="right")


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


def test_miami_names_in_near_black_with_swatches_and_shapes_by_category() -> None:
    groups, kme, track = _modules(seed=4)
    family = pd.Series(
        np.resize(["Intensity", "Texture", "Morphology"], len(groups)), index=groups.index
    )
    tracks = {}
    for name, strength in (("Total effect", 6.0), ("Direct effect", 4.0), ("Indirect", 2.0)):
        tracks[name] = track(strength).assign(family_group=family)
    fig = plot_miami(tracks, groups, order=kme, marker_by="family_group")
    fig.canvas.draw()
    colours = module_color_map(groups)
    names = {t.get_text(): t for t in fig.texts if t.get_text() in set(groups)}
    assert set(names) == {"M1", "M2", "M3", "grey"}
    for group, text in names.items():
        assert _contrast(text.get_color()) >= 4.5  # text contrast, whatever the group colour
        swatch = next(
            p for p in fig.patches if to_hex(p.get_facecolor()) == to_hex(colours[group])
        )
        box, name_box = swatch.get_window_extent(), text.get_window_extent()
        assert box.x1 <= name_box.x0 and box.y0 < name_box.y1 and box.y1 > name_box.y0
    lowest = min(ax.get_window_extent().y0 for ax in fig.axes)
    assert all(t.get_window_extent().y1 <= lowest for t in names.values())  # under three tracks
    shapes = _marker_map(["Intensity", "Morphology", "Texture"], {})
    assert shapes == {"Intensity": "o", "Morphology": "^", "Texture": "s"}
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"Intensity", "Morphology", "Texture"} <= set(legend)
    plt.close(fig)
    by_feature = plot_miami({"Only": track(3.0)}, groups, marker_by=family.to_dict())
    assert len(by_feature.axes[0].collections) > 2 * 4  # a pair for each shape in each group
    plt.close(by_feature)
    with pytest.raises(ValueError, match="marker_by"):
        plot_miami({"Only": track(3.0)}, groups, marker_by="family_group")


def _map_case(seed: int = 5):
    """Three modules: near full mediation, partial, and against the total effect."""
    rng = np.random.default_rng(seed)
    n = 200
    index = pd.Index([f"p{i}" for i in range(n)])
    exposure = pd.Series(rng.integers(0, 2, n), index=index).astype(float)
    mediator = 1.0 * exposure + rng.normal(0, 0.8, n)
    unrelated = pd.Series(rng.normal(0, 1, n), index=index)
    sizes = {"M1": 12, "M2": 10, "M3": 8, "grey": 6}
    groups = pd.Series(
        [m for m, k in sizes.items() for _ in range(k)], index=[f"f{i}" for i in range(36)]
    )
    followup = pd.DataFrame(rng.normal(0, 0.6, (n, 36)), index=index, columns=groups.index)
    for feature, group in groups.items():
        if group == "M1":
            followup[feature] += 0.5 * mediator
        elif group == "M2":
            followup[feature] += 0.25 * mediator + 0.25 * exposure
        elif group == "M3":
            followup[feature] += -0.2 * mediator + 0.6 * exposure
    results = {
        "Mediator": compute_mediation_effects(followup, exposure, mediator, n_boot=10),
        "Unrelated": compute_mediation_effects(followup, exposure, unrelated, n_boot=10),
    }
    family = pd.Series(np.resize(["Intensity", "Texture"], 36), index=groups.index)
    return results, groups, family


def test_the_mediation_map_turns_the_effects_and_draws_its_lines() -> None:
    results, groups, family = _map_case()
    fig = plot_mediation_map(results, groups, marker_by=family)
    panels = [ax for ax in fig.axes if ax.get_title()]
    assert [ax.get_title() for ax in panels] == ["Mediator", "Unrelated"]
    colours = module_color_map(groups)
    for ax, result in zip(panels, results.values(), strict=True):
        table = result.table.set_index(["model", "feature"])
        total = table.loc["Total effect", "effect"]
        indirect = table.loc["Indirect effect", "effect"].reindex(total.index)
        x, y = total.abs(), indirect * np.sign(total)
        points = np.vstack([c.get_offsets() for c in ax.collections if len(c.get_offsets())])
        expected = np.column_stack([x, y])
        assert len(points) == len(expected)
        assert np.allclose(np.sort(points, axis=0), np.sort(expected, axis=0))
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        assert x1 - x0 == pytest.approx(y1 - y0)  # one scale: y = x is the diagonal
        box = ax.get_window_extent()
        assert box.width == pytest.approx(box.height, rel=0.01)  # square
        lines = {line.get_linestyle(): line for line in ax.get_lines()}
        full, share = lines["--"], lines[":"]
        assert np.allclose(full.get_ydata(), full.get_xdata())  # y = x
        slope = share.get_ydata()[-1] / share.get_xdata()[-1]
        assert slope == pytest.approx(y.sum() / x.sum())  # the pooled share
        assert any(line.get_ydata()[0] == 0 == line.get_ydata()[-1] for line in ax.get_lines())
        label = next(t.get_text() for t in ax.texts if t.get_text().startswith("pooled share"))
        assert label.endswith("%")
        fdr = table.loc["Indirect effect", "p_fdr_hc3"]
        named = {t.get_text() for t in ax.texts} & set(groups)
        hits = set(groups[fdr[fdr < 0.05].index])
        assert named == hits  # each group with a coloured point gets its name
        filled = {
            to_hex(c.get_facecolors()[0], keep_alpha=False)
            for c in ax.collections
            if len(c.get_offsets()) and len(c.get_facecolors()) and c.get_facecolors()[0][3] > 0
        }
        assert filled <= {to_hex(colours[g]) for g in hits}
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"Full mediation (y = x)", "No mediation (y = 0)", "Pooled share"} <= set(legend)
    assert {"Intensity", "Texture"} <= set(legend)
    plt.close(fig)


def test_the_mediation_map_shares_a_scale_and_checks_its_input() -> None:
    results, groups, _ = _map_case(seed=6)
    fig = plot_mediation_map(results, groups, shared_scale=True)
    panels = [ax for ax in fig.axes if ax.get_title()]
    assert (
        len({ax.get_xlim() for ax in panels}) == 1 and len({ax.get_ylim() for ax in panels}) == 1
    )
    plt.close(fig)
    plain = plot_mediation_map({"Only": results["Mediator"]})  # no groups: one colour, no names
    (ax,) = [a for a in plain.axes if a.get_title()]
    assert not {t.get_text() for t in ax.texts} & set(groups)
    plt.close(plain)
    with pytest.raises(ValueError, match="empty"):
        plot_mediation_map({})
    with pytest.raises(TypeError, match="MediationResult"):
        plot_mediation_map({"Bad": object()})
    with pytest.raises(ValueError, match="max_columns"):
        plot_mediation_map(results, max_columns=0)


def test_the_mediation_summary_takes_the_shape_rule_of_the_feature_figures() -> None:
    results, _, family = _map_case(seed=7)  # two family groups only: each keeps its shape
    for result in results.values():
        result.table["family_group"] = result.table["feature"].map(family)
    fig = plot_mediation_summary(results)
    legend = fig.legends[0]
    texts = [t.get_text() for t in legend.get_texts()]
    shapes = dict(zip(texts, [h.get_marker() for h in legend.legend_handles], strict=False))
    assert shapes["Intensity"] == "o" and shapes["Texture"] == "s"
    plt.close(fig)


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


def test_the_numbers_line_never_ends_with_a_separator_and_writes_the_true_minus() -> None:
    followup, exposure, mediator, _, _ = _trial()
    fig = plot_mediation_geometry(
        followup, exposure, mediator, page=120, max_columns=2, significant={"flat": False}
    )
    wrapped = 0
    for ax in _panels(fig):
        note = next(t.get_text() for t in ax.texts if t.get_text().startswith(("total", "not")))
        lines = [line.strip() for line in note.split("\n")]
        wrapped += len(lines) > 1
        assert not any(line.endswith("·") or line.startswith("·") for line in lines), lines
        assert "-" not in note  # the true minus sign, as the ticks
    assert wrapped  # narrow panels: the line of numbers wraps
    plt.close(fig)
    assert minus("total -0.29 (-13%)") == "total \u22120.29 (\u221213%)"
    assert (
        minus("follow-up, p = 1.2e-05, r = -.40") == "follow-up, p = 1.2e\u221205, r = \u2212.40"
    )


def _map_labels(fig) -> list:
    """The labels inside the map panels: the pooled share and the group names."""
    return [t for ax in fig.axes if ax.get_title() for t in ax.texts if t.get_text()]


def test_the_map_labels_never_meet_and_stay_inside_their_panel() -> None:
    rng = np.random.default_rng(8)
    n = 160
    index = pd.Index([f"p{i}" for i in range(n)])
    exposure = pd.Series(rng.integers(0, 2, n), index=index).astype(float)
    mediator = 1.0 * exposure + rng.normal(0, 0.8, n)
    sizes = {"M1": 20, "M2": 18, "M3": 16, "M4": 14, "M5": 12, "grey": 10}
    groups = pd.Series(
        [m for m, k in sizes.items() for _ in range(k)], index=[f"f{i}" for i in range(90)]
    )
    via = {"M1": 0.5, "M2": 0.3, "M3": 0.35, "M4": 0.25, "M5": 0.4, "grey": 0.0}
    followup = pd.DataFrame(rng.normal(0, 0.5, (n, 90)), index=index, columns=groups.index)
    for feature, group in groups.items():
        followup[feature] += via[group] * mediator + 0.1 * exposure
    result = compute_mediation_effects(followup, exposure, mediator, n_boot=10)
    fig = plot_mediation_map({"Close clusters": result, "Again": result}, groups)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = _map_labels(fig)
    assert {t.get_text() for t in labels} >= {"M1", "M2"}
    assert sum(t.get_text().startswith("pooled share") for t in labels) == 2
    for ax in [a for a in fig.axes if a.get_title()]:
        frame = ax.get_window_extent(renderer)
        boxes = [t.get_window_extent(renderer) for t in ax.texts if t.get_text()]
        for i, box in enumerate(boxes):
            assert frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0
            assert box.y1 <= frame.y1  # inside the panel
            assert not any(box.overlaps(other) for other in boxes[i + 1 :])  # never meet
    plt.close(fig)


@pytest.mark.parametrize(
    "clouds",
    [
        [(6, (0.15, 0.10)), (6, (0.55, 0.45))],  # two clouds: the median stood between them
        [(5, (0.10, 0.40)), (4, (0.50, 0.05)), (3, (0.30, 0.25))],  # it stood at the smallest
    ],
)
def test_a_group_name_stands_at_its_largest_cloud(clouds) -> None:
    results, groups, _ = _map_case()
    result = results["Mediator"]
    table = result.table
    members = groups.index[groups == "M1"]  # 12 features, all coloured
    rng = np.random.default_rng(0)
    spots = np.vstack([np.add(centre, rng.uniform(-0.02, 0.02, (k, 2))) for k, centre in clouds])
    for model, axis in (("Total effect", 0), ("Indirect effect", 1)):
        rows = (table["model"] == model) & table["feature"].isin(members)
        value_of = pd.Series(spots[:, axis], index=members)
        table.loc[rows, "effect"] = table.loc[rows, "feature"].map(value_of)
    table.loc[rows, "p_fdr_hc3"] = 0.001  # the indirect effects: coloured
    fig = plot_mediation_map({"Mediator": result}, groups)
    (ax,) = [a for a in fig.axes if a.get_title()]
    (name,) = [t for t in ax.texts if t.get_text() == "M1"]
    near = np.hypot(*(spots - np.asarray(name.xy)).T) <= 0.05
    assert near.sum() >= max(k for k, _ in clouds)  # at a largest cloud, where its points lie
    plt.close(fig)


@pytest.mark.parametrize(
    "titles",
    [
        ["One"],
        ["One", "Two"],
        ["One", "Two", "Three"],
        ["A long title of the panel for one result"] * 2,
    ],
)
def test_the_map_height_fits_its_content_and_fills_the_page_width(titles) -> None:
    from tests.layout_checks import content_boxes

    results, groups, _ = _map_case(seed=9)
    result = results["Mediator"]
    fig = plot_mediation_map({f"{t} {k}": result for k, t in enumerate(titles)}, groups)
    fig.canvas.draw()
    boxes = content_boxes(fig)
    mm = 25.4 / fig.dpi
    assert (fig.bbox.height - max(b.y1 for b in boxes)) * mm <= 4.0  # white above
    assert min(b.y0 for b in boxes) * mm <= 4.0  # white below
    width, height = (value * 25.4 for value in fig.get_size_inches())
    assert width <= 180.05 and height <= 170.05
    assert width == pytest.approx(180.0) or height == pytest.approx(170.0, abs=1.0)  # page full
    plt.close(fig)


def test_the_map_raises_no_annotation_warning() -> None:
    import warnings

    results, groups, _ = _map_case(seed=10)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="You have used the textcoords")
        fig = plot_mediation_map(results, groups)
        plt.close(fig)
        fig = plot_mediation_map(results, groups, label_points=True)
        plt.close(fig)
