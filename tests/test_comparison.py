"""Tests for the side-by-side comparison of several feature results."""

from __future__ import annotations

import itertools
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from eigenradiomics import (  # noqa: E402
    FeatureAssociationResult,
    plot_effect_agreement,
    plot_significance_upset,
    plot_volcano,
    plot_volcano_grid,
    significance_overlap,
)
from tests.layout_checks import markers_under_the_frame  # noqa: E402
from tests.legend_cases import legend_cells, together  # noqa: E402

TIERS = ["M1", "M3"]
FILLED, OPEN = "FDR < 0.05 in both (filled)", "Otherwise (open)"
EQUAL, FIT = "Equal effect (dashed)", "Least-squares line (solid)"
UNITS = {"A": "SD", "B": "SD", "C": "SD per unit"}


def _result(effects, fdrs, *, scale=1.0, extra_feature=False):
    """Six features in two tiers; feature f<i> has the effect and FDR given."""
    rows = []
    for tier in TIERS:
        for i, (effect, fdr) in enumerate(zip(effects, fdrs, strict=True)):
            rows.append(
                {
                    "feature": f"f{i}",
                    "model": tier,
                    "coef": effect * scale,
                    "effect": effect * scale,
                    "p_value": fdr / 2,
                    "p_fdr": fdr,
                    "status": "ok",
                    "family_group": "Intensity" if i % 2 == 0 else "Texture",
                    "family": "intensity" if i % 2 == 0 else "glcm",
                    "feature_name": f"f{i}",
                }
            )
        if extra_feature:  # fitted in this result only
            rows.append({**rows[-1], "feature": "only_here", "model": tier})
    return FeatureAssociationResult(
        table=pd.DataFrame(rows), outcome_type="continuous", tiers=TIERS
    )


def _results():
    # Significant (FDR < 0.05): A in f0-f3, B in f0, f1, f4, C in f0, f2, f4.
    a = _result([0.5, 0.4, 0.3, 0.2, 0.05, 0.01], [0.001, 0.01, 0.02, 0.04, 0.3, 0.9])
    b = _result(
        [0.45, 0.35, 0.1, 0.05, 0.3, 0.02], [0.001, 0.01, 0.2, 0.5, 0.03, 0.9], extra_feature=True
    )
    c = _result([0.5, 0.1, 0.3, 0.05, 0.2, -0.01], [0.001, 0.3, 0.01, 0.6, 0.02, 0.9], scale=0.5)
    return {"A": a, "B": b, "C": c}


def test_overlap_patterns_and_columns():
    overlap = significance_overlap(_results(), "M1")
    assert list(overlap.index) == [f"f{i}" for i in range(6)]  # only features fitted in all
    assert overlap["pattern"].tolist() == ["A + B + C", "A + B", "A + C", "A", "B + C", "none"]
    assert list(overlap.columns[:3]) == ["family_group", "family", "feature_name"]
    assert overlap.loc["f2", "C effect"] == pytest.approx(0.15)  # the effect on its own scale
    assert overlap["A significant"].sum() == 4


def test_overlap_needs_two_results_and_the_tier():
    results = _results()
    with pytest.raises(ValueError, match="at least two"):
        significance_overlap({"A": results["A"]}, "M1")
    with pytest.raises(ValueError, match="lacks the tier"):
        significance_overlap(results, "M2")


def test_volcano_grid_axes():
    fig = plot_volcano_grid(
        _results(),
        TIERS,
        x_labels={"C": "per unit"},
        row_labels={"M1": "Model 1"},
        marker_by="family_group",
    )
    axes = np.array(fig.axes).reshape(2, 3)
    assert [ax.get_title() for ax in axes[0]] == ["A", "B", "C"]  # column titles on top
    assert all(ax.get_title() == "" for ax in axes[1])
    assert [ax.get_title(loc="left") for ax in axes.ravel()] == list("ABCDEF")
    assert len({ax.get_ylim() for ax in axes.ravel()}) == 1  # one y-axis
    assert axes[0, 0].get_xlim() == axes[1, 0].get_xlim()  # shared within a column
    assert axes[0, 0].get_xlim() != axes[0, 2].get_xlim()  # C has smaller effects
    assert axes[0, 0].get_xlim()[1] >= 0.5  # the full range, nothing pinned
    assert axes[1, 2].get_xlabel() == "per unit" and axes[0, 2].get_xlabel() == ""
    assert axes[0, 0].get_ylabel().startswith("Model 1\n")
    assert not axes[0, 1].yaxis.majorTicks[0].label1.get_visible()  # no repeated y labels
    plt.close(fig)


def test_the_volcano_grid_frame_cuts_no_marker_at_p_one():
    results = _results()
    for result in results.values():
        result.table.loc[result.table["feature"] == "f5", "p_value"] = 1.0  # -log10 p = 0
    fig = plot_volcano_grid(results, TIERS)
    assert markers_under_the_frame(fig) == 0
    corner = np.array(fig.axes).reshape(2, 3)[1, 0]  # x and y tick labels
    labels = [t.get_text() for t in corner.get_yticklabels()]
    ticks = dict(zip(corner.get_yticks(), labels, strict=False))
    assert ticks.get(0.0) == ""  # the corner rule, as without the margin under 0
    plt.close(fig)


def test_upset_counts_and_order():
    fig = plot_significance_upset(_results(), TIERS, set_labels={"A": "Primary"})
    bars = fig.axes[0]
    heights = [patch.get_height() for patch in bars.patches]
    # Order: A+B+C, A+B, A+C, B+C, A, (B and C alone have no feature), none.
    assert heights == [1, 1, 1, 1, 1, 1]
    assert [text.get_text() for text in bars.texts] == ["1"] * 6
    dots = fig.axes[1]
    labels = [label.get_text() for label in dots.get_yticklabels()]
    assert labels == ["C (3)", "B (3)", "Primary (4)"]  # bottom to top: the first result on top
    assert len(fig.axes) == 4  # two panels, bars and dots each
    plt.close(fig)


def test_volcano_grid_letter_on_the_first_title_line():
    results = {f"Role {k}\n{k} vs none": v for k, v in _results().items()}
    fig = plot_volcano_grid(results, TIERS)
    assert fig.axes[0].get_title(loc="left") == "A\n"  # beside "Role A", not the wide second line
    assert fig.axes[3].get_title(loc="left") == "D"
    plt.close(fig)


def test_upset_without_the_empty_bar():
    fig = plot_significance_upset(_results(), ["M1"], show_empty=False)
    assert len(fig.axes[0].patches) == 5
    plt.close(fig)


def test_effect_agreement_lines_and_r():
    results = _results()
    fig = plot_effect_agreement(
        results, TIERS, units={"A": "SD", "B": "SD", "C": "SD per unit"}, legend_columns=3
    )
    axes = np.array(fig.axes).reshape(2, 3)
    dashed = [line for line in axes[0, 0].lines if line.get_linestyle() == "--"]
    assert len(dashed) == 1  # A and B share a unit: the line of equal effect
    assert not [line for line in axes[0, 1].lines if line.get_linestyle() == "--"]
    overlap = significance_overlap(results, "M1")
    r = np.corrcoef(overlap["A effect"], overlap["C effect"])[0, 1]
    assert axes[0, 1].texts[0].get_text() == f"r = {r:.3f}"
    legend = [text.get_text() for text in fig.legends[0].get_texts()]
    assert "FDR < 0.05 in both (filled)" in legend
    assert {"Equal effect (dashed)", "Least-squares line (solid)"} <= set(legend)
    assert axes[0, 0].get_ylabel() == "B" and axes[1, 0].get_xlabel() == "A"
    plt.close(fig)


def _filled_points(ax) -> int:
    """The points with a filled face in a panel (an open point has no face)."""
    return sum(
        len(c.get_offsets())
        for c in ax.collections
        if len(c.get_facecolor()) and c.get_facecolor()[0][3] > 0
    )


@pytest.mark.parametrize(
    ("filled", "named", "general", "passing"),
    [
        ("both", "in both", "in both", {"f0", "f1"}),
        ("either", "in First or Second", "on either axis", {"f0", "f1", "f2", "f3", "f4"}),
        ("x", "in First", "on the x axis", {"f0", "f1", "f2", "f3"}),
        ("y", "in Second", "on the y axis", {"f0", "f1", "f4"}),
    ],
)
def test_effect_agreement_fills_by_the_chosen_results(filled, named, general, passing):
    results = _results()  # FDR < 0.05: A in f0-f3, B in f0, f1 and f4
    fig = plot_effect_agreement(
        {"A": results["A"], "B": results["B"]}, ["M1"], set_labels={"A": "First", "B": "Second"},
        filled=filled, label_points=False,
    )  # fmt: skip
    (ax,) = [ax for ax in fig.axes if ax.collections]
    assert _filled_points(ax) == len(passing)
    legend = [text.get_text() for text in fig.legends[0].get_texts()]
    assert f"FDR < 0.05 {named} (filled)" in legend  # one pair: the rule names the results
    plt.close(fig)
    fig = plot_effect_agreement(results, ["M1"], filled=filled, label_points=False)
    legend = [text.get_text() for text in fig.legends[0].get_texts()]
    assert f"FDR < 0.05 {general} (filled)" in legend  # three pairs: a general rule
    plt.close(fig)


def _filled_marker(fig, text: str) -> str:
    """The face colour of the legend marker with the label *text*."""
    legend = fig.legends[0]
    faces = {
        label.get_text(): handle.get_markerfacecolor()
        for handle, label in zip(legend.legend_handles, legend.get_texts(), strict=True)
    }
    return to_hex(faces[text])


def test_the_filled_legend_marker_is_grey_when_no_point_passes():
    # With a colour column, filled points have the colours of their groups, and the
    # legend marker is dark grey; the code before the fix drew it orange when no
    # point passed, an orange that no point in the figure had.
    grey, orange = to_hex("0.25"), "#d55e00"
    none_pass = {name: _result([0.5, 0.4, 0.3, 0.2, 0.05, 0.01], [0.3] * 6) for name in "AB"}
    figs = [
        plot_volcano(none_pass["A"], marker_by="family_group"),
        plot_volcano_grid(none_pass, TIERS, marker_by="family_group"),
    ]
    for fig in figs:
        assert _filled_marker(fig, "FDR < 0.05 (filled)") == grey
        plt.close(fig)
    fig = plot_effect_agreement(none_pass, ["M1"], label_points=False)
    assert _filled_marker(fig, FILLED) == grey
    plt.close(fig)
    fig = plot_volcano(_results()["A"], marker_by="family_group")  # some points pass
    assert _filled_marker(fig, "FDR < 0.05 (filled)") == grey
    plt.close(fig)
    fig = plot_volcano(_results()["A"], color_by=None)  # no colour column: orange points
    assert _filled_marker(fig, "FDR < 0.05 (filled)") == orange
    plt.close(fig)


@pytest.mark.parametrize("seed", [9, 11, 23])
def test_each_point_name_stands_with_its_own_point(seed):
    # Four points in a tight cluster: the code before the fix put a name in a free
    # place that was nearer to a neighbour than to its own point, without a line.
    rng = np.random.default_rng(seed)
    x = np.array([-0.45, -0.41, -0.38, -0.30, -0.15, 0.40]) + rng.normal(0, 0.02, 6)
    y = np.array([-0.40, -0.14, -0.15, -0.14, 0.15, 0.40]) + rng.normal(0, 0.02, 6)
    results = {"A": _result(list(x), [0.01] * 6), "B": _result(list(y), [0.01] * 6)}
    fig = plot_effect_agreement(results, ["M1"], units={"A": "SD", "B": "SD"})
    fig.canvas.draw()
    (ax,) = [ax for ax in fig.axes if ax.collections]
    names = [text for text in ax.texts if hasattr(text, "xy")]  # the names of the points
    assert sorted(text.get_text() for text in names) == [f"f{i}" for i in range(6)]
    points = np.array([ax.transData.transform(text.xy) for text in names])
    for i, text in enumerate(names):
        if text.arrow_patch is not None:
            continue  # a leader line joins the name to its point
        box = text.get_window_extent()
        dx = np.maximum(np.maximum(box.x0 - points[:, 0], points[:, 0] - box.x1), 0)
        dy = np.maximum(np.maximum(box.y0 - points[:, 1], points[:, 1] - box.y1), 0)
        distance = np.hypot(dx, dy)
        assert distance[i] < np.delete(distance, i).min(), text.get_text()  # its own is nearest
    plt.close(fig)


def test_effect_agreement_rejects_an_unknown_fill_rule():
    with pytest.raises(ValueError, match="filled must be"):
        plot_effect_agreement(_results(), ["M1"], filled="any")


def test_effect_agreement_pairs_with_other_features():
    # Two pairs of results with no shared feature (for example two lesion components):
    # each panel shows the features of its own pair.
    results = _results()
    other = {}
    for name in ("A", "B"):
        table = results[name].table.assign(feature=lambda t: "y_" + t["feature"])
        other[f"Y{name}"] = FeatureAssociationResult(
            table=table, outcome_type="continuous", tiers=TIERS
        )
    fig = plot_effect_agreement(
        {"A": results["A"], "B": results["B"], **other}, ["M1"], pairs=[("A", "B"), ("YA", "YB")]
    )
    for ax in fig.axes[:2]:
        texts = [text.get_text() for text in ax.texts]
        assert "no fitted features" not in texts
        assert any(text.startswith("r = ") for text in texts)
        points = sum(len(c.get_offsets()) for c in ax.collections)
        assert points == 6
    plt.close(fig)


def test_effect_agreement_unknown_pair():
    with pytest.raises(KeyError, match="unknown"):
        plot_effect_agreement(_results(), TIERS, pairs=[("A", "D")])


def test_figures_are_saved(tmp_path):
    results = _results()
    plot_volcano_grid(results, TIERS, path=tmp_path / "grid.png", save_pdf=True)
    plot_significance_upset(results, TIERS, path=tmp_path / "upset.png")
    plot_effect_agreement(results, TIERS, path=tmp_path / "agreement.png")
    assert {p.name for p in tmp_path.iterdir()} == {
        "grid.png",
        "grid.pdf",
        "upset.png",
        "agreement.png",
    }
    plt.close("all")


@pytest.mark.parametrize("marker_by", [None, "family"])
def test_one_panel_legends_fit_the_figure(marker_by):
    """With one or two panels, the legend wraps into more rows instead of being cut off."""
    results = _results()
    figures = [
        plot_volcano_grid({"A": results["A"], "B": results["B"]}, TIERS[:1], marker_by=marker_by),
        plot_effect_agreement(results, TIERS[:1], pairs=[("A", "B")], marker_by=marker_by),
    ]
    for fig in figures:
        fig.canvas.draw()
        box = fig.legends[0].get_window_extent(fig.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width
        plt.close(fig)


def _families(results, n_families):
    """Give the features two or three family groups, in the colour order of the groups."""
    names = ["Intensity", "Morphology", "Texture"] if n_families == 3 else ["Intensity", "Texture"]
    for result in results.values():
        number = result.table["feature"].str.extract(r"(\d+)")[0].fillna(0).astype(int)
        result.table["family_group"] = [names[i % n_families] for i in number]
    return names


@pytest.mark.parametrize("n_families", [2, 3])
@pytest.mark.parametrize("units", [UNITS, None])
@pytest.mark.parametrize("columns", [None, 3])
@pytest.mark.parametrize("n_panels", [1, 2, 3])
def test_effect_agreement_legend_keeps_each_group_together(n_panels, columns, units, n_families):
    """The families, the significance pair and the lines each stay in one row or column."""
    results = _results()
    families = _families(results, n_families)
    pairs = [("A", "B"), ("A", "C"), ("B", "C")][:n_panels]
    fig = plot_effect_agreement(
        results, TIERS[:1], pairs=pairs, units=units, legend_columns=columns
    )
    cells = legend_cells(fig)
    lines = [line for line in (EQUAL, FIT) if line in cells]
    assert lines == ([EQUAL] if units and n_panels == 1 else [EQUAL, FIT] if units else [FIT])
    blocks = [families, [FILLED, OPEN], lines]
    assert set(cells) == {text for block in blocks for text in block}
    assert all(together(cells, block) for block in blocks)
    box = fig.legends[0].get_window_extent(fig.canvas.get_renderer())
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width
    group_columns = [{cells[text][0] for text in block} for block in blocks]
    if columns == 3:  # the panels fill the page width: one group in each column
        assert group_columns == [{0}, {1}, {2}]
    plt.close(fig)


def test_effect_agreement_with_three_legend_columns_has_one_pair_in_each():
    """The look before the block packing: each pair of entries in its own column."""
    fig = plot_effect_agreement(_results(), TIERS, units=UNITS, legend_columns=3)
    assert legend_cells(fig) == {
        "Intensity": (0, 0),
        "Texture": (0, 1),
        FILLED: (1, 0),
        OPEN: (1, 1),
        EQUAL: (2, 0),
        FIT: (2, 1),
    }
    plt.close(fig)


@pytest.mark.parametrize("n_families", [2, 3])
def test_a_legend_that_fits_stays_in_one_row(n_families):
    """The volcano grid of three panels has room for every entry in one row."""
    results = _results()
    families = _families(results, n_families)
    fig = plot_volcano_grid(results, TIERS)
    cells = legend_cells(fig)
    assert {row for _, row in cells.values()} == {0}
    assert together(cells, families) and together(
        cells, ["FDR < 0.05 (filled)", "FDR ≥ 0.05 (open)"]
    )
    plt.close(fig)


def test_a_narrow_legend_stacks_whole_groups():
    """Two columns for three groups: the third group goes below, whole."""
    results = _results()
    fig = plot_effect_agreement(
        results, TIERS[:1], pairs=[("A", "B")], units=UNITS, legend_columns=2
    )
    cells = legend_cells(fig)
    assert together(cells, ["Intensity", "Texture"]) and together(cells, [FILLED, OPEN])
    assert cells[EQUAL][1] > max(cells[FILLED][1], cells[OPEN][1])  # in a lower band
    plt.close(fig)


# ---------------------------------------------------------------------------
# The UpSet design, one-tier titles and plot_agreement_overview
# ---------------------------------------------------------------------------

from matplotlib.colors import to_hex  # noqa: E402

from eigenradiomics import plot_agreement_overview  # noqa: E402
from eigenradiomics._colors import outline_color  # noqa: E402

GROUPS = ["Intensity", "Texture", "Morphology"]


def _synthetic(n_results=3, n_families=2, seed=0, outcome="continuous", n_features=60):
    """Results of one tier with correlated effects; n_families=0 gives no family column."""
    from scipy import stats

    rng = np.random.default_rng(seed)
    base = rng.normal(scale=0.2, size=n_features)
    results = {}
    for k in range(n_results):
        effect = base * (1 + 0.1 * k) + rng.normal(scale=0.03, size=n_features)
        p = 2 * stats.norm.sf(np.abs(effect / 0.05))
        table = pd.DataFrame(
            {
                "feature": [f"f{i}" for i in range(n_features)],
                "model": "M3",
                "coef": effect,
                "effect": np.exp(effect) if outcome == "binary" else effect,
                "p_value": p,
                "p_fdr": np.minimum(1.0, p * 10),
                "status": "ok",
            }
        )
        if n_families:
            table["family_group"] = [GROUPS[i % n_families] for i in range(n_features)]
        results[f"Result {k}"] = FeatureAssociationResult(
            table=table, outcome_type=outcome, tiers=["M3"]
        )
    return results


def _box(fig, artist):
    fig.canvas.draw()
    return artist.get_window_extent(fig.canvas.get_renderer())


def test_upset_bars_stack_the_categories_and_the_none_bar_is_open():
    results = _synthetic(n_families=2)
    fig = plot_significance_upset(results, ["M3"], show_empty=True)
    bars, dots = fig.axes[0], fig.axes[1]
    colours = {"Intensity": "#ee84e6", "Texture": "#5fecd4"}
    faces = [to_hex(patch.get_facecolor()) for patch in bars.patches]
    edges = [to_hex(patch.get_edgecolor()) for patch in bars.patches]
    for face, edge in zip(faces, edges, strict=True):
        if face == "#ffffff":
            assert edge == "#767676"  # the open bar: features that pass in no result
        else:
            assert face in colours.values() and edge == outline_color(face).lower()
    assert faces.count("#ffffff") == 1
    first = [patch for patch in bars.patches if patch.get_x() < 0.5]  # the first bar
    assert [to_hex(p.get_facecolor()) for p in first] == ["#ee84e6", "#5fecd4"]  # legend order
    filled = [c for c in dots.collections if len(c.get_offsets())]
    assert to_hex(filled[0].get_facecolor()[0]) == "#333333"
    assert all(to_hex(line.get_color()) == "#333333" for line in dots.lines)
    counts = [int(t.get_text()) for t in bars.texts]
    heights = {}
    for patch in bars.patches:
        x = round(patch.get_x(), 3)
        heights[x] = heights.get(x, 0) + patch.get_height()
    assert sorted(counts) == sorted(int(h) for h in heights.values())
    labels = [label.get_text() for label in dots.get_yticklabels()]
    assert all(label.endswith(")") and "(" in label for label in labels)
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert legend == ["Intensity", "Texture"]
    plt.close(fig)


def test_upset_without_categories_keeps_one_bar_colour():
    fig = plot_significance_upset(_synthetic(n_families=0), ["M3"])
    faces = {to_hex(patch.get_facecolor()) for patch in fig.axes[0].patches}
    assert faces <= {"#4d4d4d", "#ffffff"} and not fig.legends
    plt.close(fig)


def test_one_tier_titles_name_the_pair_and_several_tiers_keep_the_tier():
    results = _synthetic(n_results=2)
    fig = plot_effect_agreement(results, ["M3"], set_labels={"Result 0": "A0", "Result 1": "B1"})
    assert fig.axes[0].get_title() == "A0 vs B1"
    plt.close(fig)
    fig = plot_effect_agreement(_results(), TIERS, pairs=[("A", "B")])
    assert [ax.get_title() for ax in fig.axes] == TIERS
    plt.close(fig)


def test_a_volcano_grid_with_an_empty_row_label_has_only_the_axis_label():
    fig = plot_volcano_grid(_results(), TIERS[:1], row_labels={TIERS[0]: ""})
    assert fig.axes[0].get_ylabel() == r"$-\log_{10}$ p"
    plt.close(fig)


@pytest.mark.parametrize("n_results", [2, 3, 4])
@pytest.mark.parametrize("n_families", [0, 1, 2, 3])
def test_the_overview_joins_upset_and_square_pair_panels(n_results, n_families):
    results = _synthetic(n_results=n_results, n_families=n_families, seed=n_results)
    short = {name: f"S{k}" for k, name in enumerate(results)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the default page fits: no warning
        fig = plot_agreement_overview(results, "M3", set_labels=short)
    width, height = fig.get_size_inches() * 25.4
    assert width == pytest.approx(180.0) and height <= 170.0 + 1e-6
    pairs = list(itertools.combinations(results, 2))
    panels = fig.axes[2:]
    assert len(panels) == len(pairs)
    assert [ax.get_title() for ax in panels] == [f"{short[a]} vs {short[b]}" for a, b in pairs]
    sizes = {(round(_box(fig, ax).width), round(_box(fig, ax).height)) for ax in panels}
    assert len(sizes) == 1 and abs(next(iter(sizes))[0] - next(iter(sizes))[1]) <= 1
    titles = [ax.get_title() for ax in fig.axes]
    assert not any("M3" in title for title in titles)  # no title shows the tier
    legend = fig.legends[0]
    box = _box(fig, legend)
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y0 >= 0
    texts = [t.get_text() for t in legend.get_texts()]
    assert {FILLED, OPEN, "Least-squares line (solid)"} <= set(texts)  # the labels of a pair panel
    plt.close(fig)


def test_the_legend_goes_right_of_the_upset_chart_when_it_fits():
    results = _synthetic(n_results=3, n_families=2)
    units = dict.fromkeys(results, "SD")
    fig = plot_agreement_overview(results, "M3", units=units)
    bars, legend = fig.axes[0], fig.legends[0]
    legend_box, bars_box = _box(fig, legend), _box(fig, bars)
    assert legend_box.x0 > bars_box.x1
    assert legend_box.y0 >= _box(fig, fig.axes[1]).y0 - 1  # beside the UpSet chart
    texts = [t.get_text() for t in legend.get_texts()]
    assert "Equal effect (dashed)" in texts and "Least-squares line (solid)" not in texts
    cells = legend_cells(fig)
    assert together(cells, ["Intensity", "Texture"])
    assert together(cells, [FILLED, OPEN])
    plt.close(fig)


def test_a_wide_legend_goes_into_the_bottom_band():
    results = _synthetic(n_results=3, n_families=3)
    labels = {
        name: f"A long category name for {name} that needs a wide legend block" for name in GROUPS
    }
    fig = plot_agreement_overview(results, "M3", page="one-and-half", category_labels=labels)
    legend_box = _box(fig, fig.legends[0])
    lowest = min(_box(fig, ax).y0 for ax in fig.axes[2:])
    assert legend_box.y1 < lowest
    assert legend_box.x0 >= 0 and legend_box.x1 <= fig.bbox.width
    plt.close(fig)


def test_panel_letters_stand_on_the_title_line_and_never_touch_a_title():
    results = _synthetic(n_results=4, n_families=2)
    fig = plot_agreement_overview(results, "M3")
    renderer = fig.canvas.get_renderer()
    fig.canvas.draw()
    letters = [t for ax in fig.axes for t in ax.texts if t.get_fontweight() == "bold"]
    assert [t.get_text() for t in letters] == list("ABCDEFG")
    for ax in [fig.axes[0], *fig.axes[2:]]:
        letter = next(t for t in ax.texts if t.get_fontweight() == "bold")
        box, title = letter.get_window_extent(renderer), ax.title.get_window_extent(renderer)
        assert box.x1 < title.x0  # clear of the title
        assert abs(box.y0 - title.y0) < 0.5 * title.height  # on the title line
    plt.close(fig)


def test_too_many_pairs_for_the_page_warn():
    results = _synthetic(n_results=6, n_families=2)  # 15 pairs
    with pytest.warns(UserWarning, match="more than the 170 mm of the page"):
        fig = plot_agreement_overview(results, "M3")
    plt.close(fig)


def test_ratios_partial_features_and_errors():
    results = _synthetic(n_results=3, outcome="binary")
    extra = results["Result 0"].table.iloc[[0]].assign(feature="only_here")
    results["Result 0"] = FeatureAssociationResult(
        table=pd.concat([results["Result 0"].table, extra]), outcome_type="binary", tiers=["M3"]
    )
    fig = plot_agreement_overview(results, "M3", pairs=[("Result 0", "Result 1")], max_columns=1)
    low, high = fig.axes[2].get_xlim()
    assert low < 0 < high  # log2 scale: a ratio of 1 is 0
    assert sum(int(t.get_text()) for t in fig.axes[0].texts if t.get_text().isdigit()) == 60
    plt.close(fig)
    with pytest.raises(ValueError, match="max_columns"):
        plot_agreement_overview(results, "M3", max_columns=0)
    with pytest.raises(KeyError, match="unknown"):
        plot_agreement_overview(results, "M3", pairs=[("Result 0", "Nope")])
    with pytest.raises(ValueError, match="lacks the tier"):
        plot_agreement_overview(results, "M9")


def test_the_overview_is_saved(tmp_path):
    fig = plot_agreement_overview(
        _synthetic(), "M3", path=tmp_path / "overview.png", save_pdf=True
    )
    assert {p.name for p in tmp_path.iterdir()} == {"overview.png", "overview.pdf"}
    plt.close(fig)


def test_a_fixed_figsize_keeps_its_size():
    fig = plot_agreement_overview(_synthetic(), "M3", figsize=(7.0, 5.0))
    np.testing.assert_allclose(fig.get_size_inches(), [7.0, 5.0])
    plt.close(fig)


def test_a_title_too_long_for_its_letter_wraps_clear_of_it():
    from tests.layout_checks import measure

    results = _synthetic(n_results=2)
    long_names = {
        name: f"A very long and descriptive result name {k}" for k, name in enumerate(results)
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no "touches its title" any more
        fig = plot_agreement_overview(results, "M3", set_labels=long_names, page=120)
    titles = [ax.get_title() for ax in fig.axes if " vs " in ax.get_title().replace("\n", " ")]
    assert titles and all("\n" in title for title in titles)  # the long titles wrap
    assert measure(fig).overlaps == []
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tick labels of narrow panels
# ---------------------------------------------------------------------------

LONG_LABELS = {
    "Result 0": "First exposure\nagainst none (SD)",
    "Result 1": "Second exposure\nagainst control (SD)",
    "Result 2": "Third exposure\n(SD per 1 unit)",
}


def _wide_range(scale=0.45, n=80, seed=0):
    """Three results whose effects reach about +-scale: symmetric limits near +-0.49."""
    from scipy import stats

    rng = np.random.default_rng(seed)
    results = {}
    for k in range(3):
        effect = np.linspace(-scale, scale, n) * (1 - 0.02 * k) + rng.normal(scale=0.01, size=n)
        effect[0], effect[-1] = -scale, scale
        p = 2 * stats.norm.sf(np.abs(effect / 0.05))
        table = pd.DataFrame(
            {
                "feature": [f"f{i}" for i in range(n)],
                "model": "M3",
                "coef": effect,
                "effect": effect,
                "p_value": p,
                "p_fdr": np.minimum(1.0, p * 5),
                "status": "ok",
                "family_group": ["Intensity", "Texture"] * (n // 2),
            }
        )
        results[f"Result {k}"] = FeatureAssociationResult(
            table=table, outcome_type="continuous", tiers=["M3"]
        )
    return results


def _tick_labels(fig, ax, axis):
    """The visible tick labels in view and the gaps (mm) between their boxes."""
    from eigenradiomics.comparison import _labelled_ticks

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ticks = _labelled_ticks(ax.xaxis if axis == "x" else ax.yaxis)
    start, end = ("x0", "x1") if axis == "x" else ("y0", "y1")
    boxes = sorted(
        (tick.label1.get_window_extent(renderer) for tick in ticks),
        key=lambda box: getattr(box, start),
    )
    gaps = [
        (getattr(b, start) - getattr(a, end)) * 25.4 / fig.dpi
        for a, b in zip(boxes, boxes[1:], strict=False)
    ]
    return [tick.label1.get_text() for tick in ticks], gaps


def test_narrow_pair_panels_thin_their_tick_labels():
    fig = plot_agreement_overview(_wide_range(), "M3", fontsize=11, axis_labels=LONG_LABELS)
    for ax in fig.axes[2:]:
        assert ax.get_window_extent().width * 25.4 / fig.dpi < 40  # narrow panels
        for axis in ("x", "y"):
            labels, gaps = _tick_labels(fig, ax, axis)
            assert min(gaps) >= 1.0  # no two labels touch
            values = [float(label.replace("\N{MINUS SIGN}", "-")) for label in labels]
            assert 0.0 in values and sorted(values) == sorted(-value for value in values)
        low, high = ax.get_xlim()
        marks = [value for value in ax.get_xticks() if low <= value <= high]
        assert len(marks) > len(_tick_labels(fig, ax, "x")[0])  # the marks stay
    plt.close(fig)


def test_a_wide_panel_keeps_its_ticks():
    pair = [("Result 0", "Result 1")]
    fig = plot_effect_agreement(_wide_range(), ["M3"], pairs=pair, fontsize=11, figsize=(8, 8))
    labels, gaps = _tick_labels(fig, fig.axes[0], "x")
    assert labels == ["\N{MINUS SIGN}0.4", "\N{MINUS SIGN}0.2", "0.0", "0.2", "0.4"]
    assert min(gaps) >= 1.0
    plt.close(fig)


def test_effect_agreement_thins_crowded_tick_labels():
    fig = plot_effect_agreement(
        _wide_range(), ["M3"], fontsize=11, axis_labels=LONG_LABELS, figsize=(6.0, 3.5)
    )
    counts = []
    for ax in fig.axes:
        for axis in ("x", "y"):
            labels, gaps = _tick_labels(fig, ax, axis)
            assert not gaps or min(gaps) >= 1.0
            counts.append(len(labels))
    assert min(counts) < 5  # some axis was thinned
    plt.close(fig)
