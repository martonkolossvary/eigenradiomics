"""Tests for the side-by-side comparison of several feature results."""

from __future__ import annotations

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
    plot_volcano_grid,
    significance_overlap,
)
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


def test_effect_agreement_pairs_with_other_features():
    # Two pairs of results with no shared feature (for example two plaque components):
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
    if columns == 3 and n_panels > 1:  # one group in each column
        assert group_columns == [{0}, {1}, {2}]
    elif columns == 3:  # one panel is too narrow for three columns: whole groups stack
        assert all(len(found) == 1 for found in group_columns)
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
