"""compute_score_correlations, plot_score_correlations and write_workbook (synthetic data only)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from eigenradiomics import (
    compute_score_correlations,
    module_color_map,
    plot_score_correlations,
    write_workbook,
)
from eigenradiomics._stats import _fdr_correct
from eigenradiomics.score_correlations import _value_text


def _data(n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 2))
    scores = pd.DataFrame(
        latent @ rng.normal(size=(2, 4)) + rng.normal(size=(n, 4)),
        columns=["M1", "M2", "M3", "M4"],
    )
    change = pd.DataFrame(
        rng.normal(size=(n, 4)) + 0.5 * scores.to_numpy(), columns=scores.columns
    )
    variables = pd.DataFrame(
        {
            "Age": latent[:, 0] + rng.normal(size=n),
            "Female": rng.integers(0, 2, n),  # 0 and 1
            "Smoker": rng.random(n) < 0.3,  # True and False
            "BMI": rng.normal(size=n),
        }
    )
    change_variables = pd.DataFrame({"Volume change": change["M2"] + rng.normal(size=n)})
    return scores, change, variables, change_variables


def _table(**options):
    scores, change, variables, change_variables = _data()
    return compute_score_correlations(
        scores, variables, change_scores=change, change_variables=change_variables, **options
    )


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


def test_a_value_writes_the_true_minus_sign_without_the_leading_zero() -> None:
    assert [_value_text(r) for r in (0.24, -0.6, 1.0, -0.004)] == [
        ".24",
        "\u2212.60",
        "1.00",
        ".00",
    ]


def test_the_blocks_their_rows_and_the_values_of_scipy() -> None:
    scores, change, variables, change_variables = _data()
    table = _table()
    assert list(table.columns) == ["score", "with", "block", "r", "p", "p_fdr", "n"]
    sizes = table.groupby("block", sort=False).size()
    assert sizes.to_dict() == {
        "Scores": 6,
        "Score changes": 6,
        "Variables": 16,
        "Change variables": 4,
    }
    row = table[(table["block"] == "Scores") & (table["score"] == "M1") & (table["with"] == "M3")]
    expected = stats.spearmanr(scores["M1"], scores["M3"])
    assert row["r"].item() == pytest.approx(expected[0]) and row["p"].item() == pytest.approx(
        expected[1]
    )
    row = table[(table["block"] == "Change variables") & (table["score"] == "M2")]
    assert row["r"].item() == pytest.approx(
        stats.spearmanr(change["M2"], change_variables.iloc[:, 0])[0]
    )
    for _, part in table.groupby("block"):  # the FDR within each block
        np.testing.assert_allclose(part["p_fdr"], _fdr_correct(part["p"].to_numpy()))
    assert (table["n"] == 120).all() and table.attrs["method"] == "spearman"


def test_pairwise_complete_cases_and_too_few_pairs() -> None:
    scores, _, variables, _ = _data()
    variables.loc[:9, "Age"] = np.nan
    variables["Rare"] = np.where(np.arange(120) < 5, 1.0, np.nan)
    table = compute_score_correlations(scores, variables)
    age = table[table["with"] == "Age"]
    assert (age["n"] == 110).all()
    assert age["r"].iloc[0] == pytest.approx(
        stats.spearmanr(scores["M1"][10:], variables["Age"][10:])[0]
    )
    rare = table[table["with"] == "Rare"]
    assert (rare["n"] == 5).all() and rare[["r", "p", "p_fdr"]].isna().all().all()


def test_groups_set_the_blocks_and_mix_baseline_and_change_variables() -> None:
    scores, change, variables, change_variables = _data()
    groups = {"Change": ["Volume change"], "Mixed": ["BMI", "Volume change", "Age"]}
    with pytest.raises(ValueError, match="unknown variables: Height"):
        compute_score_correlations(scores, variables, groups={"A": ["Height"]})
    table = compute_score_correlations(
        scores,
        variables,
        change_scores=change,
        change_variables=change_variables,
        groups=groups,
        method="pearson",
    )
    assert list(dict.fromkeys(table["block"])) == ["Scores", "Score changes", "Change", "Mixed"]
    mixed = table[(table["block"] == "Mixed") & (table["score"] == "M1")]
    assert list(mixed["with"]) == ["BMI", "Volume change", "Age"]
    assert mixed["r"].iloc[0] == pytest.approx(np.corrcoef(scores["M1"], variables["BMI"])[0, 1])
    assert mixed["r"].iloc[1] == pytest.approx(
        np.corrcoef(change["M1"], change_variables["Volume change"])[0, 1]  # with the changes
    )
    np.testing.assert_allclose(
        table.loc[table["block"] == "Mixed", "p_fdr"],
        _fdr_correct(table.loc[table["block"] == "Mixed", "p"].to_numpy()),
    )


def test_errors_name_the_problem() -> None:
    scores, change, variables, change_variables = _data()
    cases = [
        ({"variables": variables.assign(Sex=["f", "m"] * 60)}, "not numeric: Sex"),
        ({"change_variables": change_variables}, "change_scores too"),
        ({"change_scores": change.iloc[:, :2]}, "the columns of scores"),
        (
            {
                "variables": variables,
                "change_scores": change,
                "change_variables": variables[["Age"]],
            },
            "Age are in variables and in change_variables",
        ),
        ({"variables": variables, "groups": {"Scores": ["Age"]}}, "name of a score block"),
        ({"method": "kendall"}, "method"),
        ({"min_pairs": 2}, "min_pairs"),
    ]
    for options, message in cases:
        with pytest.raises(ValueError, match=message):
            compute_score_correlations(scores, **options)


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------


def _blocks(fig) -> list:
    """The axes of the cell blocks (not the colour bar)."""
    return [ax for ax in fig.axes if ax.get_ylim()[0] > ax.get_ylim()[1]]


def _cell_texts(ax) -> dict:
    return {(int(t.get_position()[1]), int(t.get_position()[0])): t for t in ax.texts}


def test_square_cells_the_halves_of_the_score_block_and_the_diagonal() -> None:
    table = _table()
    sizes = {"M1": 40, "M2": 30, "M3": 20, "M4": 10}
    fig = plot_score_correlations(table, sizes=sizes, score_title="Module scores")
    width, height = (value * 25.4 for value in fig.get_size_inches())
    assert width <= 180.0 and height <= 170.0  # as wide as the content, at most the page
    blocks = _blocks(fig)
    assert len(blocks) == 3  # the scores and two variable blocks
    cells = set()
    for ax in blocks:
        box = ax.get_window_extent()
        columns, rows = ax.get_xlim()[1], ax.get_ylim()[0]
        cells.add((round(box.width / columns, 3), round(box.height / rows, 3)))
    assert len(cells) == 1 and len({round(v, 3) for v in cells.pop()}) == 1  # square, one size
    titles = {t.get_text().replace("\n", " ") for t in fig.texts}  # a title may wrap
    assert {"Module scores", "Variables", "Change variables"} <= titles
    texts = _cell_texts(blocks[0])
    base = table[(table["block"] == "Scores") & (table["score"] == "M1") & (table["with"] == "M2")]
    change = table[
        (table["block"] == "Score changes") & (table["score"] == "M1") & (table["with"] == "M2")
    ]
    assert texts[0, 1].get_text() == _value_text(base["r"].item())  # above: baseline
    assert texts[1, 0].get_text() == _value_text(change["r"].item())  # below: the changes
    assert [texts[i, i].get_text() for i in range(4)] == ["40", "30", "20", "10"]
    colours = module_color_map(["M1", "M2", "M3", "M4"])
    diagonal = [p for p in blocks[0].patches if p.get_x() == p.get_y()]
    assert [to_hex(p.get_facecolor()) for p in diagonal] == [to_hex(colours[m]) for m in colours]
    plt.close(fig)


@pytest.mark.parametrize(
    ("score_block", "source", "note"),
    [
        ("baseline", "Scores", "Scores: the correlations at baseline."),
        ("change", "Score changes", "Scores: the correlations of the score changes."),
    ],
)
def test_the_score_block_shows_one_full_matrix(score_block, source, note) -> None:
    table = _table()
    fig = plot_score_correlations(table, score_block=score_block, order="cluster")
    blocks = _blocks(fig)
    names = [t.get_text() for t in blocks[0].get_yticklabels()]
    r = table[table["block"] == source].set_index(["score", "with"])["r"]
    texts = _cell_texts(blocks[0])
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:  # both halves: the same symmetric matrix
                value = r.get((a, b), r.get((b, a)))
                assert texts[i, j].get_text() == _value_text(value)
    distance = np.ones((4, 4)) - np.eye(4)
    order = ["M1", "M2", "M3", "M4"]
    for (a, b), value in r.items():  # the tree of the matrix that the block shows
        distance[order.index(a), order.index(b)] = distance[order.index(b), order.index(a)] = (
            1 - value
        )
    assert names == [order[i] for i in leaves_list(linkage(squareform(distance), "average"))]
    lines = " ".join(t.get_text() for t in fig.texts)
    assert note in lines and "above the diagonal" not in lines
    variables = [t.get_text() for ax in blocks[1:] for t in ax.texts]
    default = plot_score_correlations(table, order="cluster")
    if score_block == "baseline":  # the order stays, so the variable blocks stay the same
        assert variables == [t.get_text() for ax in _blocks(default)[1:] for t in ax.texts]
    plt.close(fig)
    plt.close(default)


def test_fade_writes_weak_values_in_grey_and_box_marks_the_strong_ones() -> None:
    table = _table()
    fig = plot_score_correlations(table)
    for ax in _blocks(fig):
        assert not [p for p in ax.patches if isinstance(p, Rectangle) and not p.get_fill()]
    grey = [t for ax in _blocks(fig) for t in ax.texts if to_hex(t.get_color()) == to_hex("0.55")]
    weak = table["p_fdr"] >= 0.05
    assert len(grey) == int(weak.sum())
    plt.close(fig)
    fig = plot_score_correlations(table, mark="box")
    boxes = [p for ax in _blocks(fig) for p in ax.patches if not p.get_fill()]
    assert len(boxes) == int((table["p_fdr"] < 0.05).sum())
    bold = [t for ax in _blocks(fig) for t in ax.texts if t.get_fontweight() == "bold"]
    assert len(bold) == len(boxes)
    plt.close(fig)


def test_a_score_block_alone_one_score_and_the_cluster_order() -> None:
    scores, _, variables, _ = _data()
    table = compute_score_correlations(scores)  # no variables and no changes
    fig = plot_score_correlations(table, order="cluster")
    (block,) = _blocks(fig)
    assert not [key for key in _cell_texts(block) if key[0] > key[1]]  # the lower half is empty
    r = table.set_index(["score", "with"])["r"]
    distance = np.ones((4, 4)) - np.eye(4)
    names = ["M1", "M2", "M3", "M4"]
    for (a, b), value in r.items():
        i, j = names.index(a), names.index(b)
        distance[i, j] = distance[j, i] = 1 - value
    expected = [names[i] for i in leaves_list(linkage(squareform(distance), method="average"))]
    assert [t.get_text() for t in block.get_yticklabels()] == expected
    plt.close(fig)
    one = plot_score_correlations(compute_score_correlations(scores[["M1"]], variables))
    assert len(_blocks(one)) == 1 and _blocks(one)[0].get_xlim()[1] == 4  # the variables only
    plt.close(one)


def test_many_cells_shrink_then_the_figure_grows_and_warns() -> None:
    rng = np.random.default_rng(3)
    scores = pd.DataFrame(rng.normal(size=(60, 30)), columns=[f"S{i}" for i in range(30)])
    variables = pd.DataFrame(rng.normal(size=(60, 40)), columns=[f"V{i}" for i in range(40)])
    table = compute_score_correlations(scores, variables)
    with pytest.warns(UserWarning, match="smaller than 4 mm"):
        fig = plot_score_correlations(table, values=False, colors=dict.fromkeys(scores, "grey"))
    assert fig.get_size_inches()[0] * 25.4 > 180
    plt.close(fig)


def test_figure_errors() -> None:
    table = _table()
    with pytest.raises(ValueError, match="no column"):
        plot_score_correlations(table.drop(columns="p_fdr"))
    with pytest.raises(ValueError, match="mark"):
        plot_score_correlations(table, mark="star")
    with pytest.raises(ValueError, match="order"):
        plot_score_correlations(table, order="random")
    with pytest.raises(ValueError, match="score_block must be"):
        plot_score_correlations(table, score_block="upper")
    with pytest.raises(ValueError, match="needs the score changes"):
        plot_score_correlations(compute_score_correlations(_data()[0]), score_block="change")
    one = compute_score_correlations(_data()[0][["M1"]])  # no pair: a notice
    fig = plot_score_correlations(one)
    assert [t.get_text() for t in fig.texts] == [
        "No correlation to show: give two or more scores, or variables."
    ]
    plt.close(fig)


# ---------------------------------------------------------------------------
# The workbook
# ---------------------------------------------------------------------------


def test_write_workbook_formats_p_values_counts_booleans_and_missing_values(tmp_path) -> None:
    table = _table()
    flags = pd.DataFrame(
        {
            "feature": ["a", "b"],
            "robust": [True, False],
            "missing": pd.array([1, None], dtype="Int64"),
            "p_value": [0.00001, 0.2],
        }
    )
    path = tmp_path / "book.xlsx"
    write_workbook({"cells": table, "flags": flags}, path)
    workbook = openpyxl.load_workbook(path)
    assert workbook.sheetnames == ["cells", "flags"]
    cells = workbook["cells"]
    header = [c.value for c in cells[1]]
    formats = {
        name: cells.cell(row=2, column=header.index(name) + 1).number_format for name in header
    }
    assert formats["r"] == "0.000" and formats["n"] == "0"
    assert formats["p"] in ("0.0000", "0.00E+00") and formats["p_fdr"] in ("0.0000", "0.00E+00")
    assert cells["A1"].fill.start_color.rgb.endswith("1F4E78")  # the header style of to_excel
    rows = [[c.value for c in row] for row in workbook["flags"].iter_rows(min_row=2)]
    assert rows[0][1] is True and rows[1][1] is False and rows[1][2] is None
    assert workbook["flags"]["D2"].number_format == "0.00E+00"


def test_names_on_the_diagonal_shrink_to_fit_and_a_fixed_size() -> None:
    rng = np.random.default_rng(4)
    names = ["A very long name of the first score", "Module 1234567", "M3"]
    scores = pd.DataFrame(rng.normal(size=(50, 3)), columns=names)
    fig = plot_score_correlations(compute_score_correlations(scores), figsize=(6.0, 5.0))
    assert [round(value, 1) for value in fig.get_size_inches()] == [6.0, 5.0]
    (block,) = _blocks(fig)
    diagonal = {
        t.get_text(): t.get_fontsize() for key, t in _cell_texts(block).items() if key[0] == key[1]
    }
    assert names[0] not in diagonal  # too long even at 4 pt: left out
    assert diagonal["Module 1234567"] < diagonal["M3"]  # smaller, so that it fits
    plt.close(fig)
