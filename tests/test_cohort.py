"""Tests for baseline_table and plot_flow_diagram."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from eigenradiomics import baseline_table, plot_flow_diagram


def _patients() -> pd.DataFrame:
    """Four treated and five control patients; one row without a group, one without an age."""
    return pd.DataFrame(
        {
            "arm": [1, 1, 1, 1, 0, 0, 0, 0, 0, np.nan],
            "age": [50, 52, 61, 70, 40, 45, np.nan, 48, 55, 60],
            "female": [1, 0, 1, 1, 0, 0, 0, 1, 0, 1],
            "center": [1, 2, 2, 3, 1, 1, 2, 3, 3, 1],
        }
    )


def test_baseline_table_summaries_and_tests():
    table = baseline_table(
        _patients(),
        "arm",
        {"age": "Age", "female": "Female", "center": "Center"},
        group_labels={1: "Treated", 0: "Control"},
        categorical=["center"],
        decimals=2,
    )
    treated, control = "Treated (n = 4)", "Control (n = 5)"
    assert list(table.columns) == [
        "characteristic",
        "level",
        treated,
        control,
        "p_value",
        "test",
        "missing",
    ]

    age = table.iloc[0]
    assert age[treated] == "56.50 (51.50 to 63.25)"  # median and quartiles of 50, 52, 61, 70
    assert age["p_value"] == pytest.approx(
        stats.mannwhitneyu([50, 52, 61, 70], [40, 45, 48, 55]).pvalue
    )
    assert age["test"] == "Mann-Whitney U" and age["missing"] == 1

    female = table.iloc[1]
    assert (female[treated], female[control]) == ("3 (75.0)", "1 (20.0)")
    assert female["p_value"] == pytest.approx(stats.fisher_exact([[3, 1], [1, 4]]).pvalue)

    center = table[table["characteristic"] == "Center"]
    assert center["level"].tolist() == ["", "1", "2", "3"]
    assert center.iloc[0]["p_value"] == pytest.approx(
        stats.chi2_contingency([[1, 2, 1], [2, 1, 2]]).pvalue
    )
    assert center.iloc[1][[treated, control]].tolist() == ["1 (25.0)", "2 (40.0)"]


def test_baseline_table_errors():
    with pytest.raises(ValueError, match="not in data"):
        baseline_table(_patients(), "arm", ["height"])
    with pytest.raises(ValueError, match="at least two groups"):
        baseline_table(_patients().assign(arm=1), "arm", ["age"])


def test_flow_diagram(tmp_path):
    fig = plot_flow_diagram(
        [("100 patients", "10 left out: no images"), "90 patients"],
        {
            "Treated": [("50 patients", "2 left out: missing age"), "48 analysed"],
            "Control": ["40 patients, all analysed"],
        },
        title="Patients",
        path=tmp_path / "flow.png",
    )
    assert (tmp_path / "flow.png").exists()
    texts = [text.get_text() for text in fig.axes[0].texts]
    assert {"Treated", "Control", "Patients", "48 analysed"} <= set(texts)
    assert len(fig.axes[0].patches) == 7  # 5 step boxes and 2 side boxes

    single = plot_flow_diagram(["Only one box"])
    assert len(single.axes[0].patches) == 1
    side_end = plot_flow_diagram(
        [("90 patients", "5 left out")], {"A": ["40"], "B": [("45", "1 left out")]}
    )
    assert len(side_end.axes[0].patches) == 5
    with pytest.raises(ValueError, match="at least one step"):
        plot_flow_diagram([])


def test_flow_diagram_fits_the_page_and_fills_its_boxes(tmp_path):
    import matplotlib.pyplot as plt

    from eigenradiomics import _heatmap_layout as hl

    fig = plot_flow_diagram(
        [("300 patients screened", "12 left out: no baseline scan of enough quality"), "288"],
        {
            "Treated": [
                ("150 patients", "1 left out: follow-up scan images lost (core lab)"),
                "149",
            ],
            "Control": [("138 patients", "2 left out: missing covariate"), "136 analysed"],
        },
        title="Patients in the analysis",
    )
    width, height = (value * 25.4 for value in fig.get_size_inches())
    assert width <= 180.05 and height <= 170.05  # the full page
    texts = [t for t in fig.axes[0].texts if t.get_text()]
    assert {t.get_fontsize() for t in texts} == {7.0, 9.0}  # the type scale
    side = next(t for t in texts if t.get_text().startswith("1 left out"))
    first, rest = side.get_text().split("\n", 1)
    box = next(
        p
        for p in fig.axes[0].patches
        if p.get_x() <= side.get_position()[0] < p.get_x() + p.get_width()
        and p.get_y() <= side.get_position()[1] <= p.get_y() + p.get_height()
    )
    room = box.get_width() - 2 * 2.3  # the box width less its padding (mm)
    next_word = rest.split()[0]
    assert hl.text_width([f"{first} {next_word}"], 7.0) > room  # the line is full: no early wrap
    plt.close(fig)
    steps = [f"{100 - k} patients" for k in range(16)]
    with pytest.warns(UserWarning, match="more than the 170 mm"):
        tall = plot_flow_diagram(steps)
    plt.close(tall)
    fixed = plot_flow_diagram(["Only one box"], page=(120.0, 80.0))
    assert [round(v * 25.4, 1) for v in fixed.get_size_inches()] == [120.0, 80.0]
    plt.close(fixed)


def test_flow_diagram_trunk_takes_the_page_and_no_word_stands_alone():
    import matplotlib.pyplot as plt

    from tests.layout_checks import lone_words

    trunk = [
        ("412 patients screened in the trial", "21 left out: no baseline scan of enough quality"),
        ("391 patients with a baseline scan", "14 left out: follow-up images lost in transfer"),
        "365 patients in the primary analysis of the trial (a synthetic example)",
    ]
    branches = {
        "Treated": [("183 patients", "3 left out: no region at one or both visits"), "180"],
        "Control": [("182 patients", "2 left out: missing covariate"), "180 analysed"],
    }
    fig = plot_flow_diagram(trunk, branches)
    assert lone_words(fig) == []  # balanced lines: no word alone on the last line
    boxes = sorted(fig.axes[0].patches, key=lambda p: -p.get_y())  # top first
    trunk_box, branch_box = boxes[0], boxes[-1]
    assert trunk_box.get_width() > branch_box.get_width() + 10  # the trunk takes the page
    assert max(p.get_x() + p.get_width() for p in boxes) <= 176.5  # inside the page
    assert fig.get_size_inches()[1] * 25.4 <= 170.05
    plt.close(fig)
