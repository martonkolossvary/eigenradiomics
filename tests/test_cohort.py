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
