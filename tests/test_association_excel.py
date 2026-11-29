"""FeatureAssociationResult.to_excel: the default workbook, and the options for one clean sheet."""

from __future__ import annotations

import numpy as np
import openpyxl
import pandas as pd
import pytest

from eigenradiomics import (
    FeatureAssociationResult,
    baseline_table,
    compute_exposure_effects,
    compute_feature_associations,
)
from eigenradiomics._excel import write_styled_workbook
from eigenradiomics.feature_models import _association_number_format

TIERS = ["Univariable", "Adjusted"]  # not in alphabetical order
NAN = np.nan
# feature, effect, p_value, p_fdr, effect_without, p_fdr_without, then the expected flags
ROWS = [
    ("robust", 0.5, 0.001, 0.01, 0.4, 0.02, True, True),
    ("weak_without", 0.5, 0.002, 0.01, 0.2, 0.2, True, False),
    ("sign_flip", 0.5, 0.003, 0.01, -0.1, 0.01, True, False),
    ("not_significant", -0.1, 0.2, 0.3, -0.1, 0.4, False, False),
    ("failed_fit", NAN, NAN, NAN, NAN, NAN, None, None),
    ("failed_refit", -0.6, 0.0001, 0.001, NAN, NAN, True, None),
]


def _result(influence: bool = True, left_out: str = "p1") -> FeatureAssociationResult:
    """Two tiers with the rows of ROWS; a failed fit has no p-value and no refit."""
    records = [
        {
            "model": tier,
            "feature": feature,
            "status": "fit_failed" if np.isnan(p) else "ok",
            "effect": effect,
            "p_value": p,
            "p_fdr": fdr,
            "left_out": None if np.isnan(p) else left_out,
            "effect_without": without,
            "p_fdr_without": fdr_without,
        }
        for tier in TIERS
        for feature, effect, p, fdr, without, fdr_without, _, _ in ROWS
    ]
    table = pd.DataFrame(records)
    if not influence:
        table = table.drop(columns=["left_out", "effect_without", "p_fdr_without"])
    return FeatureAssociationResult(table=table, outcome_type="continuous", tiers=TIERS)


def _sheets(path) -> dict[str, list[list]]:
    """Each sheet as its rows of cell values, the header first."""
    workbook = openpyxl.load_workbook(path)
    return {ws.title: [[c.value for c in row] for row in ws.iter_rows()] for ws in workbook}


def _column(rows: list[list], name: str) -> list:
    position = rows[0].index(name)
    return [row[position] for row in rows[1:]]


def test_the_default_workbook_stays_the_same(tmp_path):
    rng = np.random.default_rng(0)
    n = 80
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["f0", "f1", "f2"])
    X["constant"] = 5.0  # a failed fit
    meta = pd.DataFrame({"age": rng.normal(60, 8, n)})
    meta["y"] = 2.0 * X["f0"] + 0.05 * meta["age"] + rng.normal(size=n)
    result = compute_feature_associations(X, meta["y"], adjust_for=["age"], covariate_data=meta)
    new, old = tmp_path / "new.xlsx", tmp_path / "old.xlsx"
    result.to_excel(new)
    sheets = {"associations": result.table, "top_hits": result.top_hits(per_panel=50)}
    write_styled_workbook(sheets, old, _association_number_format)  # the former to_excel

    def cells(path):
        workbook = openpyxl.load_workbook(path)
        return {
            ws.title: [
                [(c.value, c.number_format, c.font.b) for c in row] for row in ws.iter_rows()
            ]
            for ws in workbook
        }

    assert cells(new) == cells(old)
    assert list(cells(new)) == ["associations", "top_hits"]


def test_columns_choose_and_order_the_columns_of_both_sheets(tmp_path):
    path = tmp_path / "columns.xlsx"
    _result().to_excel(path, columns=["p_value", "feature", "model"])
    sheets = _sheets(path)
    assert sheets["associations"][0] == sheets["top_hits"][0] == ["p_value", "feature", "model"]
    assert len(sheets["associations"]) == 1 + 2 * len(ROWS)
    with pytest.raises(ValueError, match=r"not in the result table: \['ghost'\]"):
        _result().to_excel(tmp_path / "unknown.xlsx", columns=["feature", "ghost"])


def test_flags_mark_the_significant_and_the_robust_rows(tmp_path):
    path = tmp_path / "flags.xlsx"
    names = ["feature", "robust to one patient", "FDR < 0.05"]
    _result().to_excel(path, flags=True, tiers="Adjusted", top_hits_mode=None, columns=names)
    rows = _sheets(path)["associations"]
    assert rows[0] == names
    assert rows[1:] == [[feature, robust, fdr] for feature, *_, fdr, robust in ROWS]
    flags = [value for row in rows[1:] for value in row[1:]]
    assert all(value is None or isinstance(value, bool) for value in flags)  # not 0 or 1
    assert None in flags  # the failed fit and the failed refit give empty cells


def test_flags_without_the_influence_columns_and_with_other_settings(tmp_path):
    path = tmp_path / "plain.xlsx"
    _result(influence=False).to_excel(path, flags=True, alpha=0.1, top_hits_mode=None)
    header = _sheets(path)["associations"][0]
    assert header[-1] == "FDR < 0.1" and not any(str(name).startswith("robust") for name in header)
    with pytest.raises(ValueError, match="robust to one patient"):
        _result(influence=False).to_excel(
            tmp_path / "absent.xlsx", flags=True, columns=["robust to one patient"]
        )
    two = tmp_path / "two.xlsx"
    _result(left_out="p1, p7").to_excel(two, flags=True, top_hits_mode=None)
    assert _sheets(two)["associations"][0][-1] == "robust to 2 patients"


def test_the_influence_check_gives_the_robust_flag(tmp_path):
    rng = np.random.default_rng(1)
    n = 60
    exposure = pd.Series(rng.integers(0, 2, n), name="treated")
    followup = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    followup["a"] += 1.5 * exposure
    result = compute_exposure_effects(
        followup, exposure, model="followup", leave_out_influential=1
    )
    path = tmp_path / "influence.xlsx"
    result.to_excel(
        path, flags=True, top_hits_mode=None, columns=["feature", "robust to one patient"]
    )
    assert _sheets(path)["associations"][1:] == [["a", True], ["b", False]]


def test_no_top_hits_sheet_and_an_extra_sheet(tmp_path):
    rng = np.random.default_rng(2)
    patients = pd.DataFrame(
        {"treated": rng.integers(0, 2, 40), "age": rng.normal(60, 8, 40)}
    ).assign(center=rng.choice(["A", "B"], 40))
    labels = {"age": "Age, years", "center": "Center"}
    table_one = baseline_table(patients, "treated", labels, categorical=["center"])
    assert table_one["missing"].isna().any()  # pd.NA in a nullable column
    path = tmp_path / "extra.xlsx"
    _result().to_excel(path, top_hits_mode=None, extra_sheets={"Table 1": table_one})
    workbook = openpyxl.load_workbook(path)
    assert workbook.sheetnames == ["associations", "Table 1"]
    rows = _sheets(path)["Table 1"]
    assert rows[0] == list(table_one.columns) and len(rows) == 1 + len(table_one)
    assert _column(rows, "missing") == [0, 0, None, None]  # pd.NA gives an empty cell
    fill = workbook["associations"]["A1"].fill.start_color.rgb
    assert workbook["Table 1"]["A1"].fill.start_color.rgb == fill  # the same styling
    with_hits = tmp_path / "hits.xlsx"
    _result().to_excel(with_hits, extra_sheets={"Table 1": table_one})
    assert openpyxl.load_workbook(with_hits).sheetnames == ["associations", "top_hits", "Table 1"]
    with pytest.raises(ValueError, match="name of a result sheet"):
        _result().to_excel(tmp_path / "clash.xlsx", extra_sheets={"Top_Hits": table_one})


def test_sort_by_sorts_the_main_sheet(tmp_path):
    path = tmp_path / "sorted.xlsx"
    _result().to_excel(path, sort_by="p_value", tiers=["Adjusted"])
    sheets = _sheets(path)
    p_values = _column(sheets["associations"], "p_value")
    assert p_values == sorted(p for p in p_values if p is not None) + [None]  # empty values last
    assert _column(sheets["top_hits"], "feature")[0] == "failed_refit"
    both = tmp_path / "both.xlsx"
    _result().to_excel(both, sort_by=["model", "p_value"], top_hits_mode=None)
    rows = _sheets(both)["associations"]
    assert _column(rows, "model") == ["Univariable"] * len(ROWS) + ["Adjusted"] * len(ROWS)
    assert _column(rows, "feature")[:2] == ["failed_refit", "robust"]
    with pytest.raises(ValueError, match="not in the result table"):
        _result().to_excel(tmp_path / "unknown.xlsx", sort_by="ghost")


def test_tiers_keep_the_chosen_tiers_in_both_sheets(tmp_path):
    path = tmp_path / "tiers.xlsx"
    _result().to_excel(path, tiers=["Adjusted"])
    sheets = _sheets(path)
    assert set(_column(sheets["associations"], "model")) == {"Adjusted"}
    assert set(_column(sheets["top_hits"], "model")) == {"Adjusted"}
    with pytest.raises(ValueError, match=r"unknown tier\(s\) \['Model 9'\]"):
        _result().to_excel(tmp_path / "unknown.xlsx", tiers=["Adjusted", "Model 9"])
