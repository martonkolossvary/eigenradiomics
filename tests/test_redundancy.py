"""Tests for RedundantFeatureRemover."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from eigenradiomics import FeatureScoreSelector, RedundantFeatureRemover


def _X() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, np.nan],
            "b": [1.0, 2.0, 3.0, np.nan],  # copy of a, with the gap in the same row
            "c": [1.0, 2.0, 3.0, 4.0],  # a has a gap where c has 4, so c is no copy
            "d": [7.0, 7.0, 7.0, np.nan],  # constant
            "e": [-0.0, 1.0, 2.0, 3.0],
            "f": [0.0, 1.0, 2.0, 3.0],  # copy of e: -0.0 matches 0.0
            "g": [np.nan] * 4,  # no values
        }
    )


def test_decisions_name_constants_and_copies():
    remover = RedundantFeatureRemover().fit(_X())
    decisions = remover.decisions_.set_index("feature")
    assert decisions["reason"].to_dict() == {
        "a": "passed",
        "b": "copy",
        "c": "passed",
        "d": "constant",
        "e": "passed",
        "f": "copy",
        "g": "constant",
    }
    assert decisions.loc["b", "copy_of"] == "a" and decisions.loc["f", "copy_of"] == "e"
    assert decisions["copy_of"].isna().sum() == 5
    assert list(remover.get_feature_names_out()) == ["a", "c", "e"]


def test_transform_keeps_the_fitted_columns_on_new_rows():
    remover = RedundantFeatureRemover().fit(_X())
    later = _X() * 2  # other values: the fit decides, not the new rows
    assert list(remover.transform(later).columns) == ["a", "c", "e"]
    with pytest.raises(ValueError, match="missing 1 kept feature"):
        remover.transform(later.drop(columns="c"))


def test_switches():
    assert list(RedundantFeatureRemover(constant=False).fit(_X()).get_feature_names_out()) == [
        "a",
        "c",
        "d",
        "e",
        "g",
    ]
    assert list(RedundantFeatureRemover(copies=False).fit(_X()).get_feature_names_out()) == [
        "a",
        "b",
        "c",
        "e",
        "f",
    ]


def test_a_copy_of_a_constant_column_is_constant():
    X = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]})
    assert RedundantFeatureRemover().fit(X).decisions_["reason"].tolist() == [
        "constant",
        "constant",
    ]


def test_in_a_pipeline_after_a_score_selector():
    X = _X()
    pipe = Pipeline(
        [
            (
                "icc",
                FeatureScoreSelector(
                    pd.Series({"a": 0.95, "b": 0.95, "c": 0.5}), threshold=0.9, on_missing="drop"
                ),
            ),
            ("redundant", RedundantFeatureRemover()),
        ]
    ).fit(X)
    assert list(pipe.transform(X).columns) == ["a"]


def test_input_checks():
    with pytest.raises(ValueError, match="DataFrame"):
        RedundantFeatureRemover().fit(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="duplicate column names"):
        RedundantFeatureRemover().fit(pd.DataFrame([[1.0, 2.0]], columns=["a", "a"]))
    fitted = RedundantFeatureRemover().fit(_X())
    with pytest.raises(ValueError, match="DataFrame"):
        fitted.transform(np.zeros((2, 7)))


def test_affine_copies_are_straight_line_functions_with_the_same_gaps():
    a = np.array([1.0, 2.0, 4.0, 7.0, 11.0, np.nan])
    X = pd.DataFrame(
        {
            "a": a,
            "b": 2 * a + 3,  # straight line, same gap
            "c": 1 - 0.5 * a,  # straight line with a negative slope
            "d": a**2,  # monotone, not a straight line
            "e": np.append(2 * a[:-1] + 3, 99.0),  # straight line, but a value in a's gap
            "f": [1.0, 2.0, np.nan, np.nan, np.nan, np.nan],  # two values only
            "g": [5.0, 9.0, np.nan, np.nan, np.nan, np.nan],  # a line through f, but 2 rows
        }
    )
    assert RedundantFeatureRemover().fit(X).decisions_["reason"].tolist() == ["passed"] * 7
    decisions = RedundantFeatureRemover(affine_copies=True).fit(X).decisions_.set_index("feature")
    assert decisions["reason"].to_dict() == {
        "a": "passed",
        "b": "affine_copy",
        "c": "affine_copy",
        "d": "passed",
        "e": "passed",
        "f": "passed",
        "g": "passed",
    }
    assert decisions.loc["b", "copy_of"] == "a" and decisions.loc["c", "copy_of"] == "a"


def test_an_exact_copy_keeps_its_own_reason_with_affine_copies():
    X = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [1.0, 2.0, 4.0], "c": [3.0, 5.0, 9.0]})
    reasons = RedundantFeatureRemover(affine_copies=True).fit(X).decisions_["reason"].tolist()
    assert reasons == ["passed", "copy", "affine_copy"]


def test_near_constant_follows_the_caret_rule():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "rare": [0.0] * 97 + [1.0, 2.0, 3.0],  # ratio 97, 3% distinct
            "two_codes": [0.0] * 96 + [1.0] * 4,  # ratio 24, 2% distinct
            "balanced": [0.0] * 50 + [1.0] * 50,  # ratio 1
            "common_but_varied": [0.0] * 97 + list(rng.normal(size=3)),  # ratio 97, 4% distinct
            "continuous": rng.normal(size=100),  # 100% distinct
            "noisy_zeros": [0.0] * 60 + [1e-32] * 37 + [0.5, 0.7, 0.9],  # rounding noise
        }
    )
    X.loc[0, "rare"] = np.nan  # a gap: the rule uses the values present
    reasons = RedundantFeatureRemover(near_constant=True).fit(X).decisions_["reason"].tolist()
    assert reasons == [
        "near_constant",
        "near_constant",
        "passed",
        "near_constant",
        "passed",
        "near_constant",  # 1e-32 counts as 0, so the ratio is 97 and not 60/37
    ]
    looser = RedundantFeatureRemover(near_constant=True, freq_ratio=30).fit(X)
    assert looser.decisions_["reason"].tolist()[1] == "passed"  # ratio 24 is below 30
    assert RedundantFeatureRemover().fit(X).decisions_["reason"].eq("passed").all()
