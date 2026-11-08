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
