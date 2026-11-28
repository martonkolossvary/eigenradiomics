"""Tests of BaseModuleReducer, the shared base of the feature-module reducers.

WGCNAReducer is the first subclass. ``tests/test_wgcna_golden.py`` checks that the
move of the module steps into the base class kept every WGCNA result.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import eigenradiomics
from eigenradiomics.reducers import BaseModuleReducer, BaseReducer

pytest.importorskip("PyWGCNA", reason="PyWGCNA not installed")

from eigenradiomics.reducers import WGCNAReducer  # noqa: E402
from tests.wgcna_golden_cases import CASE_PARAMS, make_case_data  # noqa: E402


def _fitted(case: str, **params: object) -> WGCNAReducer:
    """Fit WGCNAReducer on the training rows of a golden case."""
    X_fit, _ = make_case_data(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WGCNAReducer(**{**CASE_PARAMS[case], **params}).fit(X_fit)


def test_base_is_exported_and_abstract() -> None:
    assert eigenradiomics.BaseModuleReducer is BaseModuleReducer
    assert issubclass(BaseModuleReducer, BaseReducer)
    assert issubclass(WGCNAReducer, BaseModuleReducer)
    with pytest.raises(TypeError, match="abstract"):
        BaseModuleReducer()  # type: ignore[abstract]


@pytest.mark.parametrize("case", sorted(CASE_PARAMS))
def test_generic_getters_equal_the_wgcna_aliases(case: str) -> None:
    reducer = _fitted(case)
    assert reducer.get_module_assignments() == reducer.wgcna_get_module_assignments()
    assert reducer.get_module_sizes() == reducer.wgcna_get_module_sizes()
    for normalize in (True, False):
        generic = reducer.get_feature_importances(normalize=normalize)
        alias = reducer.wgcna_get_feature_importances(normalize=normalize)
        assert list(generic) == list(alias) == reducer.module_names_
        for module in generic:
            pd.testing.assert_frame_equal(generic[module], alias[module])


@pytest.mark.parametrize("case", sorted(CASE_PARAMS))
def test_module_labels_equal_the_colours_and_the_artifact_labels(case: str) -> None:
    reducer = _fitted(case)
    assert reducer.module_labels_ == reducer.module_colors_
    assert reducer.get_reduction_artifacts().cluster_labels.tolist() == reducer.module_labels_
    for module, positions in reducer.module_assignments_.items():
        assert {reducer.module_labels_[i] for i in positions} == {module}
    outside = np.setdiff1d(np.arange(len(reducer.module_labels_)), reducer.network_features_)
    assert all(reducer.module_labels_[i] == "grey" for i in outside)


def test_constant_features_are_grey() -> None:
    """The pairwise case has two constant columns and an all-NaN training column."""
    reducer = _fitted("pairwise")
    names = list(reducer.feature_names_in_)
    for name in ("pairwise_38", "pairwise_39", "pairwise_40"):
        assert reducer.module_labels_[names.index(name)] == "grey"


def test_refit_removes_the_attributes_of_the_previous_fit() -> None:
    reducer = _fitted("clear", store_tom=True)
    assert hasattr(reducer, "tom_")
    X_fit, _ = make_case_data("clear")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer.set_params(store_tom=False).fit(X_fit)
    assert not hasattr(reducer, "tom_")
    assert reducer.module_labels_ == reducer.module_colors_


def test_reducer_pickled_without_module_labels_gets_them_on_load() -> None:
    """A reducer pickled before ``module_labels_`` existed still gives its artifacts."""
    reducer = _fitted("clear")
    expected = reducer.get_reduction_artifacts().cluster_labels
    del reducer.module_labels_  # as in a reducer pickled by an older version
    restored = pickle.loads(pickle.dumps(reducer))
    assert restored.module_labels_ == restored.module_colors_
    pd.testing.assert_series_equal(restored.get_reduction_artifacts().cluster_labels, expected)
