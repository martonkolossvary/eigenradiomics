"""The correlations behind the feature similarity of the module reducers.

The parity tests with R (Kendall's tau-b and WGCNA ``bicor``) are in
``test_hierarchical_modules.py``. These tests check the properties of each method.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import kendalltau, rankdata

from eigenradiomics.reducers import HierarchicalModuleReducer, _modules
from eigenradiomics.reducers._modules import CORRELATION_METHODS, _feature_correlation
from tests.module_cases import fit_quietly, module_data


def test_kendall_is_tau_b_in_any_block_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """The matrix product equals SciPy tau-b, also with ties and with blocks of 5 values."""
    rng = np.random.default_rng(0)
    X = np.round(rng.normal(size=(40, 4)), 1)  # the rounded values tie
    expected = [[kendalltau(X[:, a], X[:, b])[0] for b in range(4)] for a in range(4)]
    np.testing.assert_allclose(_feature_correlation(X, "kendall", False), expected, atol=1e-12)
    monkeypatch.setattr(_modules, "_KENDALL_BLOCK", 5)
    np.testing.assert_allclose(_feature_correlation(X, "kendall", False), expected, atol=1e-12)


def test_gaussian_rank_is_the_pearson_r_of_the_normal_scores() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    scores = ndtri(rankdata(X, axis=0) / 51)
    r = _feature_correlation(X, "gaussian_rank", False)
    np.testing.assert_allclose(r, np.corrcoef(scores, rowvar=False), atol=1e-12)
    # A rank method: a monotone change of the features changes nothing.
    np.testing.assert_allclose(_feature_correlation(np.exp(X), "gaussian_rank", False), r)


def test_bicor_uses_pearson_for_a_feature_with_a_mad_of_zero() -> None:
    """More than half of the values are equal, so R uses Pearson ("individual" fallback)."""
    rng = np.random.default_rng(2)
    X = np.zeros((40, 2))
    X[:15] = rng.normal(size=(15, 2))
    expected = np.corrcoef(X, rowvar=False)
    np.testing.assert_allclose(_feature_correlation(X, "bicor", False), expected, atol=1e-12)


@pytest.mark.parametrize("method", ["spearman", "kendall", "bicor", "gaussian_rank"])
def test_one_shared_outlier_does_not_link_two_independent_features(method: str) -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2))
    X[0] = 25.0  # one patient with an extreme value of both features
    assert abs(_feature_correlation(X, "pearson", False)[0, 1]) > 0.7
    assert abs(_feature_correlation(X, method, False)[0, 1]) < 0.2


@pytest.mark.parametrize("method", CORRELATION_METHODS)
def test_pairwise_uses_the_shared_rows_of_each_pair(method: str) -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 4))
    X[:, 1] += X[:, 0]
    X[[2, 7], 0] = np.nan
    X[[7, 11, 12], 1] = np.nan
    r = _feature_correlation(X, method, True)
    shared = ~np.isnan(X[:, 0]) & ~np.isnan(X[:, 1])
    assert r[0, 1] == pytest.approx(_feature_correlation(X[shared][:, :2], method, False)[0, 1])
    assert r[2, 3] == pytest.approx(_feature_correlation(X[:, 2:], method, False)[0, 1])
    np.testing.assert_array_equal(np.diag(r), 1.0)
    np.testing.assert_array_equal(r, r.T)


@pytest.mark.parametrize("method", CORRELATION_METHODS)
def test_a_pair_without_variation_on_its_shared_rows_has_no_correlation(method: str) -> None:
    rng = np.random.default_rng(5)
    X = np.column_stack(
        [
            np.r_[rng.normal(size=5), np.full(5, np.nan)],  # values in rows 0-4 only
            np.r_[np.full(5, 2.0), rng.normal(size=5)],  # constant in rows 0-4
            rng.normal(size=10),
        ]
    )
    r = _feature_correlation(X, method, True)
    assert np.isnan(r[0, 1]) and np.isfinite(r[1, 2])


def test_a_robust_correlation_keeps_an_outlier_pair_out_of_the_modules() -> None:
    """Two noise features that share one extreme patient form a Pearson module only."""
    X, _, _ = module_data(seed=6)
    X.loc[0, ["f18", "f19"]] = 30.0  # f18 and f19 are noise features
    pearson = fit_quietly(HierarchicalModuleReducer(correlation_method="pearson"), X)
    assert {"f18", "f19"} in [set(m) for m in pearson.get_module_assignments().values()]
    for method in ("kendall", "bicor", "gaussian_rank"):
        robust = fit_quietly(HierarchicalModuleReducer(correlation_method=method), X)
        assert robust.module_labels_[18] == robust.module_labels_[19] == "grey"
