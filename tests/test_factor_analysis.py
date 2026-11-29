"""FactorAnalysisReducer, Horn's parallel analysis and compare_components.

The parity test compares with R 4.5.2 ``stats::factanal`` and ``varimax`` on the
stored input ``features_a`` (see ``dev/reference/r_reference.R``).
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import FactorAnalysis
from sklearn.utils.estimator_checks import parametrize_with_checks

from eigenradiomics import compare_components
from eigenradiomics.reducers import FactorAnalysisReducer, PCAReducer
from eigenradiomics.reducers._factor import _parallel_analysis
from tests.module_cases import R_REFERENCE, reference_features


def _z(X: np.ndarray) -> np.ndarray:
    """z-scores with the population SD: their covariance is the correlation matrix."""
    return (X - X.mean(axis=0)) / X.std(axis=0)


def _factor_data(seed: int = 0, n: int = 200, noise: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Three planted factors of four features each; feature 3 also loads on factor 2."""
    rng = np.random.default_rng(seed)
    loadings = np.zeros((12, 3))
    for k in range(3):
        loadings[4 * k : 4 * k + 4, k] = rng.uniform(0.6, 0.9, 4)
    loadings[3, 1] = 0.4
    X = rng.normal(size=(n, 3)) @ loadings.T + rng.normal(scale=noise, size=(n, 12))
    return _z(X), loadings


def test_factor_analysis_equals_r_factanal() -> None:
    """Uniquenesses and varimax loadings equal R (factanal; varimax, normalize = FALSE)."""
    X = _z(reference_features("features_a").to_numpy())
    entry = R_REFERENCE["features"]["features_a"]["factanal"]
    unrotated = FactorAnalysisReducer(n_components=4, rotation=None).fit(X)
    np.testing.assert_allclose(unrotated.noise_variance_, entry["uniquenesses"], atol=1e-4)
    rotated = FactorAnalysisReducer(n_components=4).fit(X)
    np.testing.assert_allclose(rotated.noise_variance_, entry["uniquenesses"], atol=1e-4)
    expected = pd.DataFrame(entry["varimax_loadings"], index=rotated.feature_names_in_)
    agreement, table = compare_components(rotated, expected)
    assert agreement["mean_congruence"] > 0.9999
    for row in table.itertuples():
        ours = rotated.components_[list(rotated.get_feature_names_out()).index(row.first)]
        np.testing.assert_allclose(
            ours, np.sign(row.congruence) * expected[row.second].to_numpy(), atol=1e-3
        )


def test_promax_equals_r_promax() -> None:
    """Promax loadings and factor correlations equal R (stats::promax, m = 4)."""
    X = _z(reference_features("features_a").to_numpy())
    entry = R_REFERENCE["features"]["features_a"]["factanal"]
    fa = FactorAnalysisReducer(n_components=4, rotation="promax").fit(X)
    np.testing.assert_allclose(fa.noise_variance_, entry["uniquenesses"], atol=1e-4)
    expected = pd.DataFrame(entry["promax_loadings"], index=fa.feature_names_in_)
    agreement, table = compare_components(fa, expected)
    assert agreement["mean_congruence"] > 0.9999
    names = list(fa.get_feature_names_out())
    match = {names.index(r.first): (r.second, np.sign(r.congruence)) for r in table.itertuples()}
    phi = np.asarray(entry["promax_correlations"])
    for i, (j, sign_i) in match.items():
        np.testing.assert_allclose(fa.components_[i], sign_i * expected[j].to_numpy(), atol=1e-3)
        for m, (other, sign_m) in match.items():
            assert fa.factor_correlations_[i, m] == pytest.approx(
                sign_i * sign_m * phi[j, other], abs=1e-3
            )


def test_promax_finds_correlated_factors_and_keeps_the_fit() -> None:
    rng = np.random.default_rng(8)
    factors = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=2000)
    loadings = np.zeros((10, 2))
    loadings[:5, 0], loadings[5:, 1] = 0.8, 0.7
    X = _z(factors @ loadings.T + rng.normal(scale=0.5, size=(2000, 10)))
    promax = FactorAnalysisReducer(n_components=2, rotation="promax").fit(X)
    unrotated = FactorAnalysisReducer(n_components=2, rotation=None).fit(X)
    assert promax.factor_correlations_[0, 1] == pytest.approx(0.5, abs=0.1)
    assert np.sort(np.abs(promax.components_), axis=0)[0].max() < 0.15  # one factor per feature
    np.testing.assert_array_equal(
        FactorAnalysisReducer(n_components=2).fit(X).factor_correlations_, np.eye(2)
    )
    # The scores of the correlated factors give the same reconstruction as the unrotated fit.
    restored = promax.inverse_transform(promax.transform(X))
    np.testing.assert_allclose(
        restored, unrotated.inverse_transform(unrotated.transform(X)), atol=1e-8
    )
    one = FactorAnalysisReducer(n_components=1, rotation="promax").fit(X)
    np.testing.assert_array_equal(one.factor_correlations_, np.eye(1))  # nothing to rotate


def test_the_planted_factors_come_back_with_a_simple_structure() -> None:
    X, truth = _factor_data()
    fa = FactorAnalysisReducer(n_components=3).fit(X)
    agreement, _ = compare_components(fa, pd.DataFrame(truth, index=fa.feature_names_in_))
    assert agreement["mean_congruence"] > 0.95
    home = np.abs(fa.components_).argmax(axis=0)  # the factor of each feature
    assert [len(set(home[4 * k : 4 * k + 4])) for k in range(3)] == [1, 1, 1]
    sums = (fa.components_**2).sum(axis=1)
    assert np.all(np.diff(sums) <= 0)  # sorted by the sum of squared loadings
    peaks = fa.components_[np.arange(3), np.abs(fa.components_).argmax(axis=1)]
    assert (peaks > 0).all()  # the largest abs(loading) of each factor is positive


@pytest.mark.parametrize("rotation", [None, "varimax", "quartimax"])
def test_scores_are_the_scikit_learn_posterior_means(rotation: str | None) -> None:
    X, _ = _factor_data(seed=1)
    ours = FactorAnalysisReducer(n_components=3, rotation=rotation).fit(X)
    theirs = FactorAnalysis(
        n_components=3, rotation=rotation, svd_method="lapack", tol=1e-8, max_iter=10000
    ).fit(X)
    scores = pd.DataFrame(ours.transform(X)), pd.DataFrame(theirs.transform(X))
    agreement, _ = compare_components(*scores)
    assert agreement["mean_congruence"] > 0.999999
    restored = ours.inverse_transform(ours.transform(X))
    np.testing.assert_allclose(restored, ours.transform(X) @ ours.components_ + ours.mean_)


def test_parallel_analysis_keeps_the_planted_factors() -> None:
    X, _ = _factor_data(seed=2)
    fa = FactorAnalysisReducer(random_state=0).fit(X)
    assert fa.n_components_ == 3
    table = fa.parallel_table_
    assert list(table.columns) == ["component", "eigenvalue", "threshold_95", "kept"]
    assert table["kept"].tolist() == [True] * 3 + [False] * 9
    noise = np.random.default_rng(3).normal(size=(100, 8))
    k, _ = _parallel_analysis(noise, 50, 0)
    assert k == 1  # at least one component, also without structure


def test_parallel_analysis_skips_constant_features_and_takes_missing_values() -> None:
    X, _ = _factor_data(seed=4)
    X = np.column_stack([X, np.ones(len(X))])
    X[np.random.default_rng(5).random(X.shape) < 0.05] = np.nan
    X[:, -1] = 1.0
    k, table = _parallel_analysis(X, 30, 0)
    assert k == 3 and len(table) == 12


def test_a_dataframe_gives_names_artifacts_and_pickle() -> None:
    X, _ = _factor_data(seed=6)
    frame = pd.DataFrame(X, columns=[f"f{j}" for j in range(12)])
    fa = FactorAnalysisReducer(n_components=2).set_output(transform="pandas").fit(frame)
    scores = fa.transform(frame)
    assert list(scores.columns) == ["fa_0", "fa_1"]
    importances = fa.get_reduction_artifacts().feature_importances
    assert list(importances.columns) == ["component_0", "component_1", "importance"]
    restored = pickle.loads(pickle.dumps(fa))
    np.testing.assert_array_equal(restored.transform(frame), scores)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"n_components": 0}, "n_components"),
        ({"n_components": 13}, "n_components"),
        ({"n_components": "auto"}, "n_components"),
        ({"n_components": True}, "n_components"),
        ({"rotation": "oblimin"}, "rotation"),
    ],
)
def test_invalid_parameters_raise(params: dict, message: str) -> None:
    X, _ = _factor_data(seed=7)
    with pytest.raises(ValueError, match=message):
        FactorAnalysisReducer(**params).fit(X)


@parametrize_with_checks(
    [
        FactorAnalysisReducer(n_components=1),
        FactorAnalysisReducer(random_state=0),
        FactorAnalysisReducer(rotation="promax", random_state=0),
    ]
)
def test_scikit_learn_estimator_checks(estimator, check) -> None:
    check(estimator)


# ---------------------------------------------------------------------------
# compare_components
# ---------------------------------------------------------------------------


def test_compare_components_matches_sign_and_order() -> None:
    rng = np.random.default_rng(8)
    first = pd.DataFrame(rng.normal(size=(10, 3)), index=[f"x{i}" for i in range(10)])
    second = -first[[2, 0, 1]]  # reordered and flipped
    second.columns = ["c", "a", "b"]
    agreement, table = compare_components(first, second)
    assert table["second"].tolist() == ["a", "b", "c"]
    np.testing.assert_allclose(table["congruence"], -1.0)
    assert agreement == {
        "mean_congruence": pytest.approx(1.0),
        "n_pairs": 3,
        "n_features": 10,
        "n_components_first": 3,
        "n_components_second": 3,
    }


def test_compare_components_of_two_fits_with_other_numbers_of_components() -> None:
    X, _ = _factor_data(seed=9)
    pca = PCAReducer(n_components=4).fit(X)
    fa = FactorAnalysisReducer(n_components=3, rotation=None).fit(X)
    agreement, table = compare_components(fa, pca)
    assert agreement["n_pairs"] == 3 and len(table) == 3
    assert table["first"].tolist() == ["fa_0", "fa_1", "fa_2"]


def test_compare_components_warns_for_features_in_one_solution_and_errors() -> None:
    first = pd.DataFrame({"a": [1.0, 0.0, 0.5]}, index=["x", "y", "z"])
    second = pd.DataFrame({"b": [1.0, 0.0, 0.2]}, index=["x", "y", "w"])
    with pytest.warns(UserWarning, match=r"2 feature\(s\) are in one solution only"):
        agreement, _ = compare_components(first, second)
    assert agreement["n_features"] == 2
    with pytest.raises(ValueError, match="no feature in common"):
        compare_components(first, pd.DataFrame({"b": [1.0]}, index=["q"]))
    with pytest.raises(ValueError, match="first must be a fitted reducer"):
        compare_components([1, 2], second)
    with pytest.raises(ValueError, match="repeated feature"):
        compare_components(pd.DataFrame({"a": [1.0, 2.0]}, index=["x", "x"]), second)
