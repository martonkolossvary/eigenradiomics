"""PPCAReducer: probabilistic PCA fitted by EM on the observed values."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.estimator_checks import parametrize_with_checks

from eigenradiomics import compare_components
from eigenradiomics.reducers import PPCAReducer
from tests.module_cases import R_REFERENCE, reference_features


def _data(seed: int = 0, n: int = 300, p: int = 20, k: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k)) @ rng.normal(size=(k, p)) + rng.normal(scale=0.5, size=(n, p))
    return (X - X.mean(axis=0)) / X.std(axis=0)


def _with_missing(X: np.ndarray, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    missing = np.random.default_rng(seed).random(X.shape) < share
    return np.where(missing, np.nan, X), missing


def test_complete_data_give_the_maximum_likelihood_solution() -> None:
    """Tipping and Bishop: W spans the leading eigenvectors; s2 is the mean of the others."""
    X = _data()
    model = PPCAReducer(n_components=3).fit(X)
    values, vectors = np.linalg.eigh(np.cov(X, rowvar=False, bias=True))
    values, vectors = values[::-1], vectors[:, ::-1]
    sigma2 = values[3:].mean()
    assert model.noise_variance_ == pytest.approx(sigma2, rel=1e-8)
    norms = (model.components_**2).sum(axis=1)
    np.testing.assert_allclose(norms, values[:3] - sigma2, rtol=1e-6)
    directions = model.components_ / np.sqrt(norms)[:, None]
    np.testing.assert_allclose(np.abs(directions @ vectors[:, :3]), np.eye(3), atol=1e-6)


def test_scores_are_the_posterior_means() -> None:
    X = _data(seed=1)
    model = PPCAReducer(n_components=3).fit(X)
    W = model.components_.T
    M = W.T @ W + model.noise_variance_ * np.eye(3)
    expected = (X - model.mean_) @ W @ np.linalg.inv(M)
    np.testing.assert_allclose(model.transform(X), expected, atol=1e-10)
    row = X[:1].copy()
    row[0, :8] = np.nan  # a new patient with 8 missing features
    Wo = W[8:]
    Mo = Wo.T @ Wo + model.noise_variance_ * np.eye(3)
    expected_row = (row[0, 8:] - model.mean_[8:]) @ Wo @ np.linalg.inv(Mo)
    np.testing.assert_allclose(model.transform(row)[0], expected_row, atol=1e-10)


def test_missing_values_keep_the_loadings_and_impute_better_than_the_mean() -> None:
    X = _data(seed=2)
    X_missing, missing = _with_missing(X, 0.15, seed=3)
    complete = PPCAReducer(n_components=3).fit(X)
    model = PPCAReducer(n_components=3).fit(X_missing)
    agreement, _ = compare_components(complete, model)
    assert agreement["mean_congruence"] > 0.98
    filled = model.impute(X_missing)
    np.testing.assert_array_equal(filled[~missing], X[~missing])  # observed values stay
    error = np.sqrt(np.mean((filled[missing] - X[missing]) ** 2))
    assert error < 0.6 * np.sqrt(np.mean(X[missing] ** 2))  # well below mean filling


BLOCKS = {f"feature_{j}": "a" if j < 10 else "b" for j in range(20)}


@pytest.mark.parametrize("noise", ["shared", "feature", "block"])
def test_the_log_likelihood_never_falls_over_the_iterations(noise: str) -> None:
    X_missing, _ = _with_missing(_data(seed=4), 0.2, seed=5)
    values = []
    for max_iter in (2, 5, 10, 40):
        model = PPCAReducer(n_components=3, noise=noise, groups=BLOCKS, max_iter=max_iter, tol=0.0)
        with pytest.warns(ConvergenceWarning, match="did not converge"):
            values.append(model.fit(X_missing))
    likelihoods = [model.log_likelihood_ for model in values]
    assert likelihoods == sorted(likelihoods)


def test_feature_noise_equals_r_factanal() -> None:
    """noise="feature" is maximum-likelihood factor analysis: R factanal, features_a."""
    X = reference_features("features_a").to_numpy()
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    entry = R_REFERENCE["features"]["features_a"]["factanal"]
    model = PPCAReducer(n_components=4, noise="feature", tol=1e-12, max_iter=10000).fit(X)
    np.testing.assert_allclose(model.noise_variance_, entry["uniquenesses"], atol=1e-4)
    loadings = np.asarray(entry["varimax_loadings"])  # W W' does not depend on the rotation
    np.testing.assert_allclose(
        model.components_.T @ model.components_, loadings @ loadings.T, atol=1e-3
    )


def test_block_noise_finds_the_noise_of_each_block_and_scores_a_missing_block() -> None:
    rng = np.random.default_rng(11)
    names = list(BLOCKS)
    noise = np.where(np.arange(20) < 10, 0.1, 1.0)  # block a is clean, block b is noisy
    X = rng.normal(size=(400, 2)) @ rng.normal(size=(2, 20)) + rng.normal(
        size=(400, 20)
    ) * np.sqrt(noise)
    frame = pd.DataFrame(X, columns=names)
    model = PPCAReducer(n_components=2, noise="block", groups=BLOCKS).fit(frame)
    assert (
        np.unique(model.noise_variance_[:10]).size
        == np.unique(model.noise_variance_[10:]).size
        == 1
    )
    assert model.noise_variance_[0] == pytest.approx(0.1, rel=0.2)
    assert model.noise_variance_[10] == pytest.approx(1.0, rel=0.2)
    assert model.log_likelihood_ > PPCAReducer(n_components=2).fit(frame).log_likelihood_
    # A patient without block b gets scores from block a alone, close to the full scores.
    full = model.transform(frame)
    partial = model.transform(frame.assign(**dict.fromkeys(names[10:], np.nan)))
    assert min(np.corrcoef(full[:, c], partial[:, c])[0, 1] for c in range(2)) > 0.95


def test_parallel_analysis_dataframes_impute_and_pickle() -> None:
    X_missing, _ = _with_missing(_data(seed=6), 0.1, seed=7)
    frame = pd.DataFrame(X_missing, columns=[f"f{j}" for j in range(20)])
    model = PPCAReducer(random_state=0).set_output(transform="pandas").fit(frame)
    assert model.n_components_ == 3 and model.parallel_table_["kept"].sum() == 3
    assert list(model.transform(frame).columns) == ["ppca_0", "ppca_1", "ppca_2"]
    filled = model.impute(frame)
    assert isinstance(filled, pd.DataFrame) and not filled.isna().any().any()
    importances = model.get_reduction_artifacts().feature_importances
    assert list(importances.columns)[-1] == "importance"
    restored = pickle.loads(pickle.dumps(model))
    pd.testing.assert_frame_equal(restored.transform(frame), model.transform(frame))


def test_a_row_without_values_gets_zero_scores() -> None:
    X = _data(seed=8)
    model = PPCAReducer(n_components=2).fit(X)
    np.testing.assert_array_equal(model.transform(np.full((1, 20), np.nan)), 0.0)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"n_components": 20}, "below the number of features"),
        ({"n_components": 0}, "n_components"),
        ({"max_iter": 0}, "max_iter"),
        ({"noise": "diagonal"}, "noise must be"),
        ({"noise": "block"}, "needs groups"),
        ({"noise": "block", "groups": {"feature_0": "a"}}, "no block for 19 feature"),
    ],
)
def test_invalid_parameters_raise(params: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PPCAReducer(**params).fit(_data(seed=9))


def test_a_feature_without_values_raises() -> None:
    X = _data(seed=10)
    X[:, 4] = np.nan
    with pytest.raises(ValueError, match=r"1 feature\(s\) have no value"):
        PPCAReducer(n_components=2).fit(X)


@parametrize_with_checks([PPCAReducer(n_components=1)])
def test_scikit_learn_estimator_checks(estimator, check) -> None:
    check(estimator)


def test_the_tags_allow_missing_values_also_for_old_scikit_learn() -> None:
    assert PPCAReducer()._get_tags()["allow_nan"] is True
    assert PPCAReducer().__sklearn_tags__().input_tags.allow_nan is True
