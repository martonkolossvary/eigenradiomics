"""ICAReducer: FastICA with the Icasso-type stability over bootstrap runs."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.estimator_checks import parametrize_with_checks

from eigenradiomics import compare_components
from eigenradiomics.reducers import ICAReducer


def _mixed(sources: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Mix the sources into ten features with a little noise; return the z-scores and the mixing.

    The mixing comes back on the scale of the z-scores.
    """
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(10, sources.shape[1]))
    X = sources @ mixing.T + rng.normal(scale=0.2, size=(len(sources), 10))
    scale = X.std(axis=0)
    return (X - X.mean(axis=0)) / scale, mixing / scale[:, None]


def _non_normal(seed: int, n: int = 300) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [rng.laplace(size=n), rng.uniform(-1.7, 1.7, n), rng.exponential(size=n) - 1]
    )


def test_non_normal_sources_come_back_and_are_stable() -> None:
    X, mixing = _mixed(_non_normal(0), seed=1)
    ica = ICAReducer(n_components=3, random_state=0).fit(X)
    assert ica.n_converged_ == 20
    agreement, _ = compare_components(ica, pd.DataFrame(mixing, index=ica.feature_names_in_))
    assert agreement["mean_congruence"] > 0.95
    assert (ica.stability_ > 0.95).all()
    scores = ica.transform(X)
    np.testing.assert_allclose(scores.var(axis=0), 1.0, atol=1e-6)  # unit variance
    np.testing.assert_allclose(np.corrcoef(scores.T), np.eye(3), atol=1e-6)


def test_normal_sources_are_less_stable_than_a_non_normal_one() -> None:
    """Two normally distributed sources can rotate into each other from sample to sample."""
    rng = np.random.default_rng(2)
    sources = np.column_stack([rng.laplace(size=300), rng.normal(size=(300, 2))])
    X, _ = _mixed(sources, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ica = ICAReducer(n_components=3, random_state=0).fit(X)
    scores = ica.transform(X)
    kurtosis = ((scores - scores.mean(axis=0)) ** 4).mean(axis=0) - 3.0
    laplace = int(np.argmax(kurtosis))
    others = np.delete(ica.stability_, laplace)
    assert ica.stability_[laplace] > others.max()


def test_order_sign_round_trip_and_the_seed() -> None:
    X, _ = _mixed(_non_normal(4), seed=5)
    ica = ICAReducer(random_state=6).fit(X)
    sums = (ica.components_**2).sum(axis=1)
    assert np.all(np.diff(sums) <= 0)  # sorted by explained variance
    peaks = ica.components_[np.arange(3), np.abs(ica.components_).argmax(axis=1)]
    assert (peaks > 0).all()
    scores = ica.transform(X)
    np.testing.assert_allclose(ica.inverse_transform(scores), scores @ ica.components_ + ica.mean_)
    again = ICAReducer(random_state=6).fit(X)
    np.testing.assert_array_equal(again.components_, ica.components_)
    np.testing.assert_array_equal(again.stability_, ica.stability_)


def test_runs_that_do_not_converge_give_one_warning_with_a_count() -> None:
    X, _ = _mixed(_non_normal(7), seed=8)
    with pytest.warns(ConvergenceWarning, match=r"5 of 5 FastICA run\(s\) did not converge"):
        ica = ICAReducer(n_components=3, n_runs=5, max_iter=1, random_state=0).fit(X)
    assert ica.n_converged_ == 0


def test_a_dataframe_gives_names_artifacts_and_pickle() -> None:
    X, _ = _mixed(_non_normal(9), seed=10)
    frame = pd.DataFrame(X, columns=[f"f{j}" for j in range(10)])
    ica = ICAReducer(n_components=2, random_state=0).set_output(transform="pandas").fit(frame)
    scores = ica.transform(frame)
    assert list(scores.columns) == ["ica_0", "ica_1"]
    importances = ica.get_reduction_artifacts().feature_importances
    assert list(importances.columns) == ["component_0", "component_1", "importance"]
    restored = pickle.loads(pickle.dumps(ica))
    np.testing.assert_array_equal(restored.transform(frame), scores)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"n_components": 0}, "n_components"),
        ({"n_components": 11}, "n_components"),
        ({"n_runs": 0}, "n_runs"),
        ({"n_runs": 2.5}, "n_runs"),
        ({"n_runs": True}, "n_runs"),
    ],
)
def test_invalid_parameters_raise(params: dict, message: str) -> None:
    X, _ = _mixed(_non_normal(11), seed=12)
    with pytest.raises(ValueError, match=message):
        ICAReducer(**params).fit(X)


@parametrize_with_checks([ICAReducer(n_components=1, n_runs=3, random_state=0)])
def test_scikit_learn_estimator_checks(estimator, check) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        check(estimator)
