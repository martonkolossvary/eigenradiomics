"""check_new_samples and embedding_quality."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from eigenradiomics import check_new_samples, embedding_quality
from eigenradiomics.reducers import HierarchicalModuleReducer, PCAReducer, PPCAReducer
from eigenradiomics.subtypes import SubtypeClusterer
from tests.module_cases import module_data


def _data(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    X, X_new, _ = module_data(seed=seed, n_new=20, rows=150)
    mean, sd = X.mean(), X.std()
    return (X - mean) / sd, (X_new - mean) / sd


def test_a_scanner_shift_is_flagged_and_typical_patients_are_not() -> None:
    Z, Z_new = _data()
    Z_new.iloc[:5] += 3.0  # five patients from a scanner that shifts every feature
    pca = PCAReducer(n_components=3).fit(Z)
    checks = check_new_samples(pca, Z, Z_new)
    assert list(checks.columns) == ["t2", "t2_limit", "q", "q_limit", "outside"]
    assert list(checks.index) == list(Z_new.index)
    assert checks["outside"].iloc[:5].all()
    assert checks["outside"].iloc[5:].sum() <= 2  # two limits at the 99% quantile


def test_t2_is_the_mahalanobis_distance_of_the_scores() -> None:
    Z, Z_new = _data(seed=1)
    pca = PCAReducer(n_components=3).fit(Z)
    reference = pca.transform(Z)
    centred = pca.transform(Z_new) - reference.mean(axis=0)
    expected = np.einsum(
        "ij,jk,ik->i", centred, np.linalg.inv(np.cov(reference, rowvar=False)), centred
    )
    checks = check_new_samples(pca, Z, Z_new)
    np.testing.assert_allclose(checks["t2"], expected)
    restored = pca.inverse_transform(pca.transform(Z_new))
    q = (((Z_new.to_numpy() - restored) / Z.std().to_numpy()) ** 2).mean(axis=1)
    np.testing.assert_allclose(checks["q"], q)


def test_a_reducer_without_inverse_transform_gives_only_t2() -> None:
    X, X_new, _ = module_data(seed=2, n_new=10, rows=120)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = HierarchicalModuleReducer(min_similarity=0.5, summary="medoid").fit(X)
    checks = check_new_samples(model, X, X_new)
    assert list(checks.columns) == ["t2", "t2_limit", "outside"]


def test_missing_values_use_the_observed_features() -> None:
    Z, Z_new = _data(seed=3)
    Z_new.iloc[0, :5] = np.nan
    Z_new.iloc[1] = np.nan  # a patient without values
    model = PPCAReducer(n_components=3).fit(Z)
    checks = check_new_samples(model, Z, Z_new)
    assert np.isfinite(checks["q"].iloc[0])
    assert np.isnan(checks["q"].iloc[1])
    assert not checks["outside"].iloc[1]


def test_a_clusterer_checks_the_distance_to_the_nearest_centre() -> None:
    Z, Z_new = _data(seed=4)
    scores = PCAReducer(n_components=3).fit(Z)
    train, new = scores.transform(Z), scores.transform(Z_new)
    new[:3] += 8.0
    clusterer = SubtypeClusterer(random_state=0).fit(train)  # n_clusters="auto"
    checks = check_new_samples(clusterer, train, new)
    assert list(checks.columns) == ["distance", "distance_limit", "outside"]
    np.testing.assert_allclose(checks["distance"], clusterer.transform(new).min(axis=1))
    assert checks["outside"].iloc[:3].all()


def test_the_seed_fixes_the_limits() -> None:
    Z, Z_new = _data(seed=5)
    pca = PCAReducer(n_components=2).fit(Z)
    first = check_new_samples(pca, Z, Z_new, random_state=7)
    pd.testing.assert_frame_equal(first, check_new_samples(pca, Z, Z_new, random_state=7))
    model = PCAReducer(n_components=2).fit(Z.to_numpy())
    arrays = check_new_samples(model, Z.to_numpy(), Z_new.to_numpy())
    assert list(arrays.index) == list(range(len(Z_new)))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cv": 1}, "cv must be"),
        ({"cv": True}, "cv must be"),
        ({"cv": 1000}, "cv must be"),
        ({"quantile": 1.0}, "quantile"),
        ({"quantile": 1}, "quantile"),
    ],
)
def test_parameter_errors(kwargs: dict, message: str) -> None:
    Z, Z_new = _data(seed=6)
    pca = PCAReducer(n_components=2).fit(Z)
    with pytest.raises(ValueError, match=message):
        check_new_samples(pca, Z, Z_new, **kwargs)


def test_a_model_without_scores_raises() -> None:
    noise = pd.DataFrame(np.random.default_rng(7).normal(size=(60, 6)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = HierarchicalModuleReducer().fit(noise)  # no module, no grey score
    with pytest.raises(ValueError, match="gives no scores"):
        check_new_samples(model, noise, noise)


# ---------------------------------------------------------------------------
# embedding_quality
# ---------------------------------------------------------------------------


def test_the_data_as_its_own_embedding_is_perfect() -> None:
    X = np.random.default_rng(8).normal(size=(80, 5))
    quality = embedding_quality(X, X)
    assert list(quality.index) == [
        "trustworthiness",
        "continuity",
        "neighbour_preservation",
        "distance_correlation",
    ]
    np.testing.assert_allclose(quality.to_numpy(), 1.0)


def test_a_random_embedding_scores_far_below_a_pca() -> None:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(100, 3)) @ rng.normal(size=(3, 12)) + rng.normal(
        scale=0.1, size=(100, 12)
    )
    good = embedding_quality(X, PCAReducer(n_components=3).fit_transform(X))
    bad = embedding_quality(X, rng.normal(size=(100, 2)))
    assert (good > 0.9).all()
    assert (bad < good).all() and bad["neighbour_preservation"] < 0.3


@pytest.mark.parametrize(
    ("Y", "kwargs", "message"),
    [
        (np.zeros((10, 2)), {}, "same rows"),
        (np.full((20, 2), np.nan), {}, "missing"),
        (np.zeros((20, 2)), {"n_neighbors": 10}, "n_neighbors"),
        (np.zeros((20, 2)), {"n_neighbors": 0}, "n_neighbors"),
    ],
)
def test_embedding_quality_errors(Y: np.ndarray, kwargs: dict, message: str) -> None:
    X = np.random.default_rng(10).normal(size=(20, 4))
    with pytest.raises(ValueError, match=message):
        embedding_quality(X, Y, **kwargs)
