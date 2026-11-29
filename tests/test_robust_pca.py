"""RobustPCAReducer: spherical principal components (Locantore et al. 1999).

The parity test compares with R ``rrcov::PcaLocantore`` on the stored input
``features_a`` (see ``dev/reference/r_reference.R``).
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks

from eigenradiomics.reducers import PCAReducer, RobustPCAReducer
from tests.module_cases import R_REFERENCE, reference_features


def test_robust_pca_equals_r_pca_locantore() -> None:
    X = reference_features("features_a")
    entry = R_REFERENCE["features"]["features_a"]["pca_locantore"]
    model = RobustPCAReducer(n_components=4).fit(X)
    np.testing.assert_allclose(model.scale_, entry["scale"], rtol=1e-12)
    np.testing.assert_allclose(model.center_, entry["center"], atol=1e-9)
    np.testing.assert_allclose(model.components_.T, entry["loadings"], atol=1e-8)
    np.testing.assert_allclose(model.explained_variance_, entry["eigenvalues"], rtol=1e-8)
    np.testing.assert_allclose(model.transform(X), entry["scores"], atol=1e-8)


def test_outlying_patients_turn_pca_but_not_robust_pca() -> None:
    rng = np.random.default_rng(0)
    axis = np.r_[np.ones(5), np.zeros(5)] / np.sqrt(5)
    X = 3 * rng.normal(size=(200, 1)) * axis + rng.normal(scale=0.5, size=(200, 10))
    away = np.r_[np.zeros(5), np.ones(5)] / np.sqrt(5)
    X[:10] = 25 * away + rng.normal(scale=0.5, size=(10, 10))  # 5% of the patients, far away
    pca_axis = PCAReducer(n_components=1).fit(X).components_[0]
    robust_axis = RobustPCAReducer(n_components=1).fit(X).components_[0]
    assert abs(pca_axis @ axis) < 0.5  # PCA turns towards the outliers
    assert abs(robust_axis @ axis) / np.linalg.norm(robust_axis) > 0.95


def test_a_feature_with_a_mad_of_zero_is_scaled_by_its_sd() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 4))
    X[:70, 1] = 0.0  # more than half of the patients share one value
    X[:, 2] = 3.0  # constant
    model = RobustPCAReducer().fit(X)
    assert model.scale_[1] == pytest.approx(X[:, 1].std())
    assert model.scale_[2] == 1.0
    assert model.n_components_ == 3  # the constant feature adds no direction
    np.testing.assert_allclose(model.components_[:, 2], 0.0, atol=1e-12)


def test_new_patients_and_the_round_trip() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 6)) @ rng.normal(size=(6, 6))
    model = RobustPCAReducer().fit(X[:60])
    new = X[60:]
    expected = (new - model.center_) / model.scale_ @ model.components_.T
    np.testing.assert_allclose(model.transform(new), expected)
    np.testing.assert_allclose(model.inverse_transform(model.transform(new)), new, atol=1e-10)
    assert model.explained_variance_ratio_.sum() == pytest.approx(1.0)
    assert np.all(np.diff(model.explained_variance_) <= 0)
    peaks = model.components_[np.arange(6), np.abs(model.components_).argmax(axis=1)]
    assert (peaks > 0).all()


def test_identical_rows_give_zero_scores() -> None:
    X = np.tile([1.0, 2.0, 3.0], (5, 1))
    model = RobustPCAReducer().fit(X)
    assert model.n_iter_ == 1
    np.testing.assert_array_equal(model.transform(X), 0.0)


def test_a_dataframe_gives_names_artifacts_and_pickle() -> None:
    frame = pd.DataFrame(np.random.default_rng(4).normal(size=(50, 5)), columns=list("abcde"))
    model = RobustPCAReducer(n_components=2).set_output(transform="pandas").fit(frame)
    assert list(model.transform(frame).columns) == ["robust_pca_0", "robust_pca_1"]
    importances = model.get_reduction_artifacts().feature_importances
    assert list(importances.columns) == ["component_0", "component_1", "importance"]
    restored = pickle.loads(pickle.dumps(model))
    pd.testing.assert_frame_equal(restored.transform(frame), model.transform(frame))


@pytest.mark.parametrize("n_components", [0, 6, 2.5, True, "parallel"])
def test_invalid_n_components_raise(n_components: object) -> None:
    X = np.random.default_rng(5).normal(size=(30, 5))
    with pytest.raises(ValueError, match="n_components"):
        RobustPCAReducer(n_components=n_components).fit(X)


@parametrize_with_checks([RobustPCAReducer(), RobustPCAReducer(n_components=1)])
def test_scikit_learn_estimator_checks(estimator, check) -> None:
    check(estimator)
