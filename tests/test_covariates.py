"""CovariateAdjuster: remove known covariates, and the factors of control features (RUV-2)."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from eigenradiomics import CovariateAdjuster, SizeAdjuster
from eigenradiomics.reducers import PCAReducer

CONTROLS = ["ctrl0", "ctrl1", "ctrl2"]


def _data(seed: int = 0, n: int = 200) -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray]:
    """Features on size, biology and an unwanted factor; three controls follow only the last."""
    rng = np.random.default_rng(seed)
    index = [f"p{i}" for i in range(n)]
    size = pd.Series(rng.normal(size=n), index=index, name="log_volume")
    biology, unwanted = rng.normal(size=n), rng.normal(size=n)
    columns = {
        f"f{j}": 2 * size.to_numpy() * (j % 2)
        + 0.8 * biology
        + 0.6 * unwanted
        + rng.normal(scale=0.3, size=n)
        for j in range(8)
    }
    for name in CONTROLS:
        columns[name] = unwanted + rng.normal(scale=0.2, size=n)
    return pd.DataFrame(columns, index=index), size, biology, unwanted


def _corr(frame: pd.DataFrame, values: np.ndarray, columns: list[str]) -> float:
    return float(np.mean([abs(np.corrcoef(frame[c], values)[0, 1]) for c in columns]))


FEATURES = [f"f{j}" for j in range(8)]


def test_one_covariate_equals_the_size_adjuster_and_keeps_means() -> None:
    X, size, _, _ = _data()
    adjusted = CovariateAdjuster().fit_transform(X, covariates=size)
    expected = SizeAdjuster().fit(X, size).transform(X, size)
    np.testing.assert_allclose(adjusted.to_numpy(), expected.to_numpy(), atol=1e-10)
    np.testing.assert_allclose(adjusted.mean(), X.mean(), atol=1e-12)
    assert _corr(adjusted, size.to_numpy(), FEATURES) < 1e-10


def test_several_covariates_give_the_least_squares_slopes() -> None:
    X, size, _, _ = _data(seed=1)
    covariates = pd.DataFrame(
        {"log_volume": size, "kvp": np.random.default_rng(2).normal(size=len(X))}
    )
    adjuster = CovariateAdjuster().fit(X, covariates=covariates)
    design = np.column_stack([np.ones(len(X)), covariates - covariates.mean()])
    slopes = np.linalg.lstsq(design, X.to_numpy(), rcond=None)[0][1:].T
    np.testing.assert_allclose(adjuster.coef_, slopes, atol=1e-10)
    assert adjuster.term_names_ == ["log_volume", "kvp"]
    shuffled = covariates.sample(frac=1.0, random_state=3)  # aligned by index
    np.testing.assert_allclose(
        adjuster.transform(X, covariates=shuffled), adjuster.transform(X, covariates=covariates)
    )


def test_missing_values_use_the_observed_rows_and_stay_missing() -> None:
    X, size, _, _ = _data(seed=4)
    X.iloc[:20, 0] = np.nan
    X.iloc[:, 1] = np.nan
    X.iloc[0, 1] = 1.0  # one value: too few rows for a slope
    adjuster = CovariateAdjuster().fit(X, covariates=size)
    rows = X["f0"].notna()
    slope = np.polyfit(size[rows], X.loc[rows, "f0"], 1)[0]
    assert adjuster.coef_[0, 0] == pytest.approx(slope)
    adjusted = adjuster.transform(X, covariates=size)
    assert adjusted["f0"].isna().sum() == 20
    assert np.isnan(adjuster.coef_[1, 0]) and adjusted.iloc[0, 1] == 1.0  # unchanged


def test_control_features_remove_the_unwanted_factor_and_keep_the_biology() -> None:
    X, size, biology, unwanted = _data(seed=5)
    plain = CovariateAdjuster().fit_transform(X, covariates=size)
    adjuster = CovariateAdjuster(control_features=CONTROLS).fit(X, covariates=size)
    adjusted = adjuster.transform(X, covariates=size)
    assert adjuster.term_names_ == ["log_volume", "control_1"]
    assert _corr(plain, unwanted, FEATURES) > 0.4
    assert _corr(adjusted, unwanted, FEATURES) < 0.05
    assert _corr(adjusted, biology, FEATURES) > 0.85
    new, new_size, _, new_unwanted = _data(seed=6, n=80)  # new rows: their own controls
    adjusted_new = adjuster.transform(new, covariates=new_size)
    assert _corr(adjusted_new, new_unwanted, FEATURES) < 0.15


def test_control_features_alone_and_arrays_work() -> None:
    X, _, _, unwanted = _data(seed=7)
    adjuster = CovariateAdjuster(control_features=CONTROLS, n_control_factors=2).fit(X)
    assert adjuster.term_names_ == ["control_1", "control_2"]
    assert adjuster.control_loadings_.shape == (3, 2)
    arrays = CovariateAdjuster().fit(X.to_numpy(), covariates=unwanted)
    assert arrays.term_names_ == ["covariate_0"]
    assert isinstance(arrays.transform(X.to_numpy(), covariates=unwanted), np.ndarray)


def test_a_pipeline_routes_the_covariates() -> None:
    X, size, _, _ = _data(seed=8)
    with sklearn.config_context(enable_metadata_routing=True):
        adjuster = CovariateAdjuster().set_fit_request(covariates=True)
        adjuster = adjuster.set_transform_request(covariates=True)
        pipe = Pipeline([("adjust", adjuster), ("pca", PCAReducer(n_components=2))])
        scores = pipe.fit_transform(X, covariates=size)
        assert scores.shape == (len(X), 2)
        np.testing.assert_allclose(pipe.transform(X, covariates=size), scores)


def test_names_pickle_and_clone() -> None:
    X, size, _, _ = _data(seed=9)
    adjuster = CovariateAdjuster(control_features=CONTROLS).fit(X, covariates=size)
    assert list(adjuster.get_feature_names_out()) == list(X.columns)
    restored = pickle.loads(pickle.dumps(adjuster))
    pd.testing.assert_frame_equal(
        restored.transform(X, covariates=size), adjuster.transform(X, covariates=size)
    )
    assert clone(adjuster).get_params() == adjuster.get_params()


@pytest.mark.parametrize(
    ("params", "covariates", "message"),
    [
        ({}, None, "needs covariates or control_features"),
        ({}, "text", "numeric"),
        ({}, "nan", "missing"),
        ({}, "short", "rows"),
        ({}, "labels", "each row label"),
        ({"control_features": ["absent"]}, None, "unknown: absent"),
        ({"control_features": []}, None, "control_features must name"),
        ({"control_features": CONTROLS, "n_control_factors": 4}, None, "n_control_factors"),
    ],
)
def test_fit_errors(params: dict, covariates: object, message: str) -> None:
    X, size, _, _ = _data(seed=10)
    values = {
        None: None,
        "text": pd.Series(["a"] * len(X), index=X.index),
        "nan": size.where(size > 0),
        "short": size.to_numpy()[:10],
        "labels": size.reset_index(drop=True),
    }[covariates]
    with pytest.raises(ValueError, match=message):
        CovariateAdjuster(**params).fit(X, covariates=values)


def test_transform_needs_the_covariates_of_fit() -> None:
    X, size, _, _ = _data(seed=11)
    adjuster = CovariateAdjuster().fit(X, covariates=size)
    with pytest.raises(ValueError, match="needs the 1 covariate"):
        adjuster.transform(X)


def test_the_tags_allow_missing_values_also_for_old_scikit_learn() -> None:
    assert CovariateAdjuster()._get_tags()["allow_nan"] is True
    assert CovariateAdjuster().__sklearn_tags__().input_tags.allow_nan is True
