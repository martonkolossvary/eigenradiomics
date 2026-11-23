"""Tests of SizeAdjuster: removal of the linear size dependence of each feature."""

import numpy as np
import pandas as pd
import pytest

from eigenradiomics import SizeAdjuster


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    index = [f"p{i}" for i in range(200)]
    size = pd.Series(rng.normal(3, 0.8, 200), index=index)
    noise = rng.normal(0, 1, (200, 3))
    columns = {
        "follows_size": 2.0 * size + noise[:, 0],
        "negative": -0.5 * size + noise[:, 1],
        "free": noise[:, 2],
    }
    X = pd.DataFrame(columns, index=index)
    return X, size


def test_slopes_match_least_squares(data):
    X, size = data
    adjuster = SizeAdjuster().fit(X, size)
    table = adjuster.table_.set_index("feature")
    for feature in X.columns:
        slope, _ = np.polyfit(size, X[feature], 1)
        assert table.loc[feature, "slope"] == pytest.approx(slope, rel=1e-10)
        r = np.corrcoef(size, X[feature])[0, 1]
        assert table.loc[feature, "r"] == pytest.approx(r, rel=1e-10)
    assert table["n"].eq(200).all()
    assert table["center"].iloc[0] == pytest.approx(size.mean())


def test_adjusted_fit_rows_lose_size_and_keep_mean(data):
    X, size = data
    adjusted = SizeAdjuster().fit_transform(X, size)
    assert adjusted.corrwith(size).abs().max() < 1e-10
    pd.testing.assert_series_equal(adjusted.mean(), X.mean(), rtol=1e-10)
    # A feature with no size dependence gets a slope near 0.
    assert abs(SizeAdjuster().fit(X, size).table_.set_index("feature").loc["free", "slope"]) < 0.2


def test_later_visit_uses_its_own_size(data):
    X, size = data
    adjuster = SizeAdjuster().fit(X, size)
    later_size = size + 0.5
    later = X + 2.0 * 0.5 * np.array([1.0, -0.25, 0.0])  # the change that the size change predicts
    adjusted = adjuster.transform(later, later_size)
    slopes = adjuster.table_.set_index("feature")["slope"]
    expected = later - np.outer(later_size - adjuster.table_["center"].iloc[0], slopes)
    np.testing.assert_allclose(adjusted.to_numpy(), expected.to_numpy())
    # The predicted change disappears up to the error of the fitted slope.
    change = adjusted - adjuster.transform(X, size)
    assert change["follows_size"].abs().max() < 0.1


def test_missing_values_use_own_rows_and_give_nan(data):
    X, size = data
    X = X.copy()
    X.iloc[:50, 0] = np.nan
    size = size.copy()
    size.iloc[-10:] = np.nan
    adjuster = SizeAdjuster().fit(X, size)
    table = adjuster.table_.set_index("feature")
    assert table.loc["follows_size", "n"] == 140
    assert table.loc["free", "n"] == 190
    rows = X["follows_size"].notna() & size.notna()
    assert table.loc["follows_size", "center"] == pytest.approx(size[rows].mean())
    adjusted = adjuster.transform(X, size)
    assert adjusted.iloc[-10:].isna().all().all()
    assert adjusted["follows_size"].iloc[:50].isna().all()


def test_size_aligns_by_index(data):
    X, size = data
    shuffled = size.sample(frac=1, random_state=1)
    a = SizeAdjuster().fit_transform(X, size)
    b = SizeAdjuster().fit_transform(X, shuffled)
    pd.testing.assert_frame_equal(a, b)


def test_too_few_rows_or_constant_size_give_nan():
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, np.nan], "b": [1.0, 2.0, 3.0, 4.0]})
    adjuster = SizeAdjuster().fit(X, pd.Series([1.0, 2.0, 3.0, 4.0]))
    assert np.isnan(adjuster.table_["slope"].iloc[0])
    assert adjuster.transform(X, pd.Series([1.0, 2.0, 3.0, 4.0]))["a"].isna().all()
    flat = SizeAdjuster().fit(X, pd.Series([2.0, 2.0, 2.0, 2.0]))
    assert flat.table_["slope"].isna().all()


def test_errors(data):
    X, size = data
    with pytest.raises(ValueError, match="fit before"):
        SizeAdjuster().transform(X, size)
    adjuster = SizeAdjuster().fit(X, size)
    with pytest.raises(ValueError, match="lacks 1 fitted"):
        adjuster.transform(X.drop(columns="free"), size)
    with pytest.raises(TypeError):
        SizeAdjuster().fit(X.to_numpy(), size)
    with pytest.raises(ValueError, match="duplicate"):
        SizeAdjuster().fit(pd.concat([X, X.iloc[:1]]), size)
