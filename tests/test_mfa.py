"""MFAReducer (multiple factor analysis) and make_groupwise_reducer."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks

from eigenradiomics.reducers import HierarchicalModuleReducer, MFAReducer, PCAReducer
from eigenradiomics.reducers._mfa import make_groupwise_reducer
from tests.module_cases import fit_quietly, module_data


def _two_blocks(seed: int = 0, n: int = 200) -> tuple[pd.DataFrame, dict[str, str]]:
    """A big texture block (50 features) and a small shape block (5), each with its own signal."""
    rng = np.random.default_rng(seed)
    big = rng.normal(size=(n, 1)) + rng.normal(scale=0.7, size=(n, 50))
    small = rng.normal(size=(n, 1)) + rng.normal(scale=0.7, size=(n, 5))
    names = [f"t{i}" for i in range(50)] + [f"s{i}" for i in range(5)]
    groups = {name: "Texture" if name.startswith("t") else "Shape" for name in names}
    return pd.DataFrame(np.hstack([big, small]), columns=names), groups


def _z(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame - frame.mean()) / frame.std(ddof=0)


def test_each_weighted_block_has_a_first_eigenvalue_of_one() -> None:
    X, groups = _two_blocks()
    mfa = MFAReducer(groups, n_components=3).fit(X)
    Z = _z(X)
    for block, weight in mfa.block_weights_.items():
        columns = [name for name, group in groups.items() if group == block]
        first = np.linalg.svd(Z[columns].to_numpy() * weight, compute_uv=False)[0] ** 2 / len(X)
        assert first == pytest.approx(1.0)
    assert 1.0 <= mfa.eigenvalues_[0] <= 2.0  # from 1 to the number of blocks


def test_a_big_block_no_longer_controls_the_first_component() -> None:
    X, groups = _two_blocks(seed=1)
    pca = PCAReducer(n_components=1).fit(_z(X))
    texture = [name for name, group in groups.items() if group == "Texture"]
    assert (pca.components_[0][: len(texture)] ** 2).sum() > 0.99  # PCA: texture only
    mfa = MFAReducer(groups, n_components=2).fit(X)
    shares = mfa.block_contributions_
    assert list(shares.index) == ["Texture", "Shape"]
    np.testing.assert_allclose(shares.sum(axis=0), 100.0)
    assert shares.loc["Shape", ["mfa_0", "mfa_1"]].sum() > 80  # both blocks shape the first two


def test_one_block_is_a_pca_of_z_scores_and_the_round_trip_is_exact() -> None:
    X, groups = _two_blocks(seed=2)
    one = MFAReducer(n_components=3).fit(X)
    pca = PCAReducer(n_components=3).fit(_z(X))
    for j in range(3):
        r = np.corrcoef(one.transform(X)[:, j], pca.transform(_z(X))[:, j])[0, 1]
        assert abs(r) == pytest.approx(1.0)
    full = MFAReducer(groups, n_components=55).fit(X)
    np.testing.assert_allclose(full.inverse_transform(full.transform(X)), X.to_numpy(), atol=1e-10)


def test_correlations_artifacts_names_and_pickle() -> None:
    X, groups = _two_blocks(seed=3)
    mfa = MFAReducer(groups, n_components=2).set_output(transform="pandas").fit(X)
    scores = mfa.transform(X)
    assert list(scores.columns) == ["mfa_0", "mfa_1"]
    r = np.corrcoef(X["t0"], scores["mfa_0"])[0, 1]
    assert mfa.correlations_.loc["t0", "mfa_0"] == pytest.approx(r)
    importances = mfa.get_reduction_artifacts().feature_importances
    assert list(importances.columns) == ["component_0", "component_1", "importance"]
    peaks = mfa.components_[np.arange(2), np.abs(mfa.components_).argmax(axis=1)]
    assert (peaks > 0).all()
    restored = pickle.loads(pickle.dumps(mfa))
    pd.testing.assert_frame_equal(restored.transform(X), scores)


def test_the_number_of_components_stops_at_the_rank_and_constant_features_work() -> None:
    X, groups = _two_blocks(seed=4, n=6)
    X["s0"] = 3.0  # a constant feature keeps scale 1
    mfa = MFAReducer(groups, n_components=40).fit(X)
    assert mfa.n_components_ <= 5  # six rows: rank 5 after centring
    assert np.isfinite(mfa.transform(X)).all()


def test_parallel_analysis_of_the_weighted_blocks() -> None:
    X, groups = _two_blocks(seed=8)
    mfa = MFAReducer(groups, n_components="parallel", random_state=0).fit(X)
    assert mfa.n_components_ == 2  # one signal in each block
    table = mfa.parallel_table_
    assert table["kept"].sum() == 2
    np.testing.assert_allclose(table["eigenvalue"][:2], mfa.eigenvalues_)
    assert MFAReducer(groups, n_components=2).fit(X).parallel_table_ is None


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"n_components": 0}, "n_components"),
        ({"n_components": "auto"}, "n_components"),
        ({"n_components": 2.5}, "n_components"),
        ({"groups": {"t0": "Texture"}}, "no block for 54 feature"),
    ],
)
def test_invalid_parameters_raise(params: dict, message: str) -> None:
    X, _ = _two_blocks(seed=5)
    with pytest.raises(ValueError, match=message):
        MFAReducer(**params).fit(X)


def test_extra_names_in_groups_are_ignored() -> None:
    X, groups = _two_blocks(seed=6)
    mfa = MFAReducer({**groups, "absent": "Other"}, n_components=2).fit(X)
    assert list(mfa.block_weights_.index) == ["Texture", "Shape"]


@parametrize_with_checks([MFAReducer(n_components=1)])
def test_scikit_learn_estimator_checks(estimator, check) -> None:
    check(estimator)


def test_a_groupwise_reducer_fits_one_reducer_per_block() -> None:
    X, _, truth = module_data(seed=7)
    groups = {name: f"block{module % 2}" for name, module in zip(X.columns, truth, strict=True)}
    pca = make_groupwise_reducer(PCAReducer(n_components=1), groups).set_output(transform="pandas")
    scores = pca.fit_transform(X)
    assert list(scores.columns) == ["block0__pca_0", "block1__pca_0"]
    modules = make_groupwise_reducer(HierarchicalModuleReducer(min_similarity=0.5), groups)
    fit_quietly(modules, X)
    fitted = modules.named_transformers_["block0"]
    members = {
        feature for features in fitted.get_module_assignments().values() for feature in features
    }
    assert members <= {name for name, block in groups.items() if block == "block0"}
