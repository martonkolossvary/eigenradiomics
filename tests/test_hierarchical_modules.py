"""Tests of HierarchicalModuleReducer and the shared parts of the module reducers.

The parity tests compare with R 4.5.2: ``hclust``, ``cutree`` and ``cor`` on the
stored inputs in ``tests/data/reference`` (see ``dev/reference/r_reference.R``).
"""

from __future__ import annotations

import json
import pickle
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import eigenradiomics  # noqa: E402
from eigenradiomics.analysis import compute_module_membership, identify_hub_features  # noqa: E402
from eigenradiomics.artifacts import PairedReductionResult  # noqa: E402
from eigenradiomics.plotting import plot_clustered_heatmap  # noqa: E402
from eigenradiomics.reducers import BaseModuleReducer, HierarchicalModuleReducer  # noqa: E402
from eigenradiomics.reducers._modules import _feature_similarity  # noqa: E402

REFERENCE_DIR = Path(__file__).resolve().parent / "data" / "reference"
R_REFERENCE = json.loads((REFERENCE_DIR / "r_reference.json").read_text())
FEATURE_SETS = ("features_a", "features_b")
# R hclust method -> SciPy linkage method ("mcquitty" is WPGMA).
R_LINKAGE = {
    "average": "average",
    "complete": "complete",
    "single": "single",
    "mcquitty": "weighted",
}


def _features(name: str) -> pd.DataFrame:
    return pd.read_csv(REFERENCE_DIR / f"{name}.csv")


def _same_partition(a: list, b: list) -> bool:
    """True when two label lists make the same groups (the label values can differ)."""
    pairs = set(zip(a, b, strict=True))
    return len(pairs) == len(set(a)) == len(set(b))


def _partition(reducer: HierarchicalModuleReducer) -> set[frozenset[str]]:
    return {frozenset(members) for members in reducer.get_module_assignments().values()}


def _r_settings(**params: object) -> HierarchicalModuleReducer:
    """The settings of the R reference: 1 - abs(Pearson r), and every cluster is a module."""
    return HierarchicalModuleReducer(
        correlation_method="pearson", similarity="absolute", min_module_size=1, **params
    )


def _module_data(
    seed: int = 0,
    sizes: tuple[int, ...] = (8, 6, 4),
    noise: int = 3,
    rows: int = 60,
    n_new: int = 0,
    signed: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Features in planted modules (loadings 0.85 to 0.97), then noise features.

    Returns the training rows, the new rows and the planted module of each feature
    (-1 for a noise feature).
    """
    rng = np.random.default_rng(seed)
    n = rows + n_new
    blocks, truth = [], []
    for module, size in enumerate(sizes):
        factor = rng.standard_normal(n)
        loading = rng.uniform(0.85, 0.97, size)
        if signed:
            loading = loading * rng.choice([-1.0, 1.0], size)
        noise_part = rng.standard_normal((n, size)) * np.sqrt(1.0 - loading**2)
        blocks.append(factor[:, None] * loading + noise_part)
        truth += [module] * size
    blocks.append(rng.standard_normal((n, noise)))
    truth += [-1] * noise
    X = pd.DataFrame(np.hstack(blocks), columns=[f"f{j:02d}" for j in range(len(truth))])
    X_new = X.iloc[rows:].reset_index(drop=True)
    return X.iloc[:rows].reset_index(drop=True), X_new, np.asarray(truth)


def _fit(X: pd.DataFrame, **params: object) -> HierarchicalModuleReducer:
    """Fit with the warnings silenced (the noise features are grey)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return HierarchicalModuleReducer(**params).fit(X)


# ---------------------------------------------------------------------------
# Parity with R
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("r_method", sorted(R_LINKAGE))
def test_tree_heights_equal_r_hclust_heights(name: str, r_method: str) -> None:
    """The merge heights equal the sorted heights of R hclust (tolerance 1e-12)."""
    reducer = _r_settings(linkage_method=R_LINKAGE[r_method]).fit(_features(name))
    expected = R_REFERENCE["features"][name]["hclust"][r_method]["heights"]
    np.testing.assert_allclose(np.sort(reducer.linkage_[:, 2]), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("r_method", sorted(R_LINKAGE))
@pytest.mark.parametrize("height", ["0.3", "0.5", "0.7"])
def test_height_cut_equals_r_cutree_by_height(name: str, r_method: str, height: str) -> None:
    """cut="height" gives the partition of R cutree(hclust(d), h = height)."""
    reducer = _r_settings(
        linkage_method=R_LINKAGE[r_method], cut="height", min_similarity=1.0 - float(height)
    ).fit(_features(name))
    expected = R_REFERENCE["features"][name]["hclust"][r_method]["cutree_h"][height]
    assert _same_partition(reducer.module_labels_, expected)


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("r_method", sorted(R_LINKAGE))
@pytest.mark.parametrize("k", range(2, 9))
def test_n_modules_cut_equals_r_cutree_by_k(name: str, r_method: str, k: int) -> None:
    """cut="n_modules" gives the partition of R cutree(hclust(d), k)."""
    reducer = _r_settings(linkage_method=R_LINKAGE[r_method], cut="n_modules", n_modules=k).fit(
        _features(name)
    )
    expected = R_REFERENCE["features"][name]["hclust"][r_method]["cutree_k"][str(k)]["labels"]
    assert _same_partition(reducer.module_labels_, expected)
    assert len(reducer.module_names_) == k


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("pairwise", [False, True])
def test_similarity_equals_r_cor(name: str, method: str, pairwise: bool) -> None:
    """D = 1 - S equals R 1 - abs(cor(X, method)) within 1e-12, on both code paths."""
    X = _features(name).to_numpy()
    S, D, n_undefined = _feature_similarity(X, method, "absolute", pairwise)
    expected = np.asarray(R_REFERENCE["features"][name][f"{method}_distance"])
    np.testing.assert_allclose(D, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(S, 1.0 - expected, rtol=0, atol=1e-12)
    assert n_undefined == 0


# ---------------------------------------------------------------------------
# The shared parts
# ---------------------------------------------------------------------------


def test_similarity_transforms_and_distance_rules() -> None:
    rng = np.random.default_rng(1)
    base = rng.standard_normal(30)
    X = np.column_stack([base, base + rng.standard_normal(30), -base + rng.standard_normal(30)])
    r = np.corrcoef(X, rowvar=False)
    off = ~np.eye(3, dtype=bool)
    expected = {"absolute": np.abs(r), "signed": (1.0 + r) / 2.0, "positive": np.maximum(r, 0.0)}
    for similarity, values in expected.items():
        S, D, _ = _feature_similarity(X, "pearson", similarity, False)
        np.testing.assert_allclose(S[off], values[off], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.diag(S), 1.0)
        np.testing.assert_array_equal(np.diag(D), 0.0)
        np.testing.assert_array_equal(D, D.T)
        np.testing.assert_allclose(D, 1.0 - S, rtol=0, atol=1e-15)
        assert D.min() >= 0.0 and D.max() <= 1.0
    S_positive, _, _ = _feature_similarity(X, "pearson", "positive", False)
    assert S_positive[0, 2] == 0.0  # a negative correlation gives no similarity


def test_recovers_planted_modules_and_names_them_by_size() -> None:
    X, _, truth = _module_data()
    reducer = HierarchicalModuleReducer(min_similarity=0.5)
    with pytest.warns(UserWarning, match=r"3 feature\(s\) are in no module"):
        reducer.fit(X)
    assert _same_partition(reducer.module_labels_, truth.tolist())
    assert reducer.module_names_ == ["M1", "M2", "M3"]
    assert reducer.get_module_sizes() == {"M1": 8, "M2": 6, "M3": 4}
    assert reducer.n_components_ == 3


def test_equal_sizes_take_the_input_order() -> None:
    X, _, _ = _module_data(seed=2, sizes=(4, 6, 4), noise=0)
    assignments = _fit(X, min_similarity=0.5).get_module_assignments()
    assert assignments["M1"] == [f"f{j:02d}" for j in range(4, 10)]
    assert assignments["M2"] == ["f00", "f01", "f02", "f03"]
    assert assignments["M3"] == ["f10", "f11", "f12", "f13"]


def test_representative_is_the_module_medoid() -> None:
    X, _, _ = _module_data(seed=3)
    reducer = _fit(X, min_similarity=0.5, store_similarity=True)
    network = list(reducer.feature_names_in_[reducer.network_features_])
    D = 1.0 - reducer.similarity_
    for module, members in reducer.get_module_assignments().items():
        idx = [network.index(feature) for feature in members]
        sums = D[np.ix_(idx, idx)].sum(axis=1)
        assert reducer.representatives_[module] == members[int(np.argmin(sums))]


def test_representative_candidates_limit_the_choice() -> None:
    X, _, _ = _module_data(seed=4)  # M1 = f00-f07, M2 = f08-f13, M3 = f14-f17
    reducer = HierarchicalModuleReducer(
        min_similarity=0.5, representative_candidates=["f05", "f06", "f09", "not_a_feature"]
    )
    with pytest.warns(UserWarning) as record:
        reducer.fit(X)
    messages = [str(item.message) for item in record]
    assert any("1 representative candidate(s) are not input features" in m for m in messages)
    assert any("1 module(s) have no representative candidate" in m for m in messages)
    assert reducer.representatives_["M1"] in {"f05", "f06"}
    assert reducer.representatives_["M2"] == "f09"
    assert reducer.representatives_["M3"] in {"f14", "f15", "f16", "f17"}


def test_medoid_summary_scores_the_z_scored_representative() -> None:
    X, X_new, _ = _module_data(seed=5, n_new=10)
    reducer = _fit(X, min_similarity=0.5, summary="medoid")
    Y = reducer.transform(X_new)
    for col, module in enumerate(reducer.module_names_):
        rep = reducer.representatives_[module]
        expected = (X_new[rep] - X[rep].mean()) / X[rep].std(ddof=1)
        np.testing.assert_allclose(Y[:, col], expected, rtol=1e-12, atol=1e-12)
    importances = reducer.get_feature_importances()["M1"]
    assert importances["feature"].iloc[0] == reducer.representatives_["M1"]
    assert importances["importance"].iloc[0] == 1.0
    with pytest.raises(NotImplementedError, match="medoid"):
        reducer.inverse_transform(Y)


def test_first_component_correlates_positively_with_the_representative() -> None:
    X, _, _ = _module_data(seed=6, signed=True)
    reducer = _fit(X, min_similarity=0.5, n_module_components=2)
    Y = reducer.transform(X)
    col = 0
    for module in reducer.module_names_:
        loadings = reducer.module_loadings_[module]
        assert np.corrcoef(Y[:, col], X[reducer.representatives_[module]])[0, 1] > 0
        col += loadings.shape[1] if loadings.ndim == 2 else 1
    assert col == reducer.n_components_


@pytest.mark.parametrize("n_components", [1, 2])
def test_representative_rule_flips_the_first_component(n_components: int) -> None:
    """With a negative representative, the first eigengene turns to its sign."""
    rng = np.random.default_rng(31)
    loading = np.array([0.97, -0.9, -0.9, -0.9, -0.9])  # f0 is the hub feature
    values = rng.standard_normal(80)[:, None] * loading
    values += rng.standard_normal((80, 5)) * np.sqrt(1.0 - loading**2)
    X = pd.DataFrame(values, columns=[f"f{j}" for j in range(5)])
    params = {"min_similarity": 0.5, "n_module_components": n_components}
    reducer = HierarchicalModuleReducer(**params, representative_candidates=["f1"]).fit(X)
    assert reducer.representatives_ == {"M1": "f1"}
    assert np.corrcoef(reducer.transform(X)[:, 0], X["f1"])[0, 1] > 0
    hub = HierarchicalModuleReducer(**params, orient_eigengenes="hub_feature").fit(X)
    assert np.corrcoef(hub.transform(X)[:, 0], X["f1"])[0, 1] < 0


def test_grey_score_of_constant_features_only() -> None:
    X, _, _ = _module_data(seed=32, noise=0)
    X["const"] = 2.0
    reducer = _fit(X, min_similarity=0.5, include_grey=True)
    assert reducer.module_names_ == ["M1", "M2", "M3", "grey"]
    grey = reducer.module_summary_.set_index("module").loc["grey"]
    assert grey["representative"] == "const"
    assert np.isnan(grey["variance_explained"])
    assert np.isnan(grey["mean_similarity"])


def test_inverse_transform_rebuilds_the_module_features() -> None:
    X, _, _ = _module_data(seed=33)
    reducer = _fit(X, min_similarity=0.5)
    rebuilt = reducer.inverse_transform(reducer.transform(X))
    assert rebuilt.shape == X.shape
    for members in reducer.module_assignments_.values():
        for j in members:
            assert np.corrcoef(rebuilt[:, j], X.iloc[:, j])[0, 1] > 0.8


def test_module_summary_describes_each_module() -> None:
    X, _, _ = _module_data(seed=7)
    reducer = _fit(X, min_similarity=0.5, store_similarity=True)
    summary = reducer.module_summary_
    assert list(summary.columns) == [
        "module",
        "size",
        "representative",
        "variance_explained",
        "mean_similarity",
        "center",
    ]
    assert summary["module"].tolist() == reducer.module_names_
    assert dict(zip(summary["module"], summary["size"], strict=True)) == reducer.get_module_sizes()
    representatives = dict(zip(summary["module"], summary["representative"], strict=True))
    assert representatives == reducer.representatives_
    assert summary["center"].isna().all()
    network = list(reducer.feature_names_in_[reducer.network_features_])
    for row in summary.itertuples():
        idx = [network.index(f) for f in reducer.get_module_assignments()[row.module]]
        block = reducer.similarity_[np.ix_(idx, idx)]
        expected = block[~np.eye(len(idx), dtype=bool)].mean()
        assert row.mean_similarity == pytest.approx(expected, rel=1e-12)
        assert 0.0 < row.variance_explained <= 1.0


def test_close_modules_merge_when_me_diss_threshold_is_set() -> None:
    X, _, _ = _module_data(seed=8, sizes=(10,), noise=0)
    split = _fit(X, cut="n_modules", n_modules=2, min_module_size=1)
    assert len(split.module_names_) == 2
    merged = _fit(X, cut="n_modules", n_modules=2, min_module_size=1, me_diss_threshold=0.5)
    assert merged.get_module_sizes() == {"M1": 10}


def test_include_grey_adds_the_grey_score_last() -> None:
    X, _, _ = _module_data(seed=9)
    reducer = _fit(X, min_similarity=0.5, include_grey=True)
    assert reducer.module_names_ == ["M1", "M2", "M3", "grey"]
    assert reducer.transform(X).shape == (len(X), 4)


# ---------------------------------------------------------------------------
# Section 4 of the plan: tests for every module reducer
# ---------------------------------------------------------------------------


def test_shuffled_columns_give_the_same_modules() -> None:
    X, _, _ = _module_data(seed=10)
    order = np.random.default_rng(0).permutation(X.columns)
    params = {"min_similarity": 0.5, "correlation_method": "pearson"}
    assert _partition(_fit(X, **params)) == _partition(_fit(X[order], **params))


def test_flipped_feature_stays_in_its_module_and_its_loading_changes_sign() -> None:
    X, _, _ = _module_data(seed=11)
    base = _fit(X, min_similarity=0.5)
    members = base.get_module_assignments()["M1"]
    target = next(feature for feature in members if feature != base.representatives_["M1"])
    flipped = X.copy()
    flipped[target] = -flipped[target]
    other = _fit(flipped, min_similarity=0.5)
    assert other.get_module_assignments() == base.get_module_assignments()
    pos = members.index(target)
    assert other.module_loadings_["M1"][pos] == pytest.approx(-base.module_loadings_["M1"][pos])
    np.testing.assert_allclose(
        np.delete(other.module_loadings_["M1"], pos), np.delete(base.module_loadings_["M1"], pos)
    )


def test_scaled_and_shifted_feature_gives_the_same_modules_and_scores() -> None:
    X, X_new, _ = _module_data(seed=12, n_new=10)
    base = _fit(X, min_similarity=0.5)
    changed, changed_new = X.copy(), X_new.copy()
    changed["f00"] = 3.0 * changed["f00"] + 5.0
    changed_new["f00"] = 3.0 * changed_new["f00"] + 5.0
    other = _fit(changed, min_similarity=0.5)
    assert other.get_module_assignments() == base.get_module_assignments()
    np.testing.assert_allclose(
        other.transform(changed_new), base.transform(X_new), rtol=1e-10, atol=1e-12
    )


def test_transform_of_new_rows_equals_the_manual_projection() -> None:
    X, X_new, _ = _module_data(seed=13, n_new=12)
    reducer = _fit(X, min_similarity=0.5, n_module_components=2)
    columns = []
    for module in reducer.module_names_:
        idx = reducer.module_assignments_[module]
        scaled = (X_new.to_numpy()[:, idx] - reducer.module_centers_[module]) / (
            reducer.module_scales_[module]
        )
        columns.append(scaled @ reducer.module_loadings_[module])
    expected = np.column_stack(columns)
    np.testing.assert_allclose(reducer.transform(X_new), expected, rtol=1e-12, atol=1e-12)


def test_clone_params_pickle_and_paired_transform() -> None:
    X, X_new, _ = _module_data(seed=14, n_new=20)
    reducer = HierarchicalModuleReducer(min_similarity=0.5, representative_candidates=["f00"])
    params = reducer.get_params()
    assert params["representative_candidates"] == ["f00"]
    assert clone(reducer).get_params() == params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer.fit(X)
    restored = pickle.loads(pickle.dumps(reducer))
    np.testing.assert_array_equal(restored.transform(X_new), reducer.transform(X_new))
    result = reducer.transform_paired(X_new, X_new + 0.1)
    assert isinstance(result, PairedReductionResult)
    assert result.delta.shape == (20, reducer.n_components_)


def test_pipeline_and_grid_search() -> None:
    X, _, _ = _module_data(seed=15)
    y = X["f00"] + X["f10"] + np.random.default_rng(0).normal(0.0, 0.1, len(X))
    pipe = Pipeline([("modules", HierarchicalModuleReducer()), ("model", LinearRegression())])
    search = GridSearchCV(pipe, {"modules__min_similarity": [0.5, 0.6]}, cv=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y)
    assert search.best_params_["modules__min_similarity"] in (0.5, 0.6)


def test_parallel_loadings_give_the_same_scores() -> None:
    X, X_new, _ = _module_data(seed=16, n_new=5)
    serial = _fit(X, min_similarity=0.5)
    parallel = _fit(X, min_similarity=0.5, n_jobs=2)
    np.testing.assert_allclose(parallel.transform(X_new), serial.transform(X_new))


def test_analysis_tools_work_with_the_modules() -> None:
    X, _, _ = _module_data(seed=17)
    reducer = _fit(X, min_similarity=0.5, store_similarity=True)
    membership = compute_module_membership(X, reducer=reducer)
    assert list(membership.columns) == reducer.module_names_
    labels = pd.Series(reducer.module_labels_, index=X.columns)
    hubs = identify_hub_features(X, labels[labels != "grey"], reducer=reducer)
    assert set(hubs["cluster"]) == set(reducer.module_names_)
    families = ["glcm" if j < 8 else "firstorder" for j in range(X.shape[1])]
    catalog = pd.DataFrame({"feature": X.columns, "family": families})
    assert not reducer.get_catalog_enrichment(catalog, columns="family").empty
    fig = plot_clustered_heatmap(reducer.get_reduction_artifacts())
    plt.close(fig)


def test_artifacts_hold_the_tree_the_leaf_order_and_the_similarity() -> None:
    X, _, _ = _module_data(seed=18)
    X["const"] = 1.0
    reducer = _fit(X, min_similarity=0.5, store_similarity=True)
    artifacts = reducer.get_reduction_artifacts()
    network = reducer.feature_names_in_[reducer.network_features_]
    np.testing.assert_array_equal(artifacts.linkage, reducer.linkage_)
    # The constant feature is not in the tree.
    assert sorted(artifacts.feature_order) == sorted(network)
    assert list(artifacts.similarity.index) == list(network)
    assert artifacts.cluster_labels["const"] == "grey"
    assert set(artifacts.feature_importances["module"]) == set(reducer.module_names_)
    assert _fit(X, min_similarity=0.5).get_reduction_artifacts().similarity is None


def test_cut_height() -> None:
    X, _, _ = _module_data(seed=19)
    assert _fit(X, min_similarity=0.6).cut_height_ == pytest.approx(0.4)
    reducer = _fit(X, cut="n_modules", n_modules=3)
    heights = np.sort(reducer.linkage_[:, 2])
    assert reducer.cut_height_ == heights[len(heights) - 3]  # the last merge that the cut keeps


@pytest.mark.parametrize("strategy", ["zero", "floor", "mean", "median", "pairwise"])
def test_every_missing_strategy_fits_and_scores_rows_with_missing_values(strategy: str) -> None:
    X, X_new, _ = _module_data(seed=20, n_new=10)
    rng = np.random.default_rng(0)
    X = X.mask(rng.random(X.shape) < 0.05)
    X_new = X_new.mask(rng.random(X_new.shape) < 0.05)
    reducer = _fit(X, min_similarity=0.5, missing_strategy=strategy)
    Y = reducer.transform(X_new)
    assert Y.shape == (10, reducer.n_components_)
    assert np.isfinite(Y).all()
    assert len(reducer.module_names_) == 3


def test_missing_values_raise_by_default() -> None:
    X, _, _ = _module_data(seed=21)
    X.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        HierarchicalModuleReducer().fit(X)


def test_all_nan_column_is_grey_with_a_warning() -> None:
    X, _, _ = _module_data(seed=22)
    X["f00"] = np.nan
    reducer = HierarchicalModuleReducer(min_similarity=0.5, missing_strategy="mean")
    with pytest.warns(UserWarning, match="entirely NaN"):
        reducer.fit(X)
    assert reducer.module_labels_[0] == "grey"


def test_pairs_with_fewer_than_3_shared_rows_get_no_similarity() -> None:
    X, _, _ = _module_data(seed=23)
    X.loc[3:, "f00"] = np.nan  # f00 is observed in rows 0-2
    X.loc[[0, 1], "f01"] = np.nan
    X.loc[5:, "f01"] = np.nan  # f01 is observed in rows 2-4: one row is shared with f00
    reducer = HierarchicalModuleReducer(
        min_similarity=0.5, missing_strategy="pairwise", store_similarity=True
    )
    with pytest.warns(UserWarning, match=r"1 feature pair\(s\) have no defined correlation"):
        reducer.fit(X)
    network = list(reducer.feature_names_in_[reducer.network_features_])
    assert reducer.similarity_[network.index("f00"), network.index("f01")] == 0.0


def test_constant_features_are_grey() -> None:
    X, _, _ = _module_data(seed=24)
    X["f00"] = 4.0
    reducer = HierarchicalModuleReducer(min_similarity=0.5)
    with pytest.warns(UserWarning, match="zero variance"):
        reducer.fit(X)
    assert reducer.module_labels_[0] == "grey"
    assert 0 not in reducer.network_features_


def test_no_modules_warns_and_gives_no_scores() -> None:
    X = pd.DataFrame(
        np.random.default_rng(25).standard_normal((40, 6)), columns=[f"f{j}" for j in range(6)]
    )
    reducer = HierarchicalModuleReducer()
    with pytest.warns(UserWarning, match="found no modules"):
        reducer.fit(X)
    assert reducer.n_components_ == 0
    assert reducer.transform(X).shape == (40, 0)
    with pytest.warns(UserWarning, match="found no modules"):
        grey_only = HierarchicalModuleReducer(include_grey=True).fit(X)
    assert grey_only.module_names_ == ["grey"]


def test_three_samples_by_three_features() -> None:
    X = np.array([[1.0, 2.0, 1.5], [2.0, 4.1, 2.9], [3.0, 5.9, 4.6]])
    reducer = HierarchicalModuleReducer().fit(X)
    assert reducer.get_module_sizes() == {"M1": 3}
    assert reducer.transform(X).shape == (3, 1)


def test_two_features_are_enough_and_one_is_not() -> None:
    X = np.column_stack([np.arange(10.0), np.arange(10.0) ** 2])
    assert HierarchicalModuleReducer().fit(X).get_module_sizes() == {"M1": 2}
    with pytest.raises(ValueError, match="n_features = 1"):
        HierarchicalModuleReducer().fit(X[:, :1])
    with pytest.raises(ValueError, match="n_samples = 2"):
        HierarchicalModuleReducer().fit(X[:2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the zero-variance warning
        with pytest.raises(ValueError, match="at least 2 non-constant features"):
            HierarchicalModuleReducer().fit(np.column_stack([X[:, 0], np.ones(10)]))


def test_one_large_module() -> None:
    X, _, _ = _module_data(seed=26, sizes=(15,), noise=0)
    assert _fit(X, min_similarity=0.5).get_module_sizes() == {"M1": 15}


def test_1000_features_by_150_samples_fit_within_20_seconds() -> None:
    X, _, _ = _module_data(seed=27, sizes=(100,) * 8, noise=200, rows=150)
    start = time.perf_counter()
    reducer = _fit(X)
    assert time.perf_counter() - start < 20.0
    assert reducer.n_features_in_ == 1000


# ---------------------------------------------------------------------------
# Parameters and exports
# ---------------------------------------------------------------------------


def test_n_modules_above_the_number_of_network_features_raises() -> None:
    X, _, _ = _module_data(seed=28, sizes=(4,), noise=2)
    with pytest.raises(ValueError, match="n_modules"):
        HierarchicalModuleReducer(cut="n_modules", n_modules=7).fit(X)


@pytest.mark.parametrize(
    ("params", "name"),
    [
        ({"linkage_method": "ward"}, "linkage_method"),
        ({"cut": "dynamic"}, "cut"),
        ({"min_similarity": 1.5}, "min_similarity"),
        ({"cut": "n_modules"}, "n_modules"),
        ({"cut": "n_modules", "n_modules": 0}, "n_modules"),
        ({"correlation_method": "kendall"}, "correlation_method"),
        ({"similarity": "cosine"}, "similarity"),
        ({"min_module_size": 0}, "min_module_size"),
        ({"include_grey": "yes"}, "include_grey"),
        ({"me_diss_threshold": 2.0}, "me_diss_threshold"),
        ({"summary": "mean"}, "summary"),
        ({"n_module_components": 0}, "n_module_components"),
        ({"summary": "medoid", "n_module_components": 2}, "n_module_components"),
        ({"orient_eigengenes": "up"}, "orient_eigengenes"),
        ({"representative_candidates": "f00"}, "representative_candidates"),
        ({"missing_strategy": "drop"}, "missing_strategy"),
        ({"store_similarity": "no"}, "store_similarity"),
        ({"n_jobs": 0}, "n_jobs"),
    ],
)
def test_invalid_parameters_raise_with_their_name(params: dict, name: str) -> None:
    X, _, _ = _module_data(seed=29)
    with pytest.raises(ValueError, match=name):
        HierarchicalModuleReducer(**params).fit(X)


def test_reducer_is_exported() -> None:
    assert eigenradiomics.HierarchicalModuleReducer is HierarchicalModuleReducer
    assert issubclass(HierarchicalModuleReducer, BaseModuleReducer)
