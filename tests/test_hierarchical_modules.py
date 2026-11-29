"""Tests of HierarchicalModuleReducer and of the shared parts of the module reducers.

The parity tests compare with R 4.5.2: ``hclust``, ``cutree``, ``cor`` and
dynamicTreeCut ``cutreeHybrid`` on the stored inputs in ``tests/data/reference``
(see ``dev/reference/r_reference.R``).
The tests that every module reducer passes are in ``test_module_contracts.py``.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

from eigenradiomics.reducers import HierarchicalModuleReducer
from eigenradiomics.reducers._modules import _feature_similarity
from tests.module_cases import (
    FEATURE_SETS,
    R_REFERENCE,
    fit_quietly,
    module_data,
    reference_features,
    same_partition,
)

# R hclust method -> SciPy linkage method ("mcquitty" is WPGMA).
R_LINKAGE = {
    "average": "average",
    "complete": "complete",
    "single": "single",
    "mcquitty": "weighted",
}


def _r_settings(**params: object) -> HierarchicalModuleReducer:
    """The settings of the R reference: 1 - abs(Pearson r), and every cluster is a module."""
    settings = {"correlation_method": "pearson", "similarity": "absolute", "min_module_size": 1}
    return HierarchicalModuleReducer(**{**settings, **params})


def _fit(X: pd.DataFrame, **params: object) -> HierarchicalModuleReducer:
    reducer: HierarchicalModuleReducer = fit_quietly(HierarchicalModuleReducer(**params), X)
    return reducer


# ---------------------------------------------------------------------------
# Parity with R
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("r_method", sorted(R_LINKAGE))
def test_tree_heights_equal_r_hclust_heights(name: str, r_method: str) -> None:
    """The merge heights equal the sorted heights of R hclust (tolerance 1e-12)."""
    reducer = _r_settings(linkage_method=R_LINKAGE[r_method]).fit(reference_features(name))
    expected = R_REFERENCE["features"][name]["hclust"][r_method]["heights"]
    np.testing.assert_allclose(np.sort(reducer.linkage_[:, 2]), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("r_method", sorted(R_LINKAGE))
@pytest.mark.parametrize("height", ["0.3", "0.5", "0.7"])
def test_height_cut_equals_r_cutree_by_height(name: str, r_method: str, height: str) -> None:
    """cut="height" gives the partition of R cutree(hclust(d), h = height)."""
    reducer = _r_settings(
        linkage_method=R_LINKAGE[r_method], cut="height", min_similarity=1.0 - float(height)
    ).fit(reference_features(name))
    expected = R_REFERENCE["features"][name]["hclust"][r_method]["cutree_h"][height]
    assert same_partition(reducer.module_labels_, expected)


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("r_method", sorted(R_LINKAGE))
@pytest.mark.parametrize("k", range(2, 9))
def test_n_modules_cut_equals_r_cutree_by_k(name: str, r_method: str, k: int) -> None:
    """cut="n_modules" gives the partition of R cutree(hclust(d), k)."""
    reducer = _r_settings(linkage_method=R_LINKAGE[r_method], cut="n_modules", n_modules=k).fit(
        reference_features(name)
    )
    expected = R_REFERENCE["features"][name]["hclust"][r_method]["cutree_k"][str(k)]["labels"]
    assert same_partition(reducer.module_labels_, expected)
    assert len(reducer.module_names_) == k


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("deep_split", range(5))
@pytest.mark.parametrize("pam_stage", [True, False])
def test_dynamic_cut_equals_r_cutree_hybrid(name: str, deep_split: int, pam_stage: bool) -> None:
    """cut="dynamic" gives the modules and the grey features of R cutreeHybrid.

    R used average linkage, minClusterSize = 4, pamRespectsDendro = FALSE and
    respectSmallClusters = FALSE. Without the PAM stage, R leaves 4 to 7 features
    out, and they must be grey.
    """
    entry = R_REFERENCE["features"][name]["dynamic"]
    expected = entry["labels"][f"deep_split_{deep_split}_pam_stage_{str(pam_stage).lower()}"]
    reducer = _r_settings(
        cut="dynamic",
        deep_split=deep_split,
        pam_stage=pam_stage,
        pam_respect_dendro=False,
        min_module_size=entry["min_cluster_size"],
    )
    fit_quietly(reducer, reference_features(name))
    assert same_partition(reducer.module_labels_, expected)
    assert [label == "grey" for label in reducer.module_labels_] == [e == 0 for e in expected]


def test_dynamic_cut_respects_the_tree_by_default_as_r() -> None:
    """R cutreeHybrid(minClusterSize = 4, deepSplit = 2), default pamRespectsDendro = TRUE."""
    from tests.test_dynamic_tree_cut import R_LABELS_PAM_RESPECTS_DENDRO

    reducer = _r_settings(cut="dynamic", min_module_size=4)
    fit_quietly(reducer, reference_features("features_b"))
    assert same_partition(reducer.module_labels_, R_LABELS_PAM_RESPECTS_DENDRO)
    assert reducer.pam_respect_dendro is True


@pytest.mark.parametrize(
    ("method", "expected"), [("spearman", ["grey"] * 3), ("pearson", ["M1", "M1", "grey"])]
)
def test_dynamic_cut_of_three_features_equals_r(method: str, expected: list[str]) -> None:
    """R cutreeHybrid(minClusterSize = 1, deepSplit = 2) gives 0 0 0 and 1 1 0.

    With Spearman, all distances are 0, so no branch has a gap above its core.
    """
    X = np.array([[1.0, 2.0, 1.5], [2.0, 4.1, 2.9], [3.0, 5.9, 4.6]])
    reducer = fit_quietly(_r_settings(cut="dynamic", correlation_method=method), X)
    assert reducer.module_labels_ == expected


@pytest.mark.parametrize("name", FEATURE_SETS)
def test_dynamic_cut_height_is_the_r_default(name: str) -> None:
    """cut_height_ is the R default cutHeight of the R hclust heights."""
    heights = np.asarray(R_REFERENCE["features"][name]["hclust"]["average"]["heights"])
    reference = heights[max(round(heights.size * 0.05), 1) - 1]
    reducer = fit_quietly(_r_settings(cut="dynamic", min_module_size=4), reference_features(name))
    expected = 0.99 * (heights.max() - reference) + reference
    assert reducer.cut_height_ == pytest.approx(expected, rel=1e-12)


def test_features_that_the_dynamic_cut_leaves_out_are_grey_with_a_warning() -> None:
    reducer = _r_settings(cut="dynamic", pam_stage=False, min_module_size=4)
    with pytest.warns(UserWarning, match=r"7 feature\(s\) are in no module, because the method"):
        reducer.fit(reference_features("features_b"))
    assert reducer.module_labels_.count("grey") == 7


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall", "bicor"])
@pytest.mark.parametrize("pairwise", [False, True])
def test_similarity_equals_r_cor(name: str, method: str, pairwise: bool) -> None:
    """D = 1 - S equals the R distance within 1e-12, on both code paths.

    R gives 1 - abs(cor(X, method)), and for "bicor" 1 - abs(WGCNA::bicor(X,
    maxPOutliers = 0.05)). Every third feature is skewed, so the weight of bicor
    widens on one side.
    """
    X = reference_features(name).to_numpy()
    S, D, n_undefined = _feature_similarity(X, method, "absolute", pairwise)
    expected = np.asarray(R_REFERENCE["features"][name][f"{method}_distance"])
    np.testing.assert_allclose(D, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(S, 1.0 - expected, rtol=0, atol=1e-12)
    assert n_undefined == 0


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("method", ["kendall", "bicor"])
def test_pairwise_similarity_with_missing_values_equals_r(name: str, method: str) -> None:
    """Each pair uses its shared rows, as R with use = "pairwise.complete.obs"."""
    X = reference_features(name).to_numpy()
    X[[1, 8, 29], 0] = np.nan  # the values that with_missing() in r_reference.R removes
    X[[3, 8], 3] = np.nan
    X[10, 5] = np.nan
    _, D, n_undefined = _feature_similarity(X, method, "absolute", True)
    expected = np.asarray(R_REFERENCE["features"][name][f"{method}_missing_distance"])
    np.testing.assert_allclose(D, expected, rtol=0, atol=1e-12)
    assert n_undefined == 0


# ---------------------------------------------------------------------------
# The shared parts, through this reducer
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


def test_n_modules_auto_keeps_the_highest_silhouette() -> None:
    """The silhouette search equals a loop over cut_tree with the scikit-learn silhouette."""
    X, _, _ = module_data(seed=47, sizes=(10, 8, 6, 5), noise=4)
    reducer = _fit(X, cut="n_modules", n_modules="auto", n_modules_range=(2, 8))
    _, D, _ = _feature_similarity(X.to_numpy(), "spearman", "absolute", False)
    tree = linkage(squareform(D, checks=False), "average")
    scores = {
        k: silhouette_score(D, cut_tree(tree, n_clusters=k).ravel(), metric="precomputed")
        for k in range(2, 9)
    }
    best = max(scores, key=lambda k: (scores[k], -k))  # for equal scores, the smaller k
    table = reducer.selection_table_
    assert table.loc[table["chosen"], "n_modules"].item() == best
    np.testing.assert_allclose(table["silhouette"], list(scores.values()))
    assert reducer.cut_height_ == tree[len(tree) - best, 2]
    assert _fit(X).selection_table_ is None


def test_n_modules_auto_errors() -> None:
    X, _, _ = module_data(seed=48)
    with pytest.raises(ValueError, match="positive integer or 'auto'"):
        HierarchicalModuleReducer(cut="n_modules", n_modules="many").fit(X)
    with pytest.raises(ValueError, match="n_modules_range must be two integers"):
        HierarchicalModuleReducer(n_modules_range=(5, 2)).fit(X)
    with pytest.raises(ValueError, match="needs n_modules_range"):
        HierarchicalModuleReducer(cut="n_modules", n_modules="auto", n_modules_range=(40, 50)).fit(
            X
        )


def test_recovers_planted_modules_and_names_them_by_size() -> None:
    X, _, truth = module_data()
    reducer = HierarchicalModuleReducer(min_similarity=0.5)
    with pytest.warns(UserWarning, match=r"3 feature\(s\) are in no module"):
        reducer.fit(X)
    assert same_partition(reducer.module_labels_, truth.tolist())
    assert reducer.module_names_ == ["M1", "M2", "M3"]
    assert reducer.get_module_sizes() == {"M1": 8, "M2": 6, "M3": 4}
    assert reducer.n_components_ == 3


def test_equal_sizes_take_the_input_order() -> None:
    X, _, _ = module_data(seed=2, sizes=(4, 6, 4), noise=0)
    assignments = _fit(X, min_similarity=0.5).get_module_assignments()
    assert assignments["M1"] == [f"f{j:02d}" for j in range(4, 10)]
    assert assignments["M2"] == ["f00", "f01", "f02", "f03"]
    assert assignments["M3"] == ["f10", "f11", "f12", "f13"]


def test_representative_is_the_module_medoid() -> None:
    X, _, _ = module_data(seed=3)
    reducer = _fit(X, min_similarity=0.5, store_similarity=True)
    network = list(reducer.feature_names_in_[reducer.network_features_])
    D = 1.0 - reducer.similarity_
    for module, members in reducer.get_module_assignments().items():
        idx = [network.index(feature) for feature in members]
        sums = D[np.ix_(idx, idx)].sum(axis=1)
        assert reducer.representatives_[module] == members[int(np.argmin(sums))]


def test_representative_candidates_limit_the_choice() -> None:
    X, _, _ = module_data(seed=4)  # M1 = f00-f07, M2 = f08-f13, M3 = f14-f17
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
    X, X_new, _ = module_data(seed=5, n_new=10)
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
    X, _, _ = module_data(seed=6, signed=True)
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
    X, _, _ = module_data(seed=32, noise=0)
    X["const"] = 2.0
    reducer = _fit(X, min_similarity=0.5, include_grey=True)
    assert reducer.module_names_ == ["M1", "M2", "M3", "grey"]
    grey = reducer.module_summary_.set_index("module").loc["grey"]
    assert grey["representative"] == "const"
    assert np.isnan(grey["variance_explained"])
    assert np.isnan(grey["mean_similarity"])


def test_inverse_transform_rebuilds_the_module_features() -> None:
    X, _, _ = module_data(seed=33)
    reducer = _fit(X, min_similarity=0.5)
    rebuilt = reducer.inverse_transform(reducer.transform(X))
    assert rebuilt.shape == X.shape
    for members in reducer.module_assignments_.values():
        for j in members:
            assert np.corrcoef(rebuilt[:, j], X.iloc[:, j])[0, 1] > 0.8


def test_module_summary_describes_each_module() -> None:
    X, _, _ = module_data(seed=7)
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
    X, _, _ = module_data(seed=8, sizes=(10,), noise=0)
    split = _fit(X, cut="n_modules", n_modules=2, min_module_size=1)
    assert len(split.module_names_) == 2
    merged = _fit(X, cut="n_modules", n_modules=2, min_module_size=1, me_diss_threshold=0.5)
    assert merged.get_module_sizes() == {"M1": 10}


def test_include_grey_adds_the_grey_score_last() -> None:
    X, _, _ = module_data(seed=9)
    reducer = _fit(X, min_similarity=0.5, include_grey=True)
    assert reducer.module_names_ == ["M1", "M2", "M3", "grey"]
    assert reducer.transform(X).shape == (len(X), 4)


# ---------------------------------------------------------------------------
# This reducer only
# ---------------------------------------------------------------------------


def test_artifacts_hold_the_tree_the_leaf_order_and_the_similarity() -> None:
    X, _, _ = module_data(seed=18)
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
    X, _, _ = module_data(seed=19)
    assert _fit(X, min_similarity=0.6).cut_height_ == pytest.approx(0.4)
    reducer = _fit(X, cut="n_modules", n_modules=3)
    heights = np.sort(reducer.linkage_[:, 2])
    assert reducer.cut_height_ == heights[len(heights) - 3]  # the last merge that the cut keeps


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
    X, _, _ = module_data(seed=26, sizes=(15,), noise=0)
    assert _fit(X, min_similarity=0.5).get_module_sizes() == {"M1": 15}


def test_1000_features_by_150_samples_fit_within_20_seconds() -> None:
    X, _, _ = module_data(seed=27, sizes=(100,) * 8, noise=200, rows=150)
    start = time.perf_counter()
    reducer = _fit(X)
    assert time.perf_counter() - start < 20.0
    assert reducer.n_features_in_ == 1000


def test_n_modules_above_the_number_of_network_features_raises() -> None:
    X, _, _ = module_data(seed=28, sizes=(4,), noise=2)
    with pytest.raises(ValueError, match="n_modules"):
        HierarchicalModuleReducer(cut="n_modules", n_modules=7).fit(X)


@pytest.mark.parametrize(
    ("params", "name"),
    [
        ({"linkage_method": "ward"}, "linkage_method"),
        ({"cut": "dendrogram"}, "cut"),
        ({"min_similarity": 1.5}, "min_similarity"),
        ({"cut": "n_modules"}, "n_modules"),
        ({"cut": "n_modules", "n_modules": 0}, "n_modules"),
        ({"cut": "dynamic", "deep_split": 5}, "deep_split"),
        ({"deep_split": 1.5}, "deep_split"),
        ({"pam_stage": "yes"}, "pam_stage"),
    ],
)
def test_invalid_parameters_raise_with_their_name(params: dict, name: str) -> None:
    X, _, _ = module_data(seed=29)
    with pytest.raises(ValueError, match=name):
        HierarchicalModuleReducer(**params).fit(X)
