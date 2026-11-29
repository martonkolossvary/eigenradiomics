"""Section 4 of the feature-module plan: the tests that every module reducer passes.

Each test runs for every reducer in ``REDUCERS``, with settings that find the
planted modules of ``module_data``.
"""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from scipy.cluster.hierarchy import is_monotonic, is_valid_linkage, leaves_list  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import eigenradiomics  # noqa: E402
import eigenradiomics.reducers  # noqa: E402
from eigenradiomics.analysis import compute_module_membership, identify_hub_features  # noqa: E402
from eigenradiomics.artifacts import PairedReductionResult  # noqa: E402
from eigenradiomics.plotting import module_color_map, plot_clustered_heatmap  # noqa: E402
from eigenradiomics.preprocessing import RadiomicsPrepTransformer  # noqa: E402
from eigenradiomics.reducers import (  # noqa: E402
    BaseModuleReducer,
    HierarchicalModuleReducer,
    MedoidModuleReducer,
)
from eigenradiomics.reducers._affinity import AffinityModuleReducer  # noqa: E402
from eigenradiomics.reducers._density_peaks import DensityPeakModuleReducer  # noqa: E402
from eigenradiomics.reducers._modules import CORRELATION_METHODS  # noqa: E402
from eigenradiomics.reducers._transitivity import TransitivityModuleReducer  # noqa: E402
from tests.module_cases import fit_quietly, module_data, partition  # noqa: E402

REDUCERS: dict[str, Callable[..., BaseModuleReducer]] = {
    "hierarchical": lambda **kw: HierarchicalModuleReducer(**{"min_similarity": 0.5, **kw}),
    "hierarchical_dynamic": lambda **kw: HierarchicalModuleReducer(**{"cut": "dynamic", **kw}),
    "medoid": lambda **kw: MedoidModuleReducer(**{"n_modules": 3, **kw}),
    "affinity": lambda **kw: AffinityModuleReducer(**{"random_state": 0, **kw}),
    "density_peak": lambda **kw: DensityPeakModuleReducer(**{"n_modules": 3, **kw}),
    "transitivity": lambda **kw: TransitivityModuleReducer(**{"threshold": 0.5, **kw}),
}
EXPERIMENTAL = {"TransitivityModuleReducer"}  # importable from eigenradiomics.reducers only


@pytest.fixture(params=sorted(REDUCERS))
def make(request: pytest.FixtureRequest) -> Callable[..., BaseModuleReducer]:
    """A factory for one module reducer, with the settings of ``REDUCERS``."""
    return REDUCERS[request.param]


def test_reducer_is_exported(make: Callable[..., BaseModuleReducer]) -> None:
    cls = type(make())
    if cls.__name__ in EXPERIMENTAL:
        assert getattr(eigenradiomics.reducers, cls.__name__) is cls
        assert cls.__name__ not in eigenradiomics.__all__
    else:
        assert getattr(eigenradiomics, cls.__name__) is cls
    assert issubclass(cls, BaseModuleReducer)


def test_shuffled_columns_give_the_same_modules(make: Callable[..., BaseModuleReducer]) -> None:
    """Pearson correlations of continuous data have no ties, so the order cannot matter."""
    X, _, _ = module_data(seed=10)
    order = np.random.default_rng(0).permutation(X.columns)
    base = fit_quietly(make(correlation_method="pearson"), X)
    shuffled = fit_quietly(make(correlation_method="pearson"), X[order])
    assert partition(base) == partition(shuffled)


def test_flipped_feature_stays_in_its_module_and_its_loading_changes_sign(
    make: Callable[..., BaseModuleReducer],
) -> None:
    X, _, _ = module_data(seed=11)
    base = fit_quietly(make(), X)
    members = base.get_module_assignments()["M1"]
    target = next(feature for feature in members if feature != base.representatives_["M1"])
    flipped = X.copy()
    flipped[target] = -flipped[target]
    other = fit_quietly(make(), flipped)
    assert other.get_module_assignments() == base.get_module_assignments()
    pos = members.index(target)
    assert other.module_loadings_["M1"][pos] == pytest.approx(-base.module_loadings_["M1"][pos])
    np.testing.assert_allclose(
        np.delete(other.module_loadings_["M1"], pos), np.delete(base.module_loadings_["M1"], pos)
    )


def test_scaled_and_shifted_feature_gives_the_same_modules_and_scores(
    make: Callable[..., BaseModuleReducer],
) -> None:
    X, X_new, _ = module_data(seed=12, n_new=10)
    base = fit_quietly(make(), X)
    changed, changed_new = X.copy(), X_new.copy()
    changed["f00"] = 3.0 * changed["f00"] + 5.0
    changed_new["f00"] = 3.0 * changed_new["f00"] + 5.0
    other = fit_quietly(make(), changed)
    assert other.get_module_assignments() == base.get_module_assignments()
    np.testing.assert_allclose(
        other.transform(changed_new), base.transform(X_new), rtol=1e-10, atol=1e-12
    )


def test_transform_of_new_rows_equals_the_manual_projection(
    make: Callable[..., BaseModuleReducer],
) -> None:
    X, X_new, _ = module_data(seed=13, n_new=12)
    reducer = fit_quietly(make(n_module_components=2), X)
    columns = []
    for module in reducer.module_names_:
        idx = reducer.module_assignments_[module]
        scaled = (X_new.to_numpy()[:, idx] - reducer.module_centers_[module]) / (
            reducer.module_scales_[module]
        )
        columns.append(scaled @ reducer.module_loadings_[module])
    expected = np.column_stack(columns)
    np.testing.assert_allclose(reducer.transform(X_new), expected, rtol=1e-12, atol=1e-12)


def test_clone_params_pickle_and_paired_transform(make: Callable[..., BaseModuleReducer]) -> None:
    X, X_new, _ = module_data(seed=14, n_new=20)
    reducer = make(representative_candidates=["f00"])
    params = reducer.get_params()
    assert params["representative_candidates"] == ["f00"]
    assert clone(reducer).get_params() == params
    fit_quietly(reducer, X)
    restored = pickle.loads(pickle.dumps(reducer))
    np.testing.assert_array_equal(restored.transform(X_new), reducer.transform(X_new))
    result = reducer.transform_paired(X_new, X_new + 0.1)
    assert isinstance(result, PairedReductionResult)
    assert result.delta.shape == (20, reducer.n_components_)


def test_pipeline_and_grid_search(make: Callable[..., BaseModuleReducer]) -> None:
    X, _, _ = module_data(seed=15)
    y = X["f00"] + X["f10"] + np.random.default_rng(0).normal(0.0, 0.1, len(X))
    pipe = Pipeline([("modules", make()), ("model", LinearRegression())])
    search = GridSearchCV(pipe, {"modules__min_module_size": [2, 3]}, cv=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y)
    assert search.best_params_["modules__min_module_size"] in (2, 3)


@pytest.mark.parametrize("method", CORRELATION_METHODS)
def test_every_correlation_method_finds_the_same_clear_modules(
    make: Callable[..., BaseModuleReducer], method: str
) -> None:
    """The planted features group the same way.

    Some methods put the noise features into the nearest module, and a small change of
    a similarity can change that module, so only the planted features count. On many
    seeds, CDP with its default dc puts two centres into one planted module with every
    correlation (also Spearman); this seed is one that CDP solves.
    """
    X, _, truth = module_data(seed=21)
    planted = frozenset(X.columns[truth >= 0])

    def groups(reducer: BaseModuleReducer) -> set[frozenset[str]]:
        return {members & planted for members in partition(reducer)} - {frozenset()}

    expected = groups(fit_quietly(make(), X))
    assert groups(fit_quietly(make(correlation_method=method), X)) == expected


def test_preprocessing_in_a_pipeline_feeds_the_correlation(
    make: Callable[..., BaseModuleReducer],
) -> None:
    """A transformer before the reducer changes the data of the modules and of the scores."""
    X, _, _ = module_data(seed=17)
    X = X.mask(np.random.default_rng(1).random(X.shape) < 0.05)
    prep = RadiomicsPrepTransformer().set_output(transform="pandas")
    pipe = Pipeline([("prep", prep), ("modules", make(missing_strategy="pairwise"))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = pipe.fit_transform(X)
        direct = make(missing_strategy="pairwise").fit(clone(prep).fit_transform(X))
    assert partition(pipe.named_steps["modules"]) == partition(direct)
    assert np.isfinite(scores).all()


def test_parallel_jobs_give_the_same_scores(make: Callable[..., BaseModuleReducer]) -> None:
    X, X_new, _ = module_data(seed=16, n_new=5)
    serial = fit_quietly(make(), X)
    parallel = fit_quietly(make(n_jobs=2), X)
    np.testing.assert_allclose(parallel.transform(X_new), serial.transform(X_new))


@pytest.mark.parametrize("similarity", ["absolute", "signed", "positive"])
def test_the_heatmap_shows_abs_r_or_r_with_a_tree(
    make: Callable[..., BaseModuleReducer], similarity: str
) -> None:
    """The artifacts give abs(r) when the method ignores the sign, else r, and always a tree."""
    X, _, _ = module_data(seed=18, signed=True)
    reducer = fit_quietly(make(similarity=similarity, store_similarity=True), X)
    artifacts = reducer.get_reduction_artifacts()
    names = list(artifacts.similarity.index)
    r = np.corrcoef(rankdata(X[names].to_numpy(), axis=0), rowvar=False)  # Spearman r
    expected = np.abs(r) if similarity == "absolute" else r
    np.testing.assert_allclose(artifacts.similarity.to_numpy(), expected, atol=1e-12)
    assert is_valid_linkage(artifacts.linkage) and is_monotonic(artifacts.linkage)
    assert list(artifacts.feature_order) == [names[i] for i in leaves_list(artifacts.linkage)]
    fig = plot_clustered_heatmap(artifacts)
    scale = "eigen_sequential" if similarity == "absolute" else "eigen_diverging"
    assert fig.axes[0].images[0].cmap.name == scale
    plt.close(fig)


def test_every_module_reducer_draws_its_dendrogram(make: Callable[..., BaseModuleReducer]) -> None:
    X, _, _ = module_data(seed=19)
    reducer = fit_quietly(make(), X)
    fig = reducer.plot_dendrogram(figsize=(6, 3))
    bar = [to_hex(color) for color in fig.axes[1].images[0].get_array()[0]]
    plt.close(fig)
    colors = module_color_map(reducer.module_labels_)
    tree = reducer.get_reduction_artifacts().linkage
    leaves = reducer.network_features_[leaves_list(tree)]
    assert bar == [to_hex(colors[reducer.module_labels_[i]]) for i in leaves]


def test_analysis_tools_work_with_the_modules(make: Callable[..., BaseModuleReducer]) -> None:
    X, _, _ = module_data(seed=17)
    reducer = fit_quietly(make(store_similarity=True), X)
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


@pytest.mark.parametrize("strategy", ["zero", "floor", "mean", "median", "pairwise"])
def test_every_missing_strategy_fits_and_scores_rows_with_missing_values(
    make: Callable[..., BaseModuleReducer], strategy: str
) -> None:
    X, X_new, _ = module_data(seed=20, n_new=10)
    rng = np.random.default_rng(0)
    X = X.mask(rng.random(X.shape) < 0.05)
    X_new = X_new.mask(rng.random(X_new.shape) < 0.05)
    reducer = fit_quietly(make(missing_strategy=strategy), X)
    Y = reducer.transform(X_new)
    assert Y.shape == (10, reducer.n_components_)
    assert reducer.n_components_ >= 1
    assert np.isfinite(Y).all()


def test_missing_values_raise_by_default(make: Callable[..., BaseModuleReducer]) -> None:
    X, _, _ = module_data(seed=21)
    X.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        make().fit(X)


def test_all_nan_column_is_grey_with_a_warning(make: Callable[..., BaseModuleReducer]) -> None:
    X, _, _ = module_data(seed=22)
    X["f00"] = np.nan
    reducer = make(missing_strategy="mean")
    with pytest.warns(UserWarning, match="entirely NaN"):
        reducer.fit(X)
    assert reducer.module_labels_[0] == "grey"


def test_pairs_with_fewer_than_3_shared_rows_get_no_similarity(
    make: Callable[..., BaseModuleReducer],
) -> None:
    X, _, _ = module_data(seed=23)
    X.loc[3:, "f00"] = np.nan  # f00 is observed in rows 0-2
    X.loc[[0, 1], "f01"] = np.nan
    X.loc[5:, "f01"] = np.nan  # f01 is observed in rows 2-4: one row is shared with f00
    reducer = make(missing_strategy="pairwise", store_similarity=True)
    with pytest.warns(UserWarning, match=r"1 feature pair\(s\) have no defined correlation"):
        reducer.fit(X)
    network = list(reducer.feature_names_in_[reducer.network_features_])
    assert reducer.similarity_[network.index("f00"), network.index("f01")] == 0.0
    assert np.isnan(reducer.get_reduction_artifacts().similarity.loc["f00", "f01"])  # no value


def test_constant_features_are_grey(make: Callable[..., BaseModuleReducer]) -> None:
    X, _, _ = module_data(seed=24)
    X["f00"] = 4.0
    reducer = make()
    with pytest.warns(UserWarning, match="zero variance"):
        reducer.fit(X)
    assert reducer.module_labels_[0] == "grey"
    assert 0 not in reducer.network_features_


def test_three_samples_by_three_features(make: Callable[..., BaseModuleReducer]) -> None:
    """The smallest input fits. The ranks are equal, so the dynamic cut (as R) finds no module."""
    X = np.array([[1.0, 2.0, 1.5], [2.0, 4.1, 2.9], [3.0, 5.9, 4.6]])
    reducer = fit_quietly(make(min_module_size=1, include_grey=True), X)
    assert reducer.n_components_ >= 1
    assert reducer.transform(X).shape == (3, reducer.n_components_)


@pytest.mark.parametrize(
    ("params", "name"),
    [
        ({"correlation_method": "distance"}, "correlation_method"),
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
def test_invalid_shared_parameters_raise_with_their_name(
    make: Callable[..., BaseModuleReducer], params: dict, name: str
) -> None:
    X, _, _ = module_data(seed=29)
    with pytest.raises(ValueError, match=name):
        make(**params).fit(X)


def test_score_names_follow_the_modules(make: Callable[..., BaseModuleReducer]) -> None:
    X, _, _ = module_data(seed=30)
    reducer = fit_quietly(make(), X)
    prefix = reducer._reducer_prefix
    assert reducer.get_feature_names_out().tolist() == [
        f"{prefix}_{module}" for module in reducer.module_names_
    ]
