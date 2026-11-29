"""Tests of MedoidModuleReducer, the PAM algorithm and the silhouette search.

The parity tests compare with R 4.5.2 and cluster 2.1.8.3: ``pam(diss = TRUE)``
with ``variant = "original"`` and ``"f_3"``, and ``silhouette()``, on the stored
inputs in ``tests/data/reference``. The tests that every module reducer passes
are in ``test_module_contracts.py``.
"""

from __future__ import annotations

import time
from itertools import combinations, groupby

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import is_monotonic, is_valid_linkage
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_samples, silhouette_score

from eigenradiomics.reducers import MedoidModuleReducer
from eigenradiomics.reducers._module_utils import _pam, _silhouette_search
from eigenradiomics.reducers._modules import _feature_similarity
from tests.module_cases import (
    FEATURE_SETS,
    R_REFERENCE,
    fit_quietly,
    module_data,
    reference_distance,
    reference_features,
    same_partition,
)

R_PAM_CASES = [("features", name, k) for name in FEATURE_SETS for k in range(2, 9)] + [
    ("patients", "patients_a", k) for k in range(2, 7)
]


def _optimum(D: np.ndarray, k: int) -> float:
    """The lowest mean distance to the nearest medoid over all sets of k medoids."""
    return min(float(D[:, list(c)].min(axis=1).mean()) for c in combinations(range(len(D)), k))


# ---------------------------------------------------------------------------
# Parity with R
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("group", "name", "k"), R_PAM_CASES)
@pytest.mark.parametrize("variant", ["original", "f_3"])
def test_pam_equals_r_pam(group: str, name: str, k: int, variant: str) -> None:
    """_pam gives the medoids, the partition and both objectives of R pam(diss = TRUE)."""
    expected = R_REFERENCE[group][name]["pam"][variant][str(k)]
    result = _pam(reference_distance(name), k)
    assert sorted((result.medoids + 1).tolist()) == sorted(expected["medoids"])
    assert same_partition(result.labels.tolist(), expected["clustering"])
    np.testing.assert_allclose(
        [result.build_objective, result.objective], expected["objective"], rtol=1e-12
    )
    assert result.converged


@pytest.mark.parametrize(("group", "name", "k"), R_PAM_CASES)
def test_silhouette_equals_r_silhouette(group: str, name: str, k: int) -> None:
    """sklearn silhouette on D gives the R silhouette widths and their mean (within 1e-10)."""
    expected = R_REFERENCE[group][name]["pam"]["original"][str(k)]
    D = reference_distance(name)
    labels = np.asarray(expected["clustering"])
    np.testing.assert_allclose(
        silhouette_samples(D, labels, metric="precomputed"),
        expected["silhouette_widths"],
        rtol=0,
        atol=1e-10,
    )
    assert silhouette_score(D, labels, metric="precomputed") == pytest.approx(
        expected["silhouette"], abs=1e-10
    )


@pytest.mark.parametrize("name", FEATURE_SETS)
@pytest.mark.parametrize("k", range(2, 9))
def test_reducer_modules_and_medoids_equal_r_pam(name: str, k: int) -> None:
    """The reducer, fitted on the data, gives the partition, medoids and objective of R pam."""
    X = reference_features(name)
    reducer = MedoidModuleReducer(correlation_method="pearson", n_modules=k, min_module_size=1)
    reducer.fit(X)
    expected = R_REFERENCE["features"][name]["pam"]["original"][str(k)]
    assert same_partition(reducer.module_labels_, expected["clustering"])
    r_medoids = sorted(X.columns[i - 1] for i in expected["medoids"])
    assert sorted(reducer.medoids_.values()) == r_medoids
    assert reducer.objective_ == pytest.approx(expected["objective"][1], rel=1e-12)
    assert reducer.converged_


# ---------------------------------------------------------------------------
# PAM against brute force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_pam_objective_is_never_below_the_brute_force_optimum(k: int, seed: int) -> None:
    X = np.random.default_rng(seed).standard_normal((30, 10))
    _, D, _ = _feature_similarity(X, "pearson", "absolute", False)
    assert _pam(D, k).objective >= _optimum(D, k) - 1e-15


@pytest.mark.parametrize(("k", "sizes"), [(2, (5, 5)), (3, (4, 3, 3))])
def test_pam_finds_the_brute_force_optimum_on_separated_data(k: int, sizes: tuple) -> None:
    X, _, _ = module_data(seed=40, sizes=sizes, noise=0)
    _, D, _ = _feature_similarity(X.to_numpy(), "pearson", "absolute", False)
    assert _pam(D, k).objective == pytest.approx(_optimum(D, k), rel=1e-12)


# ---------------------------------------------------------------------------
# The silhouette search
# ---------------------------------------------------------------------------


def test_silhouette_search_keeps_fewer_modules_on_equal_scores() -> None:
    """With all distances equal, every partition scores 0, so the fewest modules win."""
    D = 1.0 - np.eye(6)
    partitions = {3: np.array([0, 0, 1, 1, 2, 2]), 2: np.array([0, 0, 0, 1, 1, 1])}
    best, _, table = _silhouette_search(
        D, [3, 2], lambda k: (partitions[k], {}, None), name="n_modules"
    )
    assert best == 1
    assert table["silhouette"].tolist() == [0.0, 0.0]
    assert table["chosen"].tolist() == [False, True]


def test_silhouette_search_skips_a_candidate_without_2_to_n_minus_1_groups() -> None:
    D = 1.0 - np.eye(4)
    partitions = {"one": np.zeros(4, dtype=int), "two": np.array([0, 0, 1, 1])}
    best, _, table = _silhouette_search(
        D, ["one", "two"], lambda key: (partitions[key], {}, None), name="setting"
    )
    assert best == 1
    assert np.isnan(table["silhouette"].iloc[0])
    with pytest.raises(ValueError, match="between 2 and 3 groups"):
        _silhouette_search(D, ["one"], lambda key: (partitions[key], {}, None), name="setting")


def test_auto_picks_the_number_of_modules_with_the_highest_silhouette() -> None:
    X, _, _ = module_data(seed=41, noise=0)
    reducer = fit_quietly(MedoidModuleReducer(n_modules_range=(2, 8)), X)
    table = reducer.selection_table_
    assert list(table.columns) == [
        "n_modules",
        "n_groups",
        "silhouette",
        "objective",
        "n_iter",
        "converged",
        "chosen",
    ]
    assert table["n_modules"].tolist() == list(range(2, 9))
    chosen = table.loc[table["chosen"]].iloc[0]
    assert chosen["silhouette"] == table["silhouette"].max()
    assert chosen["n_modules"] == 3
    assert len(reducer.module_names_) == 3
    _, D, _ = _feature_similarity(X.to_numpy(), "spearman", "absolute", False)
    expected = silhouette_score(D, _pam(D, 3).labels, metric="precomputed")
    assert chosen["silhouette"] == pytest.approx(expected, rel=1e-12)


def test_parallel_search_gives_the_same_table() -> None:
    X, _, _ = module_data(seed=41, noise=0)
    serial = fit_quietly(MedoidModuleReducer(n_modules_range=(2, 6)), X)
    parallel = fit_quietly(MedoidModuleReducer(n_modules_range=(2, 6), n_jobs=2), X)
    pd.testing.assert_frame_equal(parallel.selection_table_, serial.selection_table_)


def test_auto_range_stops_below_the_number_of_features() -> None:
    X, _, _ = module_data(seed=42, sizes=(3, 3), noise=0)
    reducer = fit_quietly(MedoidModuleReducer(), X)
    assert reducer.selection_table_["n_modules"].tolist() == [2, 3, 4, 5]


def test_fixed_n_modules_has_no_selection_table() -> None:
    X, _, _ = module_data(seed=42)
    assert fit_quietly(MedoidModuleReducer(n_modules=3), X).selection_table_ is None


# ---------------------------------------------------------------------------
# Medoids, convergence and the feature order
# ---------------------------------------------------------------------------


def test_medoids_are_the_centres_and_the_representatives() -> None:
    X, _, _ = module_data(seed=43)
    reducer = fit_quietly(MedoidModuleReducer(n_modules=3), X)
    summary = reducer.module_summary_.set_index("module")
    assert summary["center"].to_dict() == reducer.medoids_
    assert reducer.representatives_ == reducer.medoids_
    for module, medoid in reducer.medoids_.items():
        assert medoid in reducer.get_module_assignments()[module]


def test_merged_module_keeps_the_medoid_of_its_largest_cluster() -> None:
    X, _, _ = module_data(seed=44, sizes=(10,), noise=0)
    split = fit_quietly(MedoidModuleReducer(n_modules=2, min_module_size=1), X)
    merged = fit_quietly(
        MedoidModuleReducer(n_modules=2, min_module_size=1, me_diss_threshold=0.5), X
    )
    assert merged.get_module_sizes() == {"M1": 10}
    assert merged.medoids_ == {"M1": split.medoids_["M1"]}


def test_max_iter_stops_pam_with_a_convergence_warning() -> None:
    X = pd.DataFrame(np.random.default_rng(3).standard_normal((40, 30)))
    X.columns = [f"f{j}" for j in range(30)]
    reducer = MedoidModuleReducer(n_modules=6, max_iter=1, min_module_size=1)
    with pytest.warns(ConvergenceWarning, match=r"max_iter \(1\)"):
        reducer.fit(X)
    assert not reducer.converged_
    assert reducer.n_iter_ == 1


def test_the_display_tree_keeps_each_module_together() -> None:
    """PAM has no tree, so it gets one: a tree inside each module, then a tree of the modules."""
    X, _, _ = module_data(seed=45)
    reducer = fit_quietly(MedoidModuleReducer(n_modules=6, min_module_size=3), X)
    labels = pd.Series(reducer.module_labels_, index=X.columns)
    assert "grey" in set(labels)
    artifacts = reducer.get_reduction_artifacts()
    assert is_valid_linkage(artifacts.linkage) and is_monotonic(artifacts.linkage)
    order = labels[list(artifacts.feature_order)].tolist()
    assert len([module for module, _ in groupby(order)]) == len(set(order))  # one block each
    tree = artifacts.linkage
    n = len(tree) + 1
    leaves: dict[int, frozenset[int]] = {i: frozenset([i]) for i in range(n)}
    for k, (a, b, _, _) in enumerate(tree):
        leaves[n + k] = leaves[int(a)] | leaves[int(b)]
    network = list(reducer.feature_names_in_[reducer.network_features_])
    for module in set(order):  # each module (and grey) is one branch of the tree
        members = frozenset(i for i, name in enumerate(network) if labels[name] == module)
        assert members in set(leaves.values())
    fig = reducer.plot_dendrogram()
    assert len(fig.axes[0].collections) > 0  # the branches
    plt.close(fig)


def test_auto_search_on_1000_features_within_60_seconds() -> None:
    X, _, _ = module_data(seed=46, sizes=(100,) * 8, noise=200, rows=150)
    start = time.perf_counter()
    reducer = fit_quietly(MedoidModuleReducer(), X)
    assert time.perf_counter() - start < 60.0
    assert reducer.selection_table_["n_modules"].tolist() == list(range(2, 31))


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def test_two_features_with_a_fixed_number_of_modules() -> None:
    X = np.column_stack([np.arange(10.0), np.arange(10.0) ** 2])
    assert fit_quietly(MedoidModuleReducer(n_modules=1), X).get_module_sizes() == {"M1": 2}
    with pytest.raises(ValueError, match="n_modules_range"):
        MedoidModuleReducer().fit(X)


def test_n_modules_above_the_number_of_network_features_raises() -> None:
    X, _, _ = module_data(seed=47, sizes=(4,), noise=2)
    with pytest.raises(ValueError, match="n_modules"):
        MedoidModuleReducer(n_modules=7).fit(X)


@pytest.mark.parametrize(
    ("params", "name"),
    [
        ({"n_modules": "many"}, "n_modules"),
        ({"n_modules": 0}, "n_modules"),
        ({"n_modules": 2.5}, "n_modules"),
        ({"n_modules_range": (1, 5)}, "n_modules_range"),
        ({"n_modules_range": (5, 3)}, "n_modules_range"),
        ({"n_modules_range": (2,)}, "n_modules_range"),
        ({"n_modules_range": "ab"}, "n_modules_range"),
        ({"max_iter": 0}, "max_iter"),
        ({"max_iter": 1.5}, "max_iter"),
    ],
)
def test_invalid_parameters_raise_with_their_name(params: dict, name: str) -> None:
    X, _, _ = module_data(seed=48)
    with pytest.raises(ValueError, match=name):
        MedoidModuleReducer(**params).fit(X)
