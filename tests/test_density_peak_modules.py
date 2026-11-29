"""DensityPeakModuleReducer: clustering by density peaks (CDP) on the feature similarity.

The shared contracts (transform, pickle, missing values, analysis tools) are in
``test_module_contracts.py``; these tests check what is special to CDP.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from eigenradiomics.reducers._density_peaks import (
    DensityPeakModuleReducer,
    _density_peak_groups,
    _density_peaks,
)
from eigenradiomics.reducers._modules import _feature_similarity
from tests.module_cases import fit_quietly, module_data

# Seven points on a line: A, B, C at 0, 1, 2 and D, E, F, G at 10, 11, 12, 13.
POSITIONS = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 13.0])
LINE = np.abs(POSITIONS[:, None] - POSITIONS[None]) / 13.0


def test_a_hand_computed_example_with_the_cutoff_kernel() -> None:
    """dc = 1.5 / 13: each point counts its neighbours at distance 1 (as computed by hand)."""
    rho, delta, nearest, order = _density_peaks(LINE, 1.5 / 13.0, "cutoff")
    np.testing.assert_array_equal(rho, [1, 2, 1, 1, 2, 2, 1])
    np.testing.assert_array_equal(order, [1, 4, 5, 0, 2, 3, 6])  # B, E, F tie: input order
    np.testing.assert_allclose(delta * 13.0, [1, 12, 1, 1, 10, 1, 1])  # B: its largest distance
    np.testing.assert_array_equal(nearest, [1, -1, 1, 4, 1, 4, 5])
    groups, centers = _density_peak_groups(2, rho, delta, nearest, order)
    assert centers == [1, 4]  # B (densest) and E (gamma 20)
    np.testing.assert_array_equal(groups, [0, 0, 0, 1, 1, 1, 1])


def test_the_gaussian_kernel_sums_the_other_features() -> None:
    dc = 0.1
    rho, delta, nearest, order = _density_peaks(LINE, dc, "gaussian")
    expected = np.exp(-((LINE / dc) ** 2)).sum(axis=1) - 1.0  # leave out the feature itself
    np.testing.assert_allclose(rho, expected)
    for position in range(1, len(order)):
        feature, denser = order[position], order[:position]
        assert delta[feature] == LINE[feature, denser].min()


def test_each_other_feature_takes_the_module_of_its_nearest_denser_feature() -> None:
    X, _, _ = module_data(seed=41, sizes=(9, 7, 5), noise=3)
    reducer = fit_quietly(DensityPeakModuleReducer(n_modules=3, min_module_size=1), X)
    _, D, _ = _feature_similarity(X.to_numpy(), "spearman", "absolute", False)
    rho, delta, nearest, order = _density_peaks(D, reducer.dc_, "gaussian")
    np.testing.assert_allclose(reducer.rho_.to_numpy(), rho)
    labels = dict(zip(X.columns, reducer.module_labels_, strict=True))
    names = list(X.columns)
    centers = {names.index(center) for center in reducer.centers_.values()}
    for feature in range(len(names)):
        if feature not in centers:
            assert labels[names[feature]] == labels[names[nearest[feature]]]


def test_dc_auto_and_the_silhouette_search() -> None:
    X, _, _ = module_data(seed=42, sizes=(10, 8, 6), noise=4)
    reducer = fit_quietly(DensityPeakModuleReducer(), X)
    _, D, _ = _feature_similarity(X.to_numpy(), "spearman", "absolute", False)
    assert reducer.dc_ == np.quantile(D[np.triu_indices(len(D), k=1)], 0.02)
    table = reducer.selection_table_
    chosen = table.loc[table["chosen"]].iloc[0]
    assert chosen["silhouette"] == table["silhouette"].max()
    assert reducer.selection_table_["n_modules"].tolist() == list(range(2, 28))  # 28 features
    fixed = fit_quietly(DensityPeakModuleReducer(n_modules=2, dc=0.3, kernel="cutoff"), X)
    assert fixed.selection_table_ is None and fixed.dc_ == 0.3


def test_identical_features_use_the_smallest_positive_distance() -> None:
    rng = np.random.default_rng(43)
    base, other = rng.normal(size=(30, 1)), rng.normal(size=(30, 1))
    X = np.hstack([base] * 8 + [other, other + rng.normal(scale=0.5, size=(30, 1))])
    reducer = fit_quietly(DensityPeakModuleReducer(n_modules=2), X)
    _, D, _ = _feature_similarity(X, "spearman", "absolute", False)
    pairs = D[np.triu_indices(len(D), k=1)]
    assert reducer.dc_ == pairs[pairs > 0].min()


def test_the_decision_graph_marks_the_centres() -> None:
    X, _, _ = module_data(seed=44)
    reducer = fit_quietly(DensityPeakModuleReducer(n_modules=3), X)
    fig = reducer.plot_decision_graph()
    ax = fig.axes[0]
    assert len(ax.collections) == 1 + len(reducer.centers_)
    assert {t.get_text() for t in ax.texts} == set(reducer.centers_)
    plt.close(fig)
    fig, ax = plt.subplots()
    assert reducer.plot_decision_graph(ax=ax) is fig
    plt.close(fig)


def test_n_modules_must_fit_the_features() -> None:
    X, _, _ = module_data(seed=45)
    with pytest.raises(ValueError, match="at most the number of non-constant features"):
        DensityPeakModuleReducer(n_modules=500).fit(X)
    with pytest.raises(ValueError, match="needs n_modules_range"):
        DensityPeakModuleReducer(n_modules_range=(40, 50)).fit(X)


@pytest.mark.parametrize(
    ("params", "name"),
    [
        ({"n_modules": 0}, "n_modules"),
        ({"n_modules": "many"}, "n_modules"),
        ({"n_modules_range": (5, 2)}, "n_modules_range"),
        ({"dc": -0.1}, "dc"),
        ({"dc": "wide"}, "dc"),
        ({"dc_quantile": 1.0}, "dc_quantile"),
        ({"kernel": "box"}, "kernel"),
    ],
)
def test_parameter_errors_name_the_parameter(params: dict, name: str) -> None:
    X, _, _ = module_data(seed=46)
    with pytest.raises(ValueError, match=name):
        DensityPeakModuleReducer(**params).fit(X)
