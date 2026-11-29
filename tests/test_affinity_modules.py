"""AffinityModuleReducer: affinity propagation (AP) on the feature similarity.

The shared contracts (transform, pickle, missing values, analysis tools) are in
``test_module_contracts.py``; these tests check what is special to AP.
"""

from __future__ import annotations

import numpy as np
import pytest

from eigenradiomics.reducers._affinity import AffinityModuleReducer
from eigenradiomics.reducers._modules import _feature_similarity
from tests.module_cases import fit_quietly, module_data, partition


def test_each_feature_joins_the_exemplar_with_the_highest_similarity() -> None:
    """At convergence, AP puts each feature with its most similar exemplar."""
    X, _, _ = module_data(seed=31, sizes=(9, 7, 5), noise=3)
    reducer = fit_quietly(AffinityModuleReducer(min_module_size=1, random_state=0), X)
    S, _, _ = _feature_similarity(X.to_numpy(), "spearman", "absolute", False)
    names = list(X.columns)
    exemplars = {module: names.index(name) for module, name in reducer.exemplars_.items()}
    assert len(set(exemplars.values())) == len(exemplars)  # one exemplar per module
    for module, members in reducer.get_module_assignments().items():
        assert reducer.exemplars_[module] in members  # the exemplar is in its own module
        for feature in members:
            best = max(exemplars, key=lambda m: S[names.index(feature), exemplars[m]])
            assert best == module


def test_modules_are_pure_and_the_seed_fixes_the_result() -> None:
    X, _, truth = module_data(seed=32, sizes=(10, 8, 6), noise=4)
    first = fit_quietly(AffinityModuleReducer(random_state=0), X)
    second = fit_quietly(AffinityModuleReducer(random_state=0), X)
    assert partition(first) == partition(second)
    group = dict(zip(X.columns, truth, strict=True))
    for members in first.get_module_assignments().values():
        planted = {group[feature] for feature in members if group[feature] >= 0}
        assert len(planted) <= 1  # never two planted modules in one module


def test_auto_keeps_the_highest_silhouette_of_the_converged_preferences() -> None:
    X, _, _ = module_data(seed=33, sizes=(10, 8, 6), noise=4)
    reducer = fit_quietly(AffinityModuleReducer(random_state=0), X)
    table = reducer.selection_table_
    assert len(table) == 11 and table["converged"].all()
    chosen = table.loc[table["chosen"]].iloc[0]
    assert chosen["silhouette"] == table["silhouette"].max()
    assert reducer.preference_ == chosen["preference"]
    S, _, _ = _feature_similarity(X.to_numpy(), "spearman", "absolute", False)
    off = S[np.triu_indices(len(S), k=1)]
    expected = [np.quantile(off, 0.05 * k) for k in range(11)]
    np.testing.assert_allclose(table["preference"], expected)
    fixed = fit_quietly(AffinityModuleReducer(preference="median", random_state=0), X)
    assert fixed.selection_table_ is None and fixed.preference_ == np.median(off)


def test_a_fit_that_does_not_converge_raises() -> None:
    X, _, _ = module_data(seed=34)
    with pytest.raises(ValueError, match="damping"):
        AffinityModuleReducer(preference="median", max_iter=1, convergence_iter=1).fit(X)
    with pytest.raises(ValueError, match="did not converge for any preference"):
        AffinityModuleReducer(max_iter=1, convergence_iter=1).fit(X)


def test_equal_similarities_pass_on_the_scikit_learn_warning() -> None:
    rng = np.random.default_rng(35)
    base = rng.normal(size=(30, 1))
    X = np.hstack([base, 2 * base, 3 * base + 1, base - 4])  # every pair has r = 1
    with pytest.warns(UserWarning, match="mutually equal similarities"):
        AffinityModuleReducer(preference="median").fit(X)
    with pytest.warns(UserWarning, match="the silhouette could not choose"):
        AffinityModuleReducer().fit(X)


@pytest.mark.parametrize(
    ("params", "name"),
    [
        ({"preference": "high"}, "preference"),
        ({"preference": np.inf}, "preference"),
        ({"preference_quantiles": [0.1, 1.5]}, "preference_quantiles"),
        ({"preference_quantiles": []}, "preference_quantiles"),
        ({"preference_quantiles": "0.5"}, "preference_quantiles"),
        ({"damping": 0.2}, "damping"),
        ({"max_iter": 0}, "max_iter"),
        ({"convergence_iter": 1.5}, "convergence_iter"),
        ({"random_state": "seed"}, "random_state"),
    ],
)
def test_parameter_errors_name_the_parameter(params: dict, name: str) -> None:
    X, _, _ = module_data(seed=36)
    with pytest.raises(ValueError, match=name):
        AffinityModuleReducer(**params).fit(X)
