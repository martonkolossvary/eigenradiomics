"""spurious_correlation_level and compare_modules: checks of a module solution.

Both follow Clarke et al. (2008): high-dimensional data hold spurious
correlations, and each normalization can give another answer from the same data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from eigenradiomics import compare_modules, spurious_correlation_level
from eigenradiomics.reducers import HierarchicalModuleReducer
from eigenradiomics.reducers._modules import _feature_correlation
from tests.module_cases import fit_quietly, module_data


def _level(levels: pd.DataFrame, column: str, quantile: float) -> float:
    return float(levels.loc[levels["quantile"] == quantile, column].iloc[0])


def test_the_pair_level_matches_the_normal_approximation() -> None:
    """Pearson r of unrelated normal features: the 95% quantile of abs(r) is 1.96 / sqrt(n - 1)."""
    X = np.random.default_rng(0).normal(size=(101, 40))
    levels = spurious_correlation_level(X, correlation_method="pearson", n_permutations=20)
    assert list(levels.columns) == ["quantile", "pair", "largest"]
    assert _level(levels, "pair", 0.95) == pytest.approx(0.196, abs=0.015)
    assert (levels["largest"] > levels["pair"]).all()
    assert levels["largest"].is_monotonic_increasing


def test_more_features_raise_and_more_patients_lower_the_largest_chance_r() -> None:
    rng = np.random.default_rng(1)

    def largest(n: int, p: int) -> float:
        levels = spurious_correlation_level(rng.normal(size=(n, p)), n_permutations=10)
        return _level(levels, "largest", 0.5)

    assert largest(60, 100) > largest(60, 20) > largest(240, 20)


def test_the_shuffles_remove_the_planted_links() -> None:
    """The planted modules give abs(r) above 0.9; chance alone stays far below."""
    X, _, _ = module_data(seed=2)
    observed = np.abs(_feature_correlation(X.to_numpy(), "spearman", False))
    assert observed[np.triu_indices(X.shape[1], k=1)].max() > 0.9
    levels = spurious_correlation_level(X, n_permutations=20)
    assert _level(levels, "largest", 0.99) < 0.6


@pytest.mark.parametrize("method", ["pearson", "kendall", "bicor", "gaussian_rank"])
def test_missing_values_use_the_pairwise_rows(method: str) -> None:
    X = np.random.default_rng(3).normal(size=(50, 10))
    X[np.random.default_rng(4).random(X.shape) < 0.1] = np.nan
    levels = spurious_correlation_level(X, correlation_method=method, n_permutations=5)
    assert np.isfinite(levels[["pair", "largest"]].to_numpy()).all()


def test_a_fixed_seed_gives_the_same_levels() -> None:
    X = pd.DataFrame(np.random.default_rng(5).normal(size=(30, 8)))
    first = spurious_correlation_level(X, n_permutations=5, quantiles=[0.9])
    pd.testing.assert_frame_equal(
        first, spurious_correlation_level(X, n_permutations=5, quantiles=[0.9])
    )
    assert first["quantile"].tolist() == [0.9]


@pytest.mark.parametrize(
    ("shape", "kwargs", "message"),
    [
        ((30, 5), {"correlation_method": "distance"}, "correlation_method"),
        ((30, 5), {"n_permutations": 0}, "n_permutations"),
        ((30, 5), {"n_permutations": 1.5}, "n_permutations"),
        ((30, 5), {"n_permutations": True}, "n_permutations"),
        ((30, 5), {"quantiles": (0.5, 1.0)}, "quantiles"),
        ((30, 5), {"quantiles": ()}, "quantiles"),
        ((2, 5), {}, "at least 3 rows"),
        ((30, 1), {}, "at least 3 rows and 2 features"),
    ],
)
def test_spurious_level_errors(shape: tuple[int, int], kwargs: dict, message: str) -> None:
    X = np.random.default_rng(6).normal(size=shape)
    with pytest.raises(ValueError, match=message):
        spurious_correlation_level(X, **kwargs)


def test_features_without_variation_have_no_level() -> None:
    with pytest.raises(ValueError, match="No feature pair has a defined correlation"):
        spurious_correlation_level(np.ones((10, 3)), n_permutations=2)


# ---------------------------------------------------------------------------
# compare_modules
# ---------------------------------------------------------------------------


def test_the_same_solution_agrees_fully() -> None:
    X, _, _ = module_data(seed=7)
    reducer = fit_quietly(HierarchicalModuleReducer(), X)
    agreement, table = compare_modules(reducer, reducer)
    assert agreement == {
        "adjusted_rand_index": 1.0,
        "n_features": X.shape[1],
        "n_modules_first": 3,
        "n_modules_second": 3,
    }
    assert (table["module"] == table["match"]).all()
    assert (table["jaccard"] == 1.0).all() and (table["grey"] == 0).all()


def test_the_table_gives_the_best_jaccard_match() -> None:
    first = pd.Series(
        {"a": "M1", "b": "M1", "c": "M1", "d": "M1", "e": "M2", "f": "M2", "g": "grey", "h": "M3"}
    )
    second = pd.Series(
        {"a": "X1", "b": "X1", "c": "X1", "d": "X2", "e": "X2", "f": "X2", "g": "grey", "h": None}
    )
    agreement, table = compare_modules(first, second)
    assert table["module"].tolist() == ["M1", "M2", "M3"]  # the largest first
    rows = table.set_index("module")
    m1 = rows.loc["M1"]
    assert (m1["match"], m1["match_size"], m1["shared"], m1["jaccard"]) == ("X1", 3, 3, 0.75)
    assert rows.loc["M2", "match"] == "X2"
    assert rows.loc["M2", "jaccard"] == pytest.approx(2 / 3)
    assert rows.loc["M3", "match"] is None  # its only feature is unassigned in second
    assert rows.loc["M3", ["shared", "jaccard", "grey"]].tolist() == [0, 0.0, 1]
    expected = adjusted_rand_score(first, second.fillna("grey"))
    assert agreement["adjusted_rand_index"] == pytest.approx(expected)
    assert (agreement["n_modules_first"], agreement["n_modules_second"]) == (3, 2)


def test_two_correlations_give_the_same_clear_modules() -> None:
    X, _, _ = module_data(seed=8)
    spearman = fit_quietly(HierarchicalModuleReducer(), X)
    bicor = fit_quietly(HierarchicalModuleReducer(correlation_method="bicor"), X)
    agreement, _ = compare_modules(spearman, bicor)
    assert agreement["adjusted_rand_index"] == 1.0


def test_features_in_one_solution_only_do_not_count() -> None:
    first = pd.Series({"a": "M1", "b": "M1", "c": "M2"})
    second = pd.Series({"a": "X1", "b": "X1", "z": "X2"})
    with pytest.warns(UserWarning, match=r"2 feature\(s\) are in one solution only"):
        agreement, table = compare_modules(first, second)
    assert agreement["n_features"] == 2
    assert table["module"].tolist() == ["M1"]


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        (HierarchicalModuleReducer(), pd.Series({"a": "M1"}), "first must be a fitted module"),
        (pd.Series({"a": "M1"}), [1, 2], "second must be a fitted module"),
        (pd.Series(["M1", "M2"], index=["a", "a"]), pd.Series({"a": "M1"}), "repeated feature"),
        (pd.Series({"a": "M1"}), pd.Series({"b": "M1"}), "no feature in common"),
    ],
)
def test_compare_modules_errors(first: object, second: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compare_modules(first, second)
