"""Cases and result collection for the WGCNAReducer golden test.

``dev/make_wgcna_golden.py`` uses this module to write ``tests/data/wgcna_golden.npz``.
``tests/test_wgcna_golden.py`` uses it to compare new results with the stored ones.

Each case also runs with ``tree_cut="pywgcna"`` (the cases with the suffix
``_pywgcna``). Their stored outputs equal the outputs of the code before the R
tree cut (except the score names, which now name the modules), so they show
that the old results stay available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

GOLDEN_PATH = Path(__file__).resolve().parent / "data" / "wgcna_golden.npz"

# The reducer parameters of each case. The cases cover the default signed hybrid
# network, the pairwise missing-value path (with constant, all-NaN and sparse
# columns), and an unsigned Spearman network with two components per module.
CASE_PARAMS: dict[str, dict[str, Any]] = {
    "clear": {"soft_power": 6, "min_module_size": 5, "verbose": 0},
    "pairwise": {
        "soft_power": 6,
        "min_module_size": 4,
        "missing_strategy": "pairwise",
        "verbose": 0,
    },
    "spearman2": {
        "soft_power": 6,
        "min_module_size": 5,
        "network_type": "unsigned",
        "tom_type": "unsigned",
        "correlation_method": "spearman",
        "n_module_components": 2,
        "include_grey": True,
        "orient_eigengenes": "hub_feature",
        "verbose": 0,
    },
}
_LEGACY = "_pywgcna"  # the suffix of a case with the PyWGCNA 2.2.1 tree cut
CASE_PARAMS.update(
    {case + _LEGACY: {**params, "tree_cut": "pywgcna"} for case, params in CASE_PARAMS.items()}
)

_SEEDS = {"clear": 20261127, "pairwise": 20261128, "spearman2": 20261129}


def _module_block(rng: np.random.Generator, n_rows: int, size: int, signed: bool) -> np.ndarray:
    """Return ``size`` features that share one factor (loadings 0.75 to 0.95)."""
    factor = rng.standard_normal(n_rows)
    loading = rng.uniform(0.75, 0.95, size)
    if signed:
        loading = loading * rng.choice([-1.0, 1.0], size)
    noise = rng.standard_normal((n_rows, size))
    block: np.ndarray = factor[:, None] * loading + noise * np.sqrt(1.0 - loading**2)
    return block


def make_case_data(case: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the seeded training rows and new rows of one case."""
    case = case.removesuffix(_LEGACY)  # a legacy case uses the data of its base case
    rng = np.random.default_rng(_SEEDS[case])
    if case == "clear":
        n_fit, n_new = 60, 15
        n = n_fit + n_new
        blocks = [_module_block(rng, n, size, signed=False) for size in (14, 12, 10, 8, 6)]
        blocks.append(rng.standard_normal((n, 6)))
        X = np.hstack(blocks)
    elif case == "pairwise":
        n_fit, n_new = 50, 12
        n = n_fit + n_new
        blocks = [_module_block(rng, n, size, signed=False) for size in (12, 10, 8, 6)]
        blocks.append(rng.standard_normal((n, 2)))
        X = np.hstack(blocks)
        X[rng.random(X.shape) < 0.05] = np.nan  # 5% of the values are missing
        constant = np.column_stack([np.full(n, 3.0), np.full(n, -1.0)])
        all_missing = np.full((n, 1), np.nan)
        all_missing[n_fit:, 0] = rng.standard_normal(n_new)  # observed in new rows only
        sparse = np.full((n, 1), np.nan)
        sparse[[0, 1, 2], 0] = rng.standard_normal(3)  # 3 training values
        sparse[n_fit:, 0] = rng.standard_normal(n_new)
        X = np.hstack([X, constant, all_missing, sparse])
    elif case == "spearman2":
        n_fit, n_new = 60, 15
        n = n_fit + n_new
        blocks = [_module_block(rng, n, size, signed=True) for size in (12, 10, 9, 7)]
        blocks.append(rng.standard_normal((n, 8)))
        X = np.hstack(blocks)
        X[:, ::3] = np.exp(X[:, ::3])  # skewed features
    else:
        raise ValueError(f"unknown case {case!r}")
    columns = [f"{case}_{j:02d}" for j in range(X.shape[1])]
    frame = pd.DataFrame(X, columns=columns)
    return frame.iloc[:n_fit].reset_index(drop=True), frame.iloc[n_fit:].reset_index(drop=True)


def collect_results(
    reducer: Any, X_fit: pd.DataFrame, X_new: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Return the outputs of a fitted WGCNAReducer as named arrays.

    String and integer arrays must match exactly; float arrays within a tolerance.
    """
    out: dict[str, np.ndarray] = {
        "feature_names_in": np.asarray(reducer.feature_names_in_, dtype=str),
        "module_colors": np.asarray(reducer.module_colors_, dtype=str),
        "module_names": np.asarray(reducer.module_names_, dtype=str),
        "network_features": np.asarray(reducer.network_features_, dtype=np.int64),
        "n_components": np.asarray(reducer.n_components_, dtype=np.int64),
        "soft_power": np.asarray(reducer.soft_power_, dtype=np.int64),
        "feature_names_out": np.asarray(reducer.get_feature_names_out(), dtype=str),
    }
    impute = reducer.impute_values_
    out["impute_values"] = np.asarray([] if impute is None else impute, dtype=float)
    for mod in reducer.module_names_:
        out[f"assignment__{mod}"] = np.asarray(reducer.module_assignments_[mod], dtype=np.int64)
        out[f"centers__{mod}"] = np.asarray(reducer.module_centers_[mod], dtype=float)
        out[f"scales__{mod}"] = np.asarray(reducer.module_scales_[mod], dtype=float)
        out[f"loadings__{mod}"] = np.asarray(reducer.module_loadings_[mod], dtype=float)

    Y_new = np.asarray(reducer.transform(X_new), dtype=float)
    out["transform_fit"] = np.asarray(reducer.transform(X_fit), dtype=float)
    out["transform_new"] = Y_new
    out["inverse_new"] = np.asarray(reducer.inverse_transform(Y_new), dtype=float)

    artifacts = reducer.get_reduction_artifacts()
    out["artifacts_available"] = np.asarray(artifacts.available(), dtype=str)
    out["linkage"] = np.asarray(artifacts.linkage, dtype=float)
    out["feature_order"] = np.asarray(artifacts.feature_order, dtype=str)
    out["cluster_labels"] = artifacts.cluster_labels.to_numpy(dtype=str)
    out["cluster_label_index"] = artifacts.cluster_labels.index.to_numpy(dtype=str)
    importances = artifacts.feature_importances
    out["importance_feature"] = importances["feature"].to_numpy(dtype=str)
    out["importance_module"] = importances["module"].to_numpy(dtype=str)
    out["importance_loading"] = importances["loading"].to_numpy(dtype=float)
    out["importance_importance"] = importances["importance"].to_numpy(dtype=float)
    return out


def public_names(cls: type) -> list[str]:
    """Return the sorted public attribute names of a class."""
    return sorted(name for name in dir(cls) if not name.startswith("_"))
