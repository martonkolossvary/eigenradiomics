"""Shared data and helpers for the tests of the feature-module reducers."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REFERENCE_DIR = Path(__file__).resolve().parent / "data" / "reference"
R_REFERENCE: dict[str, Any] = json.loads((REFERENCE_DIR / "r_reference.json").read_text())
FEATURE_SETS = ("features_a", "features_b")


def reference_features(name: str) -> pd.DataFrame:
    """The stored input matrix of a reference set."""
    return pd.read_csv(REFERENCE_DIR / f"{name}.csv")


def reference_distance(name: str) -> np.ndarray:
    """The stored distance matrix that R clustered."""
    return np.loadtxt(REFERENCE_DIR / f"{name}_distance.csv", delimiter=",", skiprows=1)


def same_partition(a: list, b: list) -> bool:
    """True when two label lists make the same groups (the label values can differ)."""
    pairs = set(zip(a, b, strict=True))
    return len(pairs) == len(set(a)) == len(set(b))


def partition(reducer: Any) -> set[frozenset[str]]:
    """The modules of a fitted reducer as sets of feature names."""
    return {frozenset(members) for members in reducer.get_module_assignments().values()}


def fit_quietly(reducer: Any, X: Any) -> Any:
    """Fit with the warnings silenced (for example, the noise features are grey)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return reducer.fit(X)


def module_data(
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
