#!/usr/bin/env python3
"""Write the seeded input matrices for the R reference results.

Run both scripts from the repository root, in this order::

    poetry run python dev/reference/make_inputs.py
    Rscript dev/reference/r_reference.R

The files go to ``tests/data/reference/``. Python and R read the same distance
matrices, so a test compares the clustering methods and not the correlation code.

The feature distances are 1 - abs(Pearson r). Spearman correlations on few rows
take few distinct values, so they tie (358 repeated values in ``features_b``), and
ties let R and SciPy build different, equally valid trees. Pearson distances of
continuous data have no ties. The R script also computes its own Pearson and
Spearman distances from the data, for the test of the similarity helper.
"""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "data" / "reference"

# Module sizes, noise features, rows, the correlation between module factors and the seed.
FEATURE_SETS = {
    "features_a": {
        "sizes": (16, 12, 10, 6),
        "noise": 4,
        "rows": 60,
        "factor_corr": 0.2,
        "seed": 101,
    },
    "features_b": {
        "sizes": (15, 12, 10, 8, 5, 4),
        "noise": 6,
        "rows": 40,
        "factor_corr": 0.3,
        "seed": 202,
    },
}
PATIENT_SETS = {
    "patients_a": {"sizes": (25, 20, 15), "scores": 6, "separation": 2.5, "seed": 303},
}


def _write_csv(path: Path, values: np.ndarray, names: list[str]) -> None:
    """Write a matrix with a header row and 17 significant digits (exact doubles)."""
    np.savetxt(path, values, delimiter=",", fmt="%.17g", header=",".join(names), comments="")


def _feature_set(
    sizes: tuple[int, ...], noise: int, rows: int, factor_corr: float, seed: int
) -> np.ndarray:
    """Features in modules with random signs; every third feature is skewed."""
    rng = np.random.default_rng(seed)
    k = len(sizes)
    cov = np.full((k, k), factor_corr) + (1.0 - factor_corr) * np.eye(k)
    factors = rng.multivariate_normal(np.zeros(k), cov, size=rows)
    blocks = []
    for m, size in enumerate(sizes):
        loading = rng.uniform(0.6, 0.95, size) * rng.choice([-1.0, 1.0], size)
        noise_part = rng.standard_normal((rows, size)) * np.sqrt(1.0 - loading**2)
        blocks.append(factors[:, [m]] * loading + noise_part)
    blocks.append(rng.standard_normal((rows, noise)))
    X = np.hstack(blocks)
    X[:, ::3] = np.exp(X[:, ::3])
    return X


def _pearson_distance(X: np.ndarray) -> np.ndarray:
    """Return 1 - abs(Pearson r), symmetric, with a zero diagonal."""
    D = 1.0 - np.abs(np.corrcoef(X, rowvar=False))
    D = np.clip((D + D.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)
    return D


def _repeated_values(D: np.ndarray) -> int:
    """Return how many distinct off-diagonal values occur more than once."""
    _, counts = np.unique(D[np.triu_indices(len(D), k=1)], return_counts=True)
    return int((counts > 1).sum())


def _patient_set(sizes: tuple[int, ...], scores: int, separation: float, seed: int) -> np.ndarray:
    """Patients in clusters around random centres, in a space of latent scores."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((len(sizes), scores))
    centres *= separation / np.linalg.norm(centres, axis=1, keepdims=True)
    groups = [
        centre + rng.standard_normal((size, scores))
        for centre, size in zip(centres, sizes, strict=True)
    ]
    return np.vstack(groups)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "sets": {},
    }
    sets: dict[str, object] = {}
    for name, spec in FEATURE_SETS.items():
        X = _feature_set(**spec)  # type: ignore[arg-type]
        D = _pearson_distance(X)
        if _repeated_values(D):
            raise RuntimeError(f"{name}: the distance matrix has tied values")
        names = [f"{name[-1]}_{j:02d}" for j in range(X.shape[1])]
        _write_csv(OUT / f"{name}.csv", X, names)
        _write_csv(OUT / f"{name}_distance.csv", D, names)
        sets[name] = {**spec, "distance": "1 - abs(Pearson r)", "shape": list(X.shape)}
    for name, spec in PATIENT_SETS.items():
        X = _patient_set(**spec)  # type: ignore[arg-type]
        D = squareform(pdist(X))
        if _repeated_values(D):
            raise RuntimeError(f"{name}: the distance matrix has tied values")
        names = [f"score_{j}" for j in range(X.shape[1])]
        rows = [f"p_{i:02d}" for i in range(X.shape[0])]
        _write_csv(OUT / f"{name}.csv", X, names)
        _write_csv(OUT / f"{name}_distance.csv", D, rows)
        sets[name] = {**spec, "distance": "Euclidean", "shape": list(X.shape)}
    meta["sets"] = sets
    (OUT / "inputs.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {2 * len(sets)} CSV files and inputs.json to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
