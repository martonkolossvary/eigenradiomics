"""PAM and the silhouette search, shared by the feature-module reducers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import silhouette_score

from eigenradiomics.reducers._modules import _is_integer

_BLOCK = 512  # the number of candidate columns in one block of the swap step


class _PamResult(NamedTuple):
    """The result of ``_pam``."""

    medoids: NDArray[np.intp]  # the medoid positions, in increasing order
    labels: NDArray[np.intp]  # the position in ``medoids`` of the medoid of each object
    build_objective: float  # the mean distance to the nearest medoid after BUILD
    objective: float  # the mean distance to the nearest medoid after SWAP
    n_iter: int  # the swap rounds; when PAM converges, the last round finds no swap
    converged: bool  # False when max_iter stopped the swaps


def _is_size_range(value: Any, lowest: int = 2) -> bool:
    """Return True for two integers (low, high) with lowest <= low <= high."""
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(_is_integer(v) for v in value)
        and lowest <= value[0] <= value[1]
    )


def _nearest_two(
    D: NDArray[np.float64], medoids: NDArray[np.intp]
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]:
    """Return the nearest medoid of each object, its distance, and the second distance.

    The nearest medoid is a position in ``medoids``. A medoid is always its own
    nearest medoid. For equal distances, the lower position wins.
    """
    n = len(D)
    Dm = D[:, medoids]
    if len(medoids) == 1:
        return np.zeros(n, dtype=np.intp), Dm[:, 0], np.full(n, np.inf)
    order = np.argsort(Dm, axis=1, kind="stable")
    nearest = order[:, 0].astype(np.intp)
    nearest[medoids] = np.arange(len(medoids))
    second = np.where(nearest == order[:, 0], order[:, 1], order[:, 0])
    rows = np.arange(n)
    return nearest, Dm[rows, nearest], Dm[rows, second]


def _last_max(values: NDArray[np.float64]) -> int:
    """Return the last position whose value is within 1e-12 (relative) of the maximum."""
    top = float(values.max())
    return int(np.flatnonzero(values >= top - 1e-12 * abs(top))[-1])


def _pam(D: NDArray[np.float64], k: int, max_iter: int = 100) -> _PamResult:
    """Partition the objects around k medoids: BUILD, then the FastPAM1 SWAP.

    BUILD (Kaufman and Rousseeuw 1990) takes the object with the lowest sum of
    distances, then each time the object that lowers the total distance most.
    Each SWAP round makes the best swap of a medoid and a non-medoid, while the
    swap lowers the total distance by more than 1e-12 of the total, for at most
    ``max_iter`` rounds. FastPAM1 (Schubert and Rousseeuw 2019) finds the same swaps as the
    original PAM, with O(n^2) work in each round.

    Ties are values within 1e-12 (relative) of the best one. As in R
    ``cluster::pam``, BUILD takes the last tied object, and SWAP takes the
    lowest candidate, then the lowest medoid.
    """
    n = len(D)
    chosen = [_last_max(-D.sum(axis=1))]
    nearest_distance = D[chosen[0]].copy()
    for _ in range(1, k):
        gains = np.empty(n)
        for start in range(0, n, _BLOCK):
            block = D[start : start + _BLOCK]
            gains[start : start + _BLOCK] = np.maximum(nearest_distance - block, 0.0).sum(axis=1)
        gains[chosen] = -np.inf
        new = _last_max(gains)
        chosen.append(new)
        nearest_distance = np.minimum(nearest_distance, D[new])
    build_objective = float(nearest_distance.sum() / n)

    medoids = np.sort(np.asarray(chosen, dtype=np.intp))
    n_iter = 0
    converged = False
    while n_iter < max_iter:
        n_iter += 1
        nearest, dn, ds = _nearest_two(D, medoids)
        tolerance = 1e-12 * float(dn.sum())
        is_medoid = np.zeros(n, dtype=bool)
        is_medoid[medoids] = True
        members = np.zeros((k, n))
        members[nearest, np.arange(n)] = 1.0
        best_delta, best_candidate, best_medoid = 0.0, -1, -1
        for start in range(0, n, _BLOCK):
            Dc = D[:, start : start + _BLOCK]
            # The change of the total distance when medoid i gives its place to
            # candidate c: every object can move to c, and the members of i move
            # to c or to their second medoid.
            shared = np.minimum(Dc - dn[:, None], 0.0).sum(axis=0)
            moved = np.minimum(np.maximum(Dc, dn[:, None]), ds[:, None]) - dn[:, None]
            delta = (shared + members @ moved).T  # one row for each candidate
            delta[is_medoid[start : start + _BLOCK]] = np.inf
            low = float(delta.min())
            if low < best_delta - tolerance:
                first = int(np.flatnonzero(delta.ravel() <= low + tolerance)[0])
                candidate, medoid = divmod(first, k)
                best_delta, best_candidate, best_medoid = low, start + candidate, medoid
        if best_candidate < 0 or best_delta >= -tolerance:
            converged = True
            break
        medoids[best_medoid] = best_candidate
        medoids.sort()
    nearest, dn, _ = _nearest_two(D, medoids)
    return _PamResult(medoids, nearest, build_objective, float(dn.sum() / n), n_iter, converged)


def _silhouette_search(
    D: NDArray[np.float64],
    candidates: Sequence[Any],
    fit_one: Callable[[Any], tuple[NDArray[np.intp], dict[str, Any], Any]],
    *,
    name: str,
    n_jobs: int | None = None,
) -> tuple[int, list[tuple[NDArray[np.intp], dict[str, Any], Any]], pd.DataFrame]:
    """Fit each candidate setting and keep the one with the highest mean silhouette.

    ``fit_one`` returns the group of each object, the table columns of its fit,
    and a result to keep. The silhouette needs from 2 to n - 1 groups, so the
    search skips a candidate outside this range. For equal silhouettes, the
    candidate with fewer groups wins, then the earlier candidate.

    Returns the position of the chosen candidate, all fits, and a table with one
    row for each candidate.
    """
    fits: list[tuple[NDArray[np.intp], dict[str, Any], Any]]
    if n_jobs is not None and n_jobs != 1:
        from joblib import Parallel, delayed

        jobs = (delayed(fit_one)(candidate) for candidate in candidates)
        fits = list(Parallel(n_jobs=n_jobs, prefer="threads")(jobs))
    else:
        fits = [fit_one(candidate) for candidate in candidates]
    rows = []
    best, best_key = -1, (np.inf, np.inf)
    for position, (candidate, (labels, row, _)) in enumerate(zip(candidates, fits, strict=True)):
        n_groups = len(np.unique(labels))
        score = np.nan
        if 2 <= n_groups <= len(D) - 1:
            score = float(silhouette_score(D, labels, metric="precomputed"))
            if (-score, n_groups) < best_key:
                best, best_key = position, (-score, n_groups)
        rows.append({name: candidate, "n_groups": n_groups, "silhouette": score, **row})
    if best < 0:
        raise ValueError(
            f"No {name} gave between 2 and {len(D) - 1} groups, so the silhouette search "
            "has no result."
        )
    table = pd.DataFrame(rows)
    table["chosen"] = np.arange(len(table)) == best
    return best, fits, table
