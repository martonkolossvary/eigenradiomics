"""Checks of new patients against a fitted reducer or subtype clusterer.

A frozen model scores any new patient, also one from a new scanner or with a
state that the training data never showed. :func:`check_new_samples` flags such
patients before their scores are trusted.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.model_selection import KFold

from eigenradiomics.reducers._modules import _is_integer


def _rows(X: Any, positions: NDArray[np.intp]) -> Any:
    """Return the rows of a DataFrame or an array at the positions."""
    return X.iloc[positions] if isinstance(X, pd.DataFrame) else np.asarray(X)[positions]


def _statistics(model: Any, X_fit: Any, X_score: Any) -> dict[str, NDArray[np.float64]]:
    """Return the statistics of the rows X_score, for a model fitted on X_fit."""
    from eigenradiomics.subtypes import SubtypeClusterer

    if isinstance(model, SubtypeClusterer):
        return {"distance": np.asarray(model.transform(X_score)).min(axis=1)}
    reference = np.asarray(model.transform(X_fit), dtype=float)
    if reference.shape[1] == 0:
        raise ValueError(f"{type(model).__name__} gives no scores, so there is nothing to check.")
    precision = np.linalg.pinv(np.atleast_2d(np.cov(reference, rowvar=False)))
    scores = np.asarray(model.transform(X_score), dtype=float)
    centred = scores - reference.mean(axis=0)
    result = {"t2": np.einsum("ij,jk,ik->i", centred, precision, centred)}
    try:
        restored = np.asarray(model.inverse_transform(scores), dtype=float)
    except NotImplementedError:
        return result
    sd = np.nanstd(np.asarray(X_fit, dtype=float), axis=0, ddof=1)
    sd[~(sd > 0)] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a row without values
        result["q"] = np.nanmean(((np.asarray(X_score, dtype=float) - restored) / sd) ** 2, axis=1)
    return result


def check_new_samples(
    model: Any,
    X_train: NDArray | pd.DataFrame,
    X_new: NDArray | pd.DataFrame,
    *,
    cv: int = 5,
    quantile: float = 0.99,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """Flag new patients that do not fit a fitted reducer or subtype clusterer.

    For a reducer, two statistics describe a new patient:

    - ``t2``, Hotelling's T²: the Mahalanobis distance of its scores from the
      training scores. A large value is an extreme patient inside the model.
    - ``q``, the projection residual: the mean squared difference between its
      features and their reconstruction from its scores, in training SDs, over
      its observed features. A large value is a patient that the model cannot
      describe, for example from a new scanner. Only reducers with
      ``inverse_transform`` give ``q``.

    For a :class:`~eigenradiomics.subtypes.SubtypeClusterer`, the statistic is
    ``distance``: the distance to the nearest centre (in the space of
    ``transform``). Assignment never creates a new subtype, so a far patient
    still gets a subtype.

    The limits must hold for patients that the fit did not see. The function
    therefore refits a clone of the model in ``cv`` folds of ``X_train``,
    scores each held-out fold, and takes the ``quantile`` of these values. A
    clusterer clone keeps the fitted number of clusters. The fitted model
    itself scores ``X_new``.

    Parameters
    ----------
    model : fitted reducer or SubtypeClusterer
        The model, fitted on ``X_train``.
    X_train : array-like of shape (n_samples, n_features)
        The training data of the model.
    X_new : array-like of shape (n_new, n_features)
        The new patients.
    cv : int, default=5
        The number of folds for the limits.
    quantile : float, default=0.99
        The quantile of the held-out values that sets each limit, in (0, 1).
    random_state : int, optional, default=42
        The seed of the folds.

    Returns
    -------
    checks : DataFrame
        One row for each new patient (the index of ``X_new``): each statistic,
        its limit (``t2_limit``, ``q_limit`` or ``distance_limit``) and
        ``outside`` (True when a statistic is above its limit).
    """
    if isinstance(cv, bool) or not _is_integer(cv) or not 2 <= cv <= len(X_train):
        raise ValueError(
            f"cv must be an integer from 2 to the number of training rows; got {cv!r}."
        )
    if not isinstance(quantile, float) or not 0 < quantile < 1:
        raise ValueError(f"quantile must be a number in (0, 1); got {quantile!r}.")
    held_out: dict[str, list[NDArray[np.float64]]] = {}
    folds = KFold(n_splits=int(cv), shuffle=True, random_state=random_state)
    for train, test in folds.split(np.arange(len(X_train))):
        fold = clone(model)
        if hasattr(model, "n_clusters_"):
            fold.set_params(n_clusters=model.n_clusters_)
        fit_rows = _rows(X_train, train)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fold.fit(fit_rows)
            values = _statistics(fold, fit_rows, _rows(X_train, test))
        for name, value in values.items():
            held_out.setdefault(name, []).append(value)
    current = _statistics(model, X_train, X_new)
    n_new = len(next(iter(current.values())))
    index = X_new.index if isinstance(X_new, pd.DataFrame) else pd.RangeIndex(n_new)
    checks = pd.DataFrame(index=index)
    outside = np.zeros(len(checks), dtype=bool)
    for name, value in current.items():
        limit = float(np.nanquantile(np.concatenate(held_out[name]), quantile))
        checks[name] = value
        checks[f"{name}_limit"] = limit
        outside |= value > limit
    checks["outside"] = outside
    return checks
