"""Robust PCA by spherical principal components, as a scikit-learn compatible reducer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.utils.validation import check_is_fitted

from eigenradiomics.reducers._base import BaseReducer
from eigenradiomics.reducers._modules import _is_integer

#: The stop rule of the spatial median (rrcov's ``delta``).
_DELTA = 1e-8


def _mad(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """The median absolute deviation of each column, times 1.4826 (as R's ``mad``)."""
    deviation: NDArray[np.float64] = 1.4826 * np.median(
        np.abs(values - np.median(values, axis=0)), axis=0
    )
    return deviation


def _spatial_median(X: NDArray[np.float64]) -> tuple[NDArray[np.float64], float, int]:
    """Return the spatial median, the distance limit of a row at the centre, and the steps.

    The Weiszfeld steps of rrcov's ``spatial.median``: start at the medians,
    weight each row by 1 / its distance (a row closer than ``delta`` times the
    median distance gets the weight of that small distance), and stop when the
    centre moves by ``delta * sqrt(p)`` or less.
    """
    centre = np.median(X, axis=0)
    limit, steps = 0.0, 0
    while steps < 10_000:
        steps += 1
        distance = np.sqrt(((X - centre) ** 2).sum(axis=1))
        limit = _DELTA * float(np.median(distance))
        far = distance > limit
        if not far.any():  # every row is at the centre
            break
        weights = np.full(len(X), limit)
        weights[far] = 1.0 / distance[far]
        new = weights @ X / weights.sum()
        moved = float(np.sqrt(((new - centre) ** 2).sum()))
        centre = new
        if moved <= _DELTA * np.sqrt(X.shape[1]):
            break
    return centre, limit, steps


class RobustPCAReducer(BaseReducer):
    """Robust PCA by spherical principal components (Locantore et al. 1999).

    A few outlying patients (a failed segmentation, an image artefact) can turn
    the axes of an ordinary PCA towards themselves. Spherical PCA limits the
    pull of each patient:

    1. Scale each feature by its MAD (median absolute deviation, times 1.4826).
    2. Centre at the spatial median: the point with the smallest sum of
       distances to the patients.
    3. Move each patient onto the unit sphere around this centre, so that each
       patient has the same weight.
    4. Take the principal axes of the patients on the sphere. The variance of a
       component is the squared MAD of the patients' projections on its axis,
       and the components are sorted by it.

    The result equals R's ``rrcov::PcaLocantore(x, scale = TRUE, delta = 1e-8)``.
    ``transform`` centres and scales a new patient with the training values and
    projects it onto the axes, without the sphere step. A feature with a MAD of
    0 (more than half of the patients share one value) is scaled by its SD; a
    constant feature keeps a scale of 1. Each axis has its largest abs(loading)
    positive.

    Parameters
    ----------
    n_components : int or None, default=None
        The number of components; None keeps all, up to the rank of the data.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        The axes, in the space of the scaled features.
    explained_variance_ : ndarray of shape (n_components_,)
        The robust variance (squared MAD of the scores) of each component.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        The share of each component in the robust variance of all components.
    center_ : ndarray of shape (n_features,)
        The spatial median, in the units of the features.
    scale_ : ndarray of shape (n_features,)
        The scale of each feature: its MAD (or its SD, or 1).
    n_components_ : int
        The number of components.
    n_iter_ : int
        The Weiszfeld steps of the spatial median.
    """

    _reducer_prefix: str = "robust_pca"

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> RobustPCAReducer:
        """Fit the robust centre, scale and axes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features without missing values.
        y : ignored
        """
        X_arr = self._validate_input(X, reset=True, allow_nan=False)
        n, p = X_arr.shape
        k = self.n_components
        if k is not None and (
            isinstance(k, (bool, np.bool_)) or not _is_integer(k) or not 1 <= k <= p
        ):
            raise ValueError(
                f"n_components must be None or an integer from 1 to n_features ({p}), got {k!r}."
            )
        mad, sd = _mad(X_arr), X_arr.std(axis=0)
        self.scale_ = np.where(mad > 0, mad, np.where(sd > 0, sd, 1.0))
        Z = X_arr / self.scale_
        centre, limit, self.n_iter_ = _spatial_median(Z)
        offsets = Z - centre
        norms = np.sqrt((offsets**2).sum(axis=1))
        sphere = np.zeros_like(offsets)
        far = norms > limit
        sphere[far] = offsets[far] / norms[far, None]
        # The axes of the sphered rows, centred at their mean as rrcov's PcaClassic does.
        _, singular, directions = np.linalg.svd(sphere - sphere.mean(axis=0), full_matrices=False)
        tolerance = singular.max(initial=0.0) * max(n, p) * np.finfo(float).eps
        rank = int(np.count_nonzero(singular > tolerance))
        axes = directions[: max(rank, 1)]
        peaks = axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)]
        axes = axes * np.where(peaks < 0, -1.0, 1.0)[:, None]
        spread = _mad(sphere @ axes.T)
        order = np.argsort(-spread, kind="stable")
        k = len(axes) if k is None else min(int(k), len(axes))
        self.components_ = axes[order][:k]
        variances = spread[order] ** 2
        self.explained_variance_ = variances[:k]
        total = variances.sum()
        self.explained_variance_ratio_ = variances[:k] / total if total > 0 else variances[:k]
        self.center_ = centre * self.scale_
        self.n_components_ = k
        return self

    def transform(self, X: NDArray | pd.DataFrame) -> NDArray:
        """Return the scores: the scaled distance to the centre, on the axes."""
        check_is_fitted(self, "components_")
        X_arr = self._validate_input(X, reset=False, allow_nan=False)
        scores: NDArray = ((X_arr - self.center_) / self.scale_) @ self.components_.T
        return scores

    def inverse_transform(self, Y: NDArray) -> NDArray:
        """Map scores back to the features."""
        check_is_fitted(self, "components_")
        restored: NDArray = np.asarray(Y) @ self.components_ * self.scale_ + self.center_
        return restored

    def _artifact_feature_importances(self) -> pd.DataFrame | None:
        """The loadings, and the largest abs(loading) of each feature."""
        check_is_fitted(self, "components_")
        frame = pd.DataFrame(
            self.components_.T,
            index=self.feature_names_in_,
            columns=[f"component_{i}" for i in range(self.n_components_)],
        )
        frame["importance"] = np.abs(self.components_).max(axis=0)
        return frame
