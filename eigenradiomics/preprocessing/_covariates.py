"""Remove the linear effect of known covariates, and of control features, from each feature."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from eigenradiomics._utils import validate_estimator_input
from eigenradiomics.reducers._modules import _is_integer


def _covariate_matrix(covariates: Any, X: Any, n_rows: int) -> tuple[NDArray, list[str]]:
    """Return the covariates as a numeric matrix and their names.

    A Series or DataFrame aligns to the rows of a DataFrame X by index; an array
    is positional.
    """
    if covariates is None:
        return np.empty((n_rows, 0)), []
    if isinstance(covariates, pd.Series):
        covariates = covariates.to_frame()
    if isinstance(covariates, pd.DataFrame):
        if isinstance(X, pd.DataFrame):
            if not covariates.index.is_unique or set(covariates.index) != set(X.index):
                raise ValueError("covariates must hold each row label of X once.")
            covariates = covariates.reindex(X.index)
        names = [str(column) for column in covariates.columns]
        values = covariates.to_numpy()
    else:
        values = np.asarray(covariates)
        values = values.reshape(len(values), -1) if values.ndim == 1 else values
        names = [f"covariate_{i}" for i in range(values.shape[1])]
    try:
        values = values.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "covariates must be numeric; encode categories first, for example with "
            "pandas.get_dummies(drop_first=True)."
        ) from error
    if values.shape[0] != n_rows:
        raise ValueError(f"covariates must have {n_rows} rows, got {values.shape[0]}.")
    if not np.isfinite(values).all():
        raise ValueError("covariates must have no missing or infinite values.")
    return values, names


class CovariateAdjuster(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Remove the linear effect of known covariates from each feature.

    Many radiomic features follow the size of the region, the scanner or the
    tube voltage, and modules then describe these instead of the biology. The
    adjuster regresses each feature on the covariates by least squares, over
    the training rows where the feature has a value. ``transform`` subtracts the
    fitted part, ``x - (c - c_mean) b``, so each feature keeps its training mean
    and its units, and new rows use the training coefficients.

    With ``control_features``, the adjuster also removes unwanted variation
    (RUV-2, Gagnon-Bartsch and Speed 2012). Control features should carry no
    biology, for example the features of a reference region that only follow
    the scanner. Their leading ``n_control_factors`` principal components join
    the covariates; a new row gets them from its own control features, with the
    training loadings. A covariate or a control factor that moves with the
    biology also removes biology, so check what the adjustment takes away.

    ``covariates`` goes to ``fit`` and ``transform`` as a keyword argument; in a
    ``Pipeline``, scikit-learn metadata routing passes it on
    (``set_fit_request(covariates=True)`` and
    ``set_transform_request(covariates=True)``), as for ``ComBatHarmonizer``.
    Covariates must be numeric and complete. Missing feature values stay missing.

    Parameters
    ----------
    control_features : sequence of str, optional
        The names of the control features.
    n_control_factors : int, default=1
        The control components that join the covariates.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features, n_terms)
        The slope of each feature on each term (covariates, then control factors).
    term_names_ : list of str
        The names of the terms; control factors are ``control_1``, ``control_2``, ...
    term_means_ : ndarray of shape (n_terms,)
        The training mean of each term.
    control_loadings_ : ndarray of shape (n_control_features, n_control_factors) or None
        The loadings of the control components on the z-scored control features.
    """

    def __init__(
        self, *, control_features: Sequence[str] | None = None, n_control_factors: int = 1
    ) -> None:
        self.control_features = control_features
        self.n_control_factors = n_control_factors

    def _get_tags(self) -> dict[str, Any]:
        """Return scikit-learn tags (sklearn < 1.6)."""
        tags = super()._get_tags() if hasattr(super(), "_get_tags") else {}  # type: ignore[misc]
        tags.update({"allow_nan": True})
        return tags

    def __sklearn_tags__(self) -> Any:
        """Return scikit-learn tags (sklearn >= 1.6)."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _control_factors(self, X_arr: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the control components of each row, with the training loadings."""
        if self.control_loadings_ is None:
            return np.empty((len(X_arr), 0))
        z = (X_arr[:, self.control_positions_] - self.control_mean_) / self.control_scale_
        factors: NDArray[np.float64] = np.nan_to_num(z) @ self.control_loadings_
        return factors

    def fit(self, X: Any, y: Any = None, *, covariates: Any = None) -> CovariateAdjuster:
        """Fit the slope of each feature on the covariates and the control factors.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The features; missing values are allowed.
        y : None
            Ignored.
        covariates : DataFrame, Series or array-like, optional
            The covariates of the rows.
        """
        X_arr = validate_estimator_input(self, X, reset=True, allow_nan=True)
        n = len(X_arr)
        values, names = _covariate_matrix(covariates, X, n)
        self.n_covariates_ = values.shape[1]
        self.control_loadings_: NDArray[np.float64] | None = None
        if self.control_features is not None:
            position = {str(name): j for j, name in enumerate(self.feature_names_in_)}
            unknown = [f for f in self.control_features if str(f) not in position]
            if unknown or not self.control_features:
                raise ValueError(
                    "control_features must name input features; unknown: "
                    f"{', '.join(map(str, unknown[:5])) or '(none given)'}."
                )
            k = self.n_control_factors
            n_controls = len(self.control_features)
            if isinstance(k, bool) or not _is_integer(k) or not 1 <= k <= n_controls:
                raise ValueError(
                    "n_control_factors must be an integer from 1 to the number of control "
                    f"features ({n_controls}), got {k!r}."
                )
            self.control_positions_ = [position[str(f)] for f in self.control_features]
            controls = X_arr[:, self.control_positions_]
            self.control_mean_ = np.nanmean(controls, axis=0)
            scale = np.nanstd(controls, axis=0)
            self.control_scale_ = np.where(scale > 0, scale, 1.0)
            z = np.nan_to_num((controls - self.control_mean_) / self.control_scale_)
            self.control_loadings_ = np.linalg.svd(z, full_matrices=False)[2][:k].T
            values = np.column_stack([values, self._control_factors(X_arr)])
            names += [f"control_{i}" for i in range(1, k + 1)]
        if values.shape[1] == 0:
            raise ValueError("CovariateAdjuster needs covariates or control_features.")
        self.term_names_ = names
        self.term_means_ = values.mean(axis=0)
        design = np.column_stack([np.ones(n), values - self.term_means_])
        observed = ~np.isnan(X_arr)
        coef = np.full((X_arr.shape[1], values.shape[1]), np.nan)
        complete = observed.all(axis=0)
        if complete.any():
            coef[complete] = np.linalg.lstsq(design, X_arr[:, complete], rcond=None)[0][1:].T
        for j in np.flatnonzero(~complete):
            rows = observed[:, j]
            if rows.sum() > design.shape[1]:
                coef[j] = np.linalg.lstsq(design[rows], X_arr[rows, j], rcond=None)[0][1:]
        self.coef_ = coef
        return self

    def transform(self, X: Any, *, covariates: Any = None) -> NDArray | pd.DataFrame:
        """Subtract the fitted effect of the covariates and the control factors.

        A feature with too few training values for its slopes stays unchanged.
        """
        check_is_fitted(self, "coef_")
        X_arr = validate_estimator_input(self, X, reset=False, allow_nan=True)
        values, _ = _covariate_matrix(covariates, X, len(X_arr))
        if values.shape[1] != self.n_covariates_:
            raise ValueError(
                f"transform needs the {self.n_covariates_} covariate(s) of fit, "
                f"got {values.shape[1]}."
            )
        terms = np.column_stack([values, self._control_factors(X_arr)]) - self.term_means_
        adjusted = X_arr - terms @ np.nan_to_num(self.coef_).T
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(adjusted, index=X.index, columns=X.columns)
        return adjusted

    def fit_transform(self, X: Any, y: Any = None, *, covariates: Any = None) -> Any:
        """Fit on X and the covariates, then adjust X."""
        return self.fit(X, covariates=covariates).transform(X, covariates=covariates)
