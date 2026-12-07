"""Custom scikit-learn compatible preprocessing transformer for radiomics."""

from __future__ import annotations

import warnings
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.preprocessing import PowerTransformer
from sklearn.utils.validation import check_is_fitted

from eigenradiomics._utils import validate_estimator_input


class RadiomicsPrepTransformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """scikit-learn compatible preprocessor for radiomics features.

    Applies outlier winsorization, Yeo-Johnson power transformation, and z-score
    standardization column-by-column while natively preserving and carrying NaN
    values (avoiding failures caused by standard sklearn transformers on incomplete matrices).

    Like the reducers, the transformer stores the feature names seen during
    ``fit`` and rejects inputs at ``transform`` time whose feature names or
    order differ, preventing silently misapplied per-column parameters.

    Parameters
    ----------
    winsor_lower : float or None, default=0.01
        Quantile used as the lower clipping boundary for winsorization. None
        turns off clipping at the lower side. Note that 0.0 still clips new
        data at ``transform`` to the training minimum.
    winsor_upper : float or None, default=0.99
        Quantile used as the upper clipping boundary for winsorization. None
        turns off clipping at the upper side; 1.0 still clips new data to the
        training maximum.
    skip_yeo_johnson : bool, default=False
        If True, skips the Yeo-Johnson power transformation step.
    standardize : bool, default=True
        If True, standardizes features to zero mean and unit variance.
    standardize_before_yeo_johnson : bool, default=False
        If True, z-scores each feature (with the training mean and SD) before the
        Yeo-Johnson step. The power transform is not scale-free: for a feature
        with a narrow range far from zero (for example 1.00 to 1.18), its fitted
        lambda can be extreme (beyond -30), and the values then become nearly
        equal. A z-score first keeps lambda moderate.

    Warns
    -----
    UserWarning
        At ``fit``, when Yeo-Johnson makes a feature nearly constant (spread below
        1e-6 of its magnitude). The feature then carries no information; set
        ``standardize_before_yeo_johnson=True`` or ``skip_yeo_johnson=True``.
    """

    def __init__(
        self,
        *,
        winsor_lower: float | None = 0.01,
        winsor_upper: float | None = 0.99,
        skip_yeo_johnson: bool = False,
        standardize: bool = True,
        standardize_before_yeo_johnson: bool = False,
    ):
        self.winsor_lower = winsor_lower
        self.winsor_upper = winsor_upper
        self.skip_yeo_johnson = skip_yeo_johnson
        self.standardize = standardize
        self.standardize_before_yeo_johnson = standardize_before_yeo_johnson

    def _get_tags(self) -> dict[str, Any]:
        """Return scikit-learn tags for estimator checks (sklearn < 1.6)."""
        tags = super()._get_tags() if hasattr(super(), "_get_tags") else {}  # type: ignore[misc]
        tags.update({"allow_nan": True})
        return tags

    def __sklearn_tags__(self) -> Any:
        """Return scikit-learn tags for estimator checks (sklearn >= 1.6)."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def fit(self, X: Any, y: Any = None) -> RadiomicsPrepTransformer:
        """Fit preprocessing parameters for each feature.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix containing raw radiomics values, potentially with NaNs.
        y : None
            Ignored.

        Returns
        -------
        self : RadiomicsPrepTransformer
            Fitted transformer.
        """
        low_q = 0.0 if self.winsor_lower is None else self.winsor_lower
        high_q = 1.0 if self.winsor_upper is None else self.winsor_upper
        if not 0.0 <= low_q < high_q <= 1.0:
            raise ValueError(
                "winsor_lower and winsor_upper must satisfy 0 <= lower < upper <= 1 "
                f"(or be None), got {self.winsor_lower!r} and {self.winsor_upper!r}."
            )
        # Validate inputs and store feature_names_in_ / n_features_in_.
        X_arr = validate_estimator_input(self, X, reset=True, allow_nan=True)
        n_samples, n_features = X_arr.shape

        self.winsor_bounds_: list[tuple[float, float]] = []
        self.power_transformers_: list[PowerTransformer | None] = []
        self.scales_: list[tuple[float, float]] = []
        self.pre_scales_: list[tuple[float, float]] = []
        collapsed = np.zeros(n_features, dtype=bool)
        all_nan_cols = []

        for col_idx in range(n_features):
            col_vals = X_arr[:, col_idx]
            valid_mask = ~np.isnan(col_vals)
            valid_vals = col_vals[valid_mask]

            if len(valid_vals) == 0:
                # Handle completely missing columns
                all_nan_cols.append(col_idx)
                self.winsor_bounds_.append((np.nan, np.nan))
                self.power_transformers_.append(None)
                self.scales_.append((0.0, 1.0))
                self.pre_scales_.append((0.0, 1.0))
                continue

            # 1. Winsorization bounds
            # None means no clipping at that side (an infinite bound).
            lower = (
                -np.inf
                if self.winsor_lower is None
                else float(np.percentile(valid_vals, self.winsor_lower * 100))
            )
            upper = (
                np.inf
                if self.winsor_upper is None
                else float(np.percentile(valid_vals, self.winsor_upper * 100))
            )
            self.winsor_bounds_.append((lower, upper))

            # Apply winsorization
            clipped = np.clip(valid_vals, lower, upper)

            # 2. Yeo-Johnson, optionally on z-scores of the clipped values
            pt = None
            pre_scale = (0.0, 1.0)
            if not self.skip_yeo_johnson:
                # Skip transformation if column is constant to avoid PowerTransformer error
                if np.nanvar(clipped) > 1e-12:
                    if self.standardize_before_yeo_johnson:
                        pre_scale = (float(np.mean(clipped)), float(np.std(clipped)))
                    pt = PowerTransformer(method="yeo-johnson", standardize=False)
                    inputs = ((clipped - pre_scale[0]) / pre_scale[1]).reshape(-1, 1)
                    pt.fit(inputs)
                    transformed = pt.transform(inputs).ravel()
                    level = float(np.max(np.abs(transformed)))
                    collapsed[col_idx] = float(np.std(transformed)) <= 1e-6 * max(level, 1e-300)
                else:
                    transformed = clipped
            else:
                transformed = clipped

            self.power_transformers_.append(pt)
            self.pre_scales_.append(pre_scale)

            # 3. Standardization scale
            if self.standardize:
                mean = float(np.nanmean(transformed))
                std = float(np.nanstd(transformed, ddof=0))
                self.scales_.append((mean, std))
            else:
                self.scales_.append((0.0, 1.0))

        self.yeo_johnson_collapsed_ = collapsed
        if collapsed.any():
            names = ", ".join(self.feature_names_in_[i] for i in np.flatnonzero(collapsed)[:5])
            suffix = " ..." if collapsed.sum() > 5 else ""
            warnings.warn(
                f"Yeo-Johnson made {int(collapsed.sum())} feature(s) nearly constant "
                f"(fitted lambda far from 0): {names}{suffix}. Set "
                "standardize_before_yeo_johnson=True, or skip_yeo_johnson=True.",
                UserWarning,
                stacklevel=2,
            )

        if all_nan_cols:
            names = ", ".join(self.feature_names_in_[i] for i in all_nan_cols[:5])
            suffix = " ..." if len(all_nan_cols) > 5 else ""
            warnings.warn(
                f"{len(all_nan_cols)} feature(s) are entirely NaN and will be skipped "
                f"during transformation (remains NaN): {names}{suffix}.",
                UserWarning,
                stacklevel=2,
            )

        return self

    def transform(self, X: Any) -> pd.DataFrame | NDArray:
        """Apply fitted winsorization, Yeo-Johnson, and scaling.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix containing raw radiomics values.

        Returns
        -------
        X_trans : pd.DataFrame or ndarray
            Preprocessed feature matrix. Returns a pandas DataFrame if *X* was a DataFrame,
            otherwise returns a numpy array.
        """
        check_is_fitted(self, "n_features_in_")
        X_arr = validate_estimator_input(self, X, reset=False, allow_nan=True)

        n_samples, n_features = X_arr.shape
        X_trans = np.empty_like(X_arr, dtype=float)

        for col_idx in range(n_features):
            col_vals = X_arr[:, col_idx]
            valid_mask = ~np.isnan(col_vals)
            valid_vals = col_vals[valid_mask]

            # Initialize column to NaN
            X_trans[:, col_idx] = np.nan

            if len(valid_vals) == 0:
                continue

            # Fetch fitted parameters
            lower, upper = self.winsor_bounds_[col_idx]
            pt = self.power_transformers_[col_idx]
            mean, std = self.scales_[col_idx]

            # 1. Apply winsorization
            clipped = np.clip(valid_vals, lower, upper)

            # 2. Apply Yeo-Johnson (to z-scores when the fit used them)
            if pt is not None:
                pre_mean, pre_std = self.pre_scales_[col_idx]
                inputs = ((clipped - pre_mean) / pre_std).reshape(-1, 1)
                transformed = pt.transform(inputs).ravel()
            else:
                transformed = clipped

            # 3. Apply standard scaling. A (near-)constant column has no spread to
            # divide by, so it is centered to zero (matching StandardScaler) rather
            # than passed through at its raw magnitude.
            if self.standardize:
                scaled = (transformed - mean) / std if std > 1e-12 else transformed - mean
            else:
                scaled = transformed

            X_trans[valid_mask, col_idx] = scaled

        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(X_trans, index=X.index, columns=X.columns)

        return cast(NDArray, X_trans)

    def get_parameters(self) -> pd.DataFrame:
        """Return the fitted parameters of each feature as a table.

        Save the table with the results, so that a later reader knows the exact
        transform, or so that the same transform can be checked on new data.

        Returns
        -------
        parameters : pandas.DataFrame
            One row per feature, in input order, with ``feature``,
            ``winsor_lower_bound`` and ``winsor_upper_bound`` (``-inf`` and
            ``inf`` without clipping), ``pre_mean`` and ``pre_std`` (the z-score
            before Yeo-Johnson; 0 and 1 without it), ``yeo_johnson_lambda``
            (missing when the step is skipped or the training column is
            constant), ``yeo_johnson_collapsed`` (True when the power step made
            the feature nearly constant), ``mean`` and ``std`` (0 and 1 without
            standardization). A training column with no values has missing bounds.
        """
        check_is_fitted(self, "n_features_in_")
        return pd.DataFrame(
            {
                "feature": [str(name) for name in self.feature_names_in_],
                "winsor_lower_bound": [bounds[0] for bounds in self.winsor_bounds_],
                "winsor_upper_bound": [bounds[1] for bounds in self.winsor_bounds_],
                "pre_mean": [scale[0] for scale in self.pre_scales_],
                "pre_std": [scale[1] for scale in self.pre_scales_],
                "yeo_johnson_lambda": [
                    np.nan if pt is None else float(pt.lambdas_[0])
                    for pt in self.power_transformers_
                ],
                "yeo_johnson_collapsed": [bool(flag) for flag in self.yeo_johnson_collapsed_],
                "mean": [scale[0] for scale in self.scales_],
                "std": [scale[1] for scale in self.scales_],
            }
        )


def apply_prep_parameters(X: pd.DataFrame, parameters: pd.DataFrame) -> pd.DataFrame:
    """Transform new rows with the saved parameters of a fitted RadiomicsPrepTransformer.

    The steps are those of :meth:`RadiomicsPrepTransformer.transform`, from the
    table of :meth:`RadiomicsPrepTransformer.get_parameters` (for example read
    back from a CSV file), so that new samples get the transform of the
    training samples without the fitted object:

    1. Clip each value to ``winsor_lower_bound`` and ``winsor_upper_bound``.
    2. Z-score it with ``pre_mean`` and ``pre_std``.
    3. Apply Yeo-Johnson with ``yeo_johnson_lambda``; a missing lambda skips
       the step.
    4. Z-score it with ``mean`` and ``std``; a ``std`` of 0 only centres.

    A column that the table lacks gives no step (no clipping, a mean of 0 and
    an SD of 1, no lambda), so a table of ``pre_mean``, ``pre_std``,
    ``yeo_johnson_lambda``, ``mean`` and ``std`` is enough. A missing value
    stays missing.

    Parameters
    ----------
    X : pandas.DataFrame
        The new samples x features; it must have each feature of the table.
        Other columns are left out.
    parameters : pandas.DataFrame
        One row per feature, with the feature names in a ``feature`` column or
        in the index.

    Returns
    -------
    pandas.DataFrame
        The transformed features, in the order of the table, with the index of
        *X*.
    """
    from scipy import stats

    table = parameters.set_index("feature") if "feature" in parameters.columns else parameters
    absent = [str(feature) for feature in table.index if feature not in X.columns]
    if absent:
        raise ValueError(f"X lacks {len(absent)} feature(s) of the parameters, e.g. {absent[:3]}.")
    steps = {
        "winsor_lower_bound": -np.inf,
        "winsor_upper_bound": np.inf,
        "pre_mean": 0.0,
        "pre_std": 1.0,
        "yeo_johnson_lambda": np.nan,
        "mean": 0.0,
        "std": 1.0,
    }
    table = table.assign(**{name: value for name, value in steps.items() if name not in table})
    out = {}
    for feature, row in table.iterrows():
        values = X[feature].to_numpy(dtype=float)
        known = ~np.isnan(values)
        x = np.clip(values[known], row["winsor_lower_bound"], row["winsor_upper_bound"])
        x = (x - row["pre_mean"]) / row["pre_std"]
        if np.isfinite(row["yeo_johnson_lambda"]) and len(x):
            x = stats.yeojohnson(x, lmbda=float(row["yeo_johnson_lambda"]))
        x = (x - row["mean"]) / row["std"] if row["std"] > 1e-12 else x - row["mean"]
        column = np.full(len(values), np.nan)
        column[known] = x
        out[feature] = column
    return pd.DataFrame(out, index=X.index)
