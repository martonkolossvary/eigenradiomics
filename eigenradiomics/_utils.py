"""Shared validation utilities for eigenradiomics."""

from __future__ import annotations

import os
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
import scipy.sparse
from numpy.typing import NDArray
from sklearn.utils.validation import check_is_fitted, validate_data  # noqa: F401


class _SupportsFeatureNames(Protocol):
    feature_names_in_: NDArray
    _feature_names_generated: bool


def validate_feature_matrix(
    X: NDArray | pd.DataFrame,
    *,
    ensure_2d: bool = True,
    allow_nan: bool = False,
    min_samples: int = 1,
    min_features: int = 1,
) -> NDArray:
    """Validate and coerce a feature matrix to a 2-D float numpy array.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input data.
    ensure_2d : bool
        Raise if X is not two-dimensional.
    allow_nan : bool
        If False, raise on NaN values.
    min_samples, min_features : int
        Minimum required dimensions.

    Returns
    -------
    X_arr : ndarray of shape (n_samples, n_features)
    """
    if isinstance(X, pd.DataFrame):
        X_arr = X.to_numpy(dtype=float, na_value=np.nan)
    else:
        X_arr = np.asarray(X, dtype=float)

    if ensure_2d and X_arr.ndim != 2:
        raise ValueError(f"Expected 2-D input, got {X_arr.ndim}-D array.")

    n, m = X_arr.shape
    if n < min_samples:
        raise ValueError(f"Expected at least {min_samples} samples, got {n}.")
    if m < min_features:
        raise ValueError(f"Expected at least {min_features} features, got {m}.")

    if not allow_nan and np.isnan(X_arr).any():
        raise ValueError("Input contains NaN values. Set allow_nan=True to permit them.")

    return cast(NDArray, X_arr)


def extract_feature_names(
    X: NDArray | pd.DataFrame,
    n_features: int | None = None,
) -> NDArray:
    """Return feature names from a DataFrame or generate them for arrays.

    Parameters
    ----------
    X : array-like
        Input data.
    n_features : int, optional
        Override number of features (used when X is not available).

    Returns
    -------
    names : ndarray of str
    """
    if isinstance(X, pd.DataFrame):
        return np.asarray(X.columns, dtype=str)
    m = n_features if n_features is not None else np.asarray(X).shape[1]
    return np.array([f"feature_{i}" for i in range(m)], dtype=str)


def _assert_dense_matrix(X: Any) -> None:
    """Raise TypeError if X is a sparse matrix."""
    if scipy.sparse.issparse(X):
        raise TypeError(
            "Sparse matrices are not supported. "
            "Convert to a dense array or DataFrame before passing to the estimator."
        )


def validate_estimator_input(
    estimator: Any,
    X: NDArray | pd.DataFrame,
    *,
    reset: bool,
    allow_nan: bool = False,
    min_samples: int = 1,
    min_features: int = 1,
) -> NDArray:
    """Validate estimator input and enforce feature identity across fit/transform.

    This wraps scikit-learn's ``validate_data`` so estimators set
    ``n_features_in_`` correctly while still supporting generated feature names
    for numpy inputs. When the fit input was a numpy array, a DataFrame at
    transform gives the scikit-learn warning, not an error.
    """
    _assert_dense_matrix(X)
    feature_name_estimator = cast(_SupportsFeatureNames, estimator)
    has_dataframe_names = isinstance(X, pd.DataFrame)
    had_feature_names = hasattr(estimator, "feature_names_in_")
    stored_feature_names = getattr(estimator, "feature_names_in_", None)
    # Generated names are not real names. Hide them from scikit-learn, so it
    # compares only real names.
    names_generated = getattr(estimator, "_feature_names_generated", False)
    hide_names = not reset and had_feature_names and (not has_dataframe_names or names_generated)

    if hide_names:
        delattr(estimator, "feature_names_in_")

    try:
        X_arr = validate_data(
            estimator,
            X=X,
            y="no_validation",
            reset=reset,
            dtype=float,
            ensure_2d=True,
            ensure_all_finite="allow-nan" if allow_nan else True,
            ensure_min_samples=min_samples,
            ensure_min_features=min_features,
        )
    finally:
        if hide_names:
            feature_name_estimator.feature_names_in_ = cast(NDArray, stored_feature_names)

    names = extract_feature_names(X, n_features=X_arr.shape[1])

    if reset:
        feature_name_estimator.feature_names_in_ = names
        feature_name_estimator._feature_names_generated = not has_dataframe_names
        return cast(NDArray, X_arr)

    check_is_fitted(estimator, "feature_names_in_")
    # Enforce the strict same-order check only when the transform input itself
    # carries real feature names (a DataFrame). Transforming a bare array of the
    # same width after fitting on a DataFrame is a supported scikit-learn pattern
    # (e.g. inside a Pipeline) and must not raise.
    if has_dataframe_names and not names_generated:
        _check_feature_names(
            feature_name_estimator.feature_names_in_,
            names,
            type(estimator).__name__,
        )
    return cast(NDArray, X_arr)


def _check_feature_names(
    expected: NDArray,
    actual: NDArray,
    estimator_name: str,
) -> None:
    """Raise when transform-time feature names differ from fit-time names."""
    if np.array_equal(expected, actual):
        return

    expected_counter = Counter(expected.tolist())
    actual_counter = Counter(actual.tolist())
    missing = list((expected_counter - actual_counter).elements())
    unexpected = list((actual_counter - expected_counter).elements())

    if missing or unexpected:
        missing_str = ", ".join(map(str, missing[:5])) or "none"
        unexpected_str = ", ".join(map(str, unexpected[:5])) or "none"
        raise ValueError(
            f"{estimator_name} expected the same feature names seen during fit. "
            f"Missing: {missing_str}. Unexpected: {unexpected_str}."
        )

    raise ValueError(
        f"{estimator_name} requires input features to be in the same order as during fit."
    )


def check_constant_features(X: NDArray, threshold: float = 1e-12) -> NDArray:
    """Identify constant columns (with standard deviation <= threshold), ignoring NaNs.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Input feature matrix.
    threshold : float, default=1e-12
        Standard deviation threshold.

    Returns
    -------
    constant_mask : ndarray of shape (n_features,)
        Boolean mask where True indicates a constant feature column.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        std = np.nanstd(X, axis=0)
    mask = np.asarray(std <= threshold)
    # Treat entirely-NaN columns as not constant here (handled by missing warnings)
    mask[np.isnan(std)] = False
    return mask


def _format_family_name(name: str) -> str:
    """Format a radiomic family name.

    Abbreviations are formatted as all-caps (e.g. GLCM, GLRLM), and standard
    words are capitalized (e.g. Morphology, Intensity).
    """
    name_lower = name.strip().lower()
    abbreviations = {"glcm", "glrlm", "glszm", "gldzm", "ngtdm", "ngldm", "ivh"}
    if name_lower in abbreviations:
        return name_lower.upper()
    return name.strip().capitalize()


def _save_figure(
    fig: Any,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
    bbox_inches: str | None = "tight",
) -> None:
    """Save a figure to disk in multiple formats.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure object to save.
    path : str or Path, optional
        Save path.
    dpi : int, default=300
        Resolution of the saved image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy.
    bbox_inches : str or None, default="tight"
        Passed to ``fig.savefig``. Use ``None`` for figures using the
        constrained layout engine, which manages margins itself (mixing with
        ``"tight"`` can shift margins and clip out-of-axes artists).

    A PDF or PostScript file embeds TrueType fonts (Type 42), whatever the
    caller set.
    """
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Determine save flags with env fallback
    env_pdf = os.environ.get("SAVE_PDF", "false").lower() in ("true", "1", "yes")
    env_tiff = os.environ.get("SAVE_TIFF", "false").lower() in ("true", "1", "yes")
    env_dpi = os.environ.get("TIFF_DPI")

    do_pdf = save_pdf or env_pdf
    do_tiff = save_tiff or env_tiff

    if env_dpi is not None:
        try:
            tiff_dpi = int(env_dpi)
        except ValueError:
            tiff_dpi = dpi
    else:
        tiff_dpi = dpi

    import matplotlib

    from eigenradiomics._plotting import TRUETYPE

    # TrueType fonts in a PDF or PostScript file, whatever the caller set.
    with matplotlib.rc_context(TRUETYPE):
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
        if do_pdf and path.suffix.lower() != ".pdf":
            fig.savefig(path.with_suffix(".pdf"), dpi=dpi, bbox_inches=bbox_inches)
        if do_tiff and path.suffix.lower() not in (".tiff", ".tif"):
            fig.savefig(path.with_suffix(".tiff"), dpi=tiff_dpi, bbox_inches=bbox_inches)
