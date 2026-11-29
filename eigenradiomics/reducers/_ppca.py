"""Probabilistic PCA that fits and scores data with missing values."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted

from eigenradiomics.reducers._base import BaseReducer
from eigenradiomics.reducers._factor import _check_n_components, _parallel_analysis
from eigenradiomics.reducers._modules import _is_integer


def _posterior(
    X: NDArray[np.float64], observed: NDArray[np.bool_], W: NDArray, mu: NDArray, sigma2: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Return the posterior means and covariances of the scores, and the log-likelihood.

    Each row uses only its observed features. The rows with one pattern of
    missing values share one k by k solve.
    """
    n, k = len(X), W.shape[1]
    means = np.zeros((n, k))
    covariances = np.zeros((n, k, k))
    loglike = 0.0
    patterns, groups = np.unique(observed, axis=0, return_inverse=True)
    for g, pattern in enumerate(patterns):
        rows = np.flatnonzero(groups.ravel() == g)
        Wo = W[pattern]
        M = Wo.T @ Wo + sigma2 * np.eye(k)
        M_inv = np.linalg.inv(M)
        residual = X[np.ix_(rows, pattern)] - mu[pattern]
        means[rows] = residual @ Wo @ M_inv
        covariances[rows] = sigma2 * M_inv
        # log N(x_o | mu_o, Wo Wo' + s2 I) by the determinant lemma and Woodbury
        n_obs = int(pattern.sum())
        _, logdet_M = np.linalg.slogdet(M)
        logdet = (n_obs - k) * np.log(sigma2) + logdet_M
        quadratic = (
            np.sum(residual**2, axis=1) - np.sum((residual @ Wo) * means[rows], axis=1)
        ) / sigma2
        loglike -= 0.5 * float(np.sum(n_obs * np.log(2 * np.pi) + logdet + quadratic))
    return means, covariances, loglike


class PPCAReducer(BaseReducer):
    """Probabilistic PCA (Tipping and Bishop 1999) that handles missing values.

    The model is x = W z + mu + e, with scores z ~ N(0, I) and one noise
    variance for all features. The EM algorithm uses only the observed values
    of each row (Ilin and Raiko 2010), so the fit needs no imputation, and
    ``transform`` scores a new patient from the features that it has: the
    posterior mean of its scores. ``impute`` fills the missing values with the
    reconstruction. On complete data, the components span the leading PCA
    directions.

    Give z-scored features (for example from ``RadiomicsPrepTransformer``,
    which keeps the missing values). The components are orthogonal, sorted by
    their variance, and each has its largest abs(loading) positive.

    Parameters
    ----------
    n_components : int or "parallel", default="parallel"
        The number of components, or "parallel" for Horn's parallel analysis
        (pairwise correlations when values are missing).
    tol : float, default=1e-6
        The stop rule: the relative change of the log-likelihood.
    max_iter : int, default=1000
        The most EM iterations.
    n_permutations : int, default=100
        The shuffled data sets of the parallel analysis.
    random_state : int, RandomState instance or None, default=None
        The seed of the parallel analysis.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        The loadings W, one row for each component.
    noise_variance_ : float
        The noise variance.
    mean_ : ndarray of shape (n_features,)
        The fitted mean of each feature.
    log_likelihood_ : float
        The log-likelihood of the observed training values.
    n_iter_ : int
        The EM iterations.
    n_components_ : int
        The number of components.
    parallel_table_ : DataFrame or None
        For ``n_components="parallel"``: the table of the parallel analysis.
    """

    _reducer_prefix: str = "ppca"

    def __init__(
        self,
        n_components: int | str = "parallel",
        *,
        tol: float = 1e-6,
        max_iter: int = 1000,
        n_permutations: int = 100,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_components = n_components
        self.tol = tol
        self.max_iter = max_iter
        self.n_permutations = n_permutations
        self.random_state = random_state

    def _get_tags(self) -> dict[str, bool]:
        """Return scikit-learn tags for estimator checks (sklearn < 1.6)."""
        tags = super()._get_tags()
        tags["allow_nan"] = True
        return tags

    def __sklearn_tags__(self) -> Any:
        """Return scikit-learn tags for estimator checks (sklearn >= 1.6)."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> PPCAReducer:
        """Fit W, mu and the noise variance by EM on the observed values.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            z-scored features; missing values are allowed.
        y : ignored
        """
        X_arr = self._validate_input(X, reset=True, allow_nan=True)
        n, p = X_arr.shape
        _check_n_components(self, p)
        if not _is_integer(self.max_iter) or self.max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {self.max_iter!r}.")
        observed = ~np.isnan(X_arr)
        empty = np.flatnonzero(~observed.any(axis=0))
        if empty.size:
            names = ", ".join(str(self.feature_names_in_[j]) for j in empty[:5])
            raise ValueError(f"{empty.size} feature(s) have no value: {names}.")
        self.parallel_table_: pd.DataFrame | None = None
        k = self.n_components
        if k == "parallel":
            k, self.parallel_table_ = _parallel_analysis(
                X_arr, self.n_permutations, self.random_state
            )
        k = int(k)
        if k >= p:
            raise ValueError(
                "n_components must be below the number of features; got "
                f"n_components={k} and n_features={p}."
            )
        # Start from the PCA of the mean-filled data.
        mu = np.nanmean(X_arr, axis=0)
        filled = np.where(observed, X_arr, mu)
        values, vectors = np.linalg.eigh(np.cov(filled, rowvar=False, bias=True))
        values, vectors = values[::-1], vectors[:, ::-1]
        sigma2 = max(float(values[k:].mean()), 1e-6)
        W = vectors[:, :k] * np.sqrt(np.maximum(values[:k] - sigma2, 1e-6))
        X0 = np.where(observed, X_arr, 0.0)
        mask = observed.astype(float)
        previous = 0.0
        for iteration in range(1, self.max_iter + 1):
            means, covariances, loglike = _posterior(X_arr, observed, W, mu, sigma2)
            mu = ((X0 - means @ W.T) * mask).sum(axis=0) / mask.sum(axis=0)
            centred = (X0 - mu) * mask
            second = means[:, :, None] * means[:, None, :] + covariances
            B = np.einsum("nj,nab->jab", mask, second)
            W = np.linalg.solve(B, (centred.T @ means)[:, :, None])[:, :, 0]
            fitted = means @ W.T
            spread = np.einsum("ja,jab,jb->", W, np.einsum("nj,nab->jab", mask, covariances), W)
            sigma2 = float((((X0 - fitted - mu) * mask) ** 2).sum() + spread) / mask.sum()
            sigma2 = max(sigma2, 1e-12)
            if iteration > 1 and abs(loglike - previous) <= self.tol * abs(loglike):
                break
            previous = loglike
        else:
            warnings.warn(
                f"PPCA did not converge in {self.max_iter} iterations; raise max_iter.",
                ConvergenceWarning,
                stacklevel=2,
            )
        # Rotate W to orthogonal columns (the principal axes), sorted by variance.
        U, S, _ = np.linalg.svd(W, full_matrices=False)
        loadings = U * S
        peaks = loadings[np.abs(loadings).argmax(axis=0), np.arange(k)]
        loadings = loadings * np.where(peaks < 0, -1.0, 1.0)
        self.components_ = loadings.T
        self.noise_variance_ = sigma2
        self.mean_ = mu
        self.n_iter_ = iteration
        self.n_components_ = k
        self.log_likelihood_ = _posterior(X_arr, observed, loadings, mu, sigma2)[2]
        return self

    def transform(self, X: NDArray | pd.DataFrame) -> NDArray:
        """Return the posterior mean of the scores, from the observed features of each row."""
        check_is_fitted(self, "components_")
        X_arr = self._validate_input(X, reset=False, allow_nan=True)
        observed = ~np.isnan(X_arr)
        means, _, _ = _posterior(
            np.where(observed, X_arr, 0.0),
            observed,
            self.components_.T,
            self.mean_,
            self.noise_variance_,
        )
        return means

    def inverse_transform(self, Y: NDArray) -> NDArray:
        """Map scores back to the features: Y W' + mu."""
        check_is_fitted(self, "components_")
        restored: NDArray = np.asarray(Y) @ self.components_ + self.mean_
        return restored

    def impute(self, X: NDArray | pd.DataFrame) -> NDArray | pd.DataFrame:
        """Fill the missing values of X with their reconstruction; keep the observed values."""
        check_is_fitted(self, "components_")
        X_arr = self._validate_input(X, reset=False, allow_nan=True)
        filled = np.where(np.isnan(X_arr), self.inverse_transform(self.transform(X_arr)), X_arr)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(filled, index=X.index, columns=X.columns)
        return filled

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
