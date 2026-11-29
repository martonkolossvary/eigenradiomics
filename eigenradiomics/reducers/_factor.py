"""Factor analysis with an optional rotation, as a scikit-learn compatible reducer.

The module also holds Horn's parallel analysis, which the linear reducers use to
choose their number of components.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.decomposition import FactorAnalysis
from sklearn.utils.validation import check_is_fitted

from eigenradiomics.reducers._base import BaseReducer
from eigenradiomics.reducers._modules import _feature_correlation, _is_integer


def _parallel_analysis(
    X: NDArray[np.float64], n_permutations: int, random_state: Any
) -> tuple[int, pd.DataFrame]:
    """Return the number of components by Horn's parallel analysis, and its table.

    Horn (1965): keep the leading eigenvalues of the feature correlation matrix
    that exceed the 95% quantile of the same eigenvalue in data with each feature
    shuffled on its own. A pair with missing values uses the rows where both
    features have a value. Constant features are left out. At least one
    component is kept.
    """
    varying = np.nanstd(X, axis=0) > 0
    data = X[:, varying]
    pairwise = bool(np.isnan(data).any())

    def eigenvalues(values: NDArray[np.float64]) -> NDArray[np.float64]:
        r = np.nan_to_num(_feature_correlation(values, "pearson", pairwise))
        return np.sort(np.linalg.eigvalsh(r))[::-1]

    observed = eigenvalues(data)
    rng = np.random.default_rng(random_state)
    null = np.array([eigenvalues(rng.permuted(data, axis=0)) for _ in range(n_permutations)])
    threshold = np.quantile(null, 0.95, axis=0)
    above = observed > threshold
    k = max(1, int(np.argmin(above)) if not above.all() else len(above))
    table = pd.DataFrame(
        {
            "component": np.arange(1, len(observed) + 1),
            "eigenvalue": observed,
            "threshold_95": threshold,
            "kept": np.arange(len(observed)) < k,
        }
    )
    return k, table


def _check_n_components(reducer: Any, n_features: int) -> None:
    """Raise a ValueError unless n_components is "parallel" or an integer in [1, n_features]."""
    value = reducer.n_components
    if value == "parallel":
        return
    if (
        isinstance(value, (bool, np.bool_))
        or not _is_integer(value)
        or not 1 <= value <= n_features
    ):
        raise ValueError(
            f"n_components must be 'parallel' or an integer from 1 to n_features "
            f"({n_features}), got {value!r}."
        )


class FactorAnalysisReducer(BaseReducer):
    """Dimensionality reduction by maximum-likelihood factor analysis.

    The model is x = W'z + mu + e: independent factors z with unit variance, and
    a noise e with a variance of its own for each feature (its uniqueness). PCA
    puts all variance of a feature into the components; factor analysis keeps
    the variance that a feature does not share apart. A varimax or quartimax
    rotation then makes each feature load on few factors, so that a factor is
    easier to name. The rotation changes neither the fit nor the uniquenesses.

    Give z-scored features (for example from ``RadiomicsPrepTransformer``): the
    loadings are then on the scale of correlations. The factors are sorted by
    their sum of squared loadings, and each factor has its largest abs(loading)
    positive. ``transform`` gives the posterior mean of the factors.

    Parameters
    ----------
    n_components : int or "parallel", default="parallel"
        The number of factors, or "parallel" for Horn's parallel analysis.
    rotation : {"varimax", "quartimax"} or None, default="varimax"
        The orthogonal rotation of the loadings.
    n_permutations : int, default=100
        The shuffled data sets of the parallel analysis.
    tol : float, default=1e-8
        The stop rule of the fit: the change of the log-likelihood.
    max_iter : int, default=10000
        The most iterations of the fit.
    random_state : int, RandomState instance or None, default=None
        The seed of the parallel analysis.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        The loadings W.
    noise_variance_ : ndarray of shape (n_features,)
        The uniqueness of each feature.
    mean_ : ndarray of shape (n_features,)
        The training mean of each feature.
    n_components_ : int
        The number of factors.
    n_iter_ : int
        The iterations of the fit.
    parallel_table_ : DataFrame or None
        For ``n_components="parallel"``: each eigenvalue, its 95% threshold and
        whether its component is kept.
    """

    _reducer_prefix: str = "fa"

    def __init__(
        self,
        n_components: int | str = "parallel",
        *,
        rotation: str | None = "varimax",
        n_permutations: int = 100,
        tol: float = 1e-8,
        max_iter: int = 10000,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_components = n_components
        self.rotation = rotation
        self.n_permutations = n_permutations
        self.tol = tol
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> FactorAnalysisReducer:
        """Fit the factor model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            z-scored features without missing values.
        y : ignored
        """
        X_arr = self._validate_input(X, reset=True, allow_nan=False)
        _check_n_components(self, X_arr.shape[1])
        if self.rotation not in ("varimax", "quartimax", None):
            raise ValueError(
                f"rotation must be 'varimax', 'quartimax' or None, got {self.rotation!r}."
            )
        self.parallel_table_: pd.DataFrame | None = None
        k = self.n_components
        if k == "parallel":
            k, self.parallel_table_ = _parallel_analysis(
                X_arr, self.n_permutations, self.random_state
            )
        model = FactorAnalysis(
            n_components=int(k),
            rotation=self.rotation,
            tol=self.tol,
            max_iter=self.max_iter,
            svd_method="lapack",
        ).fit(X_arr)
        loadings = model.components_
        order = np.argsort(-(loadings**2).sum(axis=1), kind="stable")
        loadings = loadings[order]
        peaks = np.abs(loadings).argmax(axis=1)
        signs = np.sign(loadings[np.arange(len(loadings)), peaks])
        self.components_ = loadings * np.where(signs == 0, 1.0, signs)[:, None]
        self.noise_variance_ = model.noise_variance_
        self.mean_ = model.mean_
        self.n_iter_ = int(model.n_iter_)
        self.n_components_ = int(k)
        return self

    def transform(self, X: NDArray | pd.DataFrame) -> NDArray:
        """Return the posterior mean of the factors of each row."""
        check_is_fitted(self, "components_")
        X_arr = self._validate_input(X, reset=False, allow_nan=False)
        weighted = self.components_ / self.noise_variance_
        covariance = np.linalg.inv(np.eye(self.n_components_) + weighted @ self.components_.T)
        scores: NDArray = (X_arr - self.mean_) @ weighted.T @ covariance
        return scores

    def inverse_transform(self, Y: NDArray) -> NDArray:
        """Map factor scores back to the features: Y W + mean."""
        check_is_fitted(self, "components_")
        restored: NDArray = np.asarray(Y) @ self.components_ + self.mean_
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
