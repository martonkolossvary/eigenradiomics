"""Independent component analysis with a stability step, as a scikit-learn reducer."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from eigenradiomics.reducers._base import BaseReducer
from eigenradiomics.reducers._factor import _check_n_components, _parallel_analysis
from eigenradiomics.reducers._modules import _is_integer


class ICAReducer(BaseReducer):
    """Dimensionality reduction by independent component analysis (FastICA).

    ICA finds components with scores that are as independent as possible. Where
    PCA mixes two sources of variation (for example a scanner effect and a
    biological process), ICA can keep them apart, if their scores are not
    normally distributed. An ICA solution depends on its random start and on
    the sample, so the fit runs FastICA ``n_runs`` times on all rows (each run
    with its own start) and ``n_runs`` times on bootstrap samples of the rows,
    as Icasso does (Himberg et al. 2004). The stability of a component is the
    mean, over the bootstrap runs, of its best abs(Tucker congruence) with
    their components. The reducer keeps the run on all rows with the highest
    mean stability. Components of normally distributed sources change from
    sample to sample, so they get a lower stability.

    Give z-scored features (for example from ``RadiomicsPrepTransformer``). The
    components are sorted by the variance that they explain, and each has its
    largest abs(loading) positive. The scores have unit variance.

    Parameters
    ----------
    n_components : int or "parallel", default="parallel"
        The number of components, or "parallel" for Horn's parallel analysis.
    n_runs : int, default=20
        The FastICA runs on all rows, and also the runs on bootstrap samples.
    max_iter : int, default=1000
        The most iterations of a run.
    tol : float, default=1e-4
        The stop rule of a run.
    n_permutations : int, default=100
        The shuffled data sets of the parallel analysis.
    random_state : int, RandomState instance or None, default=None
        The seed of the runs and of the parallel analysis.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        The loadings: the mixing matrix, transposed. A row gives the feature
        pattern of one component.
    unmixing_ : ndarray of shape (n_components_, n_features)
        The scores are (X - mean_) @ unmixing_.T.
    mean_ : ndarray of shape (n_features,)
        The training mean of each feature.
    stability_ : ndarray of shape (n_components_,)
        The stability of each component, from 0 to 1. A value near 1 means that
        every bootstrap run found the component.
    n_components_ : int
        The number of components.
    n_iter_ : int
        The iterations of the kept run.
    n_converged_ : int
        The runs on all rows that converged.
    parallel_table_ : DataFrame or None
        For ``n_components="parallel"``: the table of the parallel analysis.
    """

    _reducer_prefix: str = "ica"

    def __init__(
        self,
        n_components: int | str = "parallel",
        *,
        n_runs: int = 20,
        max_iter: int = 1000,
        tol: float = 1e-4,
        n_permutations: int = 100,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_components = n_components
        self.n_runs = n_runs
        self.max_iter = max_iter
        self.tol = tol
        self.n_permutations = n_permutations
        self.random_state = random_state

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> ICAReducer:
        """Run FastICA on all rows and on bootstrap samples; keep the most stable run.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            z-scored features without missing values.
        y : ignored
        """
        X_arr = self._validate_input(X, reset=True, allow_nan=False)
        _check_n_components(self, X_arr.shape[1])
        runs = self.n_runs
        if isinstance(runs, (bool, np.bool_)) or not _is_integer(runs) or runs < 1:
            raise ValueError(f"n_runs must be a positive integer, got {runs!r}.")
        seed = check_random_state(self.random_state).randint(np.iinfo(np.int32).max)
        self.parallel_table_: pd.DataFrame | None = None
        k = self.n_components
        if k == "parallel":
            k, self.parallel_table_ = _parallel_analysis(X_arr, self.n_permutations, seed)
        rng = np.random.default_rng(seed)
        seeds = rng.integers(np.iinfo(np.int32).max, size=2 * runs)
        samples = [rng.integers(len(X_arr), size=len(X_arr)) for _ in range(runs)]

        def run(data: NDArray[np.float64], run_seed: int) -> FastICA:
            return FastICA(
                n_components=int(k),
                whiten="unit-variance",
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=int(run_seed),
            ).fit(data)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fits = [run(X_arr, s) for s in seeds[:runs]]
            boot = [run(X_arr[rows], s) for rows, s in zip(samples, seeds[runs:], strict=True)]
        self.n_converged_ = sum(ica.n_iter_ < self.max_iter for ica in fits)
        if self.n_converged_ < runs:
            warnings.warn(
                f"{runs - self.n_converged_} of {runs} FastICA run(s) did not converge; "
                "raise max_iter.",
                ConvergenceWarning,
                stacklevel=2,
            )

        # The stability of a component: its mean best abs(congruence) with the bootstrap runs.
        def unit(ica: FastICA) -> NDArray[np.float64]:
            columns: NDArray[np.float64] = ica.mixing_ / np.linalg.norm(ica.mixing_, axis=0)
            return columns

        bootstrap = [unit(ica) for ica in boot]
        stability = np.array(
            [np.mean([np.abs(unit(f).T @ b).max(axis=1) for b in bootstrap], axis=0) for f in fits]
        )
        best = int(np.argmax(stability.mean(axis=1)))
        mixing, unmixing = fits[best].mixing_, fits[best].components_
        order = np.argsort(-(mixing**2).sum(axis=0), kind="stable")
        mixing, unmixing = mixing[:, order], unmixing[order]
        peaks = mixing[np.abs(mixing).argmax(axis=0), np.arange(mixing.shape[1])]
        signs = np.where(peaks < 0, -1.0, 1.0)
        self.components_ = (mixing * signs).T
        self.unmixing_ = unmixing * signs[:, None]
        self.mean_ = fits[best].mean_
        self.n_iter_ = int(fits[best].n_iter_)
        self.stability_ = stability[best][order]
        self.n_components_ = int(k)
        return self

    def transform(self, X: NDArray | pd.DataFrame) -> NDArray:
        """Return the component scores of each row."""
        check_is_fitted(self, "unmixing_")
        X_arr = self._validate_input(X, reset=False, allow_nan=False)
        scores: NDArray = (X_arr - self.mean_) @ self.unmixing_.T
        return scores

    def inverse_transform(self, Y: NDArray) -> NDArray:
        """Map component scores back to the features: Y @ components_ + mean_."""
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
