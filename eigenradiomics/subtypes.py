"""Patient subtypes: cluster the patients on latent scores, then describe the clusters.

* :class:`SubtypeClusterer` puts the patients into clusters by PAM or k-means on
  latent scores, and puts each new patient into the cluster of its nearest centre.
* :func:`describe_subtypes` tests each feature for a difference between the clusters.
* :func:`subtype_batch_association` tests whether the clusters follow the batch,
  for example the scanner.
* :func:`subtype_null_test` tests whether the clusters are stronger than in data
  without subtypes.
* :func:`subtype_consensus` measures how stable the clusters are over subsamples.
"""

from __future__ import annotations

import warnings
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_samples
from sklearn.mixture import GaussianMixture
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted, validate_data

from eigenradiomics._stats import _fdr_correct, kruskal_effect
from eigenradiomics._utils import (
    check_constant_features,
    extract_feature_names,
    validate_feature_matrix,
)
from eigenradiomics.reducers._module_utils import _is_size_range, _pam, _silhouette_search
from eigenradiomics.reducers._modules import _is_integer


def _distances(A: NDArray[np.float64], B: NDArray[np.float64], metric: str) -> NDArray[np.float64]:
    """Return the distance of each row of A to each row of B.

    "correlation" gives 1 - Pearson r. A constant row has no defined r, so each of
    its pairs gets r = 0, that is, the distance 1.
    """
    D: NDArray[np.float64] = cdist(A, B, metric)
    if metric == "correlation":
        D = np.clip(np.nan_to_num(D, nan=1.0), 0.0, 2.0)
    return D


class SubtypeClusterer(ClusterMixin, TransformerMixin, BaseEstimator):
    """Patient subtypes from PAM, k-means or a Gaussian mixture on latent scores.

    Give the clusterer latent scores, for example the module scores of a module
    reducer, not the raw features. Large blocks of correlated raw features control
    a raw distance, and distances lose contrast in many dimensions.

    The clusterer z-scores each column with the training mean and SD, so that each
    score has the same weight. PAM chooses k medoid patients and puts each patient
    into the cluster of its nearest medoid. k-means uses scikit-learn ``KMeans``.
    With ``n_clusters="auto"``, the clusterer fits each k in ``n_clusters_range``
    and keeps the k with the highest mean silhouette. ``predict`` z-scores new rows
    with the stored mean and SD, and gives the cluster of the nearest centre.

    ``method="gmm"`` fits a Gaussian mixture (scikit-learn ``GaussianMixture``).
    Each patient then gets a probability for each subtype (``predict_proba``),
    and ``predict`` gives the most probable subtype. With ``n_clusters="auto"``,
    the mixture keeps the k with the lowest BIC; with ``n_clusters_range=(1, 8)``
    the BIC can also choose one group, that is, no subtypes.

    Parameters
    ----------
    method : {"pam", "kmeans", "gmm"}, default="pam"
        "pam": partitioning around medoids, as R ``cluster::pam``. "kmeans":
        scikit-learn ``KMeans`` with k-means++ starts (Euclidean distance only).
        "gmm": a Gaussian mixture (Euclidean distance only).
    n_clusters : int or "auto", default="auto"
        The number of clusters, from 1 to n_samples, or "auto" for the silhouette
        search.
    n_clusters_range : tuple of two int, default=(2, 8)
        The smallest and the largest k for "auto". The clusterer cuts the largest k
        to n_samples - 1. The smallest k can be 1 for ``method="gmm"``.
    metric : {"euclidean", "correlation"}, default="euclidean"
        The distance between two patients: the Euclidean distance, or 1 - Pearson r
        between the two rows. "correlation" needs ``method="pam"`` and at least 3
        columns.
    standardize : bool, default=True
        z-score each column with the training mean and SD (denominator n - 1).
        With False, the clusterer uses the units of X.
    n_init : int, default=10
        The number of k-means or mixture starts. PAM ignores it.
    covariance_type : {"full", "tied", "diag", "spherical"}, default="full"
        The covariance of each mixture component (``method="gmm"`` only).
    random_state : int, RandomState instance or None, default=None
        The seed of the k-means and mixture starts. PAM has no randomness.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        The cluster of each training row, by the rule of ``predict``.
    cluster_centers_ : ndarray of shape (n_clusters_, n_features)
        The centre of each cluster in the units of X: the medoid rows (PAM), the
        k-means centroids or the mixture means.
    medoid_indices_ : ndarray of shape (n_clusters_,) or None
        PAM: the row position of each medoid, in increasing order. None for k-means.
    n_clusters_ : int
        The number of clusters.
    selection_table_ : DataFrame or None
        For ``n_clusters="auto"``: one row for each k, with the number of groups,
        the mean silhouette (the BIC for ``method="gmm"``), the fit details and
        the chosen k. None for a fixed ``n_clusters``.
    mixture_ : GaussianMixture or None
        The fitted mixture for ``method="gmm"``; else None.
    silhouette_samples_ : ndarray of shape (n_samples,) or None
        The silhouette width of each training row in its cluster (Rousseeuw
        1987), by the distance of the fit. A row at or below 0 is as close to
        another cluster as to its own, so it sits between subtypes. None with
        one cluster, or with one cluster for each row.
    mean_ : ndarray of shape (n_features,)
        The training mean of each column. Zeros when ``standardize=False``.
    scale_ : ndarray of shape (n_features,)
        The training SD of each column. A constant column gets 1. Ones when
        ``standardize=False``.
    n_features_in_ : int
        The number of columns in ``fit``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        The column names. The clusterer sets them only when X is a DataFrame with
        string column names.

    Notes
    -----
    PAM uses BUILD and SWAP (Kaufman and Rousseeuw 1990) with the FastPAM1 swap
    search (Schubert and Rousseeuw 2019). PAM breaks ties by the input position,
    as R ``cluster::pam`` does: BUILD takes the last tied row, and SWAP takes the
    lowest candidate, then the lowest medoid. The cluster numbers follow the row
    positions of the medoids. For equal silhouettes, the smaller k wins. For
    equal distances to two centres, the lower cluster number wins.
    """

    def __init__(
        self,
        method: str = "pam",
        n_clusters: int | str = "auto",
        n_clusters_range: tuple[int, int] = (2, 8),
        metric: str = "euclidean",
        standardize: bool = True,
        n_init: int = 10,
        covariance_type: str = "full",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.method = method
        self.n_clusters = n_clusters
        self.n_clusters_range = n_clusters_range
        self.metric = metric
        self.standardize = standardize
        self.n_init = n_init
        self.covariance_type = covariance_type
        self.random_state = random_state

    def _check_params(self) -> None:
        """Check the parameters. Each message names the parameter and the value."""
        if self.method not in ("pam", "kmeans", "gmm"):
            raise ValueError(f"method must be 'pam', 'kmeans' or 'gmm'; got {self.method!r}.")
        if self.metric not in ("euclidean", "correlation"):
            raise ValueError(f"metric must be 'euclidean' or 'correlation'; got {self.metric!r}.")
        if self.metric == "correlation" and self.method != "pam":
            raise ValueError(
                f"metric='correlation' needs method='pam'; got method={self.method!r}."
            )
        n_clusters = self.n_clusters
        if n_clusters != "auto" and (
            not isinstance(n_clusters, (int, np.integer)) or n_clusters < 1
        ):
            raise ValueError(
                f"n_clusters must be 'auto' or a positive integer; got {self.n_clusters!r}."
            )
        lowest = 1 if self.method == "gmm" else 2
        if not _is_size_range(self.n_clusters_range, lowest):
            raise ValueError(
                f"n_clusters_range must be two integers (low, high) with {lowest} <= low <= "
                f"high; got {self.n_clusters_range!r}."
            )
        if self.covariance_type not in ("full", "tied", "diag", "spherical"):
            raise ValueError(
                "covariance_type must be 'full', 'tied', 'diag' or 'spherical'; "
                f"got {self.covariance_type!r}."
            )
        if not isinstance(self.standardize, (bool, np.bool_)):
            raise ValueError(f"standardize must be True or False; got {self.standardize!r}.")
        if not _is_integer(self.n_init) or self.n_init < 1:
            raise ValueError(f"n_init must be a positive integer; got {self.n_init!r}.")

    def _fit_one(
        self, Z: NDArray[np.float64], D: NDArray[np.float64], k: int
    ) -> tuple[NDArray[np.intp], dict[str, Any], Any]:
        """Fit one k; return the groups, the table columns and the fitted result."""
        if self.method == "pam":
            result = _pam(D, k)
            row: dict[str, Any] = {
                "objective": result.objective,
                "n_iter": result.n_iter,
                "converged": result.converged,
            }
            return result.labels, row, result
        if self.method == "gmm":
            mixture = GaussianMixture(
                n_components=k,
                covariance_type=self.covariance_type,
                n_init=self.n_init,
                random_state=self.random_state,
            ).fit(Z)
            row = {
                "bic": float(mixture.bic(Z)),
                "converged": bool(mixture.converged_),
                "n_iter": int(mixture.n_iter_),
            }
            return mixture.predict(Z).astype(np.intp), row, mixture
        model = KMeans(n_clusters=k, n_init=self.n_init, random_state=self.random_state).fit(Z)
        row = {"inertia": float(model.inertia_), "n_iter": int(model.n_iter_)}
        return model.labels_.astype(np.intp), row, model

    def _center_distances(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the distance of each z-scored row to each z-scored centre."""
        centers = (self.cluster_centers_ - self.mean_) / self.scale_
        return _distances((X - self.mean_) / self.scale_, centers, self.metric)

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> SubtypeClusterer:
        """Cluster the patients.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Latent scores, for example module scores, with at least 3 rows and no
            missing values.
        y : ignored

        Returns
        -------
        self : SubtypeClusterer
        """
        self._check_params()
        X_arr: NDArray[np.float64] = validate_data(self, X, dtype=np.float64, ensure_min_samples=3)
        n_samples, n_features = X_arr.shape
        if self.metric == "correlation" and n_features < 3:
            raise ValueError(
                f"metric='correlation' needs at least 3 features; got n_features = {n_features}."
            )
        if self.n_clusters == "auto":
            low = int(self.n_clusters_range[0])
            high = min(int(self.n_clusters_range[1]), n_samples - 1)
            if low > high:
                raise ValueError(
                    f"n_clusters='auto' needs n_clusters_range[0] ({low}) below n_samples "
                    f"({n_samples}). Set n_clusters to an integer."
                )
            k_values = list(range(low, high + 1))
        else:
            if int(self.n_clusters) > n_samples:
                raise ValueError(
                    f"n_clusters must be at most n_samples ({n_samples}); got {self.n_clusters}."
                )
            k_values = [int(self.n_clusters)]

        if self.standardize:
            mean = X_arr.mean(axis=0)
            scale = X_arr.std(axis=0, ddof=1)
            scale[check_constant_features(X_arr)] = 1.0
        else:
            mean, scale = np.zeros(n_features), np.ones(n_features)
        Z = (X_arr - mean) / scale

        D: NDArray[np.float64] = np.empty((0, 0))  # k-means with a fixed k and mixtures need none
        if self.method == "pam" or (self.method == "kmeans" and self.n_clusters == "auto"):
            D = _distances(Z, Z, self.metric)
            np.fill_diagonal(D, 0.0)  # remove the rounding error of a row to itself

        fit_one = partial(self._fit_one, Z, D)
        table: pd.DataFrame | None = None
        if self.method == "gmm":
            fits = [fit_one(k) for k in k_values]
            best = int(np.argmin([fit[1]["bic"] for fit in fits]))  # equal BIC: smaller k
            if self.n_clusters == "auto":
                table = pd.DataFrame(
                    [
                        {"n_clusters": k, "n_groups": len(np.unique(labels)), **row}
                        for k, (labels, row, _) in zip(k_values, fits, strict=True)
                    ]
                )
                table["chosen"] = np.arange(len(table)) == best
        elif self.n_clusters == "auto":
            best, fits, table = _silhouette_search(D, k_values, fit_one, name="n_clusters")
        else:
            best, fits = 0, [fit_one(k_values[0])]
        result = fits[best][2]

        medoids: NDArray[np.intp] | None = None
        if self.method == "pam":
            stopped = [k for k, fit in zip(k_values, fits, strict=True) if not fit[2].converged]
            if stopped:
                warnings.warn(
                    "PAM reached its limit of swap rounds before it converged, for "
                    f"{len(stopped)} value(s) of n_clusters: {', '.join(map(str, stopped))}.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            medoids = result.medoids
            centers: NDArray[np.float64] = X_arr[result.medoids]
        elif self.method == "gmm":
            centers = result.means_ * scale + mean
        else:
            centers = result.cluster_centers_ * scale + mean

        self.mean_ = mean
        self.scale_ = scale
        self.cluster_centers_ = centers
        self.medoid_indices_ = medoids
        self.n_clusters_ = len(centers)
        self.selection_table_ = table
        self.mixture_: GaussianMixture | None = result if self.method == "gmm" else None
        self.labels_ = self._labels(X_arr)
        self.silhouette_samples_: NDArray[np.float64] | None = None
        if 2 <= len(np.unique(self.labels_)) <= n_samples - 1:
            # Without a distance matrix (k-means, fixed k), scikit-learn computes the
            # Euclidean distances in chunks.
            self.silhouette_samples_ = (
                silhouette_samples(D, self.labels_, metric="precomputed")
                if D.size
                else silhouette_samples(Z, self.labels_)
            )
        return self

    def transform(self, X: NDArray | pd.DataFrame) -> NDArray[np.float64]:
        """Return the distance of each row to each cluster centre.

        The clusterer z-scores the rows and the centres with the stored mean and
        SD. The distance is Euclidean, or 1 - Pearson r for ``metric="correlation"``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        distances : ndarray of shape (n_samples, n_clusters_)
        """
        check_is_fitted(self)
        X_arr: NDArray[np.float64] = validate_data(self, X, reset=False, dtype=np.float64)
        return self._center_distances(X_arr)

    def _labels(self, X_arr: NDArray[np.float64]) -> NDArray[np.intp]:
        """Return the cluster of each validated row."""
        if self.mixture_ is not None:
            labels = self.mixture_.predict((X_arr - self.mean_) / self.scale_)
        else:
            labels = np.argmin(self._center_distances(X_arr), axis=1)
        return np.asarray(labels, dtype=np.intp)

    def predict(self, X: NDArray | pd.DataFrame) -> NDArray[np.intp]:
        """Give each row the cluster of its nearest centre (``method="gmm"``: the most probable).

        For equal distances, the lower cluster number wins.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        labels : ndarray of shape (n_samples,)
        """
        check_is_fitted(self)
        X_arr: NDArray[np.float64] = validate_data(self, X, reset=False, dtype=np.float64)
        return self._labels(X_arr)

    @available_if(lambda self: self.method == "gmm")
    def predict_proba(self, X: NDArray | pd.DataFrame) -> NDArray[np.float64]:
        """Return the probability of each cluster for each row (``method="gmm"`` only).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        probabilities : ndarray of shape (n_samples, n_clusters_)
        """
        check_is_fitted(self)
        X_arr: NDArray[np.float64] = validate_data(self, X, reset=False, dtype=np.float64)
        assert self.mixture_ is not None
        probabilities: NDArray[np.float64] = self.mixture_.predict_proba(
            (X_arr - self.mean_) / self.scale_
        )
        return probabilities


def _row_labels(values: Any, name: str, n_rows: int, index: pd.Index | None) -> NDArray:
    """Return one label for each row as a 1-D array.

    A Series aligns to ``index`` (the row labels of the other input) when
    ``index`` is given. Other inputs are positional.
    """
    if index is not None and isinstance(values, pd.Series):
        if not values.index.is_unique or set(values.index) != set(index):
            raise ValueError(
                f"{name} must hold each index label of the rows once; got other index labels."
            )
        values = values.reindex(index)
    array = np.asarray(values)
    if array.shape != (n_rows,):
        raise ValueError(
            f"{name} must hold one label for each of the {n_rows} rows; got shape {array.shape}."
        )
    missing = int(pd.isna(array).sum())
    if missing:
        raise ValueError(f"{name} must have no missing values; got {missing}.")
    return array


def _mann_whitney(parts: list[NDArray]) -> tuple[float, float, float]:
    """Return U of the first group, the two-sided p-value and the rank-biserial correlation."""
    first, second = parts
    if not len(first) or not len(second):
        return np.nan, np.nan, np.nan
    result = stats.mannwhitneyu(first, second)
    u = float(result.statistic)
    return u, float(result.pvalue), 1.0 - 2.0 * u / (len(first) * len(second))


def describe_subtypes(X: NDArray | pd.DataFrame, labels: Any) -> pd.DataFrame:
    """Test each column of X for a difference between the clusters.

    Two clusters get the two-sided Mann-Whitney U test and the rank-biserial
    correlation. Three or more clusters get the Kruskal-Wallis test and
    epsilon-squared.

    Parameters
    ----------
    X : DataFrame or ndarray of shape (n_samples, n_features)
        The features to describe, for example the raw features or the module
        scores. The function leaves out missing and infinite values, column by
        column.
    labels : array-like of shape (n_samples,)
        The cluster of each row, for example ``SubtypeClusterer.labels_``. A Series
        aligns to a DataFrame X by index. Other inputs are positional.

    Returns
    -------
    table : DataFrame
        One row for each column of X, sorted by p-value. Missing p-values come
        last, and equal p-values keep the column order. The columns are:

        - ``feature``: the column name;
        - ``test``: "Mann-Whitney U" or "Kruskal-Wallis";
        - ``statistic``: U of the first cluster (in sorted label order), or H;
        - ``p_value``, and ``p_fdr`` (Benjamini-Hochberg over all columns);
        - ``rank_biserial`` (two clusters): 1 - 2U / (n1 n2), from -1 to 1. A
          positive value means higher values in the second cluster;
        - ``epsilon_squared`` (three or more clusters): (H - k + 1) / (n - k),
          clipped at 0, with n values in k clusters, as in
          ``compute_batch_effects``;
        - ``median_<label>``: the median of each cluster.

        A column with one distinct value gets no test (missing values).
    """
    X_arr = validate_feature_matrix(X, allow_nan=True, min_samples=3)
    names = extract_feature_names(X, n_features=X_arr.shape[1])
    index = X.index if isinstance(X, pd.DataFrame) else None
    groups = _row_labels(labels, "labels", len(X_arr), index)
    clusters = np.unique(groups)
    if len(clusters) < 2:
        raise ValueError(f"labels must hold at least 2 clusters; got {len(clusters)}.")
    two = len(clusters) == 2

    rows = []
    for column in X_arr.T:
        parts = [column[groups == cluster] for cluster in clusters]
        parts = [part[np.isfinite(part)] for part in parts]
        result = (np.nan, np.nan, np.nan)
        if len(np.unique(np.concatenate(parts))) > 1:
            result = _mann_whitney(parts) if two else kruskal_effect(parts)
        medians = [float(np.median(part)) if len(part) else np.nan for part in parts]
        rows.append([*result, *medians])

    effect = "rank_biserial" if two else "epsilon_squared"
    medians_columns = [f"median_{cluster}" for cluster in clusters]
    table = pd.DataFrame(rows, columns=["statistic", "p_value", effect, *medians_columns])
    table.insert(0, "feature", names)
    table.insert(1, "test", "Mann-Whitney U" if two else "Kruskal-Wallis")
    table.insert(4, "p_fdr", _fdr_correct(table["p_value"].to_numpy()))
    return table.sort_values("p_value", kind="stable").reset_index(drop=True)


def subtype_batch_association(labels: Any, batch: Any) -> tuple[dict[str, float], pd.DataFrame]:
    """Test whether the subtypes follow the batch, for example the scanner.

    The function crosses the subtype of each patient with its batch, and runs the
    Pearson chi-square test of independence without the continuity correction.
    Cramér's V gives the strength of the association, from 0 (independent) to 1
    (complete association).

    Parameters
    ----------
    labels : array-like of shape (n_samples,)
        The subtype of each patient, for example ``SubtypeClusterer.labels_``.
    batch : array-like of shape (n_samples,)
        The batch of each patient, for example the scanner. A Series aligns to a
        Series ``labels`` by index. Other inputs are positional.

    Returns
    -------
    result : dict
        ``chi2``, ``dof``, ``p_value``, ``cramers_v`` and ``n_samples``. Cramér's
        V is sqrt(chi2 / (n (min(r, c) - 1))) for a table with r rows and c
        columns.
    table : DataFrame
        The cross table of the counts: one row for each subtype and one column for
        each batch.

    Notes
    -----
    The chi-square approximation needs an expected count of about 5 or more in
    each cell.
    """
    groups = _row_labels(labels, "labels", len(labels), None)
    index = labels.index if isinstance(labels, pd.Series) else None
    batches = _row_labels(batch, "batch", len(groups), index)
    table = pd.crosstab(pd.Series(groups, name="subtype"), pd.Series(batches, name="batch"))
    for name, size in (("labels", table.shape[0]), ("batch", table.shape[1])):
        if size < 2:
            raise ValueError(f"{name} must hold at least 2 groups; got {size}.")
    observed = table.to_numpy()
    chi2, p_value, dof, _ = stats.chi2_contingency(observed, correction=False)
    n = int(observed.sum())
    result = {
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "cramers_v": float(np.sqrt(chi2 / (n * (min(observed.shape) - 1)))),
        "n_samples": n,
    }
    return result, table


def subtype_null_test(
    clusterer: SubtypeClusterer,
    X: NDArray | pd.DataFrame,
    *,
    n_references: int = 99,
    random_state: int | None = 42,
    n_jobs: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Test whether the subtypes are stronger than in data without subtypes.

    A silhouette search always finds 2 or more clusters, also in noise, and
    spurious clusters are a main risk of class discovery (Clarke et al. 2008).
    The reference data have no subtypes: data sets of the same size from one
    multivariate normal distribution with the mean and the covariance of X, as
    in SigClust (Liu et al. 2008).

    1. Fit a clone of *clusterer* on X. The statistic is the mean silhouette of
       its clusters (with ``n_clusters="auto"``, the highest of the search).
    2. Fit a clone on each reference data set in the same way, so that the
       search for k is part of the reference.
    3. The p-value is (1 + the number of reference silhouettes at or above the
       observed silhouette) / (n_references + 1).

    A strongly skewed score can also beat the normal reference, so check the
    subtypes with :func:`describe_subtypes` and over subsamples as well.

    Parameters
    ----------
    clusterer : SubtypeClusterer
        A clusterer (fitted or not); only its parameters are used. It must find
        2 or more clusters.
    X : array-like of shape (n_samples, n_features)
        The latent scores of the fit.
    n_references : int, default=99
        The number of reference data sets.
    random_state : int, optional, default=42
        The seed of the reference data.
    n_jobs : int, optional
        Parallel fits (threads).

    Returns
    -------
    result : dict
        ``silhouette`` (the observed mean silhouette), ``n_clusters`` (the
        observed k), ``p_value``, ``reference_95`` (the 95% quantile of the
        reference silhouettes) and ``n_references``.
    references : DataFrame
        One row for each reference data set: ``reference``, ``n_clusters`` and
        ``silhouette``.
    """
    from joblib import Parallel, delayed
    from sklearn.base import clone

    if isinstance(n_references, bool) or not _is_integer(n_references) or n_references < 1:
        raise ValueError(f"n_references must be a positive integer; got {n_references!r}.")

    def fit(data: NDArray | pd.DataFrame) -> tuple[int, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = clone(clusterer).fit(data)
        if model.silhouette_samples_ is None:
            raise ValueError(
                "subtype_null_test needs a clusterer that finds 2 or more clusters; "
                f"got n_clusters_ = {model.n_clusters_}."
            )
        return int(model.n_clusters_), float(np.mean(model.silhouette_samples_))

    k, silhouette = fit(X)
    values = np.asarray(X, dtype=float)
    mean = values.mean(axis=0)
    covariance = np.atleast_2d(np.cov(values, rowvar=False))
    rng = np.random.default_rng(random_state)
    data_sets = [
        rng.multivariate_normal(mean, covariance, size=len(values)) for _ in range(n_references)
    ]
    fits = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(fit)(data) for data in data_sets)
    references = pd.DataFrame(fits, columns=["n_clusters", "silhouette"])
    references.insert(0, "reference", np.arange(1, n_references + 1))
    exceed = int((references["silhouette"] >= silhouette).sum())
    result = {
        "silhouette": silhouette,
        "n_clusters": k,
        "p_value": (exceed + 1) / (n_references + 1),
        "reference_95": float(references["silhouette"].quantile(0.95)),
        "n_references": n_references,
    }
    return result, references


def subtype_consensus(
    clusterer: SubtypeClusterer,
    X: NDArray | pd.DataFrame,
    *,
    n_clusters_range: tuple[int, int] | None = None,
    n_resamples: int = 100,
    fraction: float = 0.8,
    random_state: int | None = 42,
    n_jobs: int | None = None,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Consensus clustering: how often two patients share a subtype over subsamples.

    For each k, the clusterer (with ``n_clusters=k``) is fitted to
    ``n_resamples`` subsamples of the rows, drawn without replacement (Monti et
    al. 2003). The consensus of two patients is the share of the subsamples
    with both patients in which they share a cluster. The PAC (proportion of
    ambiguous clustering; Şenbabaoğlu et al. 2014) is the share of the patient
    pairs with a consensus between 0.1 and 0.9: a low PAC means stable
    subtypes. Stability is not existence: noise can also cluster stably, so
    also run :func:`subtype_null_test`.

    Parameters
    ----------
    clusterer : SubtypeClusterer
        A clusterer (fitted or not); only its parameters are used.
    X : array-like of shape (n_samples, n_features)
        The latent scores.
    n_clusters_range : tuple of two int, optional
        The smallest and the largest k (default: the ``n_clusters_range`` of the
        clusterer).
    n_resamples : int, default=100
        The subsamples for each k.
    fraction : float, default=0.8
        The share of the rows in each subsample, in (0, 1).
    random_state : int, optional, default=42
        The seed of the subsamples.
    n_jobs : int, optional
        Parallel fits (threads).

    Returns
    -------
    table : DataFrame
        One row for each k: ``n_clusters``, ``pac`` and ``chosen`` (the lowest
        PAC; for equal values, the smaller k).
    consensus : dict of int to DataFrame
        The consensus matrix of each k, with the patients as rows and columns.
    """
    from joblib import Parallel, delayed
    from sklearn.base import clone

    if isinstance(n_resamples, bool) or not _is_integer(n_resamples) or n_resamples < 1:
        raise ValueError(f"n_resamples must be a positive integer; got {n_resamples!r}.")
    if not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise ValueError(f"fraction must be a number in (0, 1); got {fraction!r}.")
    limits = clusterer.n_clusters_range if n_clusters_range is None else n_clusters_range
    if not _is_size_range(limits):
        raise ValueError(
            "n_clusters_range must be two integers (low, high) with 2 <= low <= high; "
            f"got {limits!r}."
        )
    data = np.asarray(X, dtype=float)
    index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(len(data))
    n = len(data)
    size = int(round(fraction * n))
    if size <= limits[1]:
        raise ValueError(
            f"Each subsample has {size} rows, which is not more than the largest k "
            f"({limits[1]}). Raise fraction or lower n_clusters_range."
        )
    rng = np.random.default_rng(random_state)
    draws = [np.sort(rng.choice(n, size=size, replace=False)) for _ in range(n_resamples)]
    sampled = np.zeros((n, n))
    for rows in draws:
        sampled[np.ix_(rows, rows)] += 1

    def labels_of(k: int, rows: NDArray[np.intp]) -> NDArray[np.intp]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = clone(clusterer).set_params(n_clusters=k).fit(data[rows])
        labels: NDArray[np.intp] = model.labels_
        return labels

    summary, consensus = [], {}
    for k in range(int(limits[0]), int(limits[1]) + 1):
        fits = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(labels_of)(k, rows) for rows in draws
        )
        together = np.zeros((n, n))
        for rows, labels in zip(draws, fits, strict=True):
            together[np.ix_(rows, rows)] += labels[:, None] == labels[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = together / sampled
        np.fill_diagonal(matrix, 1.0)
        pairs = matrix[np.triu_indices(n, k=1)]
        pairs = pairs[np.isfinite(pairs)]
        summary.append({"n_clusters": k, "pac": float(np.mean((pairs > 0.1) & (pairs < 0.9)))})
        consensus[k] = pd.DataFrame(matrix, index=index, columns=index)
    table = pd.DataFrame(summary)
    table["chosen"] = np.arange(len(table)) == int(np.argmin(table["pac"]))
    return table, consensus
