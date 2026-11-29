"""Shared base class of the feature-module reducers.

A module reducer puts each feature into one module, or leaves it unassigned
(``"grey"``). It scores each module by its eigengenes: the first principal
components of the scaled module features. The stored centres, scales and
loadings let ``transform`` score new patients without a refit.
"""

from __future__ import annotations

import logging
import numbers
import warnings
from abc import abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.cluster.hierarchy import cut_tree, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.utils.validation import check_is_fitted

from eigenradiomics._utils import check_constant_features
from eigenradiomics.reducers._base import BaseReducer
from eigenradiomics.reducers._wgcna_utils import (
    _wgcna_compute_eigengene,
    _wgcna_fit_single,
    _wgcna_project_module,
)

logger = logging.getLogger(__name__)

GREY = "grey"  # the label of the unassigned features

# The correlations behind the feature similarity. The rank methods merge close
# modules on the ranks of the data.
CORRELATION_METHODS = ("spearman", "pearson", "kendall", "bicor", "gaussian_rank")
RANK_METHODS = ("spearman", "kendall", "gaussian_rank")
_KENDALL_BLOCK = 2**20  # the most sign values in one block of the Kendall product


def _is_integer(value: Any) -> bool:
    """Return True for Python and NumPy integers."""
    return isinstance(value, numbers.Integral)


def _is_real(value: Any) -> bool:
    """Return True for a Python or NumPy real number that is not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _check_option(name: str, value: Any, options: Sequence[Any]) -> None:
    """Raise a ValueError that names the parameter when ``value`` is not an option."""
    if value not in options:
        raise ValueError(f"{name} must be one of {list(options)}, got {value!r}.")


def _kendall_tau_b(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return Kendall's tau-b of the columns of X, which has no missing values.

    tau-b is the cosine of the signs of the differences of all row pairs (a
    tie gives 0), so a matrix product gives all column pairs at once. The row
    pairs go in blocks of ``_KENDALL_BLOCK`` values, to limit the memory.
    """
    first, second = np.triu_indices(len(X), k=1)
    gram = np.zeros((X.shape[1], X.shape[1]))
    step = max(1, _KENDALL_BLOCK // X.shape[1])
    for start in range(0, first.size, step):
        signs = np.sign(X[first[start : start + step]] - X[second[start : start + step]])
        gram += signs.T @ signs
    norms = np.sqrt(np.diag(gram))
    tau: NDArray[np.float64] = gram / np.outer(norms, norms)
    return tau


def _bicor_scores(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the unit biweight score of each column of X, as R WGCNA ``bicor``.

    A value gets the weight (1 - u^2)^2 for |u| < 1 (else 0), with
    u = (x - median) / (9 MAD). As R with ``maxPOutliers = 0.05``, the weight
    widens on a side of the median when the 5% quantile of u on that side is
    beyond 0.5, so that the quantile falls at 0.5. A column with a MAD of 0
    uses the Pearson score x - mean (R ``pearsonFallback = "individual"``).
    """
    median = np.median(X, axis=0)
    deviation = X - median
    mad = np.median(np.abs(deviation), axis=0)
    u = deviation / (9.0 * mad)
    low = np.minimum(np.quantile(u, 0.05, axis=0), -0.5)
    high = np.maximum(np.quantile(u, 0.95, axis=0), 0.5)
    u = np.where(u < 0, u * 0.5 / -low, u * 0.5 / high)
    scores = deviation * (1.0 - np.minimum(np.abs(u), 1.0) ** 2) ** 2
    flat = mad == 0
    scores[:, flat] = X[:, flat] - X[:, flat].mean(axis=0)
    unit: NDArray[np.float64] = scores / np.linalg.norm(scores, axis=0)
    return unit


def _complete_correlation(X: NDArray[np.float64], method: str) -> NDArray[np.float64]:
    """Return the correlation of the columns of X, which has no missing values.

    A column without variation gives NaN.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "kendall":
            return _kendall_tau_b(X)
        if method == "bicor":
            scores = _bicor_scores(X)
            corr: NDArray[np.float64] = scores.T @ scores
            return corr
        data = X if method == "pearson" else rankdata(X, axis=0)
        if method == "gaussian_rank":  # the normal scores of the ranks
            data = ndtri(data / (len(X) + 1))
        return np.asarray(np.corrcoef(data, rowvar=False))


def _pairwise_correlation(X: NDArray[np.float64], method: str) -> NDArray[np.float64]:
    """Return the correlation of each column pair on the rows where both have a value.

    A pair with fewer than 3 such rows gets NaN. The complete columns share
    one computation; a pair with a missing value gets its own, on its shared
    rows (as R ``use = "pairwise.complete.obs"``).
    """
    observed = ~np.isnan(X)
    missing = np.asarray(~observed.all(axis=0))
    complete = np.flatnonzero(~missing)
    r = np.full((X.shape[1], X.shape[1]), np.nan)
    if complete.size:
        r[np.ix_(complete, complete)] = _complete_correlation(X[:, complete], method)
    for j, k in combinations(range(X.shape[1]), 2):
        rows = observed[:, j] & observed[:, k]
        if (missing[j] or missing[k]) and rows.sum() >= 3:
            r[j, k] = r[k, j] = _complete_correlation(X[rows][:, [j, k]], method)[0, 1]
    return r


def _feature_correlation(
    X: NDArray[np.float64], method: str, pairwise: bool
) -> NDArray[np.float64]:
    """Return the feature correlation r, with NaN for a pair without a defined correlation.

    Without missing values, Pearson and Spearman are ``np.corrcoef`` of the
    data or of its average ranks. With ``pairwise=True``, they are
    ``DataFrame.corr`` with ``min_periods=3``, and the other methods use
    :func:`_pairwise_correlation`. The diagonal is 1.
    """
    if not pairwise:
        corr = _complete_correlation(X, method)
    elif method in ("pearson", "spearman"):
        corr = pd.DataFrame(X).corr(method=method, min_periods=3).to_numpy(dtype=float)
    else:
        corr = _pairwise_correlation(X, method)
    undefined = ~np.isfinite(corr)
    undefined |= undefined.T
    r: NDArray[np.float64] = np.where(undefined, np.nan, corr)
    np.fill_diagonal(r, 1.0)
    return r


def _feature_similarity(
    X: NDArray[np.float64], method: str, similarity: str, pairwise: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Return the feature similarity S, the distance D = 1 - S, and the undefined pairs.

    The correlation comes from :func:`_feature_correlation`.
    """
    return _similarity_of(_feature_correlation(X, method, pairwise), similarity)


def _similarity_of(
    r: NDArray[np.float64], similarity: str
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Return S, D = 1 - S and the number of undefined pairs of the correlation r.

    A pair without a defined correlation (NaN) gets S = 0. S is symmetric, in
    [0, 1], with a diagonal of 1, so D is symmetric, in [0, 1], with a diagonal of 0.
    """
    undefined = np.isnan(r)
    filled = np.where(undefined, 0.0, r)
    if similarity == "absolute":
        S = np.abs(filled)
    elif similarity == "signed":
        S = (1.0 + filled) / 2.0
    else:  # "positive"
        S = np.maximum(filled, 0.0)
    S = np.clip((S + S.T) / 2.0, 0.0, 1.0)
    S[undefined] = 0.0
    np.fill_diagonal(S, 1.0)
    D = 1.0 - S
    np.fill_diagonal(D, 0.0)
    return S, D, int(np.triu(undefined, k=1).sum())


def _partition_tree(D: NDArray[np.float64], labels: Sequence[str]) -> NDArray[np.float64]:
    """Return a tree that keeps each module together, for a method without a tree.

    Average linkage joins the members of each module (and the grey features) by
    D, and then the modules by their mean distance, as a heatmap with row groups
    does (for example ComplexHeatmap). A join is never lower than a join below it,
    and the rows are in height order, as SciPy gives them.
    """
    n = len(labels)
    names = np.asarray(labels)
    groups = list(dict.fromkeys(labels))
    rows: list[list[float]] = []
    tops: list[tuple[int, float, int]] = []  # the node, the height and the size of each group
    for group in groups:
        members = np.flatnonzero(names == group)
        node, height = int(members[0]), 0.0
        if members.size > 1:
            ids = [int(member) for member in members]
            inner = linkage(squareform(D[np.ix_(members, members)], checks=False), "average")
            for a, b, h, size in inner:
                ids.append(n + len(rows))
                rows.append([ids[int(a)], ids[int(b)], h, size])
            node, height = n + len(rows) - 1, float(rows[-1][2])
        tops.append((node, height, int(members.size)))
    if len(groups) > 1:
        masks = [names == group for group in groups]
        between = np.array([[D[np.ix_(a, b)].mean() for b in masks] for a in masks])
        np.fill_diagonal(between, 0.0)
        for a, b, h, _ in linkage(squareform(between, checks=False), "average"):
            (node_a, height_a, size_a), (node_b, height_b, size_b) = tops[int(a)], tops[int(b)]
            height = max(float(h), height_a, height_b)
            tops.append((n + len(rows), height, size_a + size_b))
            rows.append([node_a, node_b, height, size_a + size_b])
    tree = np.asarray(rows, dtype=float)
    # SciPy wants the joins in height order. A stable sort keeps a join after the
    # joins below it, so the node numbers only need a new count.
    order = np.argsort(tree[:, 2], kind="stable")
    position = np.empty(order.size, dtype=np.intp)
    position[order] = np.arange(order.size)
    tree = tree[order]
    for column in (0, 1):
        nodes = tree[:, column].astype(np.intp)
        joined = nodes >= n
        tree[joined, column] = n + position[nodes[joined] - n]
    return tree


def _name_by_size(labels: list[str]) -> list[str]:
    """Rename the modules M1, M2, ... by decreasing size; grey keeps its label.

    For equal sizes, the module whose first member comes first gets the lower number.
    """
    size: dict[str, int] = {}
    first: dict[str, int] = {}
    for pos, label in enumerate(labels):
        if label != GREY:
            size[label] = size.get(label, 0) + 1
            first.setdefault(label, pos)
    order = sorted(size, key=lambda label: (-size[label], first[label]))
    names = {label: f"M{number}" for number, label in enumerate(order, start=1)}
    return [names.get(label, GREY) for label in labels]


class BaseModuleReducer(BaseReducer):
    """Shared base of the reducers that group features into modules.

    A subclass finds the modules in ``fit``. This class gives the steps that
    all module reducers share: the input checks, the imputation, the check for
    constant features, the merge of close modules, the eigengene loadings,
    ``transform``, ``inverse_transform``, the module getters and the catalog
    enrichment.

    The class has no ``__init__``. scikit-learn reads the parameters from the
    subclass signature, so each subclass declares the shared parameters
    ``missing_strategy``, ``include_grey``, ``me_diss_threshold``,
    ``n_module_components``, ``orient_eigengenes`` and ``n_jobs``.

    Attributes (set after ``fit``)
    ------------------------------
    impute_values_ : ndarray or None
        The training value that fills a missing value of each feature (None
        when ``missing_strategy="raise"``).
    network_features_ : ndarray of int
        The positions of the non-constant features. Only these features can
        be in a module.
    module_labels_ : list of str
        The module of each input feature. ``"grey"`` marks an unassigned feature.
    module_names_ : list of str
        The modules that give scores, in output order.
    module_assignments_ : dict of str to ndarray of int
        The feature positions in each module.
    module_centers_, module_scales_, module_loadings_ : dict of str to ndarray
        The centres, scales and eigengene loadings of each module. ``transform``
        uses them to score new data.
    n_components_ : int
        The number of scores.
    """

    # The shared parameters. Each subclass sets them in its __init__.
    missing_strategy: str
    include_grey: bool
    me_diss_threshold: float | None
    n_module_components: int
    orient_eigengenes: str | bool
    n_jobs: int | None

    # The smallest number of (non-constant) features that fit accepts.
    _min_features: int = 3

    # The fitted attributes that a refit removes. A subclass adds its own.
    _fitted_attributes: tuple[str, ...] = (
        "network_features_",
        "module_labels_",
        "module_names_",
        "module_assignments_",
        "module_centers_",
        "module_scales_",
        "module_loadings_",
        "n_components_",
        "feature_names_in_",
        "n_features_in_",
        "impute_values_",
    )

    # ------------------------------------------------------------------
    # sklearn interface
    # ------------------------------------------------------------------

    def _get_tags(self) -> dict[str, bool]:
        """Return scikit-learn tags for estimator checks (sklearn < 1.6)."""
        tags = super()._get_tags()
        tags["allow_nan"] = self.missing_strategy != "raise"
        return tags

    def __sklearn_tags__(self) -> Any:
        """Return scikit-learn tags for estimator checks (sklearn >= 1.6)."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = self.missing_strategy != "raise"
        return tags

    @abstractmethod
    def _signed_merge(self) -> bool:
        """Return True to merge modules by 1 - r, or False to merge by 1 - |r|."""

    def _orientation_mode(self) -> str | bool:
        """Return the sign rule that the eigengene fit applies."""
        return self.orient_eigengenes

    def _clear_fitted_attributes(self) -> None:
        """Remove all fitted attributes so a refit starts clean."""
        for attr in self._fitted_attributes:
            if hasattr(self, attr):
                delattr(self, attr)

    # ------------------------------------------------------------------
    # shared fit steps
    # ------------------------------------------------------------------

    def _prepare_fit_data(self, X: NDArray | pd.DataFrame) -> tuple[NDArray, NDArray]:
        """Run the first steps of ``fit``: check, impute, find the network features.

        Returns
        -------
        X_imputed : ndarray
            The training data after imputation. With ``missing_strategy="pairwise"``
            it keeps its missing values, for the pairwise correlations.
        X_filled : ndarray
            The training data with no missing values, as ``transform`` sees it.
            The constant-feature check and the loadings use it.
        """
        X_arr = self._validate_input(X, reset=True, allow_nan=(self.missing_strategy != "raise"))
        feature_names = self.feature_names_in_
        n_samples, n_features = X_arr.shape
        name = type(self).__name__
        if n_samples < 3:
            raise ValueError(
                f"{name} requires n_samples >= 3 to estimate correlations; "
                f"got n_samples = {n_samples}."
            )
        if n_features < self._min_features:
            raise ValueError(
                f"{name} requires n_features >= {self._min_features} to build a correlation "
                f"network; got n_features = {n_features}."
            )

        if self.missing_strategy == "raise":
            self.impute_values_: NDArray | None = None
            X_imputed = X_arr
        elif self.missing_strategy == "zero":
            self.impute_values_ = np.zeros(n_features, dtype=float)
            X_imputed = np.where(np.isnan(X_arr), 0.0, X_arr)
        elif self.missing_strategy == "floor":
            self.impute_values_ = np.nanmin(X_arr, axis=0)
            self._guard_all_nan_features(feature_names)
            X_imputed = np.where(np.isnan(X_arr), self.impute_values_, X_arr)
        elif self.missing_strategy in ("mean", "pairwise"):
            self.impute_values_ = np.nanmean(X_arr, axis=0)
            self._guard_all_nan_features(feature_names)
            if self.missing_strategy == "pairwise":
                X_imputed = X_arr
            else:
                X_imputed = np.where(np.isnan(X_arr), self.impute_values_, X_arr)
        elif self.missing_strategy == "median":
            self.impute_values_ = np.nanmedian(X_arr, axis=0)
            self._guard_all_nan_features(feature_names)
            X_imputed = np.where(np.isnan(X_arr), self.impute_values_, X_arr)

        # The constant-feature check and the loadings use the matrix that
        # transform() sees.
        if self.missing_strategy != "pairwise":
            X_filled = X_imputed
        else:
            assert self.impute_values_ is not None
            X_filled = np.where(np.isnan(X_arr), self.impute_values_, X_arr)
        constant_mask = check_constant_features(X_filled, threshold=0.0)
        constant = np.flatnonzero(constant_mask)
        if constant.size > 0:
            names = ", ".join(str(feature_names[i]) for i in constant[:5])
            suffix = " ..." if constant.size > 5 else ""
            warnings.warn(
                f"{constant.size} feature(s) have zero variance and will not enter the "
                f"correlation network (left unassigned): {names}{suffix}.",
                stacklevel=3,
            )
        # Only non-constant features can be in a module.
        self.network_features_ = np.flatnonzero(~constant_mask)
        n_net = self.network_features_.size
        if n_net < self._min_features:
            raise ValueError(
                f"{name} requires at least {self._min_features} non-constant features to "
                f"build a correlation network; got {n_net}."
            )
        return X_imputed, X_filled

    def _guard_all_nan_features(self, feature_names: Sequence[str]) -> None:
        """Check for all-NaN features, replace impute value with 0.0, and warn."""
        if self.impute_values_ is None:
            return
        nan_mask = np.isnan(self.impute_values_)
        if np.any(nan_mask):
            n_nan = int(np.sum(nan_mask))
            names = ", ".join(str(feature_names[i]) for i in np.flatnonzero(nan_mask)[:5])
            suffix = " ..." if n_nan > 5 else ""
            warnings.warn(
                f"{n_nan} feature(s) are entirely NaN across all training samples; "
                f"their impute values are set to 0.0: {names}{suffix}.",
                UserWarning,
                stacklevel=4,
            )
            self.impute_values_[nan_mask] = 0.0

    def _store_modules(
        self, labels: list[str], X_filled: NDArray, names: list[str] | None = None
    ) -> None:
        """Store the module of each feature, the modules and their loadings.

        The modules come in the order of ``names`` (default: alphabetical order).
        ``"grey"`` gives scores only when ``include_grey=True``.
        """
        names = sorted(set(labels)) if names is None else list(names)
        if not self.include_grey and GREY in names:
            names.remove(GREY)
        self.module_labels_ = list(labels)
        self.module_names_ = names
        self.module_assignments_: dict[str, NDArray] = {
            mod: np.array([i for i, label in enumerate(labels) if label == mod]) for mod in names
        }
        self._compute_module_loadings(X_filled, self.n_module_components)
        self.n_components_ = sum(
            self.module_loadings_[mod].shape[1] if self.module_loadings_[mod].ndim == 2 else 1
            for mod in names
        )

    def _merge_close_modules(
        self, X_arr: NDArray, color_list: list[str], protect: str | None = None
    ) -> list[str]:
        """Iteratively merge modules via hierarchical clustering of eigengene dissimilarity."""
        colors = list(color_list)
        signed = self._signed_merge()

        while True:
            unique_mods = sorted(set(colors))
            if protect is not None and protect in unique_mods:
                unique_mods.remove(protect)
            n_mods = len(unique_mods)
            if n_mods <= 1:
                break

            # Compute eigengenes per module using NaN-safe math
            eigengenes = np.empty((X_arr.shape[0], n_mods))
            for col, mod in enumerate(unique_mods):
                idx = np.array([i for i, c in enumerate(colors) if c == mod])
                X_mod = X_arr[:, idx]
                centers = np.nanmean(X_mod, axis=0)
                centers = np.nan_to_num(centers, nan=0.0)
                scales = np.nanstd(X_mod, axis=0, ddof=1)
                scales = np.nan_to_num(scales, nan=1.0)
                n_const = int((scales == 0).sum())
                if n_const > 0:
                    logger.debug(
                        "Module '%s' has %d zero-variance feature(s) during merge.",
                        mod,
                        n_const,
                    )
                    scales[scales == 0] = 1.0
                X_scaled = np.nan_to_num((X_mod - centers) / scales, nan=0.0)
                # Orient along the module mean, so that a signed merge is defined.
                eg, _ = _wgcna_compute_eigengene(X_scaled, 1, "mean_correlation")
                eigengenes[:, col] = eg

            # Dissimilarity: 1 - cor (signed) or 1 - |cor| (absolute).
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                corr_mat = np.corrcoef(eigengenes, rowvar=False)

            n_nan = np.isnan(corr_mat).sum()
            if n_nan > 0:
                warnings.warn(
                    f"Eigengene correlation matrix contains {n_nan} NaN "
                    f"entries (likely from constant-variance modules). "
                    f"These are set to 0 for merging.",
                    stacklevel=2,
                )
                np.nan_to_num(corr_mat, copy=False, nan=0.0)
            diss_mat = np.asarray(1.0 - corr_mat if signed else 1.0 - np.abs(corr_mat))
            np.fill_diagonal(diss_mat, 0.0)

            # Hierarchical clustering (average linkage) + cut at threshold
            diss_condensed = squareform(diss_mat, checks=False)
            me_dendro = linkage(diss_condensed, method="average")
            branch_labels = cut_tree(me_dendro, height=self.me_diss_threshold).ravel()

            # Determine merges: modules sharing a branch are merged
            n_new_mods = len(set(branch_labels))
            if n_new_mods >= n_mods:
                break

            branch_to_color: dict[int, str] = {}
            for branch_id in sorted(set(branch_labels)):
                members = [unique_mods[k] for k, b in enumerate(branch_labels) if b == branch_id]
                best = max(members, key=lambda m: sum(1 for c in colors if c == m))
                branch_to_color[branch_id] = best

            mod_to_merged: dict[str, str] = {}
            for k, mod in enumerate(unique_mods):
                mod_to_merged[mod] = branch_to_color[branch_labels[k]]
            colors = [mod_to_merged.get(c, c) for c in colors]

        return colors

    def _compute_module_loadings(self, X_arr: NDArray, n_module_components: int = 1) -> None:
        """Compute and store SVD loadings for each module."""
        self.module_centers_: dict[str, NDArray] = {}
        self.module_scales_: dict[str, NDArray] = {}
        self.module_loadings_: dict[str, NDArray] = {}

        effective_jobs = self.n_jobs
        if effective_jobs is not None and effective_jobs != 1 and len(self.module_names_) > 1:
            from joblib import Parallel, delayed

            results = Parallel(n_jobs=effective_jobs)(
                delayed(_wgcna_fit_single)(
                    mod,
                    X_arr,
                    self.module_assignments_[mod],
                    n_module_components,
                    self._orientation_mode(),
                )
                for mod in self.module_names_
            )
        else:
            results = [
                _wgcna_fit_single(
                    mod,
                    X_arr,
                    self.module_assignments_[mod],
                    n_module_components,
                    self._orientation_mode(),
                )
                for mod in self.module_names_
            ]

        for mod, centers, scales, loadings in results:
            self.module_centers_[mod] = centers
            self.module_scales_[mod] = scales
            self.module_loadings_[mod] = loadings

    # ------------------------------------------------------------------
    # scores of new data
    # ------------------------------------------------------------------

    def transform(self, X: NDArray | pd.DataFrame) -> NDArray:
        """Project data into the module eigengene space.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        Y : ndarray of shape (n_samples, n_components_)
        """
        check_is_fitted(self, "module_loadings_")
        X_arr = self._validate_input(X, reset=False, allow_nan=(self.missing_strategy != "raise"))
        if self.missing_strategy != "raise" and self.impute_values_ is not None:
            X_arr = np.where(np.isnan(X_arr), self.impute_values_, X_arr)

        n_samples = X_arr.shape[0]

        effective_jobs = self.n_jobs
        if effective_jobs is not None and effective_jobs != 1 and len(self.module_names_) > 1:
            from joblib import Parallel, delayed

            columns = Parallel(n_jobs=effective_jobs)(
                delayed(_wgcna_project_module)(
                    X_arr,
                    self.module_assignments_[mod],
                    self.module_centers_[mod],
                    self.module_scales_[mod],
                    self.module_loadings_[mod],
                )
                for mod in self.module_names_
            )
        else:
            columns = [
                _wgcna_project_module(
                    X_arr,
                    self.module_assignments_[mod],
                    self.module_centers_[mod],
                    self.module_scales_[mod],
                    self.module_loadings_[mod],
                )
                for mod in self.module_names_
            ]

        result: NDArray = np.column_stack(columns) if columns else np.empty((n_samples, 0))
        return result

    def inverse_transform(self, Y: NDArray) -> NDArray:
        """Map reduced data back to the original space via the SVD loadings.

        Parameters
        ----------
        Y : array-like of shape (n_samples, n_components_)

        Returns
        -------
        X_recon : ndarray of shape (n_samples, n_features)
        """
        check_is_fitted(self, "module_loadings_")
        Y_arr = np.asarray(Y, dtype=float)
        if Y_arr.ndim != 2 or Y_arr.shape[1] != self.n_components_:
            raise ValueError(
                f"Expected 2-D array with {self.n_components_} columns, got {Y_arr.shape}."
            )

        n_samples = Y_arr.shape[0]
        n_features = len(self.feature_names_in_)
        X_recon = np.zeros((n_samples, n_features))

        col_offset = 0
        for mod in self.module_names_:
            feat_idx = self.module_assignments_[mod]
            loadings = self.module_loadings_[mod]
            if loadings.ndim == 2:
                k_i = loadings.shape[1]
                Y_mod = Y_arr[:, col_offset : col_offset + k_i]
                X_mod_scaled = Y_mod @ loadings.T
                col_offset += k_i
            else:
                Y_mod = Y_arr[:, col_offset : col_offset + 1]
                loadings_row = loadings.reshape(1, -1)
                X_mod_scaled = Y_mod @ loadings_row
                col_offset += 1
            # Unscale and recenter
            X_recon[:, feat_idx] = (
                X_mod_scaled * self.module_scales_[mod] + self.module_centers_[mod]
            )

        return X_recon

    # ------------------------------------------------------------------
    # module getters
    # ------------------------------------------------------------------

    def get_feature_names_out(self, input_features: NDArray | None = None) -> NDArray:
        """Return the score names by module: ``{prefix}_{module}``.

        With ``n_module_components > 1``, the components of a module are
        ``{prefix}_{module}_0``, ``{prefix}_{module}_1`` and so on. The names
        follow the columns of ``transform`` (the order of ``module_names_``), so a
        join by name cannot pick the score of another module.
        """
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, "n_components_")
        names: list[str] = []
        for module in self.module_names_:
            loadings = np.asarray(self.module_loadings_[module])
            width = loadings.shape[1] if loadings.ndim == 2 else 1
            if self.n_module_components == 1:
                names.append(f"{self._reducer_prefix}_{module}")
            else:
                names.extend(f"{self._reducer_prefix}_{module}_{k}" for k in range(width))
        return np.asarray(names, dtype=str)

    def get_module_assignments(self) -> dict[str, list[str]]:
        """Return mapping of module name → list of input feature names.

        Returns
        -------
        assignments : dict[str, list[str]]
        """
        check_is_fitted(self, "module_assignments_")
        return {
            mod: self.feature_names_in_[idx].tolist()
            for mod, idx in self.module_assignments_.items()
        }

    def get_module_sizes(self) -> dict[str, int]:
        """Return number of features in each module.

        Returns
        -------
        sizes : dict[str, int]
        """
        check_is_fitted(self, "module_assignments_")
        return {mod: len(idx) for mod, idx in self.module_assignments_.items()}

    def get_feature_importances(self, *, normalize: bool = True) -> dict[str, pd.DataFrame]:
        """Return per-module feature importances based on SVD loadings.

        Parameters
        ----------
        normalize : bool
            If True (default), loadings are rescaled so that each module's
            importances sum to 1.

        Returns
        -------
        importances : dict[str, DataFrame]
            Mapping of module name → DataFrame with columns
            ``["feature", "loading", "importance"]``, sorted by
            ``importance`` descending.
        """
        check_is_fitted(self, "module_loadings_")
        result: dict[str, pd.DataFrame] = {}
        for mod in self.module_names_:
            feat_idx = self.module_assignments_[mod]
            names = self.feature_names_in_[feat_idx]
            loadings = self.module_loadings_[mod]
            if loadings.ndim == 2:
                abs_load = np.sqrt((loadings**2).sum(axis=1))
                primary_loading = loadings[:, 0]
            else:
                abs_load = np.abs(loadings)
                primary_loading = loadings
            if normalize and abs_load.sum() > 0:
                importance = abs_load / abs_load.sum()
            else:
                importance = abs_load
            df = pd.DataFrame(
                {
                    "feature": names,
                    "loading": primary_loading,
                    "importance": importance,
                }
            )
            result[mod] = df.sort_values("importance", ascending=False).reset_index(drop=True)
        return result

    def get_catalog_enrichment(
        self,
        catalog: Any,
        columns: str | Sequence[str] | None = None,
        *,
        include_grey: bool = False,
        method: str = "fisher",
        alternative: str = "greater",
    ) -> pd.DataFrame:
        """Compute over-representation analysis of catalog metadata within the modules.

        Parameters
        ----------
        catalog : FeatureCatalog, DataFrame, or CSV path
            Catalog describing features.
        columns : str or sequence of str, optional
            Catalog columns to test (e.g. ``["family", "family_group"]``). If None,
            tests all eligible string/categorical columns in the catalog.
        include_grey : bool, default=False
            Whether to include the unassigned 'grey' module in enrichment calculations.
        method : {"fisher", "chi2", "hypergeometric"}, default="fisher"
            Statistical test for over-representation.
        alternative : {"greater", "less", "two-sided"}, default="greater"
            Alternative hypothesis for the test.

        Returns
        -------
        enrichment : pandas.DataFrame
            Detailed over-representation results table.
        """
        check_is_fitted(self, "module_assignments_")
        assignments = {}
        for mod, idxs in self.module_assignments_.items():
            for i in idxs:
                assignments[self.feature_names_in_[i]] = mod

        labels_series = pd.Series(assignments)
        if not include_grey:
            labels_series = labels_series[labels_series != GREY]

        from eigenradiomics.analysis import compute_group_enrichment

        return compute_group_enrichment(
            labels_series,
            catalog,
            columns=columns,
            method=method,
            alternative=alternative,
        )

    # ------------------------------------------------------------------
    # reduction-artifact hooks (override BaseReducer defaults)
    # ------------------------------------------------------------------

    def plot_dendrogram(
        self,
        figsize: tuple[float, float] = (12, 4),
        colors: Mapping[Any, Any] | str | None = None,
    ) -> Any:
        """Plot the feature tree with a module colour bar.

        A method without a tree of its own (for example PAM) draws the tree that
        keeps each module together: a tree inside each module, then a tree of
        the modules.

        Parameters
        ----------
        figsize : tuple, default=(12, 4)
            The figure size in inches.
        colors : mapping or "r", optional
            ``{module: colour}``, or ``"r"`` for the R WGCNA colours with their
            R RGB values (R "green" and "grey", for example, differ from the
            matplotlib colours of these names). By default, the modules get the
            colours of :func:`~eigenradiomics.plot_clustered_heatmap`:
            :func:`~eigenradiomics.module_palette` colours in name order, and the
            grey features a light grey. A branch whose features all belong to one
            module takes a darker line version of its colour.

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgba
        from scipy.cluster.hierarchy import dendrogram

        from eigenradiomics.plotting import MIXED_BRANCH, _link_colors, _module_color_map

        check_is_fitted(self, "module_labels_")
        tree = cast(NDArray, self._artifact_linkage())  # every module reducer has a tree
        labels = [self.module_labels_[i] for i in self.network_features_]  # one per leaf
        color_map = _module_color_map(self.module_labels_, colors, GREY)
        links = _link_colors(tree, labels, color_map, GREY)  # as in the heatmap
        fig, (ax_tree, ax_bar) = plt.subplots(
            2, 1, figsize=figsize, gridspec_kw={"height_ratios": [4, 0.4]}
        )
        drawn = dendrogram(
            tree,
            ax=ax_tree,
            no_labels=True,
            link_color_func=lambda k: links.get(k, MIXED_BRANCH),
        )
        ax_tree.set_title("Feature Dendrogram")
        ax_tree.set_ylabel("Height")
        bar = [to_rgba(color_map[labels[leaf]]) for leaf in drawn["leaves"]]
        ax_bar.imshow([bar], aspect="auto", interpolation="nearest")
        ax_bar.set_yticks([])
        ax_bar.set_xticks([])
        ax_bar.set_ylabel("Module")
        fig.tight_layout()
        return fig

    def _artifact_cluster_labels(self) -> pd.Series | None:
        """Per-feature merged module label (includes any unassigned features)."""
        return pd.Series(self.module_labels_, index=self.feature_names_in_, name="module")

    def _artifact_feature_importances(self) -> pd.DataFrame | None:
        """Per-module SVD-loading importances flattened into one table."""
        frames = []
        for module, frame in self.get_feature_importances().items():
            annotated = frame.copy()
            annotated["module"] = module
            frames.append(annotated)
        if not frames:
            return None
        return pd.concat(frames, ignore_index=True)


class _SimilarityModuleReducer(BaseModuleReducer):
    """Shared steps of the module reducers that cluster a feature similarity.

    A subclass computes S and D with ``_network_similarity``, groups the network
    features, and passes the groups to ``_finish_fit``. ``_finish_fit`` names the
    modules by size, merges close modules (if asked), stores the loadings, and
    finds the representative feature of each module.
    """

    # The shared parameters of the new reducers. Each subclass sets them in __init__.
    correlation_method: str
    similarity: str
    min_module_size: int
    summary: str
    representative_candidates: Sequence[str] | None
    store_similarity: bool

    # Two features can make a module. (The scikit-learn checks also fit two features.)
    _min_features = 2

    _fitted_attributes = (
        *BaseModuleReducer._fitted_attributes,
        "linkage_",
        "similarity_",
        "correlation_",
        "representatives_",
        "module_summary_",
    )

    def _signed_merge(self) -> bool:
        """Merge by 1 - |r| for an absolute similarity, else by 1 - r."""
        return self.similarity != "absolute"

    def _orientation_mode(self) -> str | bool:
        """Fit "representative" as "hub_feature"; ``_finish_fit`` then orients the first one."""
        if self.orient_eigengenes == "representative":
            return "hub_feature"
        return self.orient_eigengenes

    def _validate_module_params(self) -> None:
        """Check the shared parameters. Each message names the parameter and the value."""
        _check_option("correlation_method", self.correlation_method, CORRELATION_METHODS)
        _check_option("similarity", self.similarity, ("absolute", "signed", "positive"))
        if not _is_integer(self.min_module_size) or self.min_module_size < 1:
            raise ValueError(
                f"min_module_size must be a positive integer, got {self.min_module_size!r}."
            )
        for name in ("include_grey", "store_similarity"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be True or False, got {getattr(self, name)!r}.")
        threshold = self.me_diss_threshold
        if threshold is not None and (not _is_real(threshold) or not 0 <= threshold <= 1):
            raise ValueError(
                f"me_diss_threshold must be None or a number in [0, 1], got {threshold!r}."
            )
        _check_option("summary", self.summary, ("eigengene", "medoid"))
        if not _is_integer(self.n_module_components) or self.n_module_components < 1:
            raise ValueError(
                "n_module_components must be a positive integer, "
                f"got {self.n_module_components!r}."
            )
        if self.summary == "medoid" and self.n_module_components != 1:
            raise ValueError(
                "n_module_components must be 1 when summary='medoid', "
                f"got {self.n_module_components!r}."
            )
        _check_option(
            "orient_eigengenes",
            self.orient_eigengenes,
            ("representative", "mean_correlation", "hub_feature", "sum_loadings", True, False),
        )
        candidates = self.representative_candidates
        if candidates is not None and (
            isinstance(candidates, str)
            or not isinstance(candidates, Iterable)
            or not all(isinstance(name, str) for name in candidates)
        ):
            raise ValueError(
                "representative_candidates must be None or a list of feature names, "
                f"got {candidates!r}."
            )
        _check_option(
            "missing_strategy",
            self.missing_strategy,
            ("raise", "zero", "floor", "mean", "median", "pairwise"),
        )
        if self.n_jobs is not None and (not _is_integer(self.n_jobs) or self.n_jobs == 0):
            raise ValueError(f"n_jobs must be a non-zero integer or None, got {self.n_jobs!r}.")

    def _network_similarity(
        self, X_imputed: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return S and D of the network features; warn for pairs without a correlation."""
        r = _feature_correlation(
            X_imputed[:, self.network_features_],
            self.correlation_method,
            self.missing_strategy == "pairwise",
        )
        S, D, n_undefined = _similarity_of(r, self.similarity)
        if n_undefined > 0:
            warnings.warn(
                f"{n_undefined} feature pair(s) have no defined correlation (fewer than 3 "
                "shared samples, or a feature without variation on them); their similarity "
                "is 0.",
                stacklevel=3,
            )
        if self.store_similarity:
            self.similarity_ = S
            self.correlation_ = r
        return S, D

    def _finish_fit(
        self,
        clusters: NDArray[np.intp],
        X_imputed: NDArray[np.float64],
        X_filled: NDArray[np.float64],
        S: NDArray[np.float64],
        D: NDArray[np.float64],
        centers: Mapping[int, int] | None = None,
    ) -> dict[str, str]:
        """Turn the groups of the network features into scored modules.

        ``clusters`` holds a group number for each network feature. A negative
        number marks a feature that the method left out, and a group smaller
        than ``min_module_size`` is grey. ``centers`` maps a group to the
        network position of the centre that the method chose (for example, a
        PAM medoid). A module takes the centre of the group with the most of its
        members; for equal counts, the group whose first member comes first.

        A method without a tree of its own gets ``linkage_`` from
        :func:`_partition_tree`, so that its heatmap and dendrogram show a tree.

        Returns the centre feature of each module (empty without ``centers``).
        """
        name = type(self).__name__
        n_features = len(self.feature_names_in_)
        groups, sizes = np.unique(clusters, return_counts=True)
        kept = {
            int(g)
            for g, n in zip(groups, sizes, strict=True)
            if g >= 0 and n >= self.min_module_size
        }
        labels = [GREY] * n_features
        for pos, group in zip(self.network_features_, clusters, strict=True):
            if int(group) in kept:
                labels[pos] = f"group{int(group)}"
        labels = _name_by_size(labels)
        if self.me_diss_threshold is not None:
            X_merge = (
                pd.DataFrame(X_imputed).rank(axis=0).to_numpy()
                if self.correlation_method in RANK_METHODS
                else X_imputed
            )
            labels = _name_by_size(self._merge_close_modules(X_merge, labels, protect=GREY))
        modules = sorted({label for label in labels if label != GREY}, key=lambda m: int(m[1:]))
        self._store_modules(labels, X_filled, names=modules + [GREY] * (GREY in labels))
        if not hasattr(self, "linkage_"):  # a method without a tree of its own
            network = [self.module_labels_[pos] for pos in self.network_features_]
            self.linkage_ = _partition_tree(D, network)

        module_centers: dict[str, str] = {}
        if centers is not None:
            pairs = zip(self.network_features_, clusters, strict=True)
            group_of = {int(position): int(group) for position, group in pairs}
            for module in modules:
                count: dict[int, int] = {}
                first: dict[int, int] = {}
                for pos in self.module_assignments_[module]:
                    group = group_of[int(pos)]
                    count[group] = count.get(group, 0) + 1
                    first.setdefault(group, int(pos))
                group = min(count, key=lambda g: (-count[g], first[g]))
                center = self.network_features_[centers[group]]
                module_centers[module] = str(self.feature_names_in_[center])

        network_pos = {int(pos): i for i, pos in enumerate(self.network_features_)}
        allowed = self._candidate_positions()
        without: list[str] = []  # the modules without a representative candidate
        self.representatives_: dict[str, str] = {}
        self.module_summary_ = pd.DataFrame(
            [
                self._summarise_module(
                    module, X_filled, S, D, network_pos, allowed, without, module_centers
                )
                for module in self.module_names_
            ],
            columns=[
                "module",
                "size",
                "representative",
                "variance_explained",
                "mean_similarity",
                "center",
            ],
        )
        if without:
            warnings.warn(
                f"{len(without)} module(s) have no representative candidate; their "
                f"representative comes from all members: {', '.join(without[:5])}.",
                stacklevel=3,
            )
        if not modules:
            warnings.warn(
                f"{name} found no modules: all {n_features} features are grey, and transform "
                f"gives {self.n_components_} score(s).",
                stacklevel=3,
            )
            return module_centers
        grey = [i for i in self.network_features_ if labels[i] == GREY]
        if grey:
            names = ", ".join(str(self.feature_names_in_[i]) for i in grey[:5])
            suffix = " ..." if len(grey) > 5 else ""
            reason = f"their group is smaller than min_module_size ({self.min_module_size})"
            if np.any(clusters < 0):
                reason = f"the method left them out, or {reason}"
            warnings.warn(
                f"{len(grey)} feature(s) are in no module, because {reason}. "
                f"They are grey: {names}{suffix}.",
                stacklevel=3,
            )
        return module_centers

    def _candidate_positions(self) -> set[int] | None:
        """Return the input positions of the representative candidates (None: all features)."""
        if self.representative_candidates is None:
            return None
        position = {str(feature): i for i, feature in enumerate(self.feature_names_in_)}
        wanted = list(dict.fromkeys(self.representative_candidates))
        unknown = [feature for feature in wanted if feature not in position]
        if unknown:
            warnings.warn(
                f"{len(unknown)} representative candidate(s) are not input features and are "
                f"ignored: {', '.join(unknown[:5])}.",
                stacklevel=4,
            )
        return {position[feature] for feature in wanted if feature in position}

    def _summarise_module(
        self,
        module: str,
        X_filled: NDArray[np.float64],
        S: NDArray[np.float64],
        D: NDArray[np.float64],
        network_pos: dict[int, int],
        allowed: set[int] | None,
        without: list[str],
        module_centers: dict[str, str],
    ) -> dict[str, Any]:
        """Find the representative of a module, orient its loadings, and describe it.

        A module without a representative candidate is added to ``without``.
        """
        members = self.module_assignments_[module]
        in_network = [k for k, pos in enumerate(members) if int(pos) in network_pos]
        pool = in_network
        if allowed is not None:
            pool = [k for k in in_network if int(members[k]) in allowed]
            if not pool and in_network:
                without.append(module)
                pool = in_network
        if pool:
            rows = [network_pos[int(members[k])] for k in pool]
            columns = [network_pos[int(members[k])] for k in in_network]
            choice = pool[int(np.argmin(D[np.ix_(rows, columns)].sum(axis=1)))]
        else:  # a grey module of constant features only
            choice = 0
        representative = str(self.feature_names_in_[members[choice]])
        self.representatives_[module] = representative

        loadings = self.module_loadings_[module]
        if self.orient_eigengenes == "representative":
            first = loadings[:, 0] if loadings.ndim == 2 else loadings
            if first[choice] < 0:
                if loadings.ndim == 2:
                    loadings[:, 0] = -loadings[:, 0]
                else:
                    self.module_loadings_[module] = -loadings
        if self.summary == "medoid":
            one_hot = np.zeros(len(members))
            one_hot[choice] = 1.0
            self.module_loadings_[module] = one_hot

        scaled = np.nan_to_num(
            (X_filled[:, members] - self.module_centers_[module]) / self.module_scales_[module],
            nan=0.0,
        )
        singular = np.linalg.svd(scaled, compute_uv=False)
        total = float(np.sum(singular**2))
        idx = [network_pos[int(members[k])] for k in in_network]
        if len(idx) > 1:
            block = S[np.ix_(idx, idx)]
            mean_similarity = float(block[~np.eye(len(idx), dtype=bool)].mean())
        else:
            mean_similarity = np.nan
        return {
            "module": module,
            "size": len(members),
            "representative": representative,
            "variance_explained": float(singular[0] ** 2 / total) if total > 0 else np.nan,
            "mean_similarity": mean_similarity,
            "center": module_centers.get(module),
        }

    def inverse_transform(self, Y: NDArray) -> NDArray:
        """Map scores back to the features. Not defined for ``summary="medoid"``."""
        if self.summary == "medoid":
            raise NotImplementedError(
                "inverse_transform is not defined for summary='medoid', because the score "
                "of a module is one feature."
            )
        return super().inverse_transform(Y)

    def _artifact_similarity(self) -> pd.DataFrame | None:
        """The matrix that the heatmap shows (with ``store_similarity=True``).

        abs(r) for ``similarity="absolute"``, which ignores the sign, else r, so
        that the heatmap shows the sign. A pair without a correlation is NaN.
        """
        if not hasattr(self, "correlation_"):
            return None
        shown = np.abs(self.correlation_) if self.similarity == "absolute" else self.correlation_
        names = self.feature_names_in_[self.network_features_]
        return pd.DataFrame(shown, index=names, columns=names)

    def _artifact_linkage(self) -> NDArray | None:
        """The tree of the network features."""
        linkage_matrix: NDArray = self.linkage_
        return linkage_matrix

    def _artifact_feature_order(self) -> NDArray | None:
        """The network features in the leaf order of the tree."""
        order = self.network_features_[leaves_list(self.linkage_)]
        ordered: NDArray = np.asarray(self.feature_names_in_)[order]
        return ordered
