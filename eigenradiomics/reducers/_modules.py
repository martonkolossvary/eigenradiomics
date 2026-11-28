"""Shared base class of the feature-module reducers.

A module reducer puts each feature into one module, or leaves it unassigned
(``"grey"``). It scores each module by its eigengenes: the first principal
components of the scaled module features. The stored centres, scales and
loadings let ``transform`` score new patients without a refit.
"""

from __future__ import annotations

import logging
import warnings
from abc import abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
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
    me_diss_threshold: float
    n_module_components: int
    orient_eigengenes: str | bool
    n_jobs: int | None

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
        if n_features < 3:
            raise ValueError(
                f"{name} requires n_features >= 3 to build a correlation network; "
                f"got n_features = {n_features}."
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
        if n_net < 3:
            raise ValueError(
                f"{name} requires at least 3 non-constant features to build a "
                f"correlation network; got {n_net}."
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

    def _store_modules(self, labels: list[str], X_filled: NDArray) -> None:
        """Store the module of each feature, the modules and their loadings.

        The modules come in alphabetical order. ``"grey"`` gives scores only
        when ``include_grey=True``.
        """
        names = sorted(set(labels))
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
                    self.orient_eigengenes,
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
                    self.orient_eigengenes,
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
