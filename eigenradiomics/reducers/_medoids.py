"""MedoidModuleReducer: feature modules from partitioning around medoids (PAM)."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning

from eigenradiomics.reducers._module_utils import (
    _is_size_range,
    _pam,
    _PamResult,
    _silhouette_search,
)
from eigenradiomics.reducers._modules import _is_integer, _SimilarityModuleReducer


class MedoidModuleReducer(_SimilarityModuleReducer):
    """Feature modules from partitioning around medoids (PAM) of a correlation similarity.

    PAM chooses k medoid features and puts each feature into the module of its
    nearest medoid, by the distance D = 1 - S (S is by default abs(Spearman r)).
    With ``n_modules="auto"``, the reducer fits each k in ``n_modules_range``
    and keeps the k with the highest mean silhouette. Each module is scored by
    its eigengene (or its representative feature), and ``transform`` scores new
    patients with the stored centres, scales and loadings.

    Parameters
    ----------
    n_modules : int or "auto", default="auto"
        The number of PAM clusters, at most the number of non-constant
        features, or "auto" for the silhouette search.
    n_modules_range : tuple of two int, default=(2, 30)
        The smallest and the largest k for "auto". The reducer cuts the largest
        k to the number of non-constant features minus 1.
    max_iter : int, default=100
        The largest number of swap rounds. Each round makes the best swap. PAM
        stops earlier when no swap lowers the mean distance.
    correlation_method : str, default="spearman"
        The correlation behind the similarity: "spearman", "pearson", "kendall"
        (Kendall's tau-b), "bicor" (the biweight midcorrelation of R WGCNA) or
        "gaussian_rank" (the Pearson r of the normal scores of the ranks). The
        last three resist outliers. See "Choose the correlation" in the reducer
        guide.
    similarity : {"absolute", "signed", "positive"}, default="absolute"
        "absolute": abs(r), so anti-correlated features can share a module;
        "signed": (1 + r) / 2; "positive": max(r, 0).
    min_module_size : int, default=2
        A smaller cluster is unassigned ("grey").
    include_grey : bool, default=False
        Add the grey features as one more score.
    me_diss_threshold : float, optional
        Merge modules whose eigengenes are closer than this dissimilarity:
        1 - |r| for an absolute similarity, else 1 - r. None means no merge.
    summary : {"eigengene", "medoid"}, default="eigengene"
        The score of a module: its eigengene, or its z-scored representative
        feature. With "medoid", ``n_module_components`` must be 1, and
        ``inverse_transform`` raises ``NotImplementedError``.
    n_module_components : int, default=1
        The number of eigengenes for each module.
    orient_eigengenes : str or bool, default="representative"
        The sign rule of the eigengenes, as in ``HierarchicalModuleReducer``.
    representative_candidates : list of str, optional
        The features that can be representatives, for example the features
        with a good ICC. A module without a candidate takes its representative
        from all its members, with a warning.
    missing_strategy : {"raise", "zero", "floor", "mean", "median", "pairwise"}, default="raise"
        As in ``WGCNAReducer``.
    store_similarity : bool, default=False
        Keep the similarity and the correlation (``similarity_`` and
        ``correlation_``), for heatmaps.
    n_jobs : int, optional
        Parallel jobs for the search over k (threads), the module loadings and
        ``transform``.

    Attributes
    ----------
    medoids_ : dict of str to str
        The PAM medoid of each module. A merged module keeps the medoid of its
        largest PAM cluster.
    objective_ : float
        The mean distance of the non-constant features to their nearest medoid,
        as R ``pam`` reports it.
    n_iter_ : int
        The number of swap rounds. When PAM converges, the last round finds no
        swap that lowers the mean distance.
    converged_ : bool
        False when ``max_iter`` stopped the swaps.
    selection_table_ : DataFrame or None
        For ``n_modules="auto"``: one row for each k, with the number of groups,
        the mean silhouette, the objective, the swaps, the convergence and the
        chosen k. None for a fixed ``n_modules``.
    linkage_ : ndarray of shape (n_network_features - 1, 4)
        PAM has no tree, so the heatmap and ``plot_dendrogram`` use this one: a
        tree inside each module (average linkage), then a tree of the modules by
        their mean distance. Each module (and the grey features) is one branch.
    similarity_, correlation_, representatives_, module_summary_
        As in ``HierarchicalModuleReducer``. The "center" column of
        ``module_summary_`` holds the medoid.

    Notes
    -----
    BUILD and SWAP follow Kaufman and Rousseeuw (1990). The swap search uses
    FastPAM1 (Schubert and Rousseeuw 2019), which makes the same swaps as the
    original PAM. The tests compare the medoids, the partitions and the
    objectives with R ``cluster::pam(diss = TRUE)``. Ties are broken as in R:
    BUILD takes the last tied feature, and SWAP the lowest candidate, then the
    lowest medoid. The silhouette uses all non-constant features, before
    ``min_module_size``. For equal silhouettes, the smaller k wins.
    """

    _reducer_prefix: str = "pam"
    _fitted_attributes = (
        *_SimilarityModuleReducer._fitted_attributes,
        "medoids_",
        "objective_",
        "n_iter_",
        "converged_",
        "selection_table_",
    )

    def __init__(
        self,
        n_modules: int | str = "auto",
        n_modules_range: tuple[int, int] = (2, 30),
        max_iter: int = 100,
        correlation_method: str = "spearman",
        similarity: str = "absolute",
        min_module_size: int = 2,
        include_grey: bool = False,
        me_diss_threshold: float | None = None,
        summary: str = "eigengene",
        n_module_components: int = 1,
        orient_eigengenes: str | bool = "representative",
        representative_candidates: Sequence[str] | None = None,
        missing_strategy: str = "raise",
        store_similarity: bool = False,
        n_jobs: int | None = None,
    ) -> None:
        self.n_modules = n_modules
        self.n_modules_range = n_modules_range
        self.max_iter = max_iter
        self.correlation_method = correlation_method
        self.similarity = similarity
        self.min_module_size = min_module_size
        self.include_grey = include_grey
        self.me_diss_threshold = me_diss_threshold
        self.summary = summary
        self.n_module_components = n_module_components
        self.orient_eigengenes = orient_eigengenes
        self.representative_candidates = representative_candidates
        self.missing_strategy = missing_strategy
        self.store_similarity = store_similarity
        self.n_jobs = n_jobs

    def _validate_params(self) -> None:
        """Check the parameters. Each message names the parameter and the value."""
        self._validate_module_params()
        n_modules = self.n_modules
        if n_modules != "auto" and (not isinstance(n_modules, (int, np.integer)) or n_modules < 1):
            raise ValueError(
                f"n_modules must be 'auto' or a positive integer, got {self.n_modules!r}."
            )
        if not _is_size_range(self.n_modules_range):
            raise ValueError(
                "n_modules_range must be two integers (low, high) with 2 <= low <= high, "
                f"got {self.n_modules_range!r}."
            )
        if not _is_integer(self.max_iter) or self.max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {self.max_iter!r}.")

    def _fit_pam(
        self, D: NDArray[np.float64], k: int
    ) -> tuple[NDArray[np.intp], dict[str, Any], _PamResult]:
        """Run PAM for one k; return its groups, its table columns and its result."""
        result = _pam(D, k, int(self.max_iter))
        row = {
            "objective": result.objective,
            "n_iter": result.n_iter,
            "converged": result.converged,
        }
        return result.labels, row, result

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> MedoidModuleReducer:
        """Cluster the features around medoids and compute the module loadings.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored
        """
        self._validate_params()
        self._clear_fitted_attributes()
        X_imputed, X_filled = self._prepare_fit_data(X)
        n_net = self.network_features_.size
        if self.n_modules == "auto":
            low = int(self.n_modules_range[0])
            high = min(int(self.n_modules_range[1]), n_net - 1)
            if low > high:
                raise ValueError(
                    f"n_modules='auto' needs n_modules_range[0] ({low}) below the number of "
                    f"non-constant features ({n_net}). Set n_modules to an integer."
                )
        elif int(self.n_modules) > n_net:
            raise ValueError(
                f"n_modules must be at most the number of non-constant features ({n_net}), "
                f"got {self.n_modules}."
            )
        S, D = self._network_similarity(X_imputed)
        if self.n_modules == "auto":
            best, fits, table = _silhouette_search(
                D,
                list(range(low, high + 1)),
                lambda k: self._fit_pam(D, k),
                name="n_modules",
                n_jobs=self.n_jobs,
            )
            result: _PamResult = fits[best][2]
            self.selection_table_: pd.DataFrame | None = table
            stopped = table.loc[~table["converged"], "n_modules"].astype(int).tolist()
        else:
            result = self._fit_pam(D, int(self.n_modules))[2]
            self.selection_table_ = None
            stopped = [] if result.converged else [int(self.n_modules)]
        if stopped:
            warnings.warn(
                f"PAM reached max_iter ({self.max_iter}) before it converged, for "
                f"{len(stopped)} value(s) of n_modules: {', '.join(map(str, stopped[:5]))}.",
                ConvergenceWarning,
                stacklevel=2,
            )
        self.objective_ = result.objective
        self.n_iter_ = result.n_iter
        self.converged_ = result.converged
        centers = {group: int(position) for group, position in enumerate(result.medoids)}
        self.medoids_ = self._finish_fit(result.labels, X_imputed, X_filled, S, D, centers)
        return self
