"""HierarchicalModuleReducer: feature modules from a hierarchical clustering tree."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.spatial.distance import squareform

from eigenradiomics.reducers._dynamic_tree_cut import _reference_heights, cutree_hybrid
from eigenradiomics.reducers._module_utils import _is_size_range, _silhouette_search
from eigenradiomics.reducers._modules import (
    _check_option,
    _is_integer,
    _is_real,
    _SimilarityModuleReducer,
)

_LINKAGES = ("average", "complete", "single", "weighted")


class HierarchicalModuleReducer(_SimilarityModuleReducer):
    """Feature modules from hierarchical clustering of a correlation similarity.

    The reducer joins the features into a tree by their similarity S (by
    default abs(Spearman r)), cuts the tree into modules, and scores each module
    by its eigengene. ``transform`` scores new patients with the stored centres,
    scales and loadings, so new data never changes the modules.

    Parameters
    ----------
    linkage_method : {"average", "complete", "single", "weighted"}, default="average"
        How the distance between two groups follows from the feature distances
        D = 1 - S. "weighted" is WPGMA (R "mcquitty"). Ward, centroid and median
        linkage need Euclidean data, so they are not allowed.
    cut : {"height", "n_modules", "dynamic"}, default="height"
        "height" cuts the tree at the height 1 - ``min_similarity``.
        "n_modules" cuts it into ``n_modules`` groups. "dynamic" is the hybrid
        dynamic tree cut of R ``cutreeHybrid`` (as in WGCNA), with
        ``min_module_size`` as the minimum cluster size.
    min_similarity : float, default=0.7
        For ``cut="height"``: groups join while their linkage similarity is at
        least this value.
    n_modules : int or "auto", optional
        For ``cut="n_modules"``: the number of groups, at most the number of
        non-constant features, or "auto": the number of groups in
        ``n_modules_range`` with the highest mean silhouette (the guideline of
        Wiwie et al. 2015).
    n_modules_range : tuple of two int, default=(2, 30)
        The smallest and the largest number of groups for "auto". The reducer
        cuts the largest to the number of non-constant features minus 1.
    deep_split : int, default=2
        For ``cut="dynamic"``: 0 to 4. A higher value gives more and smaller
        modules.
    pam_stage : bool, default=True
        For ``cut="dynamic"``: put each feature that the tree cut leaves out
        into the nearest module, if it is near enough (R ``pamStage``). With
        False, these features are grey.
    pam_respect_dendro : bool, default=True
        For ``cut="dynamic"`` with the PAM stage: use only the modules on the
        feature's own branch of the tree, as R ``pamRespectsDendro`` does by
        default. With False, a feature can join a module on another branch, so
        the modules break into pieces along the tree.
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
        A smaller group is unassigned ("grey").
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
        The sign rule of the eigengenes. With "representative", the first
        eigengene correlates positively with the representative feature, and
        the further eigengenes follow "hub_feature". The modes
        "mean_correlation", "hub_feature", "sum_loadings" and False are as in
        ``WGCNAReducer``.
    representative_candidates : list of str, optional
        The features that can be representatives, for example the features
        with a good ICC. A module without a candidate takes its representative
        from all its members, with a warning.
    missing_strategy : {"raise", "zero", "floor", "mean", "median", "pairwise"}, default="raise"
        As in ``WGCNAReducer``. "pairwise" computes each correlation on the
        rows that both features have (at least 3), and fills the missing values
        with the training mean for the scores.
    store_similarity : bool, default=False
        Keep the similarity and the correlation (``similarity_`` and
        ``correlation_``), for heatmaps.
    n_jobs : int, optional
        Parallel jobs for the module loadings and ``transform``.

    Attributes
    ----------
    linkage_ : ndarray of shape (n_network_features - 1, 4)
        The SciPy linkage matrix of the network (non-constant) features.
    cut_height_ : float
        The tree height of the cut. For ``cut="n_modules"``, the height of the
        last merge that the cut keeps. For ``cut="dynamic"``, the R default
        maximum height: 99% of the way from the merge at the 5% point to the
        top merge.
    selection_table_ : DataFrame or None
        For ``n_modules="auto"``: one row for each number of groups, with the
        mean silhouette and the chosen number. None otherwise.
    similarity_ : ndarray
        The similarity S of the network features (with ``store_similarity=True``).
    correlation_ : ndarray
        The correlation r of the network features (with ``store_similarity=True``).
        The artifacts give the heatmap abs(r) for ``similarity="absolute"``, else r.
    representatives_ : dict of str to str
        The representative of each module: the member with the lowest sum of
        distances to the other members (the medoid).
    module_summary_ : DataFrame
        For each module: its size, its representative, the share of the module
        variance in the first eigengene, the mean similarity of its members, and
        the centre of the method (None for this method).

    Notes
    -----
    The other fitted attributes, ``transform`` and the module getters come
    from ``BaseModuleReducer``. The modules are named M1, M2, ... by decreasing
    size. For equal sizes, the module whose first member comes first in the
    input gets the lower number. For equal sums of distances, the earlier
    feature is the representative. With tied distances, the tree can depend on
    the column order.
    """

    _reducer_prefix: str = "hc"
    _fitted_attributes = (
        *_SimilarityModuleReducer._fitted_attributes,
        "cut_height_",
        "selection_table_",
    )

    def __init__(
        self,
        linkage_method: str = "average",
        cut: str = "height",
        min_similarity: float = 0.7,
        n_modules: int | str | None = None,
        n_modules_range: tuple[int, int] = (2, 30),
        deep_split: int = 2,
        pam_stage: bool = True,
        pam_respect_dendro: bool = True,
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
        self.linkage_method = linkage_method
        self.cut = cut
        self.min_similarity = min_similarity
        self.n_modules = n_modules
        self.n_modules_range = n_modules_range
        self.deep_split = deep_split
        self.pam_stage = pam_stage
        self.pam_respect_dendro = pam_respect_dendro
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
        if self.linkage_method not in _LINKAGES:
            raise ValueError(
                f"linkage_method must be one of {list(_LINKAGES)}, got {self.linkage_method!r}. "
                "Ward, centroid and median linkage need Euclidean data."
            )
        _check_option("cut", self.cut, ("height", "n_modules", "dynamic"))
        value = self.min_similarity
        if not _is_real(value) or not 0 <= value <= 1:
            raise ValueError(f"min_similarity must be a number in [0, 1], got {value!r}.")
        n_modules: Any = self.n_modules  # an int, "auto" or None
        if self.cut == "n_modules" and not (
            n_modules == "auto" or (_is_integer(n_modules) and n_modules >= 1)
        ):
            raise ValueError(
                "n_modules must be a positive integer or 'auto' when cut='n_modules', "
                f"got {self.n_modules!r}."
            )
        if not _is_size_range(self.n_modules_range):
            raise ValueError(
                "n_modules_range must be two integers (low, high) with 2 <= low <= high, "
                f"got {self.n_modules_range!r}."
            )
        if not _is_integer(self.deep_split) or not 0 <= self.deep_split <= 4:
            raise ValueError(
                f"deep_split must be an integer from 0 to 4, got {self.deep_split!r}."
            )
        for name in ("pam_stage", "pam_respect_dendro"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be True or False, got {getattr(self, name)!r}.")

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> HierarchicalModuleReducer:
        """Cluster the features into modules and compute the module loadings.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored
        """
        self._validate_params()
        self._clear_fitted_attributes()
        X_imputed, X_filled = self._prepare_fit_data(X)
        n_net = self.network_features_.size
        k: Any = self.n_modules if self.cut == "n_modules" else None  # int, "auto" or None
        if k == "auto":
            low, high = int(self.n_modules_range[0]), min(int(self.n_modules_range[1]), n_net - 1)
            if low > high:
                raise ValueError(
                    f"n_modules='auto' needs n_modules_range[0] ({low}) below the number of "
                    f"non-constant features ({n_net}). Set n_modules to an integer."
                )
        elif k is not None and int(k) > n_net:
            raise ValueError(
                f"n_modules must be at most the number of non-constant features ({n_net}), "
                f"got {k}."
            )
        self.selection_table_: pd.DataFrame | None = None
        S, D = self._network_similarity(X_imputed)
        self.linkage_: NDArray[np.float64] = linkage(
            squareform(D, checks=False), method=self.linkage_method
        )
        if self.cut == "dynamic":
            labels = cutree_hybrid(
                self.linkage_,
                D,
                min_cluster_size=int(self.min_module_size),
                deep_split=int(self.deep_split),
                pam_stage=bool(self.pam_stage),
                pam_respects_dendro=bool(self.pam_respect_dendro),
            )
            clusters = labels - 1  # cutree_hybrid gives 0 to a feature in no cluster: grey
            self.cut_height_ = _reference_heights(self.linkage_[:, 2])[1]
        elif k is None:
            self.cut_height_ = 1.0 - float(self.min_similarity)
            clusters = fcluster(self.linkage_, self.cut_height_, criterion="distance")
        else:
            # cut_tree gives exactly k groups; fcluster with "maxclust" can give fewer
            # when heights tie.
            if k == "auto":
                best, _, self.selection_table_ = _silhouette_search(
                    D,
                    list(range(low, high + 1)),
                    lambda n: (cut_tree(self.linkage_, n_clusters=n).ravel(), {}, None),
                    name="n_modules",
                    n_jobs=self.n_jobs,
                )
                k = low + best
            clusters = cut_tree(self.linkage_, n_clusters=int(k)).ravel()
            self.cut_height_ = float(self.linkage_[n_net - k - 1, 2]) if k < n_net else 0.0
        self._finish_fit(np.asarray(clusters, dtype=np.intp), X_imputed, X_filled, S, D)
        return self
