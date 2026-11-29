"""DensityPeakModuleReducer: feature modules from clustering by density peaks (CDP)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from eigenradiomics.reducers._module_utils import _is_size_range, _silhouette_search
from eigenradiomics.reducers._modules import (
    _check_option,
    _is_integer,
    _is_real,
    _SimilarityModuleReducer,
)


def _density_peaks(
    D: NDArray[np.float64], dc: float, kernel: str
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp], NDArray[np.intp]]:
    """Return the density rho, the distance delta, the nearest denser feature and the rank order.

    rho is the sum of exp(-(d / dc)^2) over the other features (Gaussian kernel),
    or the number of other features closer than dc (cutoff kernel). The order
    sorts the features by rho, high first; for equal rho, the earlier feature
    comes first. delta is the distance to the nearest feature earlier in this
    order (for equal distances, the earliest one); the first feature gets its
    largest distance and no nearest feature (-1).
    """
    n = len(D)
    others = ~np.eye(n, dtype=bool)
    if kernel == "gaussian":
        rho = np.where(others, np.exp(-((D / dc) ** 2)), 0.0).sum(axis=1)
    else:
        rho = ((dc > D) & others).sum(axis=1).astype(float)
    order = np.argsort(-rho, kind="stable").astype(np.intp)
    delta = np.empty(n)
    nearest = np.full(n, -1, dtype=np.intp)
    delta[order[0]] = D[order[0]].max()
    for position in range(1, n):
        feature, denser = order[position], order[:position]
        k = int(denser[int(np.argmin(D[feature, denser]))])
        delta[feature], nearest[feature] = D[feature, k], k
    return rho, delta, nearest, order


def _density_peak_groups(
    k: int,
    rho: NDArray[np.float64],
    delta: NDArray[np.float64],
    nearest: NDArray[np.intp],
    order: NDArray[np.intp],
) -> tuple[NDArray[np.intp], list[int]]:
    """Return the group of each feature and the k centres.

    The densest feature is always a centre; the other k - 1 centres have the
    highest gamma = rho * delta (for equal gamma, the earlier feature). In rank
    order, each other feature takes the group of its nearest denser feature.
    """
    gamma = rho * delta
    top = int(order[0])
    rest = [int(i) for i in np.argsort(-gamma, kind="stable") if int(i) != top]
    centers = [top, *rest[: k - 1]]
    groups = np.full(len(rho), -1, dtype=np.intp)
    groups[centers] = np.arange(len(centers))
    for feature in order:
        if groups[feature] < 0:
            groups[feature] = groups[nearest[feature]]
    return groups, centers


class DensityPeakModuleReducer(_SimilarityModuleReducer):
    """Feature modules from clustering by density peaks of a correlation similarity.

    Clustering by density peaks (Rodriguez and Laio 2014) takes as centres the
    features that have a high local density rho and a large distance delta to
    any denser feature. Each other feature joins the module of its nearest
    denser feature. With ``n_modules="auto"``, the reducer tries each number of
    modules in ``n_modules_range`` and keeps the one with the highest mean
    silhouette (the guideline of Wiwie et al. 2015). Each module is scored by
    its eigengene (or its representative feature), and ``transform`` scores new
    patients with the stored centres, scales and loadings.

    Parameters
    ----------
    n_modules : int or "auto", default="auto"
        The number of centres, at most the number of non-constant features, or
        "auto" for the silhouette search.
    n_modules_range : tuple of two int, default=(2, 30)
        The smallest and the largest number for "auto". The reducer cuts the
        largest to the number of non-constant features minus 1.
    dc : float or "auto", default="auto"
        The kernel radius on the distance D = 1 - S; "auto" takes the
        ``dc_quantile`` of the off-diagonal distances (when it is 0, because
        many features are identical, the smallest positive distance).
    dc_quantile : float, default=0.02
        The rule of thumb of Rodriguez and Laio (2014): about 2% of the pairs
        are closer than dc.
    kernel : {"gaussian", "cutoff"}, default="gaussian"
        The density: the sum of exp(-(d / dc)^2) over the other features, or the
        number of other features closer than dc.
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
        A smaller module is unassigned ("grey").
    include_grey : bool, default=False
        Add the grey features as one more score.
    me_diss_threshold : float, optional
        Merge modules whose eigengenes are closer than this dissimilarity.
    summary : {"eigengene", "medoid"}, default="eigengene"
        The score of a module: its eigengene, or its z-scored representative.
    n_module_components : int, default=1
        The number of principal components of each module.
    orient_eigengenes : str or bool, default="representative"
        How the sign of each eigengene is set, as in ``HierarchicalModuleReducer``.
    representative_candidates : list of str, optional
        The features that can be representatives, for example the features
        with a good ICC.
    missing_strategy : {"raise", "zero", "floor", "mean", "median", "pairwise"}, default="raise"
        As in ``WGCNAReducer``.
    store_similarity : bool, default=False
        Keep the similarity and the correlation (``similarity_`` and
        ``correlation_``), for heatmaps.
    n_jobs : int, optional
        Parallel jobs for the search (threads), the module loadings and ``transform``.

    Attributes
    ----------
    rho_, delta_, gamma_ : Series
        The density, the distance to the nearest denser feature and their
        product, for each non-constant feature.
    centers_ : dict of str to str
        The density peak of each module (the "center" column of ``module_summary_``).
    dc_ : float
        The kernel radius of the fit.
    selection_table_ : DataFrame or None
        For ``n_modules="auto"``: one row for each number, with the mean
        silhouette and the chosen number. None for a fixed number.
    linkage_, similarity_, correlation_, representatives_, module_summary_
        As in ``MedoidModuleReducer``: CDP has no tree, so ``linkage_`` keeps
        each module together for the heatmap and ``plot_dendrogram``.

    Notes
    -----
    Wiwie et al. (2015) found CDP often among the best methods with ideal
    settings, but its results varied when the silhouette chose the settings.
    Check the choice with ``plot_decision_graph`` (the centres stand apart at
    the top right) and with ``compute_module_stability``.
    """

    _reducer_prefix: str = "cdp"
    _fitted_attributes = (
        *_SimilarityModuleReducer._fitted_attributes,
        "rho_",
        "delta_",
        "gamma_",
        "centers_",
        "dc_",
        "selection_table_",
    )

    def __init__(
        self,
        n_modules: int | str = "auto",
        n_modules_range: tuple[int, int] = (2, 30),
        dc: float | str = "auto",
        dc_quantile: float = 0.02,
        kernel: str = "gaussian",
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
        self.dc = dc
        self.dc_quantile = dc_quantile
        self.kernel = kernel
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
        n_modules: Any = self.n_modules
        if not (n_modules == "auto" or (_is_integer(n_modules) and n_modules >= 1)):
            raise ValueError(f"n_modules must be a positive integer or 'auto', got {n_modules!r}.")
        if not _is_size_range(self.n_modules_range):
            raise ValueError(
                "n_modules_range must be two integers (low, high) with 2 <= low <= high, "
                f"got {self.n_modules_range!r}."
            )
        dc: Any = self.dc
        if not (dc == "auto" or (_is_real(dc) and dc > 0)):
            raise ValueError(f"dc must be a positive number or 'auto', got {dc!r}.")
        if not _is_real(self.dc_quantile) or not 0 < self.dc_quantile < 1:
            raise ValueError(f"dc_quantile must be a number in (0, 1), got {self.dc_quantile!r}.")
        _check_option("kernel", self.kernel, ("gaussian", "cutoff"))

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> DensityPeakModuleReducer:
        """Cluster the features by density peaks and compute the module loadings.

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
        if self.dc == "auto":
            pairs = D[np.triu_indices(n_net, k=1)]
            dc = float(np.quantile(pairs, self.dc_quantile))
            if dc <= 0:  # many identical features: the smallest positive distance
                positive = pairs[pairs > 0]
                dc = float(positive.min()) if positive.size else 1.0
        else:
            dc = float(self.dc)
        rho, delta, nearest, order = _density_peaks(D, dc, self.kernel)
        if self.n_modules == "auto":
            best, fits, self.selection_table_ = _silhouette_search(
                D,
                list(range(low, high + 1)),
                lambda k: (*_density_peak_groups(k, rho, delta, nearest, order)[:1], {}, None),
                name="n_modules",
                n_jobs=self.n_jobs,
            )
            k = low + best
        else:
            k = int(self.n_modules)
            self.selection_table_ = None
        groups, centers = _density_peak_groups(k, rho, delta, nearest, order)
        names = self.feature_names_in_[self.network_features_]
        self.rho_ = pd.Series(rho, index=names, name="rho")
        self.delta_ = pd.Series(delta, index=names, name="delta")
        self.gamma_ = pd.Series(rho * delta, index=names, name="gamma")
        self.dc_ = dc
        self.centers_ = self._finish_fit(
            groups, X_imputed, X_filled, S, D, dict(enumerate(centers))
        )
        return self

    def plot_decision_graph(self, ax: Any = None) -> Any:
        """Plot the decision graph: rho against delta, with the centres marked.

        The centres should stand apart at the top right: a high density and a
        large distance to any denser feature. A gap between them and the other
        features supports the number of modules.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Draw into this axes; otherwise into a new figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        from sklearn.utils.validation import check_is_fitted

        from eigenradiomics.plotting import module_color_map

        check_is_fitted(self, "rho_")
        if ax is None:
            fig, ax = plt.subplots(figsize=(4.0, 3.5))
        else:
            fig = ax.get_figure()
        ax.scatter(self.rho_, self.delta_, s=14, facecolors="none", edgecolors="0.45", lw=0.6)
        colors = module_color_map(self.module_labels_)
        for module, center in self.centers_.items():
            ax.scatter(
                [self.rho_[center]],
                [self.delta_[center]],
                s=40,
                color=colors[module],
                edgecolors="0.15",
                lw=0.5,
                zorder=3,
            )
            ax.annotate(module, (self.rho_[center], self.delta_[center]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")  # fmt: skip
        ax.set_xlabel("Density (rho)")
        ax.set_ylabel("Distance to a denser feature (delta)")
        ax.set_title("Decision graph", fontsize=9)
        return fig
