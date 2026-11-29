"""WGCNAReducer — sklearn-compatible WGCNA dimensionality reduction.

Wraps PyWGCNA's static network-construction functions and adds custom SVD-based
eigengene computation so that ``transform`` can project unseen data. The module
steps that all module reducers share live in ``BaseModuleReducer``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import warnings
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.utils.validation import check_is_fitted

from eigenradiomics import _r_colors
from eigenradiomics.reducers._dynamic_tree_cut import _MAX_CORE_SCATTER, cutree_hybrid
from eigenradiomics.reducers._modules import BaseModuleReducer, _is_integer

if TYPE_CHECKING:
    import matplotlib.figure

logger = logging.getLogger(__name__)

# Lock shared across all WGCNAReducer instances to serialise fd-level
# stdout redirection, making _capture_output safe in threaded callers.
_capture_lock = threading.Lock()


def _import_pywgcna() -> Any:
    """Lazy import of PyWGCNA with a clear error message.

    When PyWGCNA loads, it turns off all warnings and the NumPy divide and
    invalid warnings, and it sets matplotlib and seaborn styles. The import
    undoes these changes, so the session keeps its own settings.
    """
    import matplotlib

    try:
        with warnings.catch_warnings(), np.errstate(), matplotlib.rc_context():
            from PyWGCNA import WGCNA as _WGCNA  # noqa: N811
    except ImportError as exc:
        raise ImportError(
            "PyWGCNA is required for WGCNAReducer. "
            "Install it with: pip install 'eigenradiomics[wgcna]'"
        ) from exc
    return _WGCNA


@contextlib.contextmanager
def _pywgcna_settings() -> Iterator[None]:
    """Run PyWGCNA code with the settings that PyWGCNA sets for itself when it loads.

    PyWGCNA ignores the NumPy divide and invalid errors. The pandas and NumPy
    warnings that its code raises are about its code, not about the input, so
    they are hidden. Warnings from other modules still show.
    """
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", module="PyWGCNA")
        yield


def _faq_soft_power(n_samples: int, network_type: str) -> int:
    """Return the soft power of the WGCNA FAQ table (December 2017) for a sample count.

    Unsigned and signed hybrid networks get 9 for fewer than 20 samples, 8 for 20
    to 30, 7 for 31 to 40 and 6 for more than 40. Signed networks get twice these
    powers. The table rows share 30 and 40 samples; these get the higher power.
    """
    power = 9 if n_samples < 20 else 8 if n_samples <= 30 else 7 if n_samples <= 40 else 6
    return 2 * power if network_type == "signed" else power


class WGCNAReducer(BaseModuleReducer):
    """Dimensionality reduction via Weighted Gene Co-expression Network Analysis.

    Builds a co-expression network from the feature matrix with PyWGCNA's
    static methods, identifies modules of correlated features with a port of
    the R dynamic tree cut, and represents each module by its first principal
    component (eigengene).  The loadings are
    stored so that ``transform`` can project unseen data without re-running
    the network construction. ``transform``, ``inverse_transform``, the module
    getters and the catalog enrichment come from :class:`BaseModuleReducer`.

    Parameters
    ----------
    network_type : str
        ``"signed hybrid"`` | ``"signed"`` | ``"unsigned"``.
    tom_type : str
        ``"signed"`` | ``"unsigned"``.
    correlation_method : str
        ``"pearson"`` (default) or ``"spearman"``.  Spearman rank-transforms the
        features for network construction (adjacency, TOM, clustering, merging),
        making the network robust to monotone non-linearities; the stored
        eigengene loadings are computed on the original scale so ``transform``
        of unseen data stays leakage-safe.
    soft_power : int or ``"auto"``
        Soft-thresholding power.  ``"auto"`` selects via scale-free topology:
        the lowest candidate power whose scale-free fit R² is above
        ``r_squared_cut``, whose mean connectivity is at most ``mean_cut``, and
        whose fitted slope is negative.
    r_squared_cut : float
        R² threshold for automatic soft-power selection.
    mean_cut : float
        Mean connectivity threshold for soft-power selection.
    power_min, power_max : int
        Inclusive range of candidate powers evaluated when ``soft_power="auto"``.
    soft_power_fallback : {"faq", "best_r2", "raise"}, default="faq"
        What ``soft_power="auto"`` does when no candidate meets all criteria.
        ``"faq"`` uses the power of the WGCNA FAQ for the number of samples: 9
        for fewer than 20, 8 for 20 to 30, 7 for 31 to 40 and 6 for more than
        40, and twice these for a signed network. ``"best_r2"`` uses the power
        with the highest R² (the PyWGCNA choice of earlier versions), which can
        be high. Both warn and set ``soft_power_criteria_met_`` to False.
        ``"raise"`` raises a ValueError. The scale-free R² can change much
        between nearby powers, also for clear modules, so inspect the power
        table.
    min_module_size : int
        Minimum number of features per module.
    me_diss_threshold : float
        Module eigengene dissimilarity threshold for merging (0–1).
    merge_policy : {"auto", "signed", "absolute"}, default="auto"
        Eigengene dissimilarity for module merging. ``"signed"`` uses
        ``1 - r`` (as R WGCNA), so modules with opposite eigengenes do not
        merge. ``"absolute"`` uses ``1 - |r|`` (the legacy behaviour).
        ``"auto"`` uses signed for signed and signed hybrid networks and
        absolute for unsigned networks.
    deep_split : int
        Sensitivity of the dynamic tree cut (0–4). A higher value gives more
        and smaller modules. Both tree cuts get the R ``maxCoreScatter`` and
        ``minGap`` of this value.
    pam_respect_dendro : bool, default=True
        In the PAM stage of the tree cut, assign an unassigned feature only to
        a module on its own branch, as R ``pamRespectsDendro`` does by default.
        With False, a feature can join a module on another branch, so the
        modules break into pieces along the tree.
    tree_cut : {"r", "pywgcna"}, default="r"
        The dynamic tree cut and the module colours. ``"r"`` is the
        eigenradiomics port of R dynamicTreeCut ``cutreeHybrid`` (with
        ``respectSmallClusters = FALSE``); its modules equal those of R WGCNA,
        and they get the R WGCNA colours (``standardColors``): turquoise for
        the largest module, then blue, brown, yellow, green and so on.
        ``"pywgcna"`` is PyWGCNA 2.2.1 ``cutreeHybrid`` with the PyWGCNA
        colours, which earlier versions of eigenradiomics used; use it only to
        repeat their results. It can put noise features into modules and take
        features out of their modules, it numbers the modules in tree order,
        not by size, and its first colours are grey shades.
    store_tom : bool
        If True, keep the TOM matrix as ``tom_`` (memory-intensive).
    include_grey : bool
        If True, include unassigned (grey) features as a pseudo-module.
    verbose : int
        0 = suppress PyWGCNA stdout, ≥1 = pass through.
    log_file : str or None
        If set, redirect PyWGCNA stdout to this file.
    n_module_components : int
        Number of principal components (eigengenes) to extract per module (default: 1).
    n_jobs : int or None
        Number of parallel jobs for per-module SVD computation during
        ``fit`` and ``transform``.  ``None`` means 1 (sequential).  -1
        means use all available cores.  Requires ``joblib``.
    missing_strategy : {"raise", "zero", "floor", "mean", "median", "pairwise"}, default="raise"
        How to handle missing values (NaNs) in the feature matrix:
        - "raise": Raise ValueError on NaN input (strict default).
        - "zero": Impute NaNs with 0.0 (ideal for delta / change matrices).
        - "floor": Impute NaNs with the training feature-wise minimum.
        - "mean": Impute NaNs with the training feature-wise mean.
        - "median": Impute NaNs with the training feature-wise median.
        - "pairwise": Compute adjacency via pairwise-complete correlation,
          falling back to training-mean imputation for SVD projection. A pair
          with fewer than 3 shared samples has no edge (adjacency 0).
        Features that are constant in the training data do not enter the
        network; they are unassigned (``"grey"``).
    orient_eigengenes : {"mean_correlation", "hub_feature", "sum_loadings", False} or bool,
        default="mean_correlation"
        Sign alignment mode for module eigengenes:
        - "mean_correlation" (or True): Ensure positive correlation with module mean expression.
        - "hub_feature": Ensure positive loading for dominant feature in each component.
        - "sum_loadings": Ensure positive sum of loadings.
        - False: Retain raw SVD sign.
    """

    _reducer_prefix: str = "wgcna"
    me_diss_threshold: float  # WGCNA always merges; None (no merge) is for the other reducers
    _fitted_attributes = (
        *BaseModuleReducer._fitted_attributes,
        "soft_power_",
        "soft_power_table_",
        "soft_power_criteria_met_",
        "dendrogram_",
        "tom_",
        "module_colors_",
    )

    def __init__(
        self,
        network_type: str = "signed hybrid",
        tom_type: str = "signed",
        correlation_method: str = "pearson",
        soft_power: int | str = "auto",
        r_squared_cut: float = 0.9,
        mean_cut: float = 100,
        power_min: int = 1,
        power_max: int = 30,
        soft_power_fallback: str = "faq",
        min_module_size: int = 50,
        me_diss_threshold: float = 0.2,
        merge_policy: str = "auto",
        deep_split: int = 2,
        pam_respect_dendro: bool = True,
        store_tom: bool = False,
        include_grey: bool = False,
        verbose: int = 0,
        log_file: str | None = None,
        n_jobs: int | None = None,
        n_module_components: int = 1,
        missing_strategy: str = "raise",
        orient_eigengenes: str | bool = "mean_correlation",
        tree_cut: str = "r",
    ) -> None:
        self.network_type = network_type
        self.tom_type = tom_type
        self.correlation_method = correlation_method
        self.soft_power = soft_power
        self.r_squared_cut = r_squared_cut
        self.mean_cut = mean_cut
        self.power_min = power_min
        self.power_max = power_max
        self.soft_power_fallback = soft_power_fallback
        self.min_module_size = min_module_size
        self.me_diss_threshold = me_diss_threshold
        self.merge_policy = merge_policy
        self.deep_split = deep_split
        self.pam_respect_dendro = pam_respect_dendro
        self.store_tom = store_tom
        self.include_grey = include_grey
        self.verbose = verbose
        self.log_file = log_file
        self.n_jobs = n_jobs
        self.n_module_components = n_module_components
        self.missing_strategy = missing_strategy
        self.orient_eigengenes = orient_eigengenes
        self.tree_cut = tree_cut

    # ------------------------------------------------------------------
    # sklearn interface
    # ------------------------------------------------------------------

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled reducer; give ``module_labels_`` to an older one."""
        if "module_colors_" in state and "module_labels_" not in state:
            state["module_labels_"] = list(state["module_colors_"])
        super().__setstate__(state)

    def _validate_params(self) -> None:
        """Validate constructor parameters at fit time."""
        if self.soft_power != "auto" and (
            not _is_integer(self.soft_power) or int(self.soft_power) < 1
        ):
            raise ValueError(
                f"soft_power must be a positive integer or 'auto', got {self.soft_power!r}."
            )
        if not 0 < self.r_squared_cut <= 1:
            raise ValueError(f"r_squared_cut must be in (0, 1], got {self.r_squared_cut}.")
        if self.mean_cut <= 0:
            raise ValueError(f"mean_cut must be positive, got {self.mean_cut}.")
        if not _is_integer(self.min_module_size) or self.min_module_size < 1:
            raise ValueError(
                f"min_module_size must be a positive integer, got {self.min_module_size}."
            )
        if not 0 <= self.me_diss_threshold <= 1:
            raise ValueError(f"me_diss_threshold must be in [0, 1], got {self.me_diss_threshold}.")
        if not _is_integer(self.n_module_components) or self.n_module_components < 1:
            raise ValueError(
                f"n_module_components must be a positive integer, got {self.n_module_components}."
            )
        if self.n_jobs is not None and (not _is_integer(self.n_jobs) or self.n_jobs == 0):
            raise ValueError(f"n_jobs must be a non-zero integer or None, got {self.n_jobs!r}.")
        if self.deep_split not in {0, 1, 2, 3, 4}:
            raise ValueError(f"deep_split must be 0, 1, 2, 3, or 4, got {self.deep_split}.")
        if not _is_integer(self.verbose) or self.verbose < 0:
            raise ValueError(f"verbose must be a non-negative integer, got {self.verbose}.")
        valid_network_types = {"signed hybrid", "signed", "unsigned"}
        if self.network_type not in valid_network_types:
            raise ValueError(
                f"network_type must be one of {valid_network_types}, got {self.network_type!r}."
            )
        valid_tom_types = {"signed", "unsigned"}
        if self.tom_type not in valid_tom_types:
            raise ValueError(f"tom_type must be one of {valid_tom_types}, got {self.tom_type!r}.")
        valid_correlation_methods = {"pearson", "spearman"}
        if self.correlation_method not in valid_correlation_methods:
            raise ValueError(
                f"correlation_method must be one of {valid_correlation_methods}, "
                f"got {self.correlation_method!r}."
            )
        if not _is_integer(self.power_min) or self.power_min < 1:
            raise ValueError(f"power_min must be a positive integer, got {self.power_min}.")
        if not _is_integer(self.power_max) or self.power_max < self.power_min:
            raise ValueError(
                f"power_max must be an integer >= power_min ({self.power_min}), "
                f"got {self.power_max}."
            )
        valid_missing_strategies = {"raise", "zero", "floor", "mean", "median", "pairwise"}
        if self.missing_strategy not in valid_missing_strategies:
            raise ValueError(
                f"missing_strategy must be one of {valid_missing_strategies}, "
                f"got {self.missing_strategy!r}."
            )
        if self.soft_power_fallback not in {"faq", "best_r2", "raise"}:
            raise ValueError(
                "soft_power_fallback must be 'faq', 'best_r2' or 'raise', "
                f"got {self.soft_power_fallback!r}."
            )
        if self.merge_policy not in {"auto", "signed", "absolute"}:
            raise ValueError(
                f"merge_policy must be 'auto', 'signed' or 'absolute', got {self.merge_policy!r}."
            )
        valid_orient_modes = {"mean_correlation", "hub_feature", "sum_loadings", True, False}
        if self.orient_eigengenes not in valid_orient_modes:
            raise ValueError(
                f"orient_eigengenes must be one of {valid_orient_modes}, "
                f"got {self.orient_eigengenes!r}."
            )
        if self.tree_cut not in {"r", "pywgcna"}:
            raise ValueError(f"tree_cut must be 'r' or 'pywgcna', got {self.tree_cut!r}.")

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> WGCNAReducer:
        """Build the WGCNA network and compute module eigengene loadings.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored
        """
        self._validate_params()
        self._clear_fitted_attributes()

        WGCNA = _import_pywgcna()

        # Check and impute the input, and leave out constant features. check_mat
        # has no missing values; the eigengene loadings use it, as transform does.
        X_imputed, check_mat = self._prepare_fit_data(X)
        feature_names = self.feature_names_in_
        n_features = check_mat.shape[1]
        n_net = self.network_features_.size
        net_names = feature_names[self.network_features_]

        if self.correlation_method == "spearman":
            X_net = pd.DataFrame(X_imputed).rank(axis=0).to_numpy()
        else:
            X_net = X_imputed
        X_topo = X_net[:, self.network_features_]

        with self._capture_output(), _pywgcna_settings():
            if self.missing_strategy == "pairwise":
                df_net = pd.DataFrame(X_topo, columns=net_names)
                corr = df_net.corr(method="pearson", min_periods=3).to_numpy()
                undefined = ~np.isfinite(corr)
                np.fill_diagonal(undefined, False)
                corr_mat = np.nan_to_num(corr, nan=0.0)
                corr_mat = 0.5 * (corr_mat + corr_mat.T)
                np.fill_diagonal(corr_mat, 1.0)

                if self.network_type == "unsigned":
                    sim_mat = np.abs(corr_mat)
                elif self.network_type == "signed":
                    sim_mat = 0.5 * (1.0 + corr_mat)
                else:  # "signed hybrid"
                    sim_mat = np.maximum(0.0, corr_mat)
                sim_mat = 0.5 * (sim_mat + sim_mat.T)
                # A pair without a defined correlation has no edge. (Zero
                # correlation would give a signed adjacency of 0.5**power.)
                sim_mat[undefined | undefined.T] = 0.0
                np.fill_diagonal(sim_mat, 1.0)
                n_undefined = int(np.triu(undefined | undefined.T, k=1).sum())
                if n_undefined > 0:
                    warnings.warn(
                        f"{n_undefined} feature pair(s) have fewer than 3 shared samples; "
                        "they get no edge in the network.",
                        stacklevel=2,
                    )
                sim_df = pd.DataFrame(sim_mat, columns=net_names, index=net_names)
                power_input, data_is_expr = sim_df, False
            else:
                power_input, data_is_expr = pd.DataFrame(X_topo, columns=net_names), True

            # --- 1. Soft power selection ---
            if self.soft_power == "auto":
                power_est, power_table = WGCNA.pickSoftThreshold(
                    power_input,
                    dataIsExpr=data_is_expr,
                    RsquaredCut=self.r_squared_cut,
                    MeanCut=self.mean_cut,
                    powerVector=list(range(self.power_min, self.power_max + 1)),
                    networkType=self.network_type,
                )
                self.soft_power_table_ = power_table
                power, criteria_met = self._select_soft_power(
                    power_table, power_est, X_topo.shape[0]
                )
                self.soft_power_ = power
                self.soft_power_criteria_met_: bool | None = criteria_met
                logger.info("Auto-selected soft power: %d", self.soft_power_)
            else:
                self.soft_power_ = int(self.soft_power)
                self.soft_power_table_ = None
                self.soft_power_criteria_met_ = None

            # --- 2. Adjacency matrix ---
            if self.missing_strategy == "pairwise":
                adj: Any = (sim_mat**self.soft_power_).astype(float)
                np.fill_diagonal(adj, 1.0)
            else:
                adj = WGCNA.adjacency(
                    power_input,
                    adjacencyType=self.network_type,
                    power=self.soft_power_,
                )

            # --- 3. TOM ---
            tom = WGCNA.TOMsimilarity(adj, TOMType=self.tom_type)
            tom_arr = tom.values if isinstance(tom, pd.DataFrame) else np.asarray(tom)
            del adj

            if self.store_tom:
                self.tom_ = tom_arr

            # --- 4. Hierarchical clustering on 1 - TOM ---
            dist = 1.0 - tom_arr
            np.fill_diagonal(dist, 0.0)
            dist_condensed = dist[np.triu_indices(n_net, k=1)]
            dendro = linkage(dist_condensed, method="average")
            del dist_condensed

            self.dendrogram_ = dendro

            # --- 5. Dynamic tree cut ---
            if self.tree_cut == "r":  # the R cutreeHybrid labels
                numeric_labels = cutree_hybrid(
                    dendro,
                    dist,
                    min_cluster_size=int(self.min_module_size),
                    deep_split=int(self.deep_split),
                    pam_respects_dendro=bool(self.pam_respect_dendro),
                )
            else:  # "pywgcna": the PyWGCNA 2.2.1 tree cut of earlier versions
                # PyWGCNA reads maxCoreScatter with a 1-based index (deepSplit 0
                # acts as 1, and 4 raises IndexError), so pass the R values.
                dist_df = pd.DataFrame(dist, columns=net_names, index=net_names)
                cut_result = WGCNA.cutreeHybrid(
                    dendro,
                    dist_df,
                    minClusterSize=int(self.min_module_size),
                    deepSplit=int(self.deep_split),
                    maxCoreScatter=_MAX_CORE_SCATTER[int(self.deep_split)],
                    minGap=(1.0 - _MAX_CORE_SCATTER[int(self.deep_split)]) * 0.75,
                    pamRespectsDendro=self.pam_respect_dendro,
                    respectSmallClusters=False,
                )
                del dist_df
                if isinstance(cut_result, pd.DataFrame):
                    numeric_labels = cut_result.iloc[:, 0].values
                else:
                    numeric_labels = np.asarray(cut_result)
            del dist

            # --- 6. Map numeric labels → colors ---
            if self.tree_cut == "r":  # R WGCNA labels2colors: turquoise, blue, brown, ...
                net_colors = _r_colors.labels2colors(numeric_labels)
            else:  # "pywgcna": the PyWGCNA 2.2.1 colours of earlier versions
                label_df = pd.DataFrame({"Value": numeric_labels})
                colors = WGCNA.labels2colors(label_df)
                net_colors = colors.tolist() if isinstance(colors, np.ndarray) else list(colors)

        # Label 0 (and every constant feature) is the unassigned "grey" module.
        # PyWGCNA 2.2.1 colours label 0 "black", so set it here.
        color_list = ["grey"] * n_features
        for pos, label, color in zip(
            self.network_features_, numeric_labels, net_colors, strict=True
        ):
            color_list[pos] = "grey" if label == 0 else str(color)
        grey_color: str | None = "grey" if "grey" in color_list else None

        # --- 7. Merge close modules ---
        merged_colors = self._merge_close_modules(X_net, color_list, protect=grey_color)

        # --- 8. Module assignments and eigengene loadings via SVD ---
        self._store_modules(merged_colors, check_mat)
        self.module_colors_ = merged_colors
        if self.n_components_ == 0:
            warnings.warn(
                "WGCNA found no modules (every feature was assigned to the grey "
                "unassigned group); transform will return a (n_samples, 0) matrix. "
                "Lower min_module_size or set include_grey=True.",
                stacklevel=2,
            )
        return self

    # ------------------------------------------------------------------
    # WGCNA-specific public methods (all prefixed wgcna_)
    # ------------------------------------------------------------------

    def wgcna_get_module_assignments(self) -> dict[str, list[str]]:
        """Return mapping of module colour → list of input feature names.

        Alias of :meth:`get_module_assignments`, with the same result.

        Returns
        -------
        assignments : dict[str, list[str]]
        """
        return self.get_module_assignments()

    def wgcna_get_module_sizes(self) -> dict[str, int]:
        """Return number of features in each module.

        Alias of :meth:`get_module_sizes`, with the same result.

        Returns
        -------
        sizes : dict[str, int]
        """
        return self.get_module_sizes()

    def wgcna_get_soft_power_table(self) -> pd.DataFrame | None:
        """Return the soft-power analysis table (only when ``soft_power="auto"``).

        Returns
        -------
        table : DataFrame or None
        """
        check_is_fitted(self, "soft_power_")
        return self.soft_power_table_

    def wgcna_get_feature_importances(self, *, normalize: bool = True) -> dict[str, pd.DataFrame]:
        """Return per-module feature importances based on SVD loadings.

        Alias of :meth:`get_feature_importances`, with the same result.

        Parameters
        ----------
        normalize : bool
            If True (default), loadings are rescaled so that each module's
            importances sum to 1.

        Returns
        -------
        importances : dict[str, DataFrame]
            Mapping of module colour → DataFrame with columns
            ``["feature", "loading", "importance"]``, sorted by
            ``importance`` descending.
        """
        return self.get_feature_importances(normalize=normalize)

    def wgcna_plot_soft_power(
        self, figsize: tuple[int, int] = (10, 5)
    ) -> matplotlib.figure.Figure:
        """Diagnostic plot for scale-free topology fit."""
        import matplotlib.pyplot as plt

        check_is_fitted(self, "soft_power_")
        table = self.soft_power_table_
        if table is None:
            raise RuntimeError(
                "Soft power table not available — fit with soft_power='auto' first."
            )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        power = table["Power"]
        ax1.scatter(power, table["SFT.R.sq"], c="steelblue", s=30)
        ax1.axhline(self.r_squared_cut, color="red", ls="--", lw=0.8)
        ax1.axvline(self.soft_power_, color="green", ls=":", lw=0.8)
        ax1.set_xlabel("Soft Threshold (power)")
        ax1.set_ylabel("Scale-Free Topology Model Fit (R²)")
        ax1.set_title("Scale independence")

        ax2.scatter(power, table["mean(k)"], c="steelblue", s=30)
        ax2.axvline(self.soft_power_, color="green", ls=":", lw=0.8)
        ax2.set_xlabel("Soft Threshold (power)")
        ax2.set_ylabel("Mean Connectivity")
        ax2.set_title("Mean connectivity")

        fig.tight_layout()
        return fig

    def wgcna_plot_dendrogram(
        self,
        figsize: tuple[int, int] = (12, 4),
        colors: Mapping[Any, Any] | str | None = None,
    ) -> matplotlib.figure.Figure:
        """Plot the feature dendrogram with module colour bar.

        Parameters
        ----------
        figsize : tuple, default=(12, 4)
            The figure size in inches.
        colors : mapping or "r", optional
            ``{module: colour}``, or ``"r"`` for the R WGCNA colours with their
            R RGB values (R "green" and "grey", for example, differ from the
            matplotlib colours of these names). By default, the modules get the
            colours of :func:`~eigenradiomics.plot_clustered_heatmap`:
            :func:`~eigenradiomics.module_palette` colours in R order, and the
            unassigned "grey" features a light grey. A branch whose features
            all belong to one module takes a darker line version of its colour.
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgba
        from scipy.cluster.hierarchy import dendrogram as scipy_dendro

        from eigenradiomics.plotting import MIXED_BRANCH, _link_colors, _module_color_map

        check_is_fitted(self, "dendrogram_")

        fig, (ax_dendro, ax_colors) = plt.subplots(
            2, 1, figsize=figsize, gridspec_kw={"height_ratios": [4, 0.4]}
        )

        labels = [self.module_colors_[i] for i in self.network_features_]  # one per leaf
        color_map = _module_color_map(self.module_colors_, colors, "grey")
        links = _link_colors(self.dendrogram_, labels, color_map, "grey")  # as in the heatmap
        d = scipy_dendro(
            self.dendrogram_,
            ax=ax_dendro,
            no_labels=True,
            link_color_func=lambda k: links.get(k, MIXED_BRANCH),
        )
        ax_dendro.set_title("Feature Dendrogram")
        ax_dendro.set_ylabel("Height")

        colors_rgba = [to_rgba(color_map[labels[leaf]]) for leaf in d["leaves"]]

        ax_colors.imshow(
            [colors_rgba],
            aspect="auto",
            interpolation="nearest",
        )
        ax_colors.set_yticks([])
        ax_colors.set_xticks([])
        ax_colors.set_ylabel("Module")

        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # reduction-artifact hooks (override BaseReducer defaults)
    # ------------------------------------------------------------------

    def _artifact_similarity(self) -> pd.DataFrame | None:
        """Topological Overlap Matrix (only available when ``store_tom=True``)."""
        if not hasattr(self, "tom_"):
            return None
        names = self.feature_names_in_[self.network_features_]
        return pd.DataFrame(self.tom_, index=names, columns=names)

    def _artifact_linkage(self) -> NDArray | None:
        """Average-linkage hierarchical clustering on ``1 - TOM``."""
        linkage_matrix: NDArray = self.dendrogram_
        return linkage_matrix

    def _artifact_feature_order(self) -> NDArray | None:
        """Feature names in dendrogram-leaf order."""
        # Network features in leaf order. Constant features are not in the
        # network, so they are not in the dendrogram or the TOM either.
        order = self.network_features_[leaves_list(self.dendrogram_)]
        ordered: NDArray = np.asarray(self.feature_names_in_)[order]
        return ordered

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _select_soft_power(
        self, table: pd.DataFrame, legacy_power: Any, n_samples: int
    ) -> tuple[int, bool]:
        """Return the selected soft power and whether it meets all criteria.

        The lowest candidate power passes when its scale-free R² is above
        ``r_squared_cut``, its mean connectivity is at most ``mean_cut``, and its
        fitted slope is negative. PyWGCNA 2.2.1 does not check the slope and
        silently returns its best-R² power (``legacy_power``) when no power
        passes. ``soft_power_fallback`` chooses the power in that case.
        """
        powers = table["Power"].to_numpy()
        passed = (
            (table["SFT.R.sq"].to_numpy(dtype=float) > self.r_squared_cut)
            & (table["mean(k)"].to_numpy(dtype=float) <= self.mean_cut)
            & (table["slope"].to_numpy(dtype=float) < 0)
        )
        if passed.any():
            return int(powers[passed].min()), True
        if self.soft_power_fallback == "raise":
            raise ValueError(
                "Automatic soft-power selection failed: no power in "
                f"[{self.power_min}, {self.power_max}] has a scale-free R² above "
                f"{self.r_squared_cut}, a mean connectivity of at most {self.mean_cut} and a "
                "negative slope. Set soft_power to an integer, change the cut-offs, or set "
                "soft_power_fallback to 'faq' or 'best_r2'."
            )
        if self.soft_power_fallback == "best_r2":
            power = int(legacy_power)
            choice = f"the best-R² power {power}"
        else:
            power = _faq_soft_power(n_samples, self.network_type)
            choice = f"the WGCNA FAQ power {power} for {n_samples} samples"
        warnings.warn(
            f"No soft power meets the scale-free criteria; using {choice} "
            f"(soft_power_fallback={self.soft_power_fallback!r}).",
            stacklevel=3,
        )
        return power, False

    def _signed_merge(self) -> bool:
        """Apply ``merge_policy``: "auto" is signed unless the network is unsigned."""
        return self.merge_policy == "signed" or (
            self.merge_policy == "auto" and self.network_type != "unsigned"
        )

    @contextlib.contextmanager
    def _capture_output(self) -> Iterator[None]:
        """Context manager to capture or suppress PyWGCNA stdout."""
        import multiprocessing

        if self.verbose >= 1 and self.log_file is None:
            yield
            return

        if multiprocessing.current_process().name != "MainProcess":
            yield
            return

        target = self.log_file if self.log_file is not None else os.devnull

        old_stdout_fd = None
        with _capture_lock:
            try:
                old_stdout_fd = os.dup(1)
                with open(target, "a", encoding="utf-8") as stream:
                    os.dup2(stream.fileno(), 1)
                    with contextlib.redirect_stdout(stream):
                        yield
                    stream.flush()
            finally:
                if old_stdout_fd is not None:
                    os.dup2(old_stdout_fd, 1)
                    os.close(old_stdout_fd)
