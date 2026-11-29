"""AffinityModuleReducer: feature modules from affinity propagation (AP)."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import AffinityPropagation
from sklearn.exceptions import ConvergenceWarning

from eigenradiomics.reducers._module_utils import _silhouette_search
from eigenradiomics.reducers._modules import _is_integer, _is_real, _SimilarityModuleReducer

_QUANTILES: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(11))  # 0.00 to 0.50


class AffinityModuleReducer(_SimilarityModuleReducer):
    """Feature modules from affinity propagation of a correlation similarity.

    Affinity propagation (Frey and Dueck 2007) passes messages between the
    features until some of them become exemplars, and each feature joins the
    module of its exemplar. The preference (the similarity of a feature to
    itself) sets how many modules form: a higher preference gives more modules.
    With ``preference="auto"``, the reducer tries the quantiles
    ``preference_quantiles`` of the off-diagonal similarities and keeps the
    value with the highest mean silhouette (the guideline of Wiwie et al. 2015).
    Each module is scored by its eigengene (or its representative feature), and
    ``transform`` scores new patients with the stored centres, scales and loadings.

    Parameters
    ----------
    preference : float, "median" or "auto", default="auto"
        The preference, a value on the scale of the similarity S; "median" takes
        the median of the off-diagonal similarities; "auto" searches
        ``preference_quantiles``.
    preference_quantiles : sequence of float, default=(0.0, 0.05, ..., 0.5)
        The quantiles of the off-diagonal similarities for "auto".
    damping : float, default=0.9
        From 0.5 to below 1. A higher damping helps convergence.
    max_iter : int, default=1000
        The largest number of message rounds.
    convergence_iter : int, default=50
        The number of rounds without a change of the exemplars that stops the fit.
    random_state : int, optional
        Passed to scikit-learn (it breaks ties with a small noise).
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
    exemplars_ : dict of str to str
        The AP exemplar of each module (the "center" column of ``module_summary_``).
    preference_ : float
        The preference of the fit.
    n_iter_ : int
        The number of message rounds of the fit.
    selection_table_ : DataFrame or None
        For ``preference="auto"``: one row for each quantile, with the
        preference, the number of groups, the mean silhouette, the rounds, the
        convergence and the chosen value. None for a fixed preference.
    linkage_, similarity_, correlation_, representatives_, module_summary_
        As in ``MedoidModuleReducer``: AP has no tree, so ``linkage_`` keeps
        each module together for the heatmap and ``plot_dendrogram``.

    Notes
    -----
    The scikit-learn default preference is the median of all similarities,
    also of the diagonal ones; this reducer uses the off-diagonal ones. A fit
    fails when scikit-learn warns that it did not converge, or when it gives no
    exemplar. With "auto", the search skips a failed value and records it; when
    all values fail, or with a fixed preference that fails, ``fit`` raises an
    error that names ``damping`` and ``max_iter``. With default settings, AP
    tends to give many small modules (Wiwie et al. 2015 found a median F1 of
    about 0.55), so check the modules with ``compute_module_stability``.
    """

    _reducer_prefix: str = "ap"
    _fitted_attributes = (
        *_SimilarityModuleReducer._fitted_attributes,
        "exemplars_",
        "preference_",
        "n_iter_",
        "selection_table_",
    )

    def __init__(
        self,
        preference: float | str = "auto",
        preference_quantiles: Sequence[float] = _QUANTILES,
        damping: float = 0.9,
        max_iter: int = 1000,
        convergence_iter: int = 50,
        random_state: int | None = None,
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
        self.preference = preference
        self.preference_quantiles = preference_quantiles
        self.damping = damping
        self.max_iter = max_iter
        self.convergence_iter = convergence_iter
        self.random_state = random_state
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
        preference = self.preference
        if preference not in ("auto", "median") and not (
            _is_real(preference) and np.isfinite(preference)
        ):
            raise ValueError(
                f"preference must be a number, 'median' or 'auto', got {preference!r}."
            )
        quantiles: Any = self.preference_quantiles
        if (
            isinstance(quantiles, str)
            or not isinstance(quantiles, Sequence)
            or len(quantiles) == 0
            or not all(_is_real(q) and 0 <= q <= 1 for q in quantiles)
        ):
            raise ValueError(f"preference_quantiles must be numbers in [0, 1], got {quantiles!r}.")
        if not _is_real(self.damping) or not 0.5 <= self.damping < 1:
            raise ValueError(
                f"damping must be a number from 0.5 to below 1, got {self.damping!r}."
            )
        for name in ("max_iter", "convergence_iter"):
            value = getattr(self, name)
            if not _is_integer(value) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if self.random_state is not None and not _is_integer(self.random_state):
            raise ValueError(
                f"random_state must be None or an integer, got {self.random_state!r}."
            )

    def _fit_ap(
        self, S: NDArray[np.float64], preference: float
    ) -> tuple[NDArray[np.intp], dict[str, Any], AffinityPropagation]:
        """Run AP for one preference; a failed fit gives one group, so the search skips it."""
        model = AffinityPropagation(
            affinity="precomputed",
            preference=preference,
            damping=float(self.damping),
            max_iter=int(self.max_iter),
            convergence_iter=int(self.convergence_iter),
            random_state=self.random_state,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(S)
        for warning in caught:  # pass on all but the convergence warning
            if not issubclass(warning.category, ConvergenceWarning):
                warnings.warn(warning.message, warning.category, stacklevel=4)
        failed = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        converged = not failed and len(model.cluster_centers_indices_) > 0
        labels = model.labels_ if converged else np.zeros(len(S), dtype=np.intp)
        row = {"n_iter": int(model.n_iter_), "converged": converged}
        return np.asarray(labels, dtype=np.intp), row, model

    def _failure(self, detail: str) -> ValueError:
        return ValueError(
            f"Affinity propagation {detail}. Raise damping (now {self.damping}) or max_iter "
            f"(now {self.max_iter}), or set another preference."
        )

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> AffinityModuleReducer:
        """Cluster the features by affinity propagation and compute the module loadings.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored
        """
        self._validate_params()
        self._clear_fitted_attributes()
        X_imputed, X_filled = self._prepare_fit_data(X)
        S, D = self._network_similarity(X_imputed)
        off_diagonal = S[np.triu_indices(len(S), k=1)]
        if self.preference == "auto":
            candidates = [float(np.quantile(off_diagonal, q)) for q in self.preference_quantiles]
            fits = {p: self._fit_ap(S, p) for p in dict.fromkeys(candidates)}
            try:
                best, _, table = _silhouette_search(
                    D, candidates, fits.__getitem__, name="preference", n_jobs=self.n_jobs
                )
            except ValueError as error:  # no preference gave 2 to n - 1 groups
                table = pd.DataFrame(
                    [
                        {"preference": p, "n_groups": len(np.unique(fits[p][0])), **fits[p][1]}
                        for p in candidates
                    ]
                )
                usable = table.index[table["converged"]]
                if usable.empty:
                    raise self._failure("did not converge for any preference") from error
                best = int(min(usable, key=lambda k: (table.at[k, "n_groups"], k)))
                table["silhouette"], table["chosen"] = np.nan, table.index == best
                warnings.warn(
                    "No preference gave between 2 and n - 1 modules, so the silhouette could "
                    "not choose; the reducer kept the converged preference with the fewest "
                    "modules.",
                    UserWarning,
                    stacklevel=2,
                )
            labels, row, model = fits[candidates[best]]
            self.selection_table_: pd.DataFrame | None = table
        else:
            chosen = (
                float(np.median(off_diagonal))
                if self.preference == "median"
                else float(self.preference)
            )
            candidates, best = [chosen], 0
            labels, row, model = self._fit_ap(S, chosen)
            if not row["converged"]:
                raise self._failure(f"did not converge with the preference {chosen:.4g}")
            self.selection_table_ = None
        self.preference_ = candidates[best]
        self.n_iter_ = int(row["n_iter"])
        centers = {
            group: int(position) for group, position in enumerate(model.cluster_centers_indices_)
        }
        self.exemplars_ = self._finish_fit(labels, X_imputed, X_filled, S, D, centers)
        return self
