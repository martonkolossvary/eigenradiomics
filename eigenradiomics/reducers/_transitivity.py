"""TransitivityModuleReducer: feature modules from transitivity clustering (TC)."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.exceptions import ConvergenceWarning

from eigenradiomics.reducers._module_utils import _silhouette_search
from eigenradiomics.reducers._modules import _is_integer, _is_real, _SimilarityModuleReducer

_THRESHOLD_GRID = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
_TIME_LIMIT = 10.0  # the seconds that the exact solver gets for one component
# The three transitivity constraints of a triple i < j < k, on (x_ij, x_jk, x_ik).
_TRIANGLE = np.array([[1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]])


class _Solution(NamedTuple):
    """The TC partition of the network features at one threshold."""

    labels: NDArray[np.intp]  # the group of each network feature
    cost: float  # the editing cost, summed over the components
    components: pd.DataFrame  # one row for each component of the graph with c_ij > 0
    failed: int  # the components without a proven optimum from the exact solver
    stopped: int  # the components where the local search reached max_passes


def _editing_cost(C: NDArray[np.float64], labels: NDArray[np.intp]) -> float:
    """Return the editing cost of a partition of the objects of the cost matrix C.

    The cost is the sum of c_ij over the split pairs with c_ij > 0, plus the sum
    of -c_ij over the joined pairs with c_ij < 0.
    """
    joined = labels[:, None] == labels[None, :]
    cost = np.where(joined, np.maximum(-C, 0.0), np.maximum(C, 0.0))
    return float(np.triu(cost, 1).sum())


def _by_first_member(labels: NDArray[np.intp]) -> NDArray[np.intp]:
    """Number the groups 0, 1, ... in the order of their first member."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(first.size, dtype=np.intp)
    rank[np.argsort(first)] = np.arange(first.size)
    renumbered: NDArray[np.intp] = rank[inverse.ravel()]
    return renumbered


def _exact_partition(
    C: NDArray[np.float64], time_limit: float = _TIME_LIMIT
) -> NDArray[np.intp] | None:
    """Solve weighted cluster editing exactly with an integer program.

    The program (Grötschel and Wakabayashi 1989) has one 0/1 variable x_ij for
    each pair i < j (1: joined) and three transitivity constraints for each
    triple i < j < k: x_ij + x_jk - x_ik <= 1, x_ij - x_jk + x_ik <= 1 and
    -x_ij + x_jk + x_ik <= 1. It maximizes the sum of c_ij x_ij, which gives the
    lowest editing cost. HiGHS (``scipy.optimize.milp``) solves it with a
    relative gap of 0.

    Parameters
    ----------
    C : ndarray of shape (n, n)
        The symmetric costs c_ij, for n >= 2 objects. The diagonal is ignored.
    time_limit : float
        The seconds that HiGHS gets.

    Returns
    -------
    labels : ndarray of int, or None
        The group of each object, numbered by the first member. None when HiGHS
        stops without a proven optimum, for example at the time limit.
    """
    n = len(C)
    rows, cols = np.triu_indices(n, 1)
    constraints = []
    if n >= 3:
        pair = np.zeros((n, n), dtype=np.intp)
        pair[rows, cols] = np.arange(rows.size)
        i, j, k = np.array(list(combinations(range(n), 3)), dtype=np.intp).T
        triples = np.column_stack([pair[i, j], pair[j, k], pair[i, k]])
        count = len(triples)
        A = csr_matrix(
            (
                np.tile(_TRIANGLE.ravel(), count),
                (np.repeat(np.arange(3 * count), 3), np.repeat(triples, 3, axis=0).ravel()),
            ),
            shape=(3 * count, rows.size),
        )
        constraints.append(LinearConstraint(A, -np.inf, 1.0))
    result = milp(
        -C[rows, cols],
        integrality=np.ones(rows.size),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    if result.status != 0:
        return None
    joined = result.x > 0.5
    graph = csr_matrix((np.ones(joined.sum()), (rows[joined], cols[joined])), shape=(n, n))
    labels: NDArray[np.intp] = connected_components(graph, directed=False)[1].astype(np.intp)
    return labels


def _average_linkage_start(C: NDArray[np.float64]) -> NDArray[np.intp]:
    """Return the average-linkage groups whose joins all have a mean c_ij of at least 0.

    The tree uses the distance max(C) - C. It differs from D = 1 - S by a
    constant, so the cut at max(C) is the cut of the tree of D at 1 - T.
    """
    shift = float(C.max())
    tree = linkage(squareform(shift - C, checks=False), "average")
    labels: NDArray[np.intp] = fcluster(tree, shift, criterion="distance").astype(np.intp)
    return labels


def _improve(
    C: NDArray[np.float64], labels: NDArray[np.intp], max_passes: int, tol: float
) -> tuple[NDArray[np.intp], bool]:
    """Lower the editing cost of a partition by moves of single objects and joins of groups.

    Each pass visits the objects in input order. It moves each object to the
    group (or a new group) that lowers the cost most, by more than ``tol``. Then
    it joins the two groups whose join lowers the cost most, while a join lowers
    it by more than ``tol``. The sum of c_ij over the members j of each group g
    (``M[i, g]``) gives the change of a move, so a move costs O(n). At the start of
    each pass, the groups are numbered by their first member. For equal gains,
    the group with the lowest number wins, but a new group wins over a group
    whose sum is 0.

    Returns the groups (numbered by the first member) and True when the passes
    stopped because a pass changed nothing (False at ``max_passes``).
    """
    n = len(C)
    for _ in range(max_passes):
        labels = _by_first_member(labels)
        size = np.bincount(labels, minlength=n)
        M = np.asarray(C @ csr_matrix((np.ones(n), (np.arange(n), labels)), shape=(n, n)))
        changed = False
        for i in range(n):
            own = labels[i]
            values = np.where(size > 0, M[i], -np.inf)
            values[own] = -np.inf
            target = int(np.argmax(values))
            value = float(values[target])
            if size[own] > 1 and value <= 0.0:  # a new group has the value 0
                target, value = int(np.argmin(size)), 0.0
            if value > M[i, own] + tol:
                M[:, own] -= C[:, i]
                M[:, target] += C[:, i]
                size[own] -= 1
                size[target] += 1
                labels[i] = target
                changed = True
        labels = _by_first_member(labels)
        k = int(labels.max()) + 1
        member = csr_matrix((np.ones(n), (np.arange(n), labels)), shape=(n, k))
        gain = np.asarray(member.T @ (C @ member))  # the sum of c_ij between two groups
        np.fill_diagonal(gain, -np.inf)
        while True:
            a, b = divmod(int(np.argmax(gain)), k)
            if gain[a, b] <= tol:
                break
            gain[a] += gain[b]
            gain[:, a] += gain[:, b]
            gain[b] = -np.inf
            gain[:, b] = -np.inf
            gain[a, a] = -np.inf
            labels[labels == b] = a
            changed = True
        if not changed:
            return _by_first_member(labels), True
    return _by_first_member(labels), False


def _local_search(C: NDArray[np.float64], max_passes: int = 100) -> tuple[NDArray[np.intp], bool]:
    """Solve weighted cluster editing approximately, by local search from two starts.

    The starts are the average-linkage groups (cut where the mean c_ij of a join
    falls below 0) and one group of all objects. :func:`_improve` runs from each
    start, and the result with the lower editing cost wins (the average-linkage
    start on a tie).

    Parameters
    ----------
    C : ndarray of shape (n, n)
        The symmetric costs c_ij, for n >= 2 objects, with a zero diagonal.
    max_passes : int
        The largest number of passes from each start.

    Returns
    -------
    labels : ndarray of int
        The group of each object, numbered by the first member.
    converged : bool
        False when a start reached ``max_passes``.
    """
    tol = 1e-10 * float(np.abs(C).max())
    starts = (_average_linkage_start(C), np.zeros(len(C), dtype=np.intp))
    runs = [_improve(C, start, max_passes, tol) for start in starts]
    costs = [_editing_cost(C, labels) for labels, _ in runs]
    best = 1 if costs[1] < costs[0] - tol else 0
    return runs[best][0], all(converged for _, converged in runs)


class TransitivityModuleReducer(_SimilarityModuleReducer):
    """Feature modules from transitivity clustering (TC) of a correlation similarity.

    .. warning::
       Experimental. Components of up to ``exact_max_size`` features are solved
       exactly, but larger ones use a local search. On 200 random problems of
       15 to 25 features, it reached the exact optimum on 98.5% of them, and its
       largest gap was 36% above the optimum (the plan asked for at most 5%). So
       the class is not in ``__all__``; import it from ``eigenradiomics.reducers``.

    TC (Wittkop et al. 2010) solves weighted cluster editing. For a threshold T,
    the cost of a pair of features is c_ij = s_ij - T, where S is the similarity
    (by default abs(Spearman r)). The editing cost of a partition is the sum of
    c_ij over the split pairs with c_ij > 0, plus the sum of -c_ij over the
    joined pairs with c_ij < 0. TC finds the partition with the lowest editing
    cost. With ``threshold="auto"``, the reducer solves each threshold in
    ``threshold_grid`` and keeps the one with the highest mean silhouette. Each
    module is scored by its eigengene (or its representative feature), and
    ``transform`` scores new patients with the stored centres, scales and
    loadings.

    Parameters
    ----------
    threshold : float or "auto", default="auto"
        T, a similarity level in [0, 1]. Two features with a similarity above T
        tend to share a module, and two features below T tend to be apart.
        "auto" selects T from ``threshold_grid`` by the silhouette. It raises a
        ValueError when no threshold gives from 2 to p - 1 groups of the p
        non-constant features (for example, when no similarity is above the grid).
    threshold_grid : sequence of float, default=(0.5, 0.55, ..., 0.95)
        The candidates for "auto", each in [0, 1]. The default goes from 0.50 to
        0.95 in steps of 0.05.
    exact_max_size : int, default=25
        The largest component that the exact solver solves. A larger component
        gets the local search. The integer program of a component with p
        features has p(p - 1)/2 variables and p(p - 1)(p - 2)/2 constraints.
    max_passes : int, default=100
        The largest number of local-search passes from each start.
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
        A smaller TC group is unassigned ("grey").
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
        Parallel jobs for the search over thresholds (threads), the module
        loadings and ``transform``.

    Attributes
    ----------
    threshold_ : float
        The threshold T of the modules.
    editing_cost_ : float
        The editing cost of the TC partition at ``threshold_``, before
        ``min_module_size`` and the merge.
    component_table_ : DataFrame
        One row for each connected component of the graph with s_ij > T, in the
        order of the first feature: the component number, its size, its number
        of TC groups, the solver ("none" for one feature, "exact" or "local"),
        its editing cost, and False in "converged" when the local search
        reached ``max_passes``.
    selection_table_ : DataFrame or None
        For ``threshold="auto"``: one row for each threshold, with the number of
        groups, the mean silhouette, the editing cost, "exact" (True when the
        exact solver solved all components), "converged" and the chosen
        threshold. None for a fixed threshold.
    linkage_ : ndarray of shape (n_network_features - 1, 4)
        TC has no tree, so the heatmap and ``plot_dendrogram`` use this one: a
        tree inside each module (average linkage), then a tree of the modules by
        their mean distance. Each module (and the grey features) is one branch.
    similarity_, correlation_, representatives_, module_summary_
        As in ``HierarchicalModuleReducer``. The "center" column of
        ``module_summary_`` is None.

    Notes
    -----
    An optimal partition never joins two connected components of the graph
    with c_ij > 0, so the reducer solves each component alone. A component of
    up to ``exact_max_size`` features gets an exact integer program: one 0/1
    variable for each pair and three transitivity constraints for each triple
    (Grötschel and Wakabayashi 1989), solved by HiGHS through
    ``scipy.optimize.milp``. When HiGHS finds no proven optimum in 10 seconds,
    the reducer warns and uses the local search for that component.

    A larger component gets a local search from two starts: the average-linkage
    groups of the component, cut at the height 1 - T, and the whole component
    as one module. Each pass moves single features to the module (or a new
    module) that lowers the cost most, and then joins two modules while a join
    lowers the cost. The passes stop when a pass changes nothing, or at
    ``max_passes``. The start with the lower cost wins. The local search can
    stop at a partition that is not optimal.

    This solver is not the FORCE heuristic of the Java program TransClust
    (Wittkop et al. 2010), so the results can differ from TransClust for large
    components. Ties: the local search visits the features in input order, and
    for equal gains the module whose first feature comes first wins. A pair
    with s_ij = T costs nothing in both cases. For a component larger than
    ``exact_max_size``, the result can depend on the column order. The
    silhouette uses all non-constant features, before ``min_module_size``. For
    equal silhouettes, the threshold with fewer groups wins, then the earlier
    threshold.
    """

    _reducer_prefix: str = "tc"
    _fitted_attributes = (
        *_SimilarityModuleReducer._fitted_attributes,
        "threshold_",
        "editing_cost_",
        "component_table_",
        "selection_table_",
    )

    def __init__(
        self,
        threshold: float | str = "auto",
        threshold_grid: Sequence[float] = _THRESHOLD_GRID,
        exact_max_size: int = 25,
        max_passes: int = 100,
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
        self.threshold = threshold
        self.threshold_grid = threshold_grid
        self.exact_max_size = exact_max_size
        self.max_passes = max_passes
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
        threshold = self.threshold
        if not (
            threshold == "auto"
            if isinstance(threshold, str)
            else _is_real(threshold) and 0 <= threshold <= 1
        ):
            raise ValueError(f"threshold must be 'auto' or a number in [0, 1], got {threshold!r}.")
        grid: Any = self.threshold_grid
        values = [] if isinstance(grid, str) or not isinstance(grid, Iterable) else list(grid)
        if not values or not all(_is_real(value) and 0 <= value <= 1 for value in values):
            raise ValueError(
                f"threshold_grid must be a non-empty list of numbers in [0, 1], got {grid!r}."
            )
        if not _is_integer(self.exact_max_size) or self.exact_max_size < 0:
            raise ValueError(
                f"exact_max_size must be a non-negative integer, got {self.exact_max_size!r}."
            )
        if not _is_integer(self.max_passes) or self.max_passes < 1:
            raise ValueError(f"max_passes must be a positive integer, got {self.max_passes!r}.")

    def _solve(
        self, S: NDArray[np.float64], threshold: float
    ) -> tuple[NDArray[np.intp], dict[str, Any], _Solution]:
        """Solve weighted cluster editing at one threshold.

        Returns the TC group of each network feature, the columns of the
        selection table, and the solution.
        """
        C = S - threshold
        np.fill_diagonal(C, 0.0)
        n_components, component = connected_components(csr_matrix(C > 0), directed=False)
        labels = np.empty(len(C), dtype=np.intp)
        rows: list[dict[str, Any]] = []
        failed = stopped = n_groups = 0
        for number in range(n_components):
            members = np.flatnonzero(component == number)
            block = C[np.ix_(members, members)]
            groups: NDArray[np.intp]
            if members.size == 1:
                groups, solver, converged = np.zeros(1, dtype=np.intp), "none", True
            else:
                small = members.size <= self.exact_max_size
                optimum = _exact_partition(block, _TIME_LIMIT) if small else None
                failed += small and optimum is None
                if optimum is None:
                    groups, converged = _local_search(block, int(self.max_passes))
                    solver = "local"
                    stopped += not converged
                else:
                    groups, solver, converged = optimum, "exact", True
            labels[members] = groups + n_groups
            n_groups += int(groups.max()) + 1
            rows.append(
                {
                    "component": number,
                    "size": members.size,
                    "n_groups": int(groups.max()) + 1,
                    "solver": solver,
                    "cost": _editing_cost(block, groups),
                    "converged": converged,
                }
            )
        components = pd.DataFrame(rows)
        cost = float(components["cost"].sum())
        exact = bool((components["solver"] != "local").all())
        row = {"editing_cost": cost, "exact": exact, "converged": stopped == 0}
        return labels, row, _Solution(labels, cost, components, failed, stopped)

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> TransitivityModuleReducer:
        """Solve weighted cluster editing of the features and compute the module loadings.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored
        """
        self._validate_params()
        self._clear_fitted_attributes()
        X_imputed, X_filled = self._prepare_fit_data(X)
        S, D = self._network_similarity(X_imputed)
        if self.threshold == "auto":
            thresholds = [float(value) for value in self.threshold_grid]
            best, fits, table = _silhouette_search(
                D,
                thresholds,
                lambda value: self._solve(S, value),
                name="threshold",
                n_jobs=self.n_jobs,
            )
            solutions = [fit[2] for fit in fits]
            self.selection_table_: pd.DataFrame | None = table
        else:
            thresholds, best = [float(self.threshold)], 0
            solutions = [self._solve(S, thresholds[0])[2]]
            self.selection_table_ = None
        self._warn_solver_problems(thresholds, solutions)
        solution = solutions[best]
        self.threshold_ = thresholds[best]
        self.editing_cost_ = solution.cost
        self.component_table_ = solution.components
        self._finish_fit(solution.labels, X_imputed, X_filled, S, D)
        return self

    def _warn_solver_problems(self, thresholds: list[float], solutions: list[_Solution]) -> None:
        """Warn once for the exact solves without an optimum, and once for the stopped searches."""
        failed = [
            (value, s.failed) for value, s in zip(thresholds, solutions, strict=True) if s.failed
        ]
        if failed:
            warnings.warn(
                f"The exact solver found no proven optimum in {_TIME_LIMIT:g} seconds for "
                f"{sum(count for _, count in failed)} component(s), at threshold "
                f"{_listed(failed)}; the local search solved them.",
                ConvergenceWarning,
                stacklevel=3,
            )
        stopped = [
            (value, s.stopped) for value, s in zip(thresholds, solutions, strict=True) if s.stopped
        ]
        if stopped:
            warnings.warn(
                f"The local search reached max_passes ({self.max_passes}) before it converged, "
                f"for {sum(count for _, count in stopped)} component(s), at threshold "
                f"{_listed(stopped)}.",
                ConvergenceWarning,
                stacklevel=3,
            )


def _listed(counts: list[tuple[float, int]]) -> str:
    """Return the first five thresholds of a list of (threshold, count) pairs as text."""
    return ", ".join(f"{value:g}" for value, _ in counts[:5])
