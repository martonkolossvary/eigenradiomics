"""Hybrid dynamic tree cut: a port of ``cutreeHybrid`` from R dynamicTreeCut 1.63.1.

PyWGCNA 2.2.1 also has a port, but its labels are not the R labels. It writes
the singleton count of a merged branch to the next branch, so later features
overwrite earlier ones and fall out of their module. In the merge step, it also
computes the core scatter as ``sum / n - 1`` in place of ``sum / (n - 1)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# R defaults for maxCoreScatter, indexed by deepSplit 0-4. minGap is (1 - value) * 3 / 4.
_MAX_CORE_SCATTER = (0.64, 0.73, 0.82, 0.91, 0.95)


def _reference_heights(heights: NDArray) -> tuple[float, float]:
    """Return the R reference height and the default cut height of the sorted merge heights.

    The reference height is the height of merge round(0.05 * n_merges). The cut
    height is 99% of the way from the reference height to the top merge.
    """
    ref_height = float(heights[max(round(heights.size * 0.05), 1) - 1])
    return ref_height, 0.99 * (float(heights.max()) - ref_height) + ref_height


def _core_scatter(distances: NDArray, members: list[int], min_cluster_size: int) -> float:
    """Return the mean distance in the core of a basic branch (R ``.CoreSize``)."""
    base = min_cluster_size / 2 + 1
    n = len(members)
    size = int(base + np.sqrt(n - base)) if base < n else n
    core = members[:size]
    return float(np.mean(distances[np.ix_(core, core)].sum(axis=0) / (size - 1)))


def cutree_hybrid(
    linkage_matrix: NDArray,
    distances: NDArray,
    *,
    min_cluster_size: int,
    deep_split: int,
    pam_stage: bool = True,
    pam_respects_dendro: bool = True,
) -> NDArray[np.int_]:
    """Cut a dendrogram into clusters with the hybrid dynamic tree cut.

    The labels are equal to those of R ``cutreeHybrid`` with the default cut
    height, ``maxCoreScatter``, ``minGap``, ``maxPamDist`` and
    ``pamRespectsDendro``, and with ``respectSmallClusters = FALSE`` and
    ``useMedoids = FALSE``.

    Parameters
    ----------
    linkage_matrix : ndarray of shape (n - 1, 4)
        SciPy linkage of ``distances``. The merge heights must not decrease
        (average linkage obeys this).
    distances : ndarray of shape (n, n)
        Symmetric distances with a zero diagonal.
    min_cluster_size : int
        Minimum number of objects in a cluster.
    deep_split : int
        0 to 4. A higher value gives more and smaller clusters.
    pam_stage : bool, default=True
        Assign each object that the tree cut leaves out to the nearest cluster,
        if that cluster is near enough (R ``pamStage``).
    pam_respects_dendro : bool, default=True
        In the PAM stage, use only the clusters on the branch of the object
        (R ``pamRespectsDendro``, also TRUE by default).

    Returns
    -------
    labels : ndarray of shape (n,)
        0 for an unassigned object. The clusters are 1, 2, ... from the largest.
    """
    heights = linkage_matrix[:, 2]
    n = heights.size + 1
    labels = np.zeros(n, dtype=int)
    ref_height, cut_height = _reference_heights(heights)
    if np.count_nonzero(heights <= cut_height) < min_cluster_size:
        return labels
    scatter_limit = ref_height + _MAX_CORE_SCATTER[deep_split] * (cut_height - ref_height)
    gap_limit = (1 - _MAX_CORE_SCATTER[deep_split]) * 3 / 4 * (cut_height - ref_height)

    # One entry for each branch. A basic branch holds objects (members); a
    # composite branch holds the basic branches below it.
    basic: list[bool] = []
    top_basic: list[bool] = []
    size: list[int] = []
    members: list[list[int]] = []
    below: list[list[int]] = []
    attach: list[float] = []
    merge_branch = np.zeros(n - 1, dtype=int)
    on_branch = np.full(n, -1)

    def add_branch(is_basic: bool, n_objects: int, items: list[int]) -> int:
        basic.append(is_basic)
        top_basic.append(is_basic)
        size.append(n_objects)
        members.append(items if is_basic else [])
        below.append([] if is_basic else items)
        attach.append(cut_height)
        return len(size) - 1

    def must_merge(branch: int, height: float) -> bool:
        """Return True for a basic branch that fails a cluster criterion."""
        if not basic[branch]:
            return False
        scatter = _core_scatter(distances, members[branch], min_cluster_size)
        return bool(
            size[branch] < min_cluster_size
            or scatter > scatter_limit
            or height - scatter < gap_limit
            or height < ref_height
        )

    def basics_of(branch: int) -> list[int]:
        return [branch] if basic[branch] else below[branch]

    for m, height in enumerate(heights):
        if height > cut_height:
            continue
        a, b = sorted(int(child) for child in linkage_matrix[m, :2])
        if b < n:  # two objects start a basic branch
            merge_branch[m] = add_branch(True, 2, [a, b])
            continue
        if a < n:  # one object joins a branch
            branch = merge_branch[b - n]
            if basic[branch]:
                members[branch].append(a)
            else:
                on_branch[a] = branch
            size[branch] += 1
            merge_branch[m] = branch
            continue
        small, large = merge_branch[a - n], merge_branch[b - n]
        if size[small] > size[large]:
            small, large = large, small
        merge = must_merge(small, height)
        if not merge and must_merge(large, height):
            merge = True
            small, large = large, small
        if merge:  # the failed basic branch becomes part of its partner
            top_basic[small] = False
            if basic[large]:
                members[large].extend(members[small])
            else:
                on_branch[members[small]] = large
            size[large] += size[small]
            merge_branch[m] = large
            continue
        # Two branches that pass join in a new composite branch. (Without
        # pamRespectsDendro, R adds a branch to a composite partner. The labels are
        # the same: only pamRespectsDendro reads the basic branches of a composite.)
        attach[small] = attach[large] = height
        items = basics_of(small) + basics_of(large)
        merge_branch[m] = add_branch(False, size[small] + size[large], items)

    # A top basic branch that meets all criteria is a cluster.
    branch_label = np.zeros(len(size), dtype=int)
    n_clusters = 0
    for branch in np.flatnonzero(top_basic):
        scatter = _core_scatter(distances, members[branch], min_cluster_size)
        if (
            size[branch] >= min_cluster_size
            and scatter < scatter_limit
            and attach[branch] - scatter > gap_limit
        ):
            n_clusters += 1
            labels[members[branch]] = n_clusters
            branch_label[branch] = n_clusters

    # PAM stage: compare the mean distance to each cluster with the cluster
    # diameter (the largest mean distance of a member) and with the cut height.
    unlabeled = np.flatnonzero(labels == 0)
    if pam_stage and unlabeled.size and n_clusters:
        clusters = [np.flatnonzero(labels == c) for c in range(1, n_clusters + 1)]
        diameter = np.array(
            [(distances[np.ix_(idx, idx)].sum(axis=0) / (idx.size - 1)).max() for idx in clusters]
        )
        mean_dist = np.column_stack(
            [distances[np.ix_(unlabeled, idx)].mean(axis=1) for idx in clusters]
        )
        if pam_respects_dendro:
            allowed = np.zeros(mean_dist.shape, dtype=bool)
            for row, obj in enumerate(unlabeled):
                if on_branch[obj] >= 0:
                    found = branch_label[below[on_branch[obj]]]
                    allowed[row, found[found > 0] - 1] = True
            mean_dist[~allowed] = np.inf
        nearest = mean_dist.argmin(axis=1)
        near = mean_dist[np.arange(unlabeled.size), nearest]
        assign = (near < diameter[nearest]) | (near < cut_height)
        labels[unlabeled[assign]] = nearest[assign] + 1

    # Number the clusters by size; ties keep the tree order.
    sizes = np.bincount(labels, minlength=n_clusters + 1)[1:]
    rank = np.zeros(n_clusters + 1, dtype=int)
    rank[np.argsort(-sizes, kind="stable") + 1] = np.arange(1, n_clusters + 1)
    ranked: NDArray[np.int_] = rank[labels]
    return ranked
