"""Parity of the dynamic tree cut with R dynamicTreeCut ``cutreeHybrid``.

``tests/data/reference/r_reference.json`` holds the R labels (dynamicTreeCut
1.63.1) for ``hclust(as.dist(D), "average")`` of the stored distances, with
``minClusterSize = 4``, ``pamRespectsDendro = FALSE`` and
``respectSmallClusters = FALSE`` (see ``dev/reference/r_reference.R``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from eigenradiomics.reducers._dynamic_tree_cut import cutree_hybrid

REFERENCE_DIR = Path(__file__).resolve().parent / "data" / "reference"
R_REFERENCE = json.loads((REFERENCE_DIR / "r_reference.json").read_text())

# R labels for features_b from cutreeHybrid(hclust(as.dist(D), "average"), D,
# minClusterSize = 4, deepSplit = 2, pamRespectsDendro = TRUE,
# respectSmallClusters = FALSE), dynamicTreeCut 1.63.1.
R_LABELS_PAM_RESPECTS_DENDRO = [
    1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 0, 2,
    2, 2, 2, 2, 2, 2, 4, 3, 3, 3, 3, 3, 1, 3, 3, 3, 3, 5, 5, 5,
    5, 5, 4, 5, 5, 4, 4, 4, 4, 4, 6, 6, 6, 6, 4, 2, 0, 2, 5, 0,
]  # fmt: skip


def _tree(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the average-linkage tree and the stored distances of a set."""
    D = np.loadtxt(REFERENCE_DIR / f"{name}_distance.csv", delimiter=",", skiprows=1)
    return linkage(squareform(D, checks=False), method="average"), D


@pytest.mark.parametrize("name", ["features_a", "features_b"])
@pytest.mark.parametrize("deep_split", range(5))
@pytest.mark.parametrize("pam_stage", [True, False])
def test_labels_equal_r_cutree_hybrid(name: str, deep_split: int, pam_stage: bool) -> None:
    """The labels equal the R labels, so the partition and the unassigned set are equal."""
    entry = R_REFERENCE["features"][name]["dynamic"]
    expected = entry["labels"][f"deep_split_{deep_split}_pam_stage_{str(pam_stage).lower()}"]
    Z, D = _tree(name)
    labels = cutree_hybrid(
        Z,
        D,
        min_cluster_size=entry["min_cluster_size"],
        deep_split=deep_split,
        pam_stage=pam_stage,
        pam_respects_dendro=False,
    )
    np.testing.assert_array_equal(labels, expected)


def test_pam_respects_dendro_labels_equal_r() -> None:
    """With pam_respects_dendro, the PAM stage uses only the clusters on the same branch."""
    Z, D = _tree("features_b")
    labels = cutree_hybrid(Z, D, min_cluster_size=4, deep_split=2)  # the R default
    np.testing.assert_array_equal(labels, R_LABELS_PAM_RESPECTS_DENDRO)


def test_too_few_merges_below_the_cut_give_no_clusters() -> None:
    """As in R, every object is unassigned when fewer merges than min_cluster_size are low."""
    Z, D = _tree("features_a")
    labels = cutree_hybrid(Z, D, min_cluster_size=len(D), deep_split=2)
    np.testing.assert_array_equal(labels, np.zeros(len(D), dtype=int))
