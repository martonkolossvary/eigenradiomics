"""Integrity of the R reference fixtures in ``tests/data/reference``.

``dev/reference/make_inputs.py`` writes the input matrices and
``dev/reference/r_reference.R`` writes ``r_reference.json`` from them. These tests
check that the two sets of files belong together, so that a parity test never
compares with R results of other inputs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

REFERENCE_DIR = Path(__file__).resolve().parent / "data" / "reference"
R_REFERENCE = json.loads((REFERENCE_DIR / "r_reference.json").read_text())
INPUTS = json.loads((REFERENCE_DIR / "inputs.json").read_text())


@pytest.mark.parametrize("filename", sorted(R_REFERENCE["meta"]["input_md5"]))
def test_r_results_belong_to_the_stored_inputs(filename: str) -> None:
    """The MD5 sum that R recorded for each input equals the sum of the stored file."""
    digest = hashlib.md5((REFERENCE_DIR / filename).read_bytes()).hexdigest()
    assert digest == R_REFERENCE["meta"]["input_md5"][filename]


@pytest.mark.parametrize("name", sorted(INPUTS["sets"]))
def test_distance_inputs_have_no_ties(name: str) -> None:
    """Each distance matrix is symmetric, has a zero diagonal and no repeated values."""
    D = np.loadtxt(REFERENCE_DIR / f"{name}_distance.csv", delimiter=",", skiprows=1)
    assert D.shape == (D.shape[0], D.shape[0])
    np.testing.assert_array_equal(D, D.T)
    np.testing.assert_array_equal(np.diag(D), 0.0)
    upper = D[np.triu_indices(len(D), k=1)]
    assert np.unique(upper).size == upper.size


def test_reference_holds_every_set_and_method() -> None:
    """The JSON file holds the results that the parity tests read."""
    for name in ("features_a", "features_b"):
        entry = R_REFERENCE["features"][name]
        assert set(entry) == {
            "pearson_distance",
            "spearman_distance",
            "kendall_distance",
            "bicor_distance",
            "kendall_missing_distance",
            "bicor_missing_distance",
            "hclust",
            "dynamic",
            "pam",
        } | ({"factanal", "pca_locantore"} if name == "features_a" else set())
        assert set(entry["hclust"]) == {"average", "complete", "single", "mcquitty"}
        assert set(entry["pam"]) == {"original", "f_3"}
        assert len(entry["dynamic"]["labels"]) == 10
    assert set(R_REFERENCE["patients"]["patients_a"]["pam"]) == {"original", "f_3"}
    factanal = R_REFERENCE["features"]["features_a"]["factanal"]
    assert {"promax_loadings", "promax_correlations"} <= set(factanal)
