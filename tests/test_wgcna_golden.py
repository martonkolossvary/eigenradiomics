"""Golden-output test for WGCNAReducer.

``tests/data/wgcna_golden.npz`` holds the results of ``dev/make_wgcna_golden.py``.
The default cases use the R tree cut and the R WGCNA module colours. The
``_pywgcna`` cases use the PyWGCNA 2.2.1 tree cut and colours, and their outputs
equal those of the code before the module code moved into a shared base (step 0
of the feature-module plan), except the score names, which now name the modules.
The test fits each case on the stored input rows and compares every output:
names, labels and indices must be equal, and numbers must agree within 1e-12.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PyWGCNA", reason="PyWGCNA not installed")

from eigenradiomics.reducers import WGCNAReducer  # noqa: E402
from tests.wgcna_golden_cases import (  # noqa: E402
    CASE_PARAMS,
    GOLDEN_PATH,
    collect_results,
    public_names,
)

TOLERANCE = 1e-12


def _stored(case: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return the stored inputs and outputs of one case."""
    inputs: dict[str, np.ndarray] = {}
    outputs: dict[str, np.ndarray] = {}
    with np.load(GOLDEN_PATH, allow_pickle=False) as golden:
        for key in golden.files:
            prefix, _, rest = key.partition("__")
            if prefix != case:
                continue
            kind, _, name = rest.partition("__")
            (inputs if kind == "in" else outputs)[name] = golden[key]
    return inputs, outputs


@pytest.mark.parametrize("case", sorted(CASE_PARAMS))
def test_wgcna_outputs_equal_the_golden_outputs(case: str) -> None:
    """Fit a stored case again and compare all outputs with the stored outputs."""
    inputs, expected = _stored(case)
    params = json.loads(str(inputs["params"]))
    assert params == CASE_PARAMS[case], "the case parameters changed after the golden run"
    columns = inputs["columns"].tolist()
    X_fit = pd.DataFrame(inputs["X_fit"], columns=columns)
    X_new = pd.DataFrame(inputs["X_new"], columns=columns)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer = WGCNAReducer(**params).fit(X_fit)
        actual = collect_results(reducer, X_fit, X_new)

    assert sorted(actual) == sorted(expected)
    for name, want in expected.items():
        got = actual[name]
        if want.dtype.kind == "f":
            np.testing.assert_allclose(
                got, want, rtol=TOLERANCE, atol=TOLERANCE, err_msg=f"{case}: {name}"
            )
        else:
            np.testing.assert_array_equal(got, want, err_msg=f"{case}: {name}")


def test_wgcna_keeps_its_public_names() -> None:
    """Every public name of the golden run still exists (new names may be added)."""
    with np.load(GOLDEN_PATH, allow_pickle=False) as golden:
        stored = set(golden["public_names"].tolist())
    missing = stored - set(public_names(WGCNAReducer))
    assert not missing, f"public names removed: {sorted(missing)}"
