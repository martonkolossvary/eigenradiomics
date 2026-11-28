#!/usr/bin/env python3
"""Write the golden outputs of the current WGCNAReducer.

Run this script only on code whose WGCNA results are correct. Step 0 of the
feature-module plan ran it before the module code moved into a shared base. The
second run came with the R tree cut (``tree_cut="r"``), and the third run with
the R WGCNA module colours for that cut. The fourth run came with score names by
module. The ``_pywgcna`` cases still equal the outputs of the first run, except
the score names. ``tests/test_wgcna_golden.py`` then checks
that later code gives the same results.

Usage, from the repository root::

    poetry run python dev/make_wgcna_golden.py
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eigenradiomics.reducers import WGCNAReducer  # noqa: E402
from tests.wgcna_golden_cases import (  # noqa: E402
    CASE_PARAMS,
    GOLDEN_PATH,
    collect_results,
    make_case_data,
    public_names,
)


def main() -> int:
    arrays: dict[str, np.ndarray] = {}
    for case, params in CASE_PARAMS.items():
        X_fit, X_new = make_case_data(case)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reducer = WGCNAReducer(**params).fit(X_fit)
            results = collect_results(reducer, X_fit, X_new)
        arrays[f"{case}__in__X_fit"] = X_fit.to_numpy(dtype=float)
        arrays[f"{case}__in__X_new"] = X_new.to_numpy(dtype=float)
        arrays[f"{case}__in__columns"] = np.asarray(X_fit.columns, dtype=str)
        arrays[f"{case}__in__params"] = np.asarray(json.dumps(params, sort_keys=True))
        for key, value in results.items():
            arrays[f"{case}__out__{key}"] = value
        sizes = reducer.wgcna_get_module_sizes()
        modules = ", ".join(f"{name} ({size})" for name, size in sizes.items())
        print(f"{case}: {reducer.n_components_} components; modules {modules}")

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    meta = {
        "commit": commit,
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{pkg: version(pkg) for pkg in ("numpy", "scipy", "pandas", "scikit-learn", "PyWGCNA")},
    }
    arrays["public_names"] = np.asarray(public_names(WGCNAReducer), dtype=str)
    arrays["meta"] = np.asarray(json.dumps(meta, sort_keys=True))

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, **arrays)
    print(f"Wrote {len(arrays)} arrays to {GOLDEN_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
