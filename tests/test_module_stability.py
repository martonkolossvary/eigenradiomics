"""compute_module_stability: the Jaccard index of each module over subsamples of the rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eigenradiomics.analysis import compute_module_stability
from eigenradiomics.reducers import (
    HierarchicalModuleReducer,
    MedoidModuleReducer,
    WGCNAReducer,
)
from eigenradiomics.reducers._affinity import AffinityModuleReducer
from eigenradiomics.reducers._density_peaks import DensityPeakModuleReducer
from tests.module_cases import module_data

REDUCERS = [
    HierarchicalModuleReducer(min_similarity=0.5),
    MedoidModuleReducer(n_modules=3),
    AffinityModuleReducer(random_state=0),
    DensityPeakModuleReducer(n_modules=3),
    WGCNAReducer(soft_power=6, min_module_size=4),
]


@pytest.mark.parametrize("reducer", REDUCERS, ids=lambda r: type(r).__name__)
def test_clear_modules_are_stable(reducer) -> None:
    X, _, _ = module_data(seed=51, sizes=(10, 8, 6), noise=3, rows=90)
    tables = compute_module_stability(reducer, X, n_resamples=8)
    modules, features = tables["modules"], tables["features"]
    assert not modules.empty
    # CDP can take a noise feature as a centre, so its modules vary more (as Wiwie et al.
    # 2015 found for CDP when the settings are not ideal).
    floor = 0.7 if isinstance(reducer, DensityPeakModuleReducer) else 0.9
    assert (modules["mean_jaccard"] >= floor).all()
    assert (features["share_together"] >= 0.75).mean() >= floor
    assert set(features["module"]) == set(modules["module"])


def test_modules_on_noise_dissolve() -> None:
    noise = pd.DataFrame(
        np.random.default_rng(52).normal(size=(80, 20)), columns=[f"n{i}" for i in range(20)]
    )
    modules = compute_module_stability(MedoidModuleReducer(n_modules=3), noise, n_resamples=10)
    assert modules["modules"]["mean_jaccard"].mean() < 0.7


def test_a_fixed_seed_gives_the_same_tables_and_arrays_work() -> None:
    X, _, _ = module_data(seed=53)
    first = compute_module_stability(MedoidModuleReducer(n_modules=3), X, n_resamples=5)
    second = compute_module_stability(MedoidModuleReducer(n_modules=3), X, n_resamples=5)
    pd.testing.assert_frame_equal(first["modules"], second["modules"])
    pd.testing.assert_frame_equal(first["features"], second["features"])
    parallel = compute_module_stability(
        MedoidModuleReducer(n_modules=3), X, n_resamples=5, n_jobs=2
    )
    pd.testing.assert_frame_equal(first["modules"], parallel["modules"])
    array = compute_module_stability(MedoidModuleReducer(n_modules=3), X.to_numpy(), n_resamples=3)
    assert len(array["modules"]) == 3
    assert np.isnan(
        compute_module_stability(MedoidModuleReducer(n_modules=3), X, n_resamples=1)["modules"][
            "sd_jaccard"
        ]
    ).all()


def test_no_modules_give_empty_tables() -> None:
    noise = pd.DataFrame(
        np.random.default_rng(54).normal(size=(40, 8)), columns=[f"n{i}" for i in range(8)]
    )
    tables = compute_module_stability(HierarchicalModuleReducer(), noise, n_resamples=3)
    assert tables["modules"].empty and tables["features"].empty
    assert list(tables["modules"].columns)[:3] == ["module", "size", "mean_jaccard"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_resamples": 0}, "n_resamples"),
        ({"n_resamples": 2.5}, "n_resamples"),
        ({"n_resamples": True}, "n_resamples"),
        ({"fraction": 1.0}, "fraction"),
        ({"fraction": "half"}, "fraction"),
        ({"fraction": 0.01}, "at least 3 rows"),
    ],
)
def test_parameter_errors(kwargs: dict, match: str) -> None:
    X, _, _ = module_data(seed=55)
    with pytest.raises(ValueError, match=match):
        compute_module_stability(MedoidModuleReducer(n_modules=3), X, **kwargs)
