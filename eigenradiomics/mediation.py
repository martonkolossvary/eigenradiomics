"""Mediation of an exposure effect on each feature (regression-based, linear).

:func:`compute_mediation_effects` splits the effect of an exposure on each feature
into a part through a mediator (the indirect effect) and the rest (the direct
effect), with the product-of-coefficients method and bootstrap confidence
intervals. With ``baseline``, the models have the ANCOVA form of
:func:`~eigenradiomics.compute_exposure_effects`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from eigenradiomics.catalog import FeatureCatalog
from eigenradiomics.feature_models import (
    _RESULT_FIELDS,
    FeatureAssociationResult,
    _align,
    _annotate_catalog,
    _apply_fdr,
)

#: The three model tiers of a mediation result.
MEDIATION_TIERS = ("Total effect", "Direct effect", "Indirect effect")


def compute_mediation_effects(
    followup: pd.DataFrame,
    exposure: pd.Series,
    mediator: pd.Series,
    *,
    baseline: pd.DataFrame | None = None,
    adjust_for: Sequence[str] = (),
    covariate_data: pd.DataFrame | None = None,
    n_boot: int = 1000,
    ci_level: float = 0.95,
    random_state: int | None = 0,
    catalog: FeatureCatalog | pd.DataFrame | None = None,
) -> FeatureAssociationResult:
    """Split the exposure effect on each feature into an indirect and a direct part.

    For each feature, three linear models on the same patients (C: the covariates
    and, with *baseline*, the baseline value of the feature):

    * mediator ~ exposure + C gives *a*, the exposure effect on the mediator;
    * feature ~ exposure + mediator + C gives the direct effect and *b*, the
      mediator effect on the feature;
    * feature ~ exposure + C gives the total effect.

    The indirect effect is *a* times *b*. In linear models fitted on the same rows,
    total = direct + indirect exactly. These are the natural direct and indirect
    effects under the usual assumptions: no unmeasured confounding of exposure and
    feature, exposure and mediator, and mediator and feature; no confounder of
    mediator and feature that the exposure changes; and no exposure-mediator
    interaction (VanderWeele, *Explanation in Causal Inference*, 2015).

    The bootstrap resamples the patients *n_boot* times (the same resamples for all
    features). The standard error is the bootstrap SD, the p-value comes from the
    estimate divided by that SE (normal reference), and the confidence interval is
    the percentile interval. Each tier gets its own Benjamini-Hochberg FDR.

    Parameters
    ----------
    followup : pandas.DataFrame
        The follow-up value of each feature, one row per patient.
    exposure : pandas.Series
        The exposure (numeric), aligned to *followup* by index.
    mediator : pandas.Series
        The mediator (numeric, for example the fall in LDL-C), aligned by index.
    baseline : pandas.DataFrame, optional
        The baseline values of the same features. Each feature then has its own
        baseline value as a covariate in all three models.
    adjust_for : sequence of str
        Columns of *covariate_data* to adjust for in all three models.
    covariate_data : pandas.DataFrame, optional
        The covariates, aligned by index.
    n_boot : int
        The number of bootstrap resamples.
    ci_level : float
        The level of the percentile confidence interval.
    random_state : int, optional
        The seed of the bootstrap.
    catalog : FeatureCatalog or pandas.DataFrame, optional
        Adds the catalog columns (for example ``family``) to the table.

    Returns
    -------
    FeatureAssociationResult
        The tiers ``"Total effect"``, ``"Direct effect"`` and ``"Indirect effect"``.
        The indirect rows also hold ``exposure_to_mediator`` (*a*),
        ``mediator_to_feature`` (*b*) and ``proportion_mediated`` (indirect divided
        by total; read it only where the total effect is clear).
    """
    if n_boot < 2:
        raise ValueError(f"n_boot must be at least 2, got {n_boot}.")
    if not 0 < ci_level < 1:
        raise ValueError(f"ci_level must be between 0 and 1, got {ci_level}.")
    index = followup.index
    exposure = _align(pd.to_numeric(exposure, errors="raise"), index, "exposure")
    mediator = _align(pd.to_numeric(mediator, errors="raise"), index, "mediator")
    columns = list(adjust_for)
    if columns:
        if covariate_data is None:
            raise ValueError("covariate_data is needed for adjust_for.")
        absent = [column for column in columns if column not in covariate_data.columns]
        if absent:
            raise KeyError(f"covariate column(s) not found: {', '.join(absent)}.")
        covariates = _align(covariate_data[columns], index, "covariate data").apply(
            pd.to_numeric, errors="raise"
        )
    else:
        covariates = pd.DataFrame(index=index)
    if baseline is not None:
        absent = followup.columns.difference(baseline.columns)
        if len(absent):
            raise ValueError(f"baseline lacks {len(absent)} feature(s), e.g. {list(absent[:3])}.")
        baseline = _align(baseline[followup.columns], index, "baseline")

    # Rows with the exposure, the mediator and all covariates; feature values may be missing.
    rows = exposure.notna() & mediator.notna() & covariates.notna().all(axis=1)
    fixed = np.column_stack(
        [np.ones(int(rows.sum())), exposure[rows], covariates[rows].to_numpy(dtype=float)]
    )
    outcome = followup[rows].to_numpy(dtype=float)
    mask = np.isfinite(outcome)
    parts = [np.broadcast_to(fixed, (outcome.shape[1], *fixed.shape))]
    if baseline is not None:
        start = baseline[rows].to_numpy(dtype=float)
        mask &= np.isfinite(start)
        parts.append(np.nan_to_num(start).T[:, :, None])
    m = mediator[rows].to_numpy(dtype=float)
    parts.append(np.broadcast_to(m[None, :, None], (outcome.shape[1], len(m), 1)))
    design = np.concatenate(
        parts, axis=2
    )  # features x patients x columns: fixed, (baseline), mediator
    outcome = np.nan_to_num(outcome)

    point = _paths(design, outcome, m, mask.astype(float))
    rng = np.random.default_rng(random_state)
    draws = np.empty((n_boot, *point.shape))
    for draw in range(n_boot):
        counts = rng.multinomial(len(m), np.full(len(m), 1 / len(m))).astype(float)
        draws[draw] = _paths(design, outcome, m, mask * counts[:, None])

    alpha = (1 - ci_level) / 2
    low, high = np.nanquantile(draws, [alpha, 1 - alpha], axis=0)
    se = np.nanstd(draws, axis=0, ddof=1)
    n = mask.sum(axis=0)
    names = ", ".join((["baseline value"] if baseline is not None else []) + columns)
    records: list[dict[str, Any]] = []
    for t, tier in enumerate(MEDIATION_TIERS):
        for j, feature in enumerate(followup.columns):
            estimate, error = point[t, j], se[t, j]
            statistic = estimate / error if error > 0 else np.nan
            record = {
                "model": tier,
                "feature": feature,
                "model_family": "ols_mediation",
                "outcome_type": "continuous",
                "covariates": names,
                "coef": estimate,
                "effect": estimate,
                "effect_name": "difference",
                "se": error,
                "statistic": statistic,
                "p_value": 2 * stats.norm.sf(abs(statistic)) if np.isfinite(statistic) else np.nan,
                "ci_low": low[t, j],
                "ci_high": high[t, j],
                "n": int(n[j]),
                "n_missing": int(len(index) - n[j]),
                "status": "ok"
                if np.isfinite(estimate) and n[j] > design.shape[2] + 1
                else "not_enough_degrees_of_freedom",
                "error": "",
                "warning": "",
            }
            if tier == "Indirect effect":
                total = point[0, j]
                record["exposure_to_mediator"] = point[3, j]
                record["mediator_to_feature"] = point[4, j]
                record["proportion_mediated"] = estimate / total if total != 0 else np.nan
            records.append(record)
    extra = ["exposure_to_mediator", "mediator_to_feature", "proportion_mediated"]
    table = pd.DataFrame(records).reindex(columns=[*_RESULT_FIELDS, "p_fdr", *extra])
    table = _annotate_catalog(_apply_fdr(table), catalog)
    return FeatureAssociationResult(
        table=table, outcome_type="continuous", tiers=list(MEDIATION_TIERS)
    )


def _paths(
    design: np.ndarray, outcome: np.ndarray, mediator: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Weighted least squares of all features at once.

    Returns the rows total, direct, indirect, a and b (one column per feature). The
    weights are 0 for a missing value and the bootstrap count otherwise. The
    exposure is design column 1; the mediator is the last column.
    """
    weighted = design * weights.T[:, :, None]
    gram = weighted.transpose(0, 2, 1) @ design
    to_outcome = np.einsum("jnk,nj->jk", weighted, outcome)
    to_mediator = weighted.transpose(0, 2, 1) @ mediator
    k = design.shape[2] - 1  # the columns without the mediator
    without = _solve(gram[:, :k, :k], np.stack([to_outcome[:, :k], to_mediator[:, :k]], axis=2))
    full = _solve(gram, to_outcome[:, :, None])[:, :, 0]
    total, a = without[:, 1, 0], without[:, 1, 1]
    direct, b = full[:, 1], full[:, -1]
    return np.vstack([total, direct, a * b, a, b])


def _solve(gram: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Solve each system. A singular system (a resample with a constant column) gives NaN."""
    try:
        return np.linalg.solve(gram, right)
    except np.linalg.LinAlgError:
        result = np.full(right.shape, np.nan)
        for j in range(len(gram)):
            with contextlib.suppress(np.linalg.LinAlgError):
                result[j] = np.linalg.solve(gram[j], right[j])
        return result
