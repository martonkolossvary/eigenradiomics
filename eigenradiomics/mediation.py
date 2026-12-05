"""Mediation of an exposure effect on each feature (regression-based, linear).

:func:`compute_mediation_effects` splits the effect of an exposure on each feature
into a part through a mediator (the indirect effect) and the rest (the direct
effect), with the product-of-coefficients method and bootstrap confidence
intervals. With ``baseline``, the models have the ANCOVA form of
:func:`~eigenradiomics.compute_exposure_effects`.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from eigenradiomics._stats import _fdr_correct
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


@dataclass
class MediationResult(FeatureAssociationResult):
    """The output of :func:`compute_mediation_effects`.

    A :class:`~eigenradiomics.FeatureAssociationResult` (``table``, ``tiers``) with
    one more attribute.

    Attributes
    ----------
    summary : pandas.DataFrame or None
        With *summary_groups*: one row per group of features, with the median total,
        direct and indirect effect, each aligned to the sign of the total effect of
        its feature (so a positive indirect effect points the same way as the total
        effect), the median share ``indirect / total``, the pooled share (the sum of
        the aligned indirect effects divided by the sum of the absolute total effects,
        ``share_pooled``; more stable than a median of ratios when some total effects
        are small), and a percentile bootstrap CI for each (columns ``*_ci_low`` and
        ``*_ci_high``). All features use the same resamples, so the CIs account for
        the correlation of the features. A share can be below 0 or above 1 (when the
        direct and indirect effects have opposite signs) and is unstable when the
        total effect is small (Preacher and Kelley, *Psychol Methods*, 2011): read it
        with its CI, next to the direct and indirect effects.
    """

    summary: pd.DataFrame | None = field(default=None)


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
    summary_groups: Mapping[str, Sequence[str]] | None = None,
) -> MediationResult:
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
    features). The standard error is the bootstrap SD and the confidence interval
    is the percentile interval. The p-value comes from the same draws: twice the
    smaller share of draws on one side of 0, as ``(count + 1) / (draws + 1)``
    (Davison and Hinkley, *Bootstrap Methods*, 1997). So it agrees with the
    interval, also for the indirect effect, whose sampling distribution is skewed
    (a product of two coefficients). The smallest possible p-value is
    ``2 / (n_boot + 1)``. Each tier gets its own Benjamini-Hochberg FDR. A resample
    whose design is rank-deficient (for example a yes/no covariate with one value
    only) gives no draw; ``n_boot_valid`` counts the draws used.

    Each row also has analytic tests with HC3 robust standard errors and the
    t reference (as :func:`~eigenradiomics.compute_exposure_effects`): ``p_hc3`` and
    ``p_fdr_hc3`` (Benjamini-Hochberg within each tier). For the total and the
    direct effect, ``p_hc3`` tests the exposure coefficient. For the indirect effect
    it is the joint-significance test (MacKinnon et al., *Psychol Methods*, 2002):
    the larger of the p-values of path *a* and path *b*, so the indirect effect is
    significant only when both paths are. The indirect rows also hold the HC3
    p-values and 95% CIs of both paths, and the exposure x mediator interaction in
    the outcome model (``interaction``, ``interaction_p`` and ``interaction_p_fdr``,
    with the mediator centred), a check of the no-interaction assumption.

    Parameters
    ----------
    followup : pandas.DataFrame
        The follow-up value of each feature, one row per patient.
    exposure : pandas.Series
        The exposure (numeric), aligned to *followup* by index.
    mediator : pandas.Series
        The mediator (numeric, for example the fall in a blood marker), aligned by index.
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
    summary_groups : mapping of str to sequence of str, optional
        Named groups of features (for example all features with a clear total
        effect, or one group per family) to summarise over with bootstrap CIs; see
        :class:`MediationResult`.

    Returns
    -------
    MediationResult
        The tiers ``"Total effect"``, ``"Direct effect"`` and ``"Indirect effect"``.
        The indirect rows also hold ``exposure_to_mediator`` (*a*),
        ``mediator_to_feature`` (*b*) and ``proportion_mediated`` (indirect divided
        by total; read it only where the total effect is clear), with its
        percentile bootstrap CI (``proportion_mediated_ci_low`` and
        ``proportion_mediated_ci_high``, the share of each resample).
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
    tests = _analytic_tests(design, outcome, m, mask)
    summary = None
    if summary_groups is not None:
        summary = _summarise(point, draws, list(followup.columns), summary_groups, alpha)
    low, high = np.nanquantile(draws, [alpha, 1 - alpha], axis=0)
    se = np.nanstd(draws, axis=0, ddof=1)
    valid = np.isfinite(draws).sum(axis=0)
    side = np.minimum((draws <= 0).sum(axis=0), (draws >= 0).sum(axis=0))
    p_values = np.minimum(1.0, 2 * (side + 1) / (valid + 1))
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
                "p_value": p_values[t, j] if np.isfinite(estimate) else np.nan,
                "ci_low": low[t, j],
                "ci_high": high[t, j],
                "n": int(n[j]),
                "n_missing": int(len(index) - n[j]),
                "status": "ok"
                if np.isfinite(estimate) and n[j] > design.shape[2] + 1
                else "collinear"
                if n[j] > design.shape[2] + 1
                else "not_enough_degrees_of_freedom",
                "n_boot_valid": int(valid[t, j]),
                "p_hc3": tests["p"][t, j],
                "error": "",
                "warning": "",
            }
            if tier == "Indirect effect":
                total = point[0, j]
                record["exposure_to_mediator"] = point[3, j]
                record["mediator_to_feature"] = point[4, j]
                record["proportion_mediated"] = estimate / total if total != 0 else np.nan
                with np.errstate(divide="ignore", invalid="ignore"):  # the share of each draw
                    shares = draws[:, t, j] / draws[:, 0, j]
                shares = shares[np.isfinite(shares)]
                record["proportion_mediated_ci_low"], record["proportion_mediated_ci_high"] = (
                    np.quantile(shares, [alpha, 1 - alpha]) if len(shares) else (np.nan, np.nan)
                )
                for name in _PATH_COLUMNS:
                    record[name] = tests[name][j]
            records.append(record)
    extra = [
        "n_boot_valid",
        "p_hc3",
        "p_fdr_hc3",
        "exposure_to_mediator",
        "mediator_to_feature",
        "proportion_mediated",
        "proportion_mediated_ci_low",
        "proportion_mediated_ci_high",
        *_PATH_COLUMNS,
        "interaction_p_fdr",
    ]
    table = pd.DataFrame(records).reindex(columns=[*_RESULT_FIELDS, "p_fdr", *extra])
    table = _apply_fdr(_apply_fdr(table), "p_hc3", "p_fdr_hc3")
    indirect = table["model"] == "Indirect effect"
    present = indirect & table["interaction_p"].notna()
    if present.any():
        table.loc[present, "interaction_p_fdr"] = _fdr_correct(
            table.loc[present, "interaction_p"].to_numpy()
        )
    table = _annotate_catalog(table, catalog)
    return MediationResult(
        table=table, outcome_type="continuous", tiers=list(MEDIATION_TIERS), summary=summary
    )


#: Columns of the indirect rows from the analytic (HC3) fits.
_PATH_COLUMNS = (
    "exposure_to_mediator_p",
    "exposure_to_mediator_ci_low",
    "exposure_to_mediator_ci_high",
    "mediator_to_feature_p",
    "mediator_to_feature_ci_low",
    "mediator_to_feature_ci_high",
    "interaction",
    "interaction_p",
)


def _hc3(design: np.ndarray, y: np.ndarray, column: int) -> tuple[float, float, float, float]:
    """OLS with HC3 standard errors and the t reference: coefficient, p, CI low, CI high."""
    n, k = design.shape
    if n <= k:
        return (np.nan,) * 4
    inverse = np.linalg.pinv(design.T @ design)
    coef = inverse @ design.T @ y
    residuals = y - design @ coef
    hat = np.einsum("ij,jk,ik->i", design, inverse, design)
    scale = (residuals / np.clip(1 - hat, 1e-12, None)) ** 2
    covariance = inverse @ (design.T * scale) @ design @ inverse
    se = float(np.sqrt(covariance[column, column]))
    t_value = coef[column] / se if se > 0 else np.nan
    p = float(2 * stats.t.sf(abs(t_value), n - k)) if np.isfinite(t_value) else np.nan
    half = float(stats.t.ppf(0.975, n - k)) * se
    return float(coef[column]), p, float(coef[column]) - half, float(coef[column]) + half


def _analytic_tests(
    design: np.ndarray, outcome: np.ndarray, mediator: np.ndarray, mask: np.ndarray
) -> dict[str, np.ndarray]:
    """The HC3 tests of each feature on its own rows (see compute_mediation_effects)."""
    features = design.shape[0]
    p = np.full((3, features), np.nan)
    paths = {name: np.full(features, np.nan) for name in _PATH_COLUMNS}
    for j in range(features):
        rows = mask[:, j]
        if rows.sum() <= design.shape[2] + 1:
            continue
        full, y, m = design[j][rows], outcome[rows, j], mediator[rows]
        without = full[:, :-1]
        p[0, j] = _hc3(without, y, 1)[1]
        p[1, j] = _hc3(full, y, 1)[1]
        a = _hc3(without, m, 1)
        b = _hc3(full, y, full.shape[1] - 1)
        p[2, j] = max(a[1], b[1])
        interaction = np.column_stack([full, full[:, 1] * (m - m.mean())])
        c = _hc3(interaction, y, interaction.shape[1] - 1)
        values = [a[1], a[2], a[3], b[1], b[2], b[3], c[0], c[1]]
        for name, value in zip(_PATH_COLUMNS, values, strict=True):
            paths[name][j] = value
    return {"p": p, **paths}


def _summarise(
    point: np.ndarray,
    draws: np.ndarray,
    features: list[str],
    groups: Mapping[str, Sequence[str]],
    alpha: float,
) -> pd.DataFrame:
    """Medians over groups of features, with percentile bootstrap CIs (see MediationResult)."""
    position = {feature: j for j, feature in enumerate(features)}
    sign = np.sign(point[0])
    rows: list[dict[str, Any]] = []
    with warnings.catch_warnings():  # a resample with no valid draw gives an all-NaN median
        warnings.simplefilter("ignore", RuntimeWarning)
        return _summarise_groups(point, draws, position, sign, groups, alpha, rows)


def _summarise_groups(
    point: np.ndarray,
    draws: np.ndarray,
    position: dict[str, int],
    sign: np.ndarray,
    groups: Mapping[str, Sequence[str]],
    alpha: float,
    rows: list[dict[str, Any]],
) -> pd.DataFrame:
    for name, members in groups.items():
        absent = [feature for feature in members if feature not in position]
        if absent:
            raise ValueError(f"summary group {name!r} has unknown feature(s): {absent[:3]}.")
        index = [position[feature] for feature in members]
        if not index:
            continue
        aligned_point = point[:3, index] * sign[index]
        aligned_draws = draws[:, :3, :][:, :, index] * sign[index]
        with np.errstate(divide="ignore", invalid="ignore"):
            share_point = point[2, index] / point[0, index]
            share_draws = draws[:, 2, index] / draws[:, 0, index]
        row: dict[str, Any] = {"group": name, "n_features": len(index)}
        for k, label in enumerate(["total", "direct", "indirect"]):
            values = np.nanmedian(aligned_draws[:, k, :], axis=1)
            row[label] = float(np.nanmedian(aligned_point[k]))
            row[f"{label}_ci_low"], row[f"{label}_ci_high"] = np.nanquantile(
                values, [alpha, 1 - alpha]
            )
        shares = np.nanmedian(np.where(np.isfinite(share_draws), share_draws, np.nan), axis=1)
        row["share"] = float(np.nanmedian(share_point))
        row["share_ci_low"], row["share_ci_high"] = np.nanquantile(shares, [alpha, 1 - alpha])
        pooled = np.nansum(aligned_draws[:, 2, :], axis=1) / np.nansum(
            aligned_draws[:, 0, :], axis=1
        )
        pooled[~np.isfinite(draws[:, 0, index]).any(axis=1)] = np.nan
        row["share_pooled"] = float(np.nansum(aligned_point[2]) / np.nansum(aligned_point[0]))
        row["share_pooled_ci_low"], row["share_pooled_ci_high"] = np.nanquantile(
            pooled, [alpha, 1 - alpha]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def describe_mediator_overlap(
    exposure: pd.Series, mediator: pd.Series, *, central: float = 0.5
) -> pd.DataFrame:
    """How much the mediator values of two exposure groups overlap.

    For each group: the number of units, the median and the central range of the
    mediator (for example the middle half with ``central=0.5``), and how many units
    of the group lie inside the central range of the other group. Natural direct and
    indirect effects compare units at mediator values of the other group, so with
    little overlap they rest on extrapolation by the model (positivity).

    Parameters
    ----------
    exposure : pandas.Series
        A two-valued exposure.
    mediator : pandas.Series
        The mediator, aligned to *exposure* by index.
    central : float, default=0.5
        The share of each group in its central range.
    """
    if not 0 < central < 1:
        raise ValueError(f"central must be between 0 and 1, got {central}.")
    frame = pd.concat([exposure.rename("exposure"), mediator.rename("mediator")], axis=1).dropna()
    levels = sorted(frame["exposure"].unique())
    if len(levels) != 2:
        raise ValueError(f"the exposure needs exactly two values, got {len(levels)}.")
    tail = (1 - central) / 2
    ranges = {
        level: frame.loc[frame["exposure"] == level, "mediator"]
        .quantile([tail, 1 - tail])
        .to_list()
        for level in levels
    }
    rows = []
    for level, other in [(levels[0], levels[1]), (levels[1], levels[0])]:
        values = frame.loc[frame["exposure"] == level, "mediator"]
        low, high = ranges[level]
        inside = int(values.between(*ranges[other]).sum())
        rows.append(
            {
                "exposure": level,
                "n": len(values),
                "median": float(values.median()),
                "range_low": low,
                "range_high": high,
                "inside_other_range": inside,
                "share_inside_other_range": inside / len(values),
            }
        )
    return pd.DataFrame(rows)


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
    """Solve each system; a rank-deficient one gives NaN.

    A system is rank-deficient when its Gram matrix, scaled to a unit diagonal, has
    a numerical rank below its size by the rule of ``numpy.linalg.matrix_rank``. A
    near-singular system does not raise an error in ``numpy.linalg.solve``; it
    gives large, wrong coefficients, so it is caught here before the solve.
    """
    diagonal = np.einsum("jii->ji", gram)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = 1 / np.sqrt(diagonal)
        scaled = gram * scale[:, :, None] * scale[:, None, :]
    usable = np.isfinite(scale).all(axis=1)
    scaled[~usable] = np.eye(gram.shape[-1])
    singular_values = np.linalg.svd(scaled, compute_uv=False)
    size = gram.shape[-1]
    full_rank = usable & (
        singular_values[:, -1] > singular_values[:, 0] * size * np.finfo(float).eps
    )
    result = np.full(right.shape, np.nan)
    if full_rank.any():
        result[full_rank] = np.linalg.solve(gram[full_rank], right[full_rank])
    return result
