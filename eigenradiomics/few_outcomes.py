"""Module scores at each visit, and one joint test of an exposure on them.

A module reducer turns many features into a few module scores. These two
functions make the scores ready as the outcomes of a trial analysis:

- :func:`module_scores` puts the scores of all visits on one scale, the SD of a
  reference visit, and orients each score by the hub feature of its module.
- :func:`joint_exposure_test` tests that an exposure has no effect on any score,
  in one robust Wald test. Each score has the model of
  :func:`~eigenradiomics.feature_models.compute_exposure_effects`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from eigenradiomics.catalog import FeatureCatalog
from eigenradiomics.feature_models import (
    _TERM_DESIGNS,
    INTERACTION_TERM,
    _align,
    _build_tiers,
    _check_modifier,
    _design,
    _modifier_columns,
    _term_names,
)
from eigenradiomics.plotting import rename_modules


def module_scores(
    reducer: Any,
    visits: Mapping[str, pd.DataFrame],
    *,
    reference: str | None = None,
    catalog: FeatureCatalog | pd.DataFrame | None = None,
    unassigned_label: Any = "grey",
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Score each module at each visit, in SD units of a reference visit.

    The function scores each visit with ``reducer.transform``. It centres each
    score on its mean in the reference visit and divides it by its SD in the
    reference visit (ddof=1). All visits use these same two constants, so an
    effect on a score is in reference SD units. The function also orients each
    score: a higher score means a higher value of the hub feature of the module.

    Parameters
    ----------
    reducer : BaseModuleReducer
        A fitted module reducer with one score for each module, for example
        :class:`~eigenradiomics.reducers.WGCNAReducer` with
        ``n_module_components=1``, with any output setting (``set_output``);
        the function leaves that setting as it is.
    visits : mapping of str to pandas.DataFrame
        The samples x features table of each visit, for example
        ``{"baseline": X0, "followup": X1}``. Each table must have all the
        features of the reducer. The function ignores other columns.
    reference : str, optional
        The visit that sets the scale. The default is the first visit.
    catalog : FeatureCatalog or pandas.DataFrame, optional
        A feature catalog with a ``family_group`` column. It adds the column
        ``family_mix``.
    unassigned_label : default="grey"
        The label of the features in no module. These features give no score.

    Returns
    -------
    scores : dict of str to pandas.DataFrame
        The scores of each visit, with the index of its table. There is one
        column for each module, named M1, M2, ... by
        :func:`~eigenradiomics.plotting.rename_modules` (largest module first).
    modules : pandas.DataFrame
        One row for each module, in the order M1, M2, .... The columns are:

        - ``module``: the new name (M1, M2, ...).
        - ``label``: the label of the module in the reducer.
        - ``n_features``: the number of features in the module.
        - ``variance_explained``: the mean over the module features of the
          squared Pearson correlation with the score in the reference visit
          (the ``varExplained`` of WGCNA).
        - ``hub_feature``: the module feature with the largest absolute
          correlation with the score in the reference visit (the largest |kME|).
        - ``hub_kme``: the correlation of the hub feature with the oriented
          score. It is always positive.
        - ``sign``: the meaning of a higher score, for example
          ``"higher score: higher f03"``.
        - ``flipped``: True when the score is the negative of
          ``reducer.transform``.
        - ``score_mean`` and ``score_sd``: the mean and the SD (ddof=1) of the
          score of ``reducer.transform`` in the reference visit, the two
          constants of all visits (see :func:`module_weights`).
        - ``family_mix`` (with a *catalog* only): the number of module features
          in each family group, largest first, for example
          ``"Texture 12, Intensity 5, Morphology 1"``. A feature without a
          family group counts as ``"unknown"``.

        Each correlation uses the samples where the feature has a value.

    Raises
    ------
    ValueError
        If the reducer is not fitted, or gives more than one score for a
        module. If *visits* is empty, *reference* is not a visit, or a visit
        lacks a feature of the reducer. If a score does not vary in the
        reference visit.
    """
    if not hasattr(reducer, "module_labels_"):
        raise ValueError("the reducer is not fitted; call its fit method first.")
    if not visits:
        raise ValueError("visits is empty; give at least one visit.")
    reference = next(iter(visits)) if reference is None else reference
    if reference not in visits:
        raise ValueError(
            f"the reference {reference!r} is not a visit; the visits are {list(visits)}."
        )
    features = list(reducer.feature_names_in_)
    raw = {}
    for visit, X in visits.items():
        absent = pd.Index(features).difference(X.columns)
        if len(absent):
            raise ValueError(
                f"the visit {visit!r} lacks {len(absent)} feature(s) of the reducer, "
                f"e.g. {list(absent[:3])}."
            )
        # An array whatever the output setting of the reducer (set_output): a table
        # from transform="pandas" has the same columns in the same order.
        raw[visit] = np.asarray(reducer.transform(X[features]), dtype=float)
    if raw[reference].shape[1] != len(reducer.module_names_):
        raise ValueError(
            "module_scores needs one score for each module; fit the reducer with "
            "n_module_components=1."
        )

    labels = list(reducer.module_labels_)
    renamed = rename_modules(labels, unassigned_label=unassigned_label)
    names = dict(zip(labels, renamed, strict=True))
    modules = sorted(
        (label for label in names if label != unassigned_label),
        key=lambda label: int(names[label][1:]),
    )
    column = {label: j for j, label in enumerate(reducer.module_names_)}
    no_score = [label for label in modules if label not in column]
    if no_score:
        raise ValueError(f"the module(s) {no_score[:3]} give no score; check unassigned_label.")

    groups = None
    if catalog is not None:
        frame = (
            catalog.frame if isinstance(catalog, FeatureCatalog) else FeatureCatalog(catalog).frame
        )
        if "family_group" not in frame.columns:
            raise ValueError("the catalog has no family_group column.")
        groups = frame.set_index("feature")["family_group"]

    X_ref = visits[reference]
    constants, rows = {}, []
    for label in modules:
        score = raw[reference][:, column[label]]
        mean, sd = score.mean(), score.std(ddof=1)
        # A rounding error can give a constant score a tiny SD; one sample gives NaN.
        if not sd > 1e-12 * np.abs(score).max():
            raise ValueError(
                f"the score of module {names[label]} does not vary in the reference visit."
            )
        members = list(reducer.feature_names_in_[reducer.module_assignments_[label]])
        r = X_ref[members].corrwith(pd.Series(score, index=X_ref.index))
        hub = r.abs().idxmax()
        sign = -1.0 if r[hub] < 0 else 1.0
        constants[label] = (mean, sd, sign)
        row = {
            "module": names[label],
            "label": label,
            "n_features": len(members),
            "variance_explained": float((r**2).mean()),
            "hub_feature": hub,
            "hub_kme": abs(float(r[hub])),
            "sign": f"higher score: higher {hub}",
            "flipped": sign < 0,
            "score_mean": float(mean),
            "score_sd": float(sd),
        }
        if groups is not None:
            row["family_mix"] = _family_mix(members, groups)
        rows.append(row)

    scores = {
        visit: pd.DataFrame(
            {
                names[label]: sign * (raw[visit][:, column[label]] - mean) / sd
                for label, (mean, sd, sign) in constants.items()
            },
            index=X.index,
        )
        for visit, X in visits.items()
    }
    columns = ["module", "label", "n_features", "variance_explained", "hub_feature"]
    columns += ["hub_kme", "sign", "flipped", "score_mean", "score_sd"]
    columns += ["family_mix"] if groups is not None else []
    return scores, pd.DataFrame(rows, columns=columns)


def module_weights(reducer: Any, modules: pd.DataFrame) -> pd.DataFrame:
    """Export the weights of the module scores, to score new rows without the reducer.

    The score of module m for a row x is

        sign * (sum over its features of loading * (x - center) / scale - score_mean) / score_sd

    as ``reducer.transform`` and :func:`module_scores` compute it: a missing
    value takes the ``impute`` value of the reducer, or else counts as the
    centre of its feature. Save the table, for example as a CSV file, and
    score new rows with :func:`apply_module_weights`.

    Parameters
    ----------
    reducer : BaseModuleReducer
        The fitted module reducer of :func:`module_scores`.
    modules : pandas.DataFrame
        The second table of :func:`module_scores`.

    Returns
    -------
    pandas.DataFrame
        One row for each feature of each module, in the order M1, M2, ...:
        ``module``, ``feature``, ``center``, ``scale``, ``impute`` (missing
        when the reducer does not impute), ``loading`` (of the eigengene),
        ``score_mean`` and ``score_sd`` (of the reducer score in the reference
        visit) and ``sign`` (1, or -1 for a flipped score).
    """
    absent = {"module", "label", "flipped", "score_mean", "score_sd"} - set(modules.columns)
    if absent:
        raise ValueError(
            f"modules lacks the columns {sorted(absent)}; give the second table of module_scores."
        )
    names = np.asarray(reducer.feature_names_in_)
    impute = getattr(reducer, "impute_values_", None)
    if getattr(reducer, "missing_strategy", "raise") == "raise":
        impute = None
    parts = []
    for row in modules.itertuples():
        index = reducer.module_assignments_[row.label]
        features = names[index]
        loading = np.asarray(reducer.module_loadings_[row.label], dtype=float)
        parts.append(
            pd.DataFrame(
                {
                    "module": row.module,
                    "feature": features,
                    "center": reducer.module_centers_[row.label],
                    "scale": reducer.module_scales_[row.label],
                    "impute": np.nan if impute is None else np.asarray(impute)[index],
                    "loading": loading.reshape(len(features), -1)[:, 0],
                    "score_mean": row.score_mean,
                    "score_sd": row.score_sd,
                    "sign": -1.0 if row.flipped else 1.0,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def apply_module_weights(X: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Score new rows with the table of :func:`module_weights`: one column per module.

    The scores equal those of :func:`module_scores` for the same rows, in SD
    units of its reference visit, also after the table has gone through a CSV
    file.

    Parameters
    ----------
    X : pandas.DataFrame
        The new samples x features; it must have each feature of the table.
    weights : pandas.DataFrame
        The table of :func:`module_weights`.

    Returns
    -------
    pandas.DataFrame
        One column per module, in the order of the table, with the index of *X*.
    """
    absent = pd.Index(weights["feature"].unique()).difference(X.columns)
    if len(absent):
        raise ValueError(
            f"X lacks {len(absent)} feature(s) of the weights, e.g. {list(absent[:3])}."
        )
    scores = {}
    for module, part in weights.groupby("module", sort=False):
        values = X[list(part["feature"])].to_numpy(dtype=float)
        values = np.where(np.isnan(values), part["impute"].to_numpy(dtype=float), values)
        scaled = (values - part["center"].to_numpy(dtype=float)) / part["scale"].to_numpy(
            dtype=float
        )
        raw = np.nan_to_num(scaled, nan=0.0) @ part["loading"].to_numpy(dtype=float)
        first = part.iloc[0]
        scores[module] = first["sign"] * (raw - first["score_mean"]) / first["score_sd"]
    return pd.DataFrame(scores, index=X.index)


def _family_mix(features: Sequence[str], groups: pd.Series) -> str:
    """Count the features in each family group, largest first: "Texture 12, Intensity 5"."""
    counts = groups.reindex(features).fillna("unknown").value_counts()
    ordered = sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))
    return ", ".join(f"{group} {count}" for group, count in ordered)


def joint_exposure_test(
    followup: pd.DataFrame,
    exposure: pd.Series,
    *,
    baseline: pd.DataFrame | None = None,
    model: str = "ancova",
    tier: str | None = None,
    model_tiers: Mapping[str, Sequence[str]] | None = None,
    adjust_for: Sequence[str] | None = None,
    covariate_data: pd.DataFrame | None = None,
    modifier: pd.Series | None = None,
    modifier_labels: Mapping[Any, str] | None = None,
    term: Any = None,
) -> pd.DataFrame:
    """Test that an exposure has no effect on any outcome, in one robust Wald test.

    For each outcome column of *followup*, the function fits the model of
    :func:`~eigenradiomics.feature_models.compute_exposure_effects` in one
    tier: an OLS of the outcome on an intercept, the exposure, the baseline
    value of the outcome (``model="ancova"``) and the covariates of the tier.
    All fits use the samples that are complete for every outcome.

    The joint covariance of the exposure coefficients b = (b_1, ..., b_m) is a
    sandwich across the outcomes, as in seemingly unrelated regressions. The
    contribution of sample i to b_j is
    psi_ij = [(X_j'X_j)^-1 x_ij]_exposure * e_ij / (1 - h_ij) (HC3 type), with
    the residual e_ij and the leverage h_ij. Then V_jk = sum_i psi_ij psi_ik,
    and the Wald statistic W = b' V^-1 b has m degrees of freedom. For one
    outcome, V is the HC3 variance and W is the square of the HC3 t statistic.

    Parameters
    ----------
    followup : pandas.DataFrame
        One row per unit, one column per outcome, for example the follow-up
        scores of :func:`module_scores`.
    exposure : pandas.Series
        The numeric exposure of each unit (0/1 or continuous), aligned to
        *followup* by index.
    baseline : pandas.DataFrame, optional
        The baseline values of the same outcomes, aligned by index. The
        ``"ancova"`` and ``"change"`` models need them.
    model : {"ancova", "change", "followup"}
        The outcome model, as in ``compute_exposure_effects``.
    tier : str, optional
        The model tier to test. The default is the first tier.
    model_tiers, adjust_for, covariate_data : optional
        The covariate tiers and their data, as in ``compute_exposure_effects``.
    modifier, modifier_labels : optional
        An effect modifier and the names of its levels, as in
        ``compute_exposure_effects``. The test is then of one *term* of the
        modifier model, for each outcome from the design in which the term is
        one coefficient, so that for one outcome W is the square of the HC3 t
        of that term.
    term : optional
        With a *modifier*: ``"interaction"`` (the default, the difference of
        the effects of the two levels), or a level (its name, or 0 or 1) for
        the effect at that level.

    Returns
    -------
    pandas.DataFrame
        One row with these columns: ``tier`` (and ``term``, with a *modifier*),
        ``n_outcomes`` (m), ``n`` (the
        samples used), ``statistic`` (W), ``df`` (m), ``p_value`` (chi-square
        with m df), ``f_statistic`` (W / m), ``df_denominator`` (n - k, with k
        the number of columns of each design) and ``p_f`` (the upper tail of
        F(m, n - k)). The F test is more conservative in a small sample. For
        one outcome, ``p_f`` is the two-sided t p-value of
        ``compute_exposure_effects``.

    Raises
    ------
    ValueError
        For the input errors of ``compute_exposure_effects``, an unknown tier,
        fewer than k + 2 complete samples, a rank-deficient design, or a
        singular V.
    KeyError
        If a covariate column is not in *covariate_data*.
    """
    which, label = None, None
    if modifier is not None:
        names = _term_names(pd.Series(modifier), modifier_labels)
        lookup = {names[0]: 0, names[1]: 1, 0: 0, 1: 1, INTERACTION_TERM: INTERACTION_TERM}
        if term is not None and term not in lookup:
            raise ValueError(f"unknown term {term!r}; the terms are {list(names.values())}.")
        which = INTERACTION_TERM if term is None else lookup[term]
        label = names[which]
    tier, coef, contributions, k = _exposure_contributions(
        followup,
        exposure,
        baseline=baseline,
        model=model,
        tier=tier,
        model_tiers=model_tiers,
        adjust_for=adjust_for,
        covariate_data=covariate_data,
        modifier=modifier,
        which=which,
    )
    n, m = contributions.shape
    cov = contributions.T @ contributions
    if not np.isfinite(cov).all() or np.linalg.matrix_rank(cov) < m:
        raise ValueError(
            "the joint covariance of the exposure effects is singular or not finite; "
            "test fewer outcomes, or outcomes that are less alike."
        )
    statistic = float(coef @ np.linalg.solve(cov, coef))
    row = {
        "tier": tier,
        **({"term": label} if label is not None else {}),
        "n_outcomes": m,
        "n": n,
        "statistic": statistic,
        "df": m,
        "p_value": float(stats.chi2.sf(statistic, m)),
        "f_statistic": statistic / m,
        "df_denominator": n - k,
        "p_f": float(stats.f.sf(statistic / m, m, n - k)),
    }
    return pd.DataFrame([row])


def _exposure_contributions(
    followup: pd.DataFrame,
    exposure: pd.Series,
    *,
    baseline: pd.DataFrame | None,
    model: str,
    tier: str | None,
    model_tiers: Mapping[str, Sequence[str]] | None,
    adjust_for: Sequence[str] | None,
    covariate_data: pd.DataFrame | None,
    modifier: pd.Series | None = None,
    which: Any = None,
) -> tuple[str, NDArray, NDArray, int]:
    """Fit the OLS of each outcome on the samples complete for every outcome.

    The checks and the design are those of ``compute_exposure_effects``; with a
    *modifier*, the design of the term *which* (a level, 0 or 1, or the
    interaction). Returns the tier, the exposure coefficient (or the term) of
    each outcome (in raw units), the contribution of each sample to each
    coefficient (samples x outcomes), and the number of columns of each design.
    """
    if model not in ("ancova", "change", "followup"):
        raise ValueError(f"model must be 'ancova', 'change' or 'followup', got {model!r}.")
    if model != "followup" and baseline is None:
        raise ValueError(f"model={model!r} needs the baseline values.")
    if not isinstance(followup, pd.DataFrame) or followup.shape[1] == 0:
        raise ValueError("followup must be a pandas DataFrame with one column per outcome.")
    if baseline is not None:
        absent = followup.columns.difference(baseline.columns)
        if len(absent):
            raise ValueError(f"baseline lacks {len(absent)} outcome(s), e.g. {list(absent[:3])}.")
        baseline = _align(baseline, followup.index, "baseline")
    exposure = _align(pd.to_numeric(exposure, errors="raise"), followup.index, "exposure")

    tiers = _build_tiers(model_tiers, adjust_for)
    covariate_cols = sorted({col for cols in tiers.values() for col in cols})
    covariates = pd.DataFrame(index=followup.index)
    if covariate_cols:
        if covariate_data is None:
            raise ValueError("covariate_data is needed for covariate tiers.")
        missing = [col for col in covariate_cols if col not in covariate_data.columns]
        if missing:
            raise KeyError(f"covariate column(s) not found: {', '.join(missing[:5])}.")
        covariates = _align(covariate_data[covariate_cols], followup.index, "covariate data")
        covariates = covariates.apply(pd.to_numeric, errors="raise")
    tier = next(iter(tiers)) if tier is None else tier
    if tier not in tiers:
        raise ValueError(f"tier {tier!r} is not a model tier; the tiers are {list(tiers)}.")

    outcomes = followup
    if model == "change":
        outcomes = followup - baseline[followup.columns]  # type: ignore[index]
    outcomes = outcomes.apply(pd.to_numeric, errors="coerce")
    work = pd.concat([exposure.rename("__exposure__"), covariates[tiers[tier]]], axis=1)
    column, extra = "__exposure__", list[str]()
    if modifier is not None:  # the design in which the term is the coefficient of column 1
        modifier = _check_modifier(modifier, followup.index, {tier: tiers[tier]}, covariates)
        work = pd.concat([work, _modifier_columns(exposure, modifier)], axis=1)
        column, extra = _TERM_DESIGNS[which]
    parts = [outcomes, work]
    base = None
    if model == "ancova":
        base = baseline[followup.columns]  # type: ignore[index]
        base = base.apply(pd.to_numeric, errors="coerce")
        parts.append(base)
    complete = pd.concat(parts, axis=1).notna().all(axis=1)
    work = work[complete]

    terms = extra + (["__baseline__"] if base is not None else []) + list(tiers[tier])
    k = 2 + len(terms)
    if len(work) < k + 2:
        raise ValueError(
            f"the joint test needs at least {k + 2} samples that are complete for every "
            f"outcome; got {len(work)}."
        )
    coefs, contributions = [], []
    for col in followup.columns:
        subset = work if base is None else work.assign(__baseline__=base.loc[complete, col])
        design, sd = _design(subset, column, terms)
        if not np.isfinite(design).all() or np.linalg.matrix_rank(design) < k:
            raise ValueError(
                f"the design of outcome {col!r} is rank-deficient or not finite: the exposure "
                "is constant, or collinear with the other terms."
            )
        y = outcomes.loc[complete, col].to_numpy(dtype=float)
        pinv = np.linalg.pinv(design)  # row 1 holds [(X'X)^-1 x_i]_exposure for each sample i
        resid = y - design @ (pinv @ y)
        leverage = np.einsum("ij,ji->i", design, pinv)
        # The design scales the exposure by its SD; dividing by the SD gives raw units.
        coefs.append(pinv[1] @ y / sd)
        contributions.append(pinv[1] * resid / (1.0 - leverage) / sd)
    return tier, np.asarray(coefs), np.column_stack(contributions), k
