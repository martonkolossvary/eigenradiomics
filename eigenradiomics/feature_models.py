"""Per-feature outcome association models (volcano analysis).

For each radiomics feature, fits an outcome model (optionally adjusted for
clinical covariates) and collects the effect, confidence interval, p-value, and
Benjamini-Hochberg FDR into a tidy table — the input to a volcano plot and to the
clustered-heatmap annotation tracks.

Every model wraps a respected statistics package. Continuous outcomes use
statsmodels OLS with HC3 robust standard errors (MacKinnon & White, 1985);
survival uses lifelines Cox proportional hazards; binary uses statsmodels logistic
regression. When a cluster / repeated-measures identifier is given, each switches
to a mixed/clustered variant: an exact REML random-intercept model (continuous;
checked against statsmodels MixedLM), a marginal GEE
(default) or a conditional GLMM (statsmodels ``BinomialBayesMixedGLM``) (binary),
and lifelines cluster-robust Cox. :func:`plot_volcano` renders the results, and
:class:`FeatureAssociationResult` bridges to the clustered heatmap and to Excel.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from eigenradiomics._colors import outline_color
from eigenradiomics._features import resolve_analysis_features
from eigenradiomics._influence import most_influential_rows
from eigenradiomics._stats import _fdr_correct
from eigenradiomics._utils import _format_family_name, _save_figure
from eigenradiomics.catalog import FeatureCatalog
from eigenradiomics.dataset import RadiomicsDataset

if TYPE_CHECKING:
    from pathlib import Path

    import matplotlib.pyplot as plt

    from eigenradiomics.plotting import Bar, ColorRows, CorrPanel, Strip

_Frame = TypeVar("_Frame", pd.Series, pd.DataFrame)

#: Columns every fitted row carries (before FDR and catalog annotation).
_RESULT_FIELDS = (
    "model",
    "feature",
    "model_family",
    "outcome_type",
    "covariates",
    "coef",
    "effect",
    "effect_name",
    "se",
    "statistic",
    "p_value",
    "ci_low",
    "ci_high",
    "c_index",
    "n",
    "n_events",
    "n_missing",
    "status",
    "error",
    "warning",
)


@dataclass
class FeatureAssociationResult:
    """Result of :func:`compute_feature_associations`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per (model tier, feature): effect / CI / p-value / FDR, fit
        diagnostics (``n``, ``status``, ...), and catalog annotations. A
        modifier model of :func:`compute_exposure_effects` has one row per
        (tier, feature, ``term``); :meth:`for_term` takes the rows of one term.
    outcome_type : str
        ``"continuous"``, ``"binary"``, or ``"survival"``.
    tiers : list of str
        Model-tier names in order (e.g. ``["Univariable", "Adjusted"]``).
    residual_frames : dict of str to DataFrame, optional
        The residuals of each tier (samples x features), kept with
        ``keep_residuals=True``; see :meth:`residuals`.
    """

    table: pd.DataFrame
    outcome_type: str
    tiers: list[str]
    residual_frames: dict[str, pd.DataFrame] | None = field(default=None, repr=False)

    def residuals(self, tier: str | None = None) -> pd.DataFrame:
        """Return the residuals of the model of each feature in *tier*: samples x features.

        They are the residuals of the OLS fits of the table (the same design and
        the same complete cases), in the units of the outcome; a sample that a
        fit left out is NaN. The correlation of their columns is the
        correlation of the test statistics of the features, for example for
        the effective number of independent tests. Fit with
        ``keep_residuals=True`` (:func:`compute_feature_associations` or
        :func:`compute_exposure_effects`, a continuous outcome without
        *groups*).
        """
        if self.residual_frames is None:
            raise ValueError("this result kept no residuals; fit with keep_residuals=True.")
        tier = tier if tier is not None else self.tiers[0]
        if tier not in self.residual_frames:
            raise ValueError(f"unknown tier {tier!r}; available: {self.tiers}.")
        return self.residual_frames[tier].copy()

    def for_term(self, term: Any) -> FeatureAssociationResult:
        """Return the rows of one term of a modifier model, as a result of their own.

        The result has the tiers, the FDR (within each tier and term) and the
        catalog columns of this one, so that :func:`plot_volcano`,
        :func:`plot_forest`, the comparison figures and ``to_excel`` take it as
        they take any result.

        Parameters
        ----------
        term : str
            A value of the ``term`` column: a level name, or ``"interaction"``.
        """
        if "term" not in self.table.columns:
            raise ValueError("this result has no terms; fit a modifier model to get them.")
        known = list(dict.fromkeys(self.table["term"]))
        if term not in known:
            raise ValueError(f"unknown term {term!r}; the terms are {known}.")
        return replace(self, table=self.table[self.table["term"] == term].reset_index(drop=True))

    def terms_as_tiers(
        self, tier: str | None = None, terms: Sequence[Any] | None = None
    ) -> FeatureAssociationResult:
        """Return the terms of one tier as the tiers of a result.

        For example the two level terms of a modifier model become two tiers, so
        that :func:`~eigenradiomics.plot_volcano_grid` draws one row per level
        and one column per result. The ``model`` column holds the term, and the
        FDR stays the one of each tier and term.

        Parameters
        ----------
        tier : str, optional
            The model tier (default: the first).
        terms : sequence, optional
            The terms, in the order of the new tiers (default: all terms).
        """
        if "term" not in self.table.columns:
            raise ValueError("this result has no terms; fit a modifier model to get them.")
        tier = tier if tier is not None else self.tiers[0]
        if tier not in self.tiers:
            raise ValueError(f"unknown tier {tier!r}; available: {self.tiers}.")
        known = list(dict.fromkeys(self.table["term"]))
        chosen = list(terms) if terms is not None else known
        absent = [term for term in chosen if term not in known]
        if absent:
            raise ValueError(f"unknown term(s) {absent}; the terms are {known}.")
        rows = self.table[self.table["model"] == tier]
        table = pd.concat(
            [rows[rows["term"] == term].assign(model=str(term)) for term in chosen],
            ignore_index=True,
        )
        frames = self.residual_frames
        return replace(
            self,
            table=table,
            tiers=[str(term) for term in chosen],
            residual_frames=None if frames is None else {str(t): frames[tier] for t in chosen},
        )

    def top_hits(
        self,
        *,
        mode: str = "fdr",
        alpha: float = 0.05,
        per_panel: int | None = None,
        by: str | None = None,
        one_per: str | None = None,
    ) -> pd.DataFrame:
        """Return the most notable rows per model tier.

        Parameters
        ----------
        mode : {"fdr", "nominal", "ranked"}
            ``"fdr"`` keeps FDR-significant rows, ``"nominal"`` keeps p < ``alpha``,
            ``"ranked"`` keeps the lowest-p rows regardless of significance. Every
            mode keeps only rows with the status ``"ok"``.
        alpha : float
            Significance threshold for ``"fdr"`` / ``"nominal"``.
        per_panel : int, optional
            Cap on rows kept per tier (applied after sorting by p-value), or per
            tier and value of *by*.
        by : str, optional
            A column of the table, for example ``"family"``: *per_panel* then
            caps the rows of each of its values in a tier, for example the three
            lowest-p features of each family. The rows stay in the order of p.
        one_per : str, optional
            A column of the table, for example ``"feature_name"`` (the base
            feature without its bin setting): a tier keeps one row for each of
            its values, the one with the lowest p. A row without a value counts
            alone.
        """
        if mode not in ("fdr", "nominal", "ranked"):
            raise ValueError(f"mode must be 'fdr', 'nominal', or 'ranked', got {mode!r}.")
        _single_term(self)
        for name, column in (("by", by), ("one_per", one_per)):
            if column is not None and column not in self.table.columns:
                raise ValueError(f"{name} {column!r} is not a column of the table.")
        fitted = self.table[self.table["status"] == "ok"]
        if mode == "fdr":
            fitted = fitted[fitted["p_fdr"] < alpha]
        elif mode == "nominal":
            fitted = fitted[fitted["p_value"] < alpha]
        parts = []
        for _, group in fitted.groupby("model", sort=False):
            ordered = group.sort_values("p_value", kind="stable")
            if one_per is not None:  # the lowest p of each value; a row without one counts alone
                values = ordered[one_per].astype(object)
                ordered = ordered[~values.where(values.notna(), ordered["feature"]).duplicated()]
            if per_panel is not None and by is not None:
                ordered = ordered.groupby(by, sort=False, dropna=False).head(per_panel)
            elif per_panel is not None:
                ordered = ordered.head(per_panel)
            parts.append(ordered)
        if not parts:
            return fitted
        return pd.concat(parts, ignore_index=True)

    def _tier_value(self, tier: str | None, value: str) -> pd.Series:
        _single_term(self)
        tier = tier if tier is not None else self.tiers[0]
        if tier not in self.tiers:
            raise ValueError(f"unknown tier {tier!r}; available: {self.tiers}.")
        sub = self.table[self.table["model"] == tier].set_index("feature")
        return _value_column(sub, value).where(sub["status"].eq("ok"))

    def _tier_significant(self, tier: str | None, alpha: float) -> pd.Series:
        """Return True for each feature of *tier* with a fit and an FDR below *alpha*."""
        _single_term(self)
        sub = self.table[self.table["model"] == (tier or self.tiers[0])].set_index("feature")
        return sub["p_fdr"].lt(alpha) & sub["status"].eq("ok")

    def bar(
        self,
        tier: str | None = None,
        *,
        value: str = "neg_log10_p",
        title: str | None = None,
        reference: float | str | None = "auto",
        color: str = "by_module",
        symmetric: bool = False,
        alpha: float = 0.05,
        align: pd.DataFrame | pd.Series | None = None,
        fade: bool = False,
    ) -> Bar:
        """Return a heatmap :class:`~eigenradiomics.Bar` of a per-feature statistic.

        ``value`` is one of ``"neg_log10_p"``, ``"neg_log10_fdr"``,
        ``"signed_neg_log10_p"`` (``sign(coef) * -log10 p``, a signed Manhattan
        track), ``"log2_effect"``, ``"coef"``, ``"effect"``, ``"statistic"``. The bar
        (indexed by feature) drops straight into ``plot_clustered_heatmap(...,
        bottom=[bar])``. ``reference="fdr"`` draws the FDR cut of the tier: the
        ``-log10`` of the largest p-value with an FDR below *alpha* (no line when
        no feature passes). ``reference="auto"`` (the default) draws this cut for
        ``"neg_log10_p"`` and ``"signed_neg_log10_p"``, ``-log10(alpha)`` for
        ``"neg_log10_fdr"``, and no line for the other values.
        ``symmetric=True`` draws a signed track with the reference line on both
        sides. ``align`` turns each bar to its module's direction (see
        :class:`~eigenradiomics.Bar`): ``value="coef"`` with the module
        membership gives the aligned effect, which shows the direction, so the
        unsigned ``-log10 p`` track next to it does not need a sign.
        ``fade=True`` makes the bars with an FDR of *alpha* or more pale, and the
        block of the pale marks in the legend band reads "Not significant" over
        "FDR ≥ alpha" (see :class:`~eigenradiomics.Bar`).
        A row whose status is not ``"ok"`` (e.g. ``"not_converged"``) gives NaN.
        ``"log2_effect"`` is log2 of the odds or hazard ratio; it is NaN for a
        linear (continuous-outcome) beta. A p-value of 0 is clipped to the smallest
        positive float before ``-log10``.
        """
        from eigenradiomics.plotting import Bar

        series = self._tier_value(tier, value)
        label = title if title is not None else value
        if reference == "auto":
            p_values = ("neg_log10_p", "signed_neg_log10_p")
            reference = "fdr" if value in p_values else None
            if value == "neg_log10_fdr":
                reference = float(-np.log10(alpha))
        if reference == "fdr":
            table = self.table
            rows = table[table["model"].eq(tier or self.tiers[0]) & table["status"].eq("ok")]
            passed = rows.loc[rows["p_fdr"] < alpha, "p_value"]
            reference = float(-np.log10(passed.max())) if len(passed) else None
        elif isinstance(reference, str):
            raise ValueError(
                f"reference must be a number, None, 'fdr' or 'auto', got {reference!r}."
            )
        return Bar(
            series.rename(label),
            title=label,
            reference=reference,
            color=color,
            symmetric=symmetric,
            align=align,
            significant=self._tier_significant(tier, alpha) if fade else None,
            fade_label=f"Not significant (FDR ≥ {alpha:g})",
        )

    def matrix(self, *, value: str = "coef", tiers: Sequence[str] | None = None) -> pd.DataFrame:
        """Return a feature x model-tier matrix of *value* (for a heatmap ``CorrPanel``)."""
        tiers = list(tiers) if tiers is not None else self.tiers
        return pd.DataFrame({tier: self._tier_value(tier, value) for tier in tiers})

    def grouped_summary(
        self,
        by: str | Sequence[str] = "family",
        *,
        tier: str | None = None,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Summarize the features of one model tier per group, for example per family.

        Parameters
        ----------
        by : str or sequence of str
            Table column(s) that define the groups, for example ``"family"``,
            ``"family_group"`` or ``"feature_name"`` (one feature across its
            settings). Catalog columns are present when the result has a catalog.
        tier : str, optional
            The model tier (default: the first).
        alpha : float
            FDR threshold for a significant feature.

        Returns
        -------
        summary : pandas.DataFrame
            One row per group with ``n_features`` (rows with the status ``"ok"``),
            ``n_significant`` (FDR below *alpha*), ``share_significant``,
            ``n_positive`` and ``n_negative`` (significant rows by the sign of the
            effect), ``median_effect``, ``median_abs_effect``, ``min_p_value`` and
            ``min_p_fdr``, sorted by ``n_significant`` and then ``min_p_value``.
        """
        tier = tier if tier is not None else self.tiers[0]
        if tier not in self.tiers:
            raise ValueError(f"unknown tier {tier!r}; available: {self.tiers}.")
        columns = [by] if isinstance(by, str) else list(by)
        _single_term(self)
        absent = [column for column in columns if column not in self.table.columns]
        if absent:
            raise ValueError(f"column(s) not in the result table: {absent}.")
        rows = self.table[(self.table["model"] == tier) & (self.table["status"] == "ok")]
        significant = rows["p_fdr"] < alpha
        summary = (
            rows.assign(
                _significant=significant,
                _positive=significant & (rows["effect"] > 0),
                _negative=significant & (rows["effect"] < 0),
                _abs_effect=rows["effect"].abs(),
            )
            .groupby(columns, dropna=False)
            .agg(
                n_features=("feature", "size"),
                n_significant=("_significant", "sum"),
                n_positive=("_positive", "sum"),
                n_negative=("_negative", "sum"),
                median_effect=("effect", "median"),
                median_abs_effect=("_abs_effect", "median"),
                min_p_value=("p_value", "min"),
                min_p_fdr=("p_fdr", "min"),
            )
            .reset_index()
        )
        summary.insert(
            len(columns) + 2, "share_significant", summary["n_significant"] / summary["n_features"]
        )
        return summary.sort_values(
            ["n_significant", "min_p_value"], ascending=[False, True], ignore_index=True
        )

    def module_summary(
        self,
        cluster_labels: pd.Series,
        kme: pd.DataFrame | pd.Series,
        *,
        tier: str | None = None,
        alpha: float = 0.05,
        unassigned_label: Any = "grey",
    ) -> pd.DataFrame:
        """Summarize the features of one model tier per module.

        The aligned effect of a feature is ``coef * sign(kME)``: its effect in
        the direction of its module score (``coef`` is the beta, or the log odds
        or hazard ratio). Within a module, most aligned effects with one sign
        mean that the module moves as one.

        Parameters
        ----------
        cluster_labels : pandas.Series
            The module of each feature, indexed by feature name.
        kme : DataFrame or Series
            The module membership: the output of
            :func:`~eigenradiomics.compute_module_membership` (features x modules,
            with a column for each module), or the kME of each feature with its
            own module.
        tier : str, optional
            The model tier (default: the first).
        alpha : float, default=0.05
            FDR threshold for a significant feature.
        unassigned_label : default="grey"
            The label of the features in no module; their kME columns are empty.

        Returns
        -------
        summary : pandas.DataFrame
            One row per module, from the largest to the smallest, with the
            unassigned features last: ``module``, ``n_features`` (rows with the
            status ``"ok"``), ``n_significant`` (FDR below *alpha*),
            ``main_sign`` (+1 or -1, the sign of most aligned effects; +1 for a
            tie), ``n_main_sign``, ``share_main_sign``,
            ``median_aligned_effect``, ``hub_feature`` (the highest absolute kME)
            and ``hub_kme``.
        """
        from eigenradiomics.plotting import _module_order, _own_module_kme

        _single_term(self)
        tier = tier if tier is not None else self.tiers[0]
        if tier not in self.tiers:
            raise ValueError(f"unknown tier {tier!r}; available: {self.tiers}.")
        rows = self.table[(self.table["model"] == tier) & (self.table["status"] == "ok")]
        rows = rows.set_index("feature")
        labels = pd.Series(cluster_labels).reindex(rows.index).dropna()
        rows = rows.loc[labels.index]
        own = _own_module_kme(kme, labels, unassigned_label)
        aligned = rows["coef"] * np.sign(own)
        records = []
        for module in _module_order(labels, unassigned_label):
            members = labels.index[labels == module]
            values = aligned.loc[members].dropna()
            positive, negative = int((values > 0).sum()), int((values < 0).sum())
            main = 1 if positive >= negative else -1
            n_main = positive if main == 1 else negative
            strength = own.loc[members].abs()
            hub = strength.idxmax() if strength.notna().any() else None
            records.append(
                {
                    "module": module,
                    "n_features": len(members),
                    "n_significant": int((rows.loc[members, "p_fdr"] < alpha).sum()),
                    "main_sign": main if len(values) else np.nan,
                    "n_main_sign": n_main if len(values) else 0,
                    "share_main_sign": n_main / len(values) if len(values) else np.nan,
                    "median_aligned_effect": float(values.median()) if len(values) else np.nan,
                    "hub_feature": hub,
                    "hub_kme": float(own.loc[hub]) if hub is not None else np.nan,
                }
            )
        return pd.DataFrame(records)

    def to_excel(
        self,
        path: Any,
        *,
        top_hits_mode: str | None = "fdr",
        alpha: float = 0.05,
        per_panel: int | None = 50,
        tiers: str | Sequence[str] | None = None,
        flags: bool = False,
        sort_by: str | Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
        extra_sheets: Mapping[str, pd.DataFrame] | None = None,
    ) -> None:
        """Write the results to a styled Excel workbook.

        The default workbook has two sheets: ``associations`` (all rows of the
        table) and ``top_hits`` (see :meth:`top_hits`). The options make one
        clean sheet. They act in this order: keep the *tiers*, add the *flags*,
        find the top hits, sort by *sort_by*, then keep the *columns*.

        Parameters
        ----------
        path : str or Path
            The ``.xlsx`` file.
        top_hits_mode : {"fdr", "nominal", "ranked"} or None, default="fdr"
            The rows of the ``top_hits`` sheet (see :meth:`top_hits`). None
            writes no ``top_hits`` sheet.
        alpha : float, default=0.05
            The threshold of the top hits and of the flags.
        per_panel : int or None, default=50
            The maximum number of top-hits rows for each tier.
        tiers : str or sequence of str, optional
            The model tiers to write (default: all).
        flags : bool, default=False
            Add True/False columns after the last column. ``"FDR < {alpha}"``
            is True when ``p_fdr`` is below *alpha*. With the influence columns
            of ``leave_out_influential``, ``"robust to one patient"`` is True
            when ``p_fdr`` and ``p_fdr_without`` are below *alpha* and
            ``effect`` and ``effect_without`` have the same sign (the name says
            ``"2 patients"`` when the check left out two units). A flag that
            needs a missing value, for example of a failed fit, gets an empty
            cell.
        sort_by : str or sequence of str, optional
            The column(s) that sort the ``associations`` sheet, from low to
            high, with empty values last. ``"model"`` sorts in the order of the
            tiers.
        columns : sequence of str, optional
            The columns of the result sheets, in this order (default: all). The
            names of the flags are valid here.
        extra_sheets : mapping of str to DataFrame, optional
            More sheets, for example a Table 1. They come after the result
            sheets and get the same styling.

        Raises
        ------
        ValueError
            For an unknown tier or column, or an extra sheet with the name of a
            result sheet.
        """
        from eigenradiomics._excel import write_workbook

        table = self.table
        if tiers is not None:
            chosen = [tiers] if isinstance(tiers, str) else list(tiers)
            unknown = [tier for tier in chosen if tier not in self.tiers]
            if unknown:
                raise ValueError(f"unknown tier(s) {unknown}; available: {self.tiers}.")
            table = table[table["model"].isin(chosen)]
        if flags:
            table = _flag_columns(table, alpha)

        def known(names: list[str]) -> list[str]:
            absent = [name for name in names if name not in table.columns]
            if absent:
                raise ValueError(f"column(s) not in the result table: {absent}.")
            return names

        sheets = {"associations": table}
        if top_hits_mode is not None:
            sheets["top_hits"] = replace(self, table=table).top_hits(
                mode=top_hits_mode, alpha=alpha, per_panel=per_panel
            )
        if sort_by is not None:
            order = {tier: i for i, tier in enumerate(self.tiers)}
            sheets["associations"] = table.sort_values(
                known([sort_by] if isinstance(sort_by, str) else list(sort_by)),
                kind="stable",
                key=lambda values: values.map(order) if values.name == "model" else values,
            )
        if columns is not None:
            names = known(list(columns))
            sheets = {name: frame[names] for name, frame in sheets.items()}
        for name, frame in (extra_sheets or {}).items():
            if name.lower() in ("associations", "top_hits"):
                raise ValueError(f"the extra sheet {name!r} has the name of a result sheet.")
            sheets[name] = frame
        write_workbook(sheets, path)


def _fit_ols_hc3(y: NDArray, design: NDArray, feature_idx: int) -> dict[str, Any]:
    """OLS with HC3 heteroskedasticity-robust inference for one coefficient.

    Wraps :class:`statsmodels.regression.linear_model.OLS` fitted with
    ``cov_type="HC3", use_t=True``. HC3 is the MacKinnon & White (1985)
    heteroskedasticity-consistent ("sandwich") covariance, recommended for small
    samples; ``use_t`` uses the t(n - k) reference distribution for the p-value and
    confidence interval. See statsmodels ``OLSResults.get_robustcov_results``.
    """
    sm = _import_statsmodels()
    n, k = design.shape
    if n < k + 2:
        return {"status": "not_enough_degrees_of_freedom"}
    try:
        res = sm.OLS(y, design).fit(cov_type="HC3", use_t=True)
    except Exception as exc:  # pragma: no cover - rank-deficient / numerical failure
        return {"status": "fit_failed", "error": _clean_error(exc)}
    conf = np.asarray(res.conf_int())
    return {
        "status": "ok",
        "model_family": "ols_hc3",
        "coef": float(res.params[feature_idx]),
        "effect": float(res.params[feature_idx]),
        "effect_name": "beta",
        "se": float(res.bse[feature_idx]),
        "statistic": float(res.tvalues[feature_idx]),
        "p_value": float(res.pvalues[feature_idx]),
        "ci_low": float(conf[feature_idx, 0]),
        "ci_high": float(conf[feature_idx, 1]),
        "n": int(n),
        "_resid": np.asarray(res.resid, dtype=float),
    }


def _keep_residuals(
    fit: dict, keep: dict[str, dict[Any, pd.Series]] | None, tier: str, feature: Any
) -> None:
    """Take the residuals out of *fit* (never into the table); keep them when asked."""
    resid = fit.pop("_resid", None)
    if keep is not None and resid is not None:
        keep.setdefault(tier, {})[feature] = resid


def _residual_frames(
    keep: dict[str, dict[Any, pd.Series]] | None,
    tiers: Sequence[str],
    index: pd.Index,
    features: Sequence[Any],
) -> dict[str, pd.DataFrame] | None:
    """The kept residuals of each tier as samples x features: NaN where a fit left a sample,
    and a NaN column for a feature without a fit."""
    if keep is None:
        return None
    return {
        tier: pd.DataFrame(keep.get(tier, {}), index=index).reindex(columns=list(features))
        for tier in tiers
    }


@dataclass(frozen=True)
class _OutcomeSpec:
    outcome_type: str
    outcome_cols: list[str]
    groups_col: str | None
    mixed_method: str
    penalizer: float
    min_events: int
    min_unique: int


def _import_lifelines() -> Any:
    try:
        from lifelines import CoxPHFitter
    except ImportError as exc:
        raise ImportError(
            "survival models require the optional 'lifelines' dependency "
            "(`pip install eigenradiomics[survival]`)."
        ) from exc
    return CoxPHFitter


def _import_statsmodels() -> Any:
    try:
        import statsmodels.api as sm
    except ImportError as exc:
        raise ImportError(
            "binary / mixed models require the optional 'statsmodels' dependency "
            "(`pip install eigenradiomics[modeling]`)."
        ) from exc
    return sm


def _clean_error(exc: Exception) -> str:
    import re

    return re.sub(r"\s+", " ", str(exc)).strip()[:300]


def _watched_fit(fit: Callable[[], Any]) -> tuple[Any, str, str]:
    """Run *fit*; return its result, the failure text, and the note text.

    A failure means the fit did not converge: a ConvergenceWarning, a
    PerfectSeparationWarning, or the ``fit_vb`` text "did not converge" (a plain
    UserWarning). A note is a HessianInversionWarning: the fit converged, but the
    caller can filter on it.
    The table keeps both texts, so this function does not show those warnings. It
    shows each other warning again.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fit()
    failures, notes = [], []
    for item in caught:
        names = {cls.__name__ for cls in item.category.__mro__}
        text = str(item.message)
        if "HessianInversionWarning" in names:
            notes.append(text)
        elif names & {"ConvergenceWarning", "PerfectSeparationWarning"} or (
            "did not converge" in text
        ):
            failures.append(text)
        else:
            warnings.warn(item.message, stacklevel=2)
    return res, "; ".join(dict.fromkeys(failures)), "; ".join(dict.fromkeys(notes))


def _converged(res: Any) -> bool:
    """Read the convergence flags of a statsmodels result (True when it has none)."""
    retvals = getattr(res, "mle_retvals", None) or {}
    return bool(getattr(res, "converged", True)) and bool(retvals.get("converged", True))


def _mark_convergence(fit: dict, converged: bool, failed: str, noted: str) -> dict:
    """Record the note text, and set "not_converged" when the optimizer failed.

    A failed fit keeps its estimates, and ``error`` gets the failure text.
    """
    fit["warning"] = " ".join(noted.split())[:300]
    if failed or not converged:
        fit["status"] = "not_converged"
        fit["error"] = " ".join(failed.split())[:300] or "the optimizer did not converge."
    return fit


def _design(
    subset: pd.DataFrame, feature: str, covariates: Sequence[str]
) -> tuple[NDArray, float]:
    """[intercept, feature, *covariates] design matrix; the feature is column 1.

    Each column after the intercept is centred and divided by its SD. Without this,
    a large gap in column units (e.g. 1e-12 vs 1e6) makes the statsmodels
    pseudo-inverse drop small singular values and gives a wrong fit. The second
    value is the feature SD: divide a feature coef, SE, or CI limit by it to get
    raw units. The t/z statistic and the p-value do not change.
    """
    raw = subset[[feature, *covariates]].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):  # an inf value gives NaN; the fit then fails
        sd = raw.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        scaled = (raw - raw.mean(axis=0)) / sd
    return np.column_stack([np.ones(len(subset)), scaled]), float(sd[0])


def _to_raw_units(fit: dict, sd: float) -> dict:
    """Divide the feature coef, effect, SE, and CI of a linear fit by the feature SD."""
    for key in ("coef", "effect", "se", "ci_low", "ci_high"):
        if key in fit:
            fit[key] /= sd
    return fit


def _ratio_result(family: str, coef: float, se: float, p: float, lo: float, hi: float) -> dict:
    """Result row for a ratio effect (HR/OR) on the exp scale."""
    return {
        "status": "ok",
        "model_family": family,
        "coef": coef,
        "effect": float(np.exp(coef)),
        "effect_name": "HR" if family.startswith("cox") else "OR",
        "se": se,
        "statistic": coef / se if se > 0 else np.nan,
        "p_value": p,
        "ci_low": float(np.exp(lo)),
        "ci_high": float(np.exp(hi)),
    }


def _fit_cox(
    subset: pd.DataFrame, feature: str, covariates: Sequence[str], spec: _OutcomeSpec
) -> dict:
    """Cox proportional-hazards model via lifelines ``CoxPHFitter``.

    With a cluster identifier, uses lifelines' cluster-robust sandwich standard
    errors (``cluster_col`` + ``robust=True``). Reports the hazard ratio exp(coef)
    and Harrell's concordance index.
    """
    cox_cls = _import_lifelines()
    time_col, event_col = spec.outcome_cols
    keep = [time_col, event_col, feature, *covariates]
    fit_kwargs = {"duration_col": time_col, "event_col": event_col, "show_progress": False}
    family = "cox"
    if spec.groups_col:
        keep = [*keep, spec.groups_col]
        fit_kwargs["cluster_col"] = spec.groups_col
        fit_kwargs["robust"] = True
        family = "cox_clustered"
    try:
        cph = cox_cls(penalizer=spec.penalizer)
        _, failed, noted = _watched_fit(lambda: cph.fit(subset[keep], **fit_kwargs))
        row = cph.summary.loc[feature]
    except Exception as exc:
        return {"status": "fit_failed", "error": _clean_error(exc)}
    result = _ratio_result(
        family,
        float(row["coef"]),
        float(row["se(coef)"]),
        float(row["p"]),
        np.log(float(row["exp(coef) lower 95%"])),
        np.log(float(row["exp(coef) upper 95%"])),
    )
    result["statistic"] = float(row["z"])
    result["c_index"] = float(cph.concordance_index_)
    return _mark_convergence(result, True, failed, noted)  # lifelines has only warnings


def _fit_binary(
    subset: pd.DataFrame, feature: str, covariates: Sequence[str], spec: _OutcomeSpec
) -> dict:
    """Logistic regression via statsmodels ``Logit``.

    With a cluster identifier, fits a marginal (population-averaged) GEE logit
    (statsmodels ``GEE`` with a Binomial family and exchangeable working
    correlation; Liang & Zeger, 1986; the default), or a conditional
    random-intercept GLMM when ``mixed_method="glmm"``. Reports the odds ratio
    exp(coef).
    """
    if spec.groups_col and spec.mixed_method == "glmm":
        return _fit_glmm(subset, feature, covariates, spec)
    sm = _import_statsmodels()
    y = subset[spec.outcome_cols[0]].to_numpy(dtype=float)
    design, sd = _design(subset, feature, covariates)
    try:
        if spec.groups_col:
            model = sm.GEE(
                y,
                design,
                groups=subset[spec.groups_col].to_numpy(),
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            )
            family = "gee_logit"
        else:
            model = sm.Logit(y, design)
            family = "logit"
        res, failed, noted = _watched_fit(
            lambda: model.fit(disp=0) if family == "logit" else model.fit()
        )
        params, bse, pvals = np.asarray(res.params), np.asarray(res.bse), np.asarray(res.pvalues)
        conf = np.asarray(res.conf_int())
    except Exception as exc:
        return {"status": "fit_failed", "error": _clean_error(exc)}
    fit = _ratio_result(
        family,
        float(params[1]) / sd,
        float(bse[1]) / sd,
        float(pvals[1]),
        float(conf[1, 0]) / sd,
        float(conf[1, 1]) / sd,
    )
    return _mark_convergence(fit, _converged(res), failed, noted)


def _fit_glmm(
    subset: pd.DataFrame, feature: str, covariates: Sequence[str], spec: _OutcomeSpec
) -> dict:
    """Conditional (subject-specific) logistic GLMM with a per-cluster random
    intercept via statsmodels ``BinomialBayesMixedGLM`` (``fit_vb`` variational
    Bayes posterior); the fixed-effect posterior mean/SD give a Wald z, p, and
    odds ratio.

    The variational posterior SD is not a frequentist standard error. The p-value
    is an approximate Bayesian value and it is anti-conservative (too small). The
    fit uses the scaled design of :func:`_design`. In raw units, a feature with a
    large SD makes ``fit_vb`` stall at OR 1 and p 1.
    """
    _import_statsmodels()
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    design, scale = _design(subset, feature, covariates)
    names = ["x", *(f"c{i}" for i in range(len(covariates)))]
    safe = pd.DataFrame(design[:, 1:], columns=names)
    safe["y"] = subset[spec.outcome_cols[0]].to_numpy(dtype=float)
    safe["g"] = subset[spec.groups_col].to_numpy()
    rhs = " + ".join(names)
    try:
        model = BinomialBayesMixedGLM.from_formula(f"y ~ {rhs}", {"g": "0 + C(g)"}, safe)
        res, failed, noted = _watched_fit(model.fit_vb)
        idx = list(res.model.fep_names).index("x")
        coef, sd = float(res.fe_mean[idx]), float(res.fe_sd[idx])
    except Exception as exc:
        return {"status": "fit_failed", "error": _clean_error(exc)}
    z = coef / sd if sd > 0 else np.nan
    p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    lo, hi = (coef - 1.96 * sd) / scale, (coef + 1.96 * sd) / scale
    fit = _ratio_result("glmm", coef / scale, sd / scale, p, lo, hi)
    return _mark_convergence(fit, True, failed, noted)  # fit_vb has only a warning


def _reml_random_intercept(y: NDArray, design: NDArray, groups: NDArray) -> dict[str, Any]:
    """Exact REML fit of ``y = X b + u[group] + e`` with one random intercept per group.

    The profile REML log-likelihood depends on one ratio, ``gamma = tau2 / sigma2``.
    With ``V = I + gamma Z Z'`` (one block per group), ``V^-1`` and ``log|V|`` have
    closed forms per group, so each evaluation is exact. The function searches
    ``gamma`` on a log grid, refines the best point with a bounded Brent step, and
    also tests ``gamma = 0``. Inference uses the z reference, as statsmodels
    ``MixedLM`` does: ``Var(b) = sigma2 (X' V^-1 X)^-1``.

    statsmodels 0.14 ``MixedLM`` can stop at ``gamma = 0`` when the REML maximum
    is above 0, and it then returns other fixed effects than the pooled fit.
    This search does not depend on a start value or on the platform.
    """
    from scipy.optimize import minimize_scalar

    codes = pd.factorize(groups)[0]
    n_groups = int(codes.max()) + 1
    n, p = design.shape
    sizes = np.bincount(codes, minlength=n_groups).astype(float)
    sum_x = np.zeros((n_groups, p))
    np.add.at(sum_x, codes, design)
    sum_y = np.bincount(codes, weights=y, minlength=n_groups)
    xtx, xty, yty = design.T @ design, design.T @ y, float(y @ y)

    def parts(gamma: float) -> tuple[NDArray, NDArray, float, float]:
        shrink = gamma / (1.0 + gamma * sizes)  # V^-1 = I - shrink_g 11' per group
        xvx = xtx - (sum_x * shrink[:, None]).T @ sum_x
        xvy = xty - sum_x.T @ (shrink * sum_y)
        beta = np.linalg.solve(xvx, xvy)
        quad = yty - float((shrink * sum_y**2).sum()) - float(xvy @ beta)  # y' P y
        return xvx, beta, quad, float(np.log1p(gamma * sizes).sum())

    def neg_loglik(log_gamma: float) -> float:
        xvx, _, quad, logdet_v = parts(float(np.exp(log_gamma)) if log_gamma > -np.inf else 0.0)
        if quad <= 0:
            return np.inf
        return float(0.5 * ((n - p) * np.log(quad) + logdet_v + np.linalg.slogdet(xvx)[1]))

    grid = np.linspace(np.log(1e-8), np.log(1e4), 49)
    values = np.array([neg_loglik(t) for t in grid])
    best = int(np.argmin(values))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    refined = minimize_scalar(neg_loglik, bounds=(lo, hi), method="bounded")
    log_gamma = float(refined.x) if refined.fun < values[best] else float(grid[best])
    gamma = float(np.exp(log_gamma))
    # gamma = 0 wins ties (the likelihood is flat when every group has one row).
    if neg_loglik(-np.inf) <= neg_loglik(log_gamma):
        gamma = 0.0
    xvx, beta, quad, _ = parts(gamma)
    sigma2 = quad / (n - p)
    se = np.sqrt(np.diag(np.linalg.inv(xvx)) * sigma2)
    return {"beta": beta, "se": se, "gamma": gamma, "sigma2": sigma2}


def _fit_continuous(
    subset: pd.DataFrame, feature: str, covariates: Sequence[str], spec: _OutcomeSpec
) -> dict:
    """Linear association: an exact REML random-intercept model (see
    :func:`_reml_random_intercept`) for clustered data, otherwise OLS with HC3
    robust SE (see :func:`_fit_ols_hc3`).
    """
    design, sd = _design(subset, feature, covariates)
    y = subset[spec.outcome_cols[0]].to_numpy(dtype=float)
    if not spec.groups_col:
        fit = _to_raw_units(_fit_ols_hc3(y, design, feature_idx=1), sd)
        if "_resid" in fit:  # the residuals of the complete cases, by sample
            fit["_resid"] = pd.Series(fit["_resid"], index=subset.index)
        return fit
    if len(y) <= design.shape[1]:
        return {"status": "not_enough_degrees_of_freedom"}
    try:
        res = _reml_random_intercept(y, design, subset[spec.groups_col].to_numpy())
    except (np.linalg.LinAlgError, ValueError) as exc:
        return {"status": "fit_failed", "error": _clean_error(exc)}
    coef, se = float(res["beta"][1]), float(res["se"][1])
    z = coef / se if se > 0 else np.nan
    half = float(stats.norm.ppf(0.975)) * se
    fit = {
        "status": "ok",
        "model_family": "mixedlm",
        "coef": coef,
        "effect": coef,
        "effect_name": "beta",
        "se": se,
        "statistic": z,
        "p_value": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
        "ci_low": coef - half,
        "ci_high": coef + half,
        "warning": (
            "the REML random-intercept variance is 0, so the fixed effect equals the "
            "pooled fit (common with few rows per cluster)"
            if res["gamma"] == 0.0
            else ""
        ),
    }
    return _to_raw_units(fit, sd)


def _fit_feature(
    work: pd.DataFrame, feature: str, covariates: Sequence[str], spec: _OutcomeSpec
) -> dict:
    """Complete-case fit for one feature in one tier, dispatched by outcome type."""
    model_cols = [*spec.outcome_cols, feature, *covariates]
    subset = work[model_cols].apply(pd.to_numeric, errors="coerce")
    if spec.groups_col:
        subset[spec.groups_col] = work[spec.groups_col].to_numpy()
    subset = subset.dropna()
    base = {"n": int(len(subset)), "n_events": np.nan, "n_missing": int(len(work) - len(subset))}
    if subset.empty:
        return {**base, "status": "no_complete_cases"}
    if subset[feature].nunique() < spec.min_unique:
        return {**base, "status": "constant_feature"}
    # statsmodels uses a pseudo-inverse, so a rank-deficient design gives a wrong
    # fit with no error. The scaled design makes the rank test free of units.
    design, _ = _design(subset, feature, covariates)
    # An inf value stops the SVD; the fitter then reports it as "fit_failed".
    testable = len(design) >= design.shape[1] and np.isfinite(design).all()
    if testable and np.linalg.matrix_rank(design) < design.shape[1]:
        return {
            **base,
            "status": "collinear",
            "error": "the feature and covariates are collinear (rank-deficient design).",
        }

    if spec.outcome_type == "survival":
        base["n_events"] = int(subset[spec.outcome_cols[1]].sum())
        if base["n_events"] < spec.min_events:
            return {**base, "status": "no_events"}
        fit = _fit_cox(subset, feature, covariates, spec)
    elif spec.outcome_type == "binary":
        outcome_values = subset[spec.outcome_cols[0]]
        base["n_events"] = int(outcome_values.sum())
        if outcome_values.nunique() < 2 or base["n_events"] < spec.min_events:
            return {**base, "status": "no_events"}
        fit = _fit_binary(subset, feature, covariates, spec)
    else:
        fit = _fit_continuous(subset, feature, covariates, spec)

    fit["n_missing"] = base["n_missing"]
    fit.setdefault("n", base["n"])
    fit.setdefault("n_events", base["n_events"])
    return fit


def _resolve_outcome(
    X: pd.DataFrame | RadiomicsDataset,
    outcome: Any,
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """Resolve the outcome to a frame of outcome columns + an inferred type."""
    if outcome is None:
        if not isinstance(X, RadiomicsDataset):
            raise ValueError("outcome is required unless X is a RadiomicsDataset with a design.")
        outcome = X.y()
        if outcome is None:
            raise ValueError(
                "the RadiomicsDataset has no outcome; set a 'target' or 'time'/'event' "
                "study-design role, or pass outcome= explicitly."
            )
    if isinstance(outcome, str):
        outcome = data[outcome]
    if isinstance(outcome, pd.Series):
        return outcome.to_frame(name="__outcome__"), "binary_or_continuous"
    if isinstance(outcome, pd.DataFrame):
        return outcome, "survival"
    raise TypeError(
        f"outcome must be a Series, DataFrame, or column name; got {type(outcome).__name__}."
    )


def _infer_outcome_type(outcome_frame: pd.DataFrame) -> str:
    if outcome_frame.shape[1] >= 2:
        return "survival"
    values = pd.to_numeric(outcome_frame.iloc[:, 0], errors="coerce").dropna()
    return "binary" if values.nunique() <= 2 else "continuous"


def compute_feature_associations(
    X: pd.DataFrame | RadiomicsDataset,
    outcome: Any = None,
    *,
    outcome_type: str = "auto",
    model_tiers: Mapping[str, Sequence[str]] | None = None,
    adjust_for: Sequence[str] | None = None,
    covariate_data: pd.DataFrame | None = None,
    groups: Any = None,
    mixed_method: str = "gee",
    penalizer: float = 0.0,
    min_events: int = 1,
    catalog: FeatureCatalog | pd.DataFrame | None = None,
    features: Any = None,
    min_unique: int = 2,
    keep_residuals: bool = False,
) -> FeatureAssociationResult:
    """Model each feature against an outcome, with optional clinical adjustment.

    Parameters
    ----------
    X : DataFrame or RadiomicsDataset
        Feature matrix (samples x features). A :class:`RadiomicsDataset` also
        supplies the outcome (study-design roles), catalog, and covariate source.
        The outcome, covariate, and group columns are never modelled as features.
    outcome : Series, DataFrame, column name, or None
        Continuous/binary outcome (Series or column), survival ``[time, event]``
        (2-column DataFrame), or ``None`` to take it from the dataset's design.
        A binary outcome with two levels other than 0/1 (e.g. 1/2, or text such
        as "no"/"yes") is mapped in sorted order: the lower level becomes 0 and the
        higher level becomes 1 (the event), so the OR is for the higher level. Text
        levels sort as strings. A Series or DataFrame outcome is aligned to *X* by
        index; its index must be unique and cover every sample of *X*.
    outcome_type : {"auto", "continuous", "binary", "survival"}
        Outcome family; ``"auto"`` infers it (2 columns -> survival, <=2 unique
        values -> binary, else continuous).
    model_tiers : mapping, optional
        ``{tier_name: [covariate columns]}`` fitted in parallel. Defaults to a
        ``"Univariable"`` tier plus an ``"Adjusted"`` tier when *adjust_for* is set.
    adjust_for : sequence of str, optional
        Convenience covariate list for a single adjusted tier. Covariates must be
        numeric; a text column raises ``ValueError`` (encode it first, e.g. with
        ``pandas.get_dummies(..., drop_first=True)``). A tier whose design is
        rank-deficient (collinear covariates) gets the status ``"collinear"``.
    covariate_data : DataFrame, optional
        Where covariate columns live when *X* is a bare feature DataFrame
        (defaults to the dataset metadata, or *X* itself). It is aligned to *X* by
        index; its index must be unique and cover every sample of *X*.
    groups : Series, array-like, or column name, optional
        Cluster / repeated-measures identifier (it must not also be a covariate).
        When given, the engine switches to a mixed/clustered variant: an exact
        REML random-intercept model (continuous), GEE or GLMM (binary), and
        cluster-robust Cox (survival). A
        Series is aligned to *X* by index (the index must be unique and cover every
        sample); an array or list is aligned by position and must have one value
        per sample.
    mixed_method : {"gee", "glmm"}
        Mixed binary model when *groups* is given: ``"gee"`` (default) is a
        cluster-robust marginal GEE logit. ``"glmm"`` is a random-intercept GLMM
        fitted by variational Bayes; its p-values use the posterior SD as a Wald
        SE, so they are approximate Bayesian values and anti-conservative.
    penalizer : float
        Optional Cox ridge penalizer for convergence support.
    min_events : int
        Minimum events required to fit a survival/binary model (else ``no_events``).
        For a binary outcome, an event is an outcome of 1.
    catalog : FeatureCatalog or DataFrame, optional
        Adds ``family`` / ``family_group`` (and any other catalog columns).
    features : optional
        Pictologics-style selectors to restrict which columns are modelled.
    min_unique : int
        Minimum distinct feature values required to fit (else ``constant_feature``).
    keep_residuals : bool, default=False
        Keep the residuals of each OLS fit (a continuous outcome without
        *groups*); :meth:`FeatureAssociationResult.residuals` returns them, as
        samples x features for one tier.

    Returns
    -------
    FeatureAssociationResult
        The ``status`` column is ``"ok"`` for a usable fit. ``"not_converged"``
        means the optimizer reported no convergence, or emitted a
        ConvergenceWarning (but not the boundary note), a PerfectSeparationWarning,
        or the GLMM ``fit_vb`` text "did not converge". Such a row keeps its
        estimates, and ``error`` holds the warning text. It stays in the BH/FDR
        family, so the family does not depend on fit diagnostics. ``top_hits``,
        ``bar``, ``matrix``, and the plots use only ``"ok"`` rows.

        The ``warning`` column (an empty string when there is none) records a note
        that keeps the status ``"ok"``: a HessianInversionWarning, or a clustered
        continuous fit whose REML random-intercept variance is 0. Such fits are
        common with few rows per cluster; the fixed effect then equals the pooled
        fit, and its model-based SE does not allow for within-cluster correlation.
    """
    if isinstance(X, RadiomicsDataset):
        feature_matrix = X.features
        data = X.data
        if catalog is None:
            catalog = X.catalog
    else:
        feature_matrix = X
        data = covariate_data if covariate_data is not None else X

    if mixed_method not in ("glmm", "gee"):
        raise ValueError(f"mixed_method must be 'glmm' or 'gee', got {mixed_method!r}.")

    outcome_frame, _ = _resolve_outcome(X, outcome, data)
    outcome_frame = _align(outcome_frame, feature_matrix.index, "outcome")
    resolved_type = _infer_outcome_type(outcome_frame) if outcome_type == "auto" else outcome_type
    if resolved_type not in ("continuous", "binary", "survival"):
        raise ValueError(
            f"outcome_type must be continuous/binary/survival, got {resolved_type!r}."
        )

    if resolved_type == "binary":
        outcome_frame = _binary_to_01(outcome_frame)

    tiers = _build_tiers(model_tiers, adjust_for)
    covariate_cols = sorted({col for cols in tiers.values() for col in cols})
    missing = [col for col in covariate_cols if col not in data.columns]
    if missing:
        raise KeyError(f"covariate column(s) not found: {', '.join(missing[:5])}.")
    text_cols = [
        col
        for col in covariate_cols
        if (pd.to_numeric(data[col], errors="coerce").isna() & data[col].notna()).any()
    ]
    if text_cols:
        raise ValueError(
            f"covariate column(s) are not numeric: {', '.join(text_cols[:5])}. Encode them "
            "as numbers first (e.g. with pandas.get_dummies(..., drop_first=True))."
        )

    # Resolve the clustering/repeated-measures identifier (column name or array).
    groups_col: str | None = None
    groups_series: pd.Series | None = None
    if isinstance(X, RadiomicsDataset) and groups is None and X.design.group:
        groups = X.design.group
    if groups is not None:
        if isinstance(groups, str):
            groups_col = groups
            groups_series = _align(data[groups], feature_matrix.index, "groups column")
        else:
            groups_col = "__groups__"
            groups_series = _align_groups(groups, feature_matrix.index)
    if isinstance(groups, str) and groups in covariate_cols:
        raise ValueError(
            f"column {groups!r} is both the group and a covariate. Remove it from the "
            "covariates; the group term already models the clustering."
        )

    # The outcome, covariate, and group columns are never features.
    roles = set(covariate_cols)
    if isinstance(groups, str):
        roles.add(groups)
    if isinstance(outcome, str):
        roles.add(outcome)
    elif isinstance(outcome, pd.Series):
        roles.add(outcome.name)
    elif isinstance(outcome, pd.DataFrame):
        roles.update(outcome.columns)
    feature_names = [
        name
        for name in resolve_analysis_features(feature_matrix, features=features)
        if name not in roles
    ]
    if not feature_names:
        raise ValueError("no feature columns to model.")

    outcome_cols = list(outcome_frame.columns)
    # Every frame has the index of X, so the concat adds no rows and n_missing
    # counts only the samples of X.
    frames = [feature_matrix[feature_names], outcome_frame]
    if covariate_cols:
        frames.append(_align(data[covariate_cols], feature_matrix.index, "covariate data"))
    if groups_series is not None:
        frames.append(groups_series.rename(groups_col).to_frame())
    work = pd.concat(frames, axis=1)

    spec = _OutcomeSpec(
        outcome_type=resolved_type,
        outcome_cols=outcome_cols,
        groups_col=groups_col,
        mixed_method=mixed_method,
        penalizer=penalizer,
        min_events=min_events,
        min_unique=min_unique,
    )

    if keep_residuals and (resolved_type != "continuous" or spec.groups_col):
        raise ValueError(
            "keep_residuals works with OLS fits: a continuous outcome without groups."
        )
    kept: dict[str, dict[Any, pd.Series]] | None = {} if keep_residuals else None
    rows = []
    for tier_name, tier_covariates in tiers.items():
        for feature in feature_names:
            fit = _fit_feature(work, feature, list(tier_covariates), spec)
            _keep_residuals(fit, kept, tier_name, feature)
            rows.append(
                {
                    "model": tier_name,
                    "feature": feature,
                    "outcome_type": resolved_type,
                    "covariates": ", ".join(tier_covariates),
                    "error": "",
                    "warning": "",
                    **fit,
                }
            )

    table = pd.DataFrame(rows).reindex(columns=[*_RESULT_FIELDS, "p_fdr"])
    table = _apply_fdr(table)
    table = _annotate_catalog(table, catalog)
    return FeatureAssociationResult(
        table=table,
        outcome_type=resolved_type,
        tiers=list(tiers),
        residual_frames=_residual_frames(kept, list(tiers), work.index, feature_names),
    )


def compute_exposure_effects(
    followup: pd.DataFrame,
    exposure: pd.Series,
    *,
    baseline: pd.DataFrame | None = None,
    model: str = "ancova",
    model_tiers: Mapping[str, Sequence[str]] | None = None,
    adjust_for: Sequence[str] | None = None,
    covariate_data: pd.DataFrame | None = None,
    groups: Any = None,
    catalog: FeatureCatalog | pd.DataFrame | None = None,
    leave_out_influential: int = 0,
    keep_residuals: bool = False,
    modifier: pd.Series | None = None,
    modifier_labels: Mapping[Any, str] | None = None,
) -> FeatureAssociationResult:
    """Estimate the effect of an exposure on each feature, as in a trial analysis.

    Here each feature is the outcome and the exposure is the predictor (the
    reverse of :func:`compute_feature_associations`). For each feature column of
    *followup*, the model is:

    - ``"ancova"`` (default): follow-up value ~ exposure + baseline value of the
      same feature + covariates. In a randomized trial this has more power than a
      change score and corrects for regression to the mean.
    - ``"change"``: (follow-up value - baseline value) ~ exposure + covariates.
    - ``"followup"``: follow-up value ~ exposure + covariates (*baseline* unused).

    The effect is the exposure coefficient: the difference in the outcome per
    unit of exposure (for a 0/1 exposure, between the two groups at the same
    baseline value and covariates), in the units of the feature. Without
    *groups* the fit is OLS with HC3 robust standard errors and t-based
    intervals; with *groups* (for example the patient of each lesion) it is an
    exact REML random-intercept model with z-based intervals.

    Parameters
    ----------
    followup : pandas.DataFrame
        One row per unit (patient or lesion), one column per feature: the values
        at follow-up.
    exposure : pandas.Series
        The exposure of each unit (numeric, for example 1 = treated, 0 = not),
        aligned to *followup* by index.
    baseline : pandas.DataFrame, optional
        The baseline values of the same features, aligned by index. Required for
        ``"ancova"`` and ``"change"``.
    model : {"ancova", "change", "followup"}
        The outcome model (see above).
    model_tiers, adjust_for : optional
        Covariate tiers, as in :func:`compute_feature_associations`. Each tier
        also has the baseline term of the model. The default is one
        ``"Univariable"`` tier (exposure and baseline term only) and an
        ``"Adjusted"`` tier when *adjust_for* is set.
    covariate_data : pandas.DataFrame, optional
        The numeric covariate columns, aligned by index.
    groups : pandas.Series, optional
        A cluster identifier for a random intercept, aligned by index.
    catalog : FeatureCatalog or DataFrame, optional
        Adds ``feature_name``, ``family``, ``family_group`` and ``config``.
    leave_out_influential : int, default=0
        An influence check (OLS only, so not with *groups*). For each fit, leave
        out this many units: the ones whose removal changes the exposure effect
        the most (DFBETA), found one at a time. The table then also has
        ``left_out`` (their index labels), ``effect_without``, ``p_without`` and
        ``p_fdr_without`` (Benjamini-Hochberg within each tier). A result that
        rests on one or two units changes much without them.
    keep_residuals : bool, default=False
        Keep the residuals of each fit (OLS only, so not with *groups*): the
        follow-up value (or the change) minus its fitted value, in the units of
        the feature. :meth:`FeatureAssociationResult.residuals` returns them, as
        units x features for one tier; their correlation is the correlation of
        the test statistics, for the effective number of independent tests.
    modifier : pandas.Series, optional
        An effect modifier: 0 or 1 for each unit (for example 1 = female),
        aligned by index. The model then has the modifier and the exposure x
        modifier product: outcome ~ exposure + modifier + exposure x modifier +
        the baseline term + the covariates of the tier (OLS only, so not with
        *groups*). Each tier and feature gets three rows, in the column
        ``term``: the effect at level 0 (b_exposure), the effect at level 1
        (b_exposure + b_interaction) and their difference, ``"interaction"``
        (b_interaction, level 1 minus level 0). All three come from the one fit,
        with the HC3 covariance and t-based intervals; ``n_0`` and ``n_1`` give
        the units of each level in the fit. The FDR is within each tier and
        term, and *leave_out_influential* leaves out the units with the largest
        influence on each term. A unit without a modifier leaves the fits. A
        tier may not hold the modifier as a covariate (the same name or the same
        values). :meth:`FeatureAssociationResult.for_term` gives the rows of one
        term as a result of their own.
    modifier_labels : mapping, optional
        The names of the two level terms, for example ``{0: "Men", 1: "Women"}``.
        Default: ``"<name> = 0"`` and ``"<name> = 1"``, with the name of the
        *modifier* Series.

    Returns
    -------
    FeatureAssociationResult
        One row per tier and feature (and term, with a *modifier*), with the
        Benjamini-Hochberg FDR within each tier (and term). It works with
        :func:`plot_volcano`, :func:`plot_forest`,
        :meth:`FeatureAssociationResult.grouped_summary` and ``to_excel``. A unit
        with a missing value leaves only the fits that need that value.
    """
    if model not in ("ancova", "change", "followup"):
        raise ValueError(f"model must be 'ancova', 'change' or 'followup', got {model!r}.")
    if leave_out_influential < 0:
        raise ValueError(f"leave_out_influential must be 0 or more, got {leave_out_influential}.")
    if keep_residuals and groups is not None:
        raise ValueError("keep_residuals works with OLS fits, not with groups.")
    if leave_out_influential and groups is not None:
        raise ValueError("leave_out_influential works with OLS only, not with groups.")
    if model != "followup" and baseline is None:
        raise ValueError(f"model={model!r} needs the baseline values.")
    if not isinstance(followup, pd.DataFrame):
        raise ValueError("followup must be a pandas DataFrame (one column per feature).")
    if baseline is not None:
        absent = followup.columns.difference(baseline.columns)
        if len(absent):
            raise ValueError(f"baseline lacks {len(absent)} feature(s), e.g. {list(absent[:3])}.")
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
    group_values = None if groups is None else _align_groups(groups, followup.index)
    # One design per term: the exposure alone, or the three equal designs of a modifier.
    designs: dict[Any, tuple[str, list[str]]] = {None: ("__exposure__", [])}
    modifier_terms: list[str] = []
    if modifier is not None:
        if group_values is not None:
            raise ValueError("modifier works with OLS fits, not with groups.")
        modifier = _check_modifier(modifier, followup.index, tiers, covariates)
        names = _term_names(modifier, modifier_labels)
        designs = _TERM_DESIGNS
        label = "modifier" if modifier.name is None else str(modifier.name)
        modifier_terms = [label, f"exposure × {label}"]

    spec = _OutcomeSpec(
        outcome_type="continuous",
        outcome_cols=["__outcome__"],
        groups_col=None if group_values is None else "__groups__",
        mixed_method="gee",
        penalizer=0.0,
        min_events=1,
        min_unique=2,
    )
    baseline_term = [] if model == "followup" else ["baseline value"]
    kept: dict[str, dict[Any, pd.Series]] | None = {} if keep_residuals else None
    rows = []
    for feature in followup.columns:
        outcome = followup[feature]
        if model == "change":
            outcome = outcome - baseline[feature]  # type: ignore[index]
        work = pd.concat(
            [outcome.rename("__outcome__"), exposure.rename("__exposure__"), covariates], axis=1
        )
        if model == "ancova":
            work["__baseline__"] = baseline[feature]  # type: ignore[index]
        if group_values is not None:
            work["__groups__"] = group_values
        if modifier is not None:
            work = pd.concat([work, _modifier_columns(exposure, modifier)], axis=1)
        for tier_name, tier_covariates in tiers.items():
            terms = (["__baseline__"] if model == "ancova" else []) + list(tier_covariates)
            levels = {}
            if modifier is not None:  # the units of each level in the fit
                used = work[["__outcome__", "__x__", "__m__", *terms]]
                used = used.apply(pd.to_numeric, errors="coerce").dropna()
                levels = {"n_0": int((used["__m__"] == 0).sum()), "n_1": int(used["__m__"].sum())}
            for which, (column, extra) in designs.items():
                fit = _fit_feature(work, column, [*extra, *terms], spec)
                _keep_residuals(fit, kept, tier_name, feature)
                if fit.get("status") == "constant_feature":
                    fit["status"] = "constant_exposure"
                if leave_out_influential and fit.get("status") == "ok":
                    fit.update(
                        _without_influential(work, column, [*extra, *terms], leave_out_influential)
                    )
                row = {
                    "model": tier_name,
                    "feature": feature,
                    "outcome_type": "continuous",
                    "covariates": ", ".join(
                        baseline_term + modifier_terms + list(tier_covariates)
                    ),
                    "error": "",
                    "warning": "",
                    **fit,
                }
                if modifier is not None:
                    row.update(term=names[which], **levels)
                rows.append(row)

    influence = ["left_out", "effect_without", "p_without", "p_fdr_without"]
    columns = [*_RESULT_FIELDS, "p_fdr", *(influence if leave_out_influential else [])]
    if modifier is not None:  # the term after the feature, and the units of each level after n
        columns.insert(columns.index("feature") + 1, "term")
        position = columns.index("n") + 1
        columns[position:position] = ["n_0", "n_1"]
    table = _apply_fdr(pd.DataFrame(rows).reindex(columns=columns))
    if leave_out_influential:
        table = _apply_fdr(table, "p_without", "p_fdr_without")
    table = _annotate_catalog(table, catalog)
    return FeatureAssociationResult(
        table=table,
        outcome_type="continuous",
        tiers=list(tiers),
        residual_frames=_residual_frames(kept, list(tiers), followup.index, followup.columns),
    )


def _binary_to_01(outcome_frame: pd.DataFrame) -> pd.DataFrame:
    """Map two binary levels other than 0/1 to 0 (lower level) and 1 (higher level).

    Text levels (e.g. "no"/"yes") sort as strings. A text outcome must have
    exactly two levels.
    """
    raw = outcome_frame.iloc[:, 0]
    numeric = pd.to_numeric(raw, errors="coerce")
    if (numeric.isna() & raw.notna()).any():
        values: pd.Series = raw.astype("string")
        levels: list[Any] = sorted(values.dropna().unique())
        if len(levels) != 2:
            raise ValueError(
                f"a text binary outcome must have exactly two levels; found {len(levels)}: "
                f"{levels[:5]}."
            )
    else:
        values, levels = numeric, sorted(numeric.dropna().unique())
        if len(levels) != 2 or set(levels) <= {0, 1}:
            return outcome_frame
    mapped = values.map({levels[0]: 0.0, levels[1]: 1.0}).astype(float)
    return mapped.to_frame(name=outcome_frame.columns[0])


def _align(obj: _Frame, index: pd.Index, name: str) -> _Frame:
    """Align *obj* to the samples of X by index label; it must cover every sample."""
    if not obj.index.is_unique:
        raise ValueError(f"the {name} must have a unique index.")
    absent = index.difference(obj.index)
    if len(absent):
        raise ValueError(
            f"the {name} index does not cover {len(absent)} sample(s) of X "
            f"(e.g. {list(absent[:3])}); give it the same index labels as X."
        )
    return obj.reindex(index)


def _align_groups(groups: Any, index: pd.Index) -> pd.Series:
    """Align a groups Series to *index* by label; align an array or list by position."""
    if isinstance(groups, pd.Series):
        return _align(groups, index, "groups Series")
    values = np.asarray(groups)
    if len(values) != len(index):
        raise ValueError(f"groups has {len(values)} values but X has {len(index)} samples.")
    return pd.Series(values, index=index)


def _build_tiers(
    model_tiers: Mapping[str, Sequence[str]] | None,
    adjust_for: Sequence[str] | None,
) -> dict[str, list[str]]:
    if model_tiers is not None:
        return {name: list(cols) for name, cols in model_tiers.items()}
    tiers: dict[str, list[str]] = {"Univariable": []}
    if adjust_for:
        tiers["Adjusted"] = list(adjust_for)
    return tiers


def _apply_fdr(
    table: pd.DataFrame, p_column: str = "p_value", fdr_column: str = "p_fdr"
) -> pd.DataFrame:
    """The Benjamini-Hochberg FDR within each tier (and term, in a modifier table)."""
    keys: Any = ["model", "term"] if "term" in table.columns else "model"
    for _, idx in table.groupby(keys, sort=False).groups.items():
        mask = table.index.isin(idx) & table[p_column].notna()
        if mask.any():
            table.loc[mask, fdr_column] = _fdr_correct(table.loc[mask, p_column].to_numpy())
    return table


def _without_influential(
    work: pd.DataFrame, exposure: str, covariates: Sequence[str], n_rows: int
) -> dict[str, Any]:
    """The OLS exposure effect after leaving out the *n_rows* most influential units.

    A unit is influential when leaving it out changes the exposure coefficient
    much (its DFBETA, see :func:`~eigenradiomics._influence.most_influential_rows`).
    The rows and the design are those of the main fit.
    """
    subset = work[["__outcome__", exposure, *covariates]].apply(pd.to_numeric, errors="coerce")
    subset = subset.dropna()
    design, _ = _design(subset, exposure, covariates)
    y = subset["__outcome__"].to_numpy(dtype=float)
    rows = most_influential_rows(design, y, [1], n_rows)
    reduced = subset.drop(index=subset.index[rows])
    reduced_design, sd = _design(reduced, exposure, covariates)
    fit = _to_raw_units(
        _fit_ols_hc3(reduced["__outcome__"].to_numpy(dtype=float), reduced_design, 1), sd
    )
    return {
        "left_out": ", ".join(str(label) for label in subset.index[rows]),
        "effect_without": fit.get("effect", np.nan),
        "p_without": fit.get("p_value", np.nan),
    }


#: The term of the difference between the two levels of a modifier: level 1 minus level 0.
INTERACTION_TERM = "interaction"
#: For each term of a modifier model: the column whose coefficient is the term, and the
#: other modifier columns. The three designs span the same columns: one fit, three views.
_TERM_DESIGNS: dict[Any, tuple[str, list[str]]] = {
    0: ("__x__", ["__m__", "__xm__"]),
    1: ("__x__", ["__m__", "__xm1__"]),
    INTERACTION_TERM: ("__xm__", ["__m__", "__x__"]),
}


def _check_modifier(
    modifier: Any, index: pd.Index, tiers: Mapping[str, Sequence[str]], covariates: pd.DataFrame
) -> pd.Series:
    """The 0/1 modifier, aligned to *index*; a tier may not hold it as a covariate."""
    values = _align(pd.to_numeric(pd.Series(modifier), errors="raise"), index, "modifier")
    if not values.dropna().isin([0, 1]).all():
        raise ValueError("modifier must be 0 or 1 (or missing) for each unit.")
    for tier, columns in tiers.items():
        for column in columns:
            same = np.array_equal(
                covariates[column].to_numpy(dtype=float),
                values.to_numpy(dtype=float),
                equal_nan=True,
            )
            if same or column == values.name:
                raise ValueError(
                    f"the tier {tier!r} has the covariate {column!r}, which is the modifier; "
                    "leave it out of the tier, because the model has the modifier term."
                )
    return values


def _term_names(modifier: pd.Series, labels: Mapping[Any, str] | None) -> dict[Any, str]:
    """The name of each term of a modifier model: the two levels, and the interaction."""
    if labels is not None and not {0, 1} <= set(labels):
        raise ValueError("modifier_labels must name the levels 0 and 1.")
    name = "modifier" if modifier.name is None else str(modifier.name)
    named = (
        {0: f"{name} = 0", 1: f"{name} = 1"}
        if labels is None
        else {0: str(labels[0]), 1: str(labels[1])}
    )
    if len({named[0], named[1], INTERACTION_TERM}) < 3:
        raise ValueError(f"modifier_labels must give two names other than {INTERACTION_TERM!r}.")
    return {**named, INTERACTION_TERM: INTERACTION_TERM}


def _modifier_columns(exposure: pd.Series, modifier: pd.Series) -> pd.DataFrame:
    """The columns of the designs of ``_TERM_DESIGNS``: x, m, x * m and x * (m - 1)."""
    return pd.DataFrame(
        {
            "__x__": exposure,
            "__m__": modifier,
            "__xm__": exposure * modifier,
            "__xm1__": exposure * (modifier - 1),
        }
    )


def _single_term(result: FeatureAssociationResult) -> None:
    """Raise an error for a table with several terms of a modifier model in one tier."""
    table = result.table
    if "term" in table.columns and table.duplicated(["model", "feature"]).any():
        raise ValueError(
            f"the result has the terms {list(dict.fromkeys(result.table['term']))} of a "
            "modifier model; choose one with result.for_term(term), or turn the terms of a "
            "tier into tiers with result.terms_as_tiers(tier, terms)."
        )


def compare_subgroup_effects(
    first: FeatureAssociationResult,
    second: FeatureAssociationResult,
    *,
    tier: str | None = None,
) -> FeatureAssociationResult:
    """Test the difference between the effects of two independent results.

    For example each subgroup in its own model. For each tier and outcome, the
    difference is the effect of *second* minus that of *first*, with
    se = sqrt(se_1^2 + se_2^2), a normal 95% CI, z, the two-sided p and the
    Benjamini-Hochberg FDR over the outcomes of each tier (Altman and Bland,
    BMJ 2003). The two fits must share no units. For ratio outcomes (binary,
    survival) the difference is of the log ratios, and the effect is the ratio
    of the two ratios.

    Parameters
    ----------
    first, second : FeatureAssociationResult
        Two results of the same outcomes, for example of two subgroups.
    tier : str, optional
        The tier to compare (default: each tier of *first* that *second* has).

    Returns
    -------
    FeatureAssociationResult
        One row per tier and outcome of both results, in the order of *first*,
        with ``effect_first`` and ``effect_second`` next to the difference, and
        the catalog columns of *first*. :func:`plot_volcano` takes it. An
        outcome without a fit in one of the results gets the status
        ``"not_compared"``.
    """
    _single_term(first)
    _single_term(second)
    if first.outcome_type != second.outcome_type:
        raise ValueError(
            f"the outcome types differ: {first.outcome_type!r} and {second.outcome_type!r}."
        )
    tiers = [t for t in first.tiers if t in second.tiers] if tier is None else [tier]
    absent = [t for t in tiers if t not in first.tiers or t not in second.tiers]
    if absent or not tiers:
        raise ValueError(
            f"the tier {absent[0]!r} is not in both results."
            if absent
            else "the two results share no tier."
        )
    ratio = first.outcome_type in ("binary", "survival")
    catalog = [c for c in ("feature_name", "family", "family_group", "config") if c in first.table]
    z_95 = float(stats.norm.ppf(0.975))
    rows = []
    for name in tiers:
        a, b = (
            result.table[result.table["model"] == name]
            .drop_duplicates("feature")
            .set_index("feature")
            for result in (first, second)
        )
        for feature in a.index.intersection(b.index, sort=False):
            both = a.at[feature, "status"] == "ok" and b.at[feature, "status"] == "ok"
            difference = float(b.at[feature, "coef"] - a.at[feature, "coef"])
            se = float(np.hypot(a.at[feature, "se"], b.at[feature, "se"]))
            z = difference / se if both and se > 0 else np.nan
            ends = [difference, difference - z_95 * se, difference + z_95 * se]
            effect, low, high = np.exp(ends) if ratio else ends
            rows.append(
                {
                    "model": name,
                    "feature": feature,
                    "model_family": "difference_z",
                    "outcome_type": first.outcome_type,
                    "coef": difference,
                    "effect": effect,
                    "effect_name": "ratio" if ratio else "difference",
                    "se": se,
                    "statistic": z,
                    "p_value": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
                    "ci_low": low,
                    "ci_high": high,
                    "n": a.at[feature, "n"] + b.at[feature, "n"],
                    "status": "ok" if np.isfinite(z) else "not_compared",
                    "error": "",
                    "warning": "",
                    "effect_first": a.at[feature, "effect"],
                    "effect_second": b.at[feature, "effect"],
                    **{column: a.at[feature, column] for column in catalog},
                }
            )
    columns = [*_RESULT_FIELDS, "p_fdr", "effect_first", "effect_second", *catalog]
    table = _apply_fdr(pd.DataFrame(rows).reindex(columns=columns))
    return FeatureAssociationResult(table=table, outcome_type=first.outcome_type, tiers=tiers)


def association_rows(
    results: Mapping[str, FeatureAssociationResult],
    tier: str | None = None,
    *,
    value: str = "signed_neg_log10_p",
    alpha: float = 0.05,
    cap: float | None = None,
    label: str | None = None,
    subtitle: str | None = None,
    align: pd.DataFrame | pd.Series | None = None,
) -> ColorRows:
    """Return heatmap :class:`~eigenradiomics.ColorRows` of several results, one row each.

    Each row is the *value* of one result in *tier* (by default the signed
    ``-log10 p``, ``sign(coef) * -log10 p``), and a cell is pale where the FDR
    of the tier is *alpha* or more. The rows drop into
    ``plot_clustered_heatmap(..., bottom=[rows])``; ``rows.data`` is the
    features x results frame and ``rows.significant`` the FDR < *alpha* mask.

    Parameters
    ----------
    results : mapping of str to FeatureAssociationResult
        ``{row name: result}``, in the order of the rows, for example one
        result for each comparison.
    tier : str, optional
        The model tier of every result (default: the first tier of each).
    value : str, default="signed_neg_log10_p"
        A value of :meth:`FeatureAssociationResult.bar`.
    alpha : float, default=0.05
        The FDR threshold of a full colour.
    cap : float, optional
        The largest absolute value of the scale (for example 10). A larger
        value gets the end colour, and the end tick reads "≥ cap".
    label : str, optional
        The title of the colour bar (default: "Signed −log₁₀ p", or "Aligned
        signed −log₁₀ p" with *align*, as math text; the value name for another
        value).
    subtitle : str, optional
        The second heading of the colour bar, in normal weight (see
        :class:`~eigenradiomics.ColorRows`).
    align : DataFrame or Series, optional
        The module membership (or the own kME) of the features: each cell turns
        to its module's direction, as with :class:`~eigenradiomics.Bar`.
    """
    from eigenradiomics.plotting import ColorRows

    if not results:
        raise ValueError("results is empty; give one association result for each row.")
    data = pd.DataFrame({name: res._tier_value(tier, value) for name, res in results.items()})
    significant = pd.DataFrame(
        {name: res._tier_significant(tier, alpha) for name, res in results.items()}
    ).reindex(index=data.index, columns=data.columns)
    if label is None:
        label = r"Signed $-\log_{10}$ p" if value == "signed_neg_log10_p" else value
        label = f"Aligned {label[0].lower()}{label[1:]}" if align is not None else label
    return ColorRows(
        data,
        significant=significant,
        label=label,
        subtitle=subtitle,
        fade_label=f"Not significant (FDR ≥ {alpha:g})",
        cap=cap,
        align=align,
    )


def _value_column(table: pd.DataFrame, value: str) -> pd.Series:
    """Per-feature Series for a bar/matrix value (feature-indexed)."""
    tiny = np.nextafter(0, 1)
    if value == "neg_log10_p":
        return -np.log10(table["p_value"].clip(lower=tiny))
    if value == "neg_log10_fdr":
        return -np.log10(table["p_fdr"].clip(lower=tiny))
    if value == "signed_neg_log10_p":
        return np.sign(table["coef"]) * -np.log10(table["p_value"].clip(lower=tiny))
    if value == "log2_effect":
        # log2 is defined only for a ratio effect (OR/HR = exp(coef)). A linear
        # beta has no log2 scale, so its rows are NaN.
        return (table["coef"] / np.log(2)).where(table["effect_name"].isin(["OR", "HR"]))
    if value in ("coef", "effect", "statistic", "ci_low", "ci_high"):
        return table[value]
    raise ValueError(
        "value must be one of neg_log10_p, neg_log10_fdr, signed_neg_log10_p, log2_effect, "
        "coef, effect, "
        f"statistic, ci_low, ci_high; got {value!r}."
    )


def _flag_columns(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Add the True/False flags of :meth:`FeatureAssociationResult.to_excel`.

    The flags use three-valued logic: a missing value gives None (an empty
    cell), but False together with a missing value gives False.
    """

    def below(values: pd.Series) -> pd.Series:
        return (values < alpha).astype("boolean").mask(values.isna())

    significant = below(table["p_fdr"])
    flags = {f"FDR < {alpha:g}": significant}
    if {"left_out", "effect_without", "p_fdr_without"} <= set(table.columns):
        effects = table[["effect", "effect_without"]]
        same_sign = np.sign(effects["effect"]) == np.sign(effects["effect_without"])
        same_sign = same_sign.astype("boolean").mask(effects.isna().any(axis=1))
        left_out = table["left_out"].dropna()
        k = int(left_out.str.count(", ").max()) + 1 if len(left_out) else 1
        name = "robust to one patient" if k == 1 else f"robust to {k} patients"
        flags[name] = significant & below(table["p_fdr_without"]) & same_sign
    return table.assign(
        **{name: flag.astype(object).where(flag.notna(), None) for name, flag in flags.items()}
    )


def _annotate_catalog(
    table: pd.DataFrame,
    catalog: FeatureCatalog | pd.DataFrame | None,
) -> pd.DataFrame:
    if catalog is None:
        return table
    frame = catalog.frame if isinstance(catalog, FeatureCatalog) else FeatureCatalog(catalog).frame
    keep = [
        c
        for c in ("feature", "feature_name", "family", "family_group", "config")
        if c in frame.columns
    ]
    # Drop the old catalog columns, so a second annotation replaces them and does
    # not make "_x"/"_y" suffixes.
    table = table.drop(columns=[c for c in keep if c != "feature" and c in table.columns])
    return table.merge(frame[keep], on="feature", how="left", validate="many_to_one")


# ----------------------------------------------------------------------
# Volcano plot
# ----------------------------------------------------------------------

#: Exact grids for small panel counts; 5-9 panels use a 3x3 grid.
_VOLCANO_LAYOUTS = {1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (2, 2)}
_VOLCANO_MARKERS = ["o", "^", "s", "D", "v", "P", "X", "*", "p", "h"]
_X_LABELS = {
    "survival": r"$\log_2$ hazard ratio",
    "binary": r"$\log_2$ odds ratio",
    "continuous": "coefficient",
}
_NONSIG_COLOR = "#B8B8B8"
#: Outline of the open markers of non-significant points (4.5:1 against white).
_NONSIG_EDGE = "#767676"
#: Fill of the significant points when no *color_by* column colours them.
_SIG_HIGHLIGHT = "#D55E00"


def _resolve_layout(layout: str | tuple[int, int], n: int) -> tuple[int, int]:
    if isinstance(layout, tuple):
        rows, cols = layout
        if rows * cols < n:
            raise ValueError(f"layout {layout} has fewer cells than the {n} panels requested.")
        return rows, cols
    return _VOLCANO_LAYOUTS.get(n, (3, 3))


def _symmetric_xlim(x: NDArray, strategy: str, percentile: float) -> tuple[float, float]:
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return (-1.0, 1.0)
    extent = (
        np.max(np.abs(finite))
        if strategy == "include"
        else np.percentile(np.abs(finite), percentile)
    )
    extent = max(float(extent), 1e-6)
    return (-extent * 1.08, extent * 1.08)


def plot_volcano(
    result: FeatureAssociationResult,
    *,
    tiers: Sequence[str] | None = None,
    color_by: str | pd.Series | Mapping[Any, Any] | None = "family_group",
    marker_by: str | None = None,
    palette: Mapping[str, Any] | None = None,
    category_labels: Mapping[str, str] | None = None,
    fdr_alpha: float = 0.05,
    threshold_lines: bool = True,
    layout: str | tuple[int, int] = "auto",
    axis_mode: str = "panel",
    outlier_strategy: str = "clip",
    core_percentile: float = 99.0,
    x_label: str | None = None,
    label_points: bool | None = None,
    fontsize: float = 8,
    square: bool = False,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Volcano plot of the feature-association results, one panel per model tier.

    The panel grid is chosen from the number of tiers shown: 1 -> 1x1, 2 -> 1x2,
    3 -> 1x3, 4 -> 2x2, and 5-9 -> 3x3 (unused cells hidden). Pass an explicit
    ``layout=(rows, cols)`` to override. A p-value of 0 (underflow) is plotted at
    ``-log10`` of the smallest positive float (about 323.3), so no fitted row is lost.
    Only rows with the status ``"ok"`` are plotted.

    Significance does not depend on colour: FDR-significant points are filled
    (with an outline in a deeper shade of their colour), the others are open grey
    markers. Two lines carry direct labels: the FDR cut (dashed, the largest
    p-value with FDR < ``fdr_alpha``) and
    the nominal p = ``fdr_alpha`` (dotted). ``threshold_lines=False`` leaves both out,
    so only the fill shows significance. Without *color_by*, the significant points
    have one highlight colour.

    When each *marker_by* category lies in one *color_by* category (for example
    the IBSI families in their large groups), the legend lists the marker
    categories under a heading for each colour category. When *marker_by* and
    *color_by* are the same column, each category has one legend entry with its
    colour and marker.

    Parameters
    ----------
    result : FeatureAssociationResult
        Output of :func:`compute_feature_associations`.
    tiers : sequence of str, optional
        Which model tiers to show as panels (default: all, capped at 9).
    color_by : str, optional
        Catalog column whose categories colour the FDR-significant points
        (default ``"family_group"``).
    marker_by : str, optional
        Catalog column whose categories set the point markers (for example
        ``"family"``).
    palette : mapping, optional
        The colour of each *color_by* category, in legend order. Default: the
        family-group colours (:data:`~eigenradiomics.plotting.FAMILY_GROUP_COLORS`)
        for family groups and IBSI families (a family takes the colour of its
        group), else a qualitative palette.
    category_labels : mapping, optional
        A legend label for a category value (for example ``{"glcm": "GLCM"}``).
        Its key order also sets the order of the marker categories. Default for
        IBSI families: :data:`~eigenradiomics.catalog.IBSI_FAMILY_LABELS`.
    fdr_alpha : float
        FDR threshold for "significant" points.
    threshold_lines : bool, default=True
        Whether to draw the FDR cut and the nominal p = ``fdr_alpha`` line, with
        their labels.
    layout : "auto" or (rows, cols)
        Panel grid.
    axis_mode : {"panel", "shared"}
        Per-panel or shared axis limits.
    outlier_strategy : {"clip", "include"}
        ``"clip"`` bounds the x-axis to ``core_percentile`` of \\|effect\\| (extreme
        points pinned to the edge); ``"include"`` shows the full range.
    core_percentile : float
        Percentile of \\|x\\| used for the "clip" x-limit.
    label_points : bool, optional
        Name each point. By default a panel with 15 or fewer points names them
        (for example module scores), at places that never meet. A name stands
        next to its point only where its point is the nearest point to it;
        else it stands farther out, with a thin leader line to its point. True
        or False forces it.
    x_label : str, optional
        The x-axis label (default: from the outcome type, for example "coefficient").
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
    square : bool, default=False
        Square plot areas. The legend then goes right of the panels when it fits
        in the room that they leave free, and else below them. The default
        figure is 2 inches wider, to give the legend that room.
    figsize : tuple, optional
        Figure size.
    title : str, optional
        Figure title.
    path : str or Path, optional
        Destination path.
    dpi : int, default=300
        The resolution in dots per inch (DPI) for saving the image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy of the plot. Enabled globally by the
        ``SAVE_PDF`` environment variable.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy of the plot. Enabled globally by the
        ``SAVE_TIFF`` environment variable. DPI is set by the ``TIFF_DPI`` environment
        variable (falling back to ``dpi``).

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from eigenradiomics._plotting import apply_science_style

    if axis_mode not in ("panel", "shared"):
        raise ValueError(f"axis_mode must be 'panel' or 'shared', got {axis_mode!r}.")
    _check_outlier_strategy(outlier_strategy)

    panels = list(tiers) if tiers is not None else list(result.tiers)
    if not 1 <= len(panels) <= 9:
        raise ValueError(f"plot_volcano supports 1-9 panels, got {len(panels)}.")

    shown = _volcano_points(result, panels, fdr_alpha)
    shown, color_by, palette = _group_colouring(shown, shown["feature"], color_by, palette)
    color_map, marker_map, labels = _volcano_encodings(
        shown, color_by, marker_by, palette, category_labels
    )

    rows, cols = _resolve_layout(layout, len(panels))
    apply_science_style(base_size=fontsize)
    default_size = (cols * 3.3 + 2.0, rows * 3.3) if square else (cols * 3.4, rows * 3.3)
    fig, axes = plt.subplots(rows, cols, figsize=figsize or default_size, squeeze=False)
    flat = axes.ravel()

    shared_xlim = _symmetric_xlim(shown["_x"].to_numpy(), outlier_strategy, core_percentile)
    shared_ylim = _volcano_ylim(shown["_y"])
    x_label = x_label or _X_LABELS[result.outcome_type]

    for index, tier in enumerate(panels):
        ax = flat[index]
        tier_data = shown[shown["model"].eq(tier)]
        if axis_mode == "shared":
            xlim, ylim = shared_xlim, shared_ylim
        else:
            xlim = _symmetric_xlim(tier_data["_x"].to_numpy(), outlier_strategy, core_percentile)
            ylim = _volcano_ylim(tier_data["_y"])
        _draw_volcano_panel(
            ax,
            tier_data,
            tier,
            color_by,
            marker_by,
            color_map,
            marker_map,
            fdr_alpha,
            xlim,
            ylim,
            x_label,
            fontsize,
            threshold_lines,
        )
        ax._eigen_from_zero = True  # the corner rule: the margin under 0 does not count
        if index % cols == 0:
            ax.set_ylabel(r"$-\log_{10}$ p")
        if square:
            ax.set_box_aspect(1)
    for hidden in flat[len(panels) :]:
        hidden.set_visible(False)

    def make_legend(**place: Any) -> Any:
        return _volcano_legend(
            fig,
            shown,
            color_by,
            marker_by,
            color_map,
            marker_map,
            labels,
            fdr_alpha,
            fontsize,
            **place,
        )

    if title:
        fig.suptitle(title, weight="bold")
    if square:
        _place_legend_beside(fig, list(flat[: len(panels)]), make_legend, dpi)
    else:
        _place_legend(fig, make_legend(), dpi)
    for ax, tier in zip(flat, panels, strict=False):  # few points: each gets its name
        data = shown[shown["model"].eq(tier)]
        _name_few(ax, data["_x"], data["_y"], data["feature"], label_points, fontsize)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def _volcano_ylim(y: pd.Series) -> tuple[float, float]:
    """The y limits of a volcano panel: 8% over the top, and 4% under 0, so that
    the frame cuts no marker at p = 1."""
    top = float(y.max()) * 1.08 if len(y) else 1.0
    return -0.04 * top, top


def _check_outlier_strategy(outlier_strategy: str) -> None:
    if outlier_strategy not in ("clip", "include"):
        raise ValueError(
            f"outlier_strategy must be 'clip' or 'include', got {outlier_strategy!r}."
        )


def _volcano_points(
    result: FeatureAssociationResult, panels: Sequence[str], fdr_alpha: float
) -> pd.DataFrame:
    """The fitted rows of *panels*, with the plot columns ``_x``, ``_y`` and ``_sig``."""
    _single_term(result)
    shown = result.table[
        result.table["model"].isin(panels)
        & result.table["status"].eq("ok")
        & result.table["p_value"].notna()
    ].copy()
    if result.outcome_type in ("survival", "binary"):
        shown["_x"] = np.log2(shown["effect"].clip(lower=np.finfo(float).tiny))
    else:
        shown["_x"] = shown["coef"]
    shown["_y"] = -np.log10(shown["p_value"].clip(lower=np.nextafter(0, 1)))
    shown["_sig"] = shown["p_fdr"].lt(fdr_alpha)
    return shown


def _volcano_encodings(
    shown: pd.DataFrame,
    color_by: str | None,
    marker_by: str | None,
    palette: Mapping[str, Any] | None,
    category_labels: Mapping[str, str] | None,
) -> tuple[dict[str, Any], dict[str, str], Mapping[str, str]]:
    """The colour of each *color_by* category (of the significant rows), the marker of
    each *marker_by* category, and the legend labels of the marker categories."""
    from eigenradiomics._colors import family_colors
    from eigenradiomics.catalog import IBSI_FAMILY_LABELS
    from eigenradiomics.plotting import _assign_colors

    has_color = bool(color_by) and color_by in shown.columns
    categories = (
        sorted(shown.loc[shown["_sig"], color_by].dropna().astype(str).unique())
        if has_color
        else []
    )
    if palette is None and categories:
        palette = family_colors(categories)  # family groups and families: the group colours
    if palette is not None:
        categories = _in_order(categories, palette)
    color_map = _assign_colors(categories, palette) if categories else {}
    has_marker = bool(marker_by) and marker_by in shown.columns
    marker_cats = sorted(shown[marker_by].dropna().astype(str).unique()) if has_marker else []
    labels = dict(category_labels) if category_labels is not None else {}
    if not labels and marker_cats and set(marker_cats) <= set(IBSI_FAMILY_LABELS):
        labels = IBSI_FAMILY_LABELS
    return color_map, _marker_map(marker_cats, labels), labels


#: The fixed shape of each IBSI family group, in every feature figure.
_FAMILY_GROUP_SHAPES = {"Intensity": "o", "Morphology": "^", "Texture": "s"}


def _marker_map(categories: Sequence[Any], labels: Mapping[str, Any]) -> dict[str, str]:
    """The marker of each category: the shape rule of every feature figure.

    The IBSI family groups keep one shape each, whichever groups a figure shows:
    a circle for Intensity, a triangle for Morphology and a square for Texture.
    Other categories take the key order of *labels*, then the rest sorted, and
    the shapes in turn: circle, triangle, square, diamond, ...
    """
    present = sorted({str(c) for c in categories})
    if present and set(present) <= set(_FAMILY_GROUP_SHAPES):
        return {c: _FAMILY_GROUP_SHAPES[c] for c in present}
    ordered = _in_order(present, labels)
    return {c: _VOLCANO_MARKERS[i % len(_VOLCANO_MARKERS)] for i, c in enumerate(ordered)}


def _volcano_legend(
    fig: Any,
    shown: pd.DataFrame,
    color_by: str | None,
    marker_by: str | None,
    color_map: Mapping[str, Any],
    marker_map: Mapping[str, str],
    labels: Mapping[str, str],
    fdr_alpha: float,
    fontsize: float,
    significance_labels: tuple[str, str] | None = None,
    extra: Sequence[Any] = (),
    columns: int | None = None,
    loc: str = "lower center",
    anchor: tuple[float, float] | None = None,
    max_width: float = 0.98,
) -> Any:
    """The figure legend of a volcano plot, below the panels.

    *significance_labels* replaces the texts of the filled and the open marker,
    and *extra* adds handles (for example lines) after them. The entries come in
    blocks: the colour categories, the marker categories (or a family heading
    with its families), the significance pair and the *extra* handles. A block
    is never split. All entries go in one row when they fit the figure width
    (not with headings); else one block goes in each column, and whole blocks
    stack when that is still too wide. *columns* sets the most columns: one row
    needs a column for each entry, and else each column holds whole blocks.
    *loc* and *anchor* (figure coordinates) place the legend elsewhere, and
    *max_width* is the share of the figure width that it may take.
    """
    from matplotlib.lines import Line2D

    has_color = bool(color_by) and color_by in shown.columns
    has_marker = bool(marker_by) and marker_by in shown.columns
    marker_cats = list(marker_map)

    def point(marker: str, face: Any, edge: str, label: str) -> Line2D:
        return Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="",
            markersize=fontsize * 0.7,
            markerfacecolor=face,
            markeredgecolor=edge,
            label=label,
        )

    def blank(label: str = "") -> Line2D:
        return Line2D([0], [0], linestyle="", marker="", label=label)

    filled_label, open_label = significance_labels or (
        f"FDR < {fdr_alpha:g} (filled)",
        f"FDR ≥ {fdr_alpha:g} (open)",
    )
    # A filled point has the colour of its category, and the legend a dark grey
    # marker for them; only without a colour column (or without a category in the
    # filled points) is a filled point in the highlight colour. With a colour column
    # and no filled point, the marker stays grey: no point is in the highlight.
    plain = not color_map and (not has_color or bool(shown["_sig"].any()))
    face = _SIG_HIGHLIGHT if plain else "0.25"
    significance = [
        point("o", face, outline_color(face), filled_label),
        point("o", "none", _NONSIG_EDGE, open_label),
    ]
    # One column sets both colour and marker: one legend entry per category, with both.
    same = has_color and has_marker and marker_by == color_by
    nested = not same and has_color and has_marker and _is_nested(shown, marker_by, color_by)  # type: ignore[arg-type]
    headings: list[str] = ["Significance"]
    blocks: list[list[Any]]
    if same:
        categories = [
            point(
                marker_map[c],
                color_map.get(c, _NONSIG_COLOR),
                outline_color(color_map.get(c, _NONSIG_COLOR)),
                labels.get(c, c),
            )
            for c in marker_cats
        ]
        blocks = [categories, significance, list(extra)]
    elif nested:
        groups = []
        for category in _in_order(
            sorted(shown[color_by].dropna().astype(str).unique()), color_map
        ):  # type: ignore[index]
            members = [
                m
                for m in marker_cats
                if shown.loc[shown[marker_by].astype(str) == m, color_by].astype(str).iloc[0]
                == category
            ]  # type: ignore[index]
            colour = color_map.get(category, _NONSIG_COLOR)
            groups.append(
                [
                    blank(category),
                    *[
                        point(marker_map[m], colour, outline_color(colour), labels.get(m, m))
                        for m in members
                    ],
                ]
            )
            headings.append(category)
        groups.append([blank("Significance"), *significance, *extra])
        blocks = groups
    else:
        colours = [
            point("o", colour, outline_color(colour), str(category))
            for category, colour in (color_map.items() if has_color else [])
        ]
        markers = [
            point(marker, "white", "black", labels.get(c, str(c)))
            for c, marker in marker_map.items()
        ]
        blocks = [colours, markers, significance, list(extra)]
    blocks = [block for block in blocks if block]
    return _block_legend(
        fig,
        blocks,
        fontsize,  # the legend text is 1 pt smaller: the type scale
        columns=columns,
        one_row=not nested,
        loc=loc,
        anchor=anchor,
        max_width=max_width,
        headings=headings,
    )


def _block_legend(
    fig: Any,
    blocks: Sequence[Sequence[Any]],
    fontsize: float,
    *,
    columns: int | None = None,
    one_row: bool = True,
    loc: str = "lower center",
    anchor: tuple[float, float] | None = None,
    max_width: float = 0.98,
    headings: Sequence[str] = (),
) -> Any:
    """A figure legend of blocks of handles, in the widest layout that fits the figure width.

    A block is never split. The layouts, from the widest: every entry in one row
    (with *one_row*), one block in each column, then whole blocks stacked in
    fewer columns, with balanced rows of blocks (2 + 2, not 3 + 1) and the normal
    line spacing; a blank row separates two rows only for blocks with headings.
    *columns* sets the most columns, *max_width* the share of the figure width
    that the legend may take, and the texts in *headings* are bold.
    """
    from matplotlib.lines import Line2D

    def blank(label: str = "") -> Line2D:
        return Line2D([0], [0], linestyle="", marker="", label=label)

    groups: list[list[Any]] = [list(block) for block in blocks if block]

    def draw(parts: list[list[Any]], n_columns: int) -> Any:
        """The legend with the blocks *parts* packed into *n_columns* columns, row by row.

        The blocks of one row of blocks get the same depth, so that the columns
        line up; a blank row separates two rows of groups.
        """
        bands = [parts[i : i + n_columns] for i in range(0, len(parts), n_columns)]
        gap = 1 if has_headings and max(len(block) for block in parts) > 1 else 0
        cells: list[list[Any]] = [[] for _ in range(n_columns)]
        for k, band in enumerate(bands):
            depth = max(len(block) for block in band) + (gap if k < len(bands) - 1 else 0)
            for j in range(n_columns):
                block = band[j] if j < len(band) else []
                cells[j] += block + [blank()] * (depth - len(block))
        packed = [handle for column in cells for handle in column]
        return fig.legend(
            handles=packed,
            loc=loc,
            bbox_to_anchor=anchor,
            ncol=n_columns,
            frameon=False,
            fontsize=fontsize - 1,
            handletextpad=0.4,
            columnspacing=1.6,
        )

    # The layouts from the widest to the narrowest: every entry in one row (not
    # with headings), one block in each column, then whole blocks stacked. The
    # first layout that fits the figure width wins.
    single = [[handle] for block in groups for handle in block]
    has_headings = any(handle.get_label() in headings for block in groups for handle in block)
    widest = len(groups) if columns is None else min(columns, len(groups))
    # Whole blocks in n columns; the rows of blocks are balanced (2 + 2, not 3 + 1).
    counts = dict.fromkeys(-(-len(groups) // -(-len(groups) // n)) for n in range(widest, 0, -1))
    layouts = [(groups, n) for n in counts]
    if one_row and (columns is None or columns >= len(single)):
        layouts.insert(0, (single, len(single)))
    renderer = fig.canvas.get_renderer()
    for position, (parts, n_columns) in enumerate(layouts, start=1):
        legend = draw(parts, n_columns)
        too_wide = legend.get_window_extent(renderer).width > max_width * fig.bbox.width
        if not too_wide or position == len(layouts):
            break
        legend.remove()
    for text in legend.get_texts():
        if text.get_text() in headings:
            text.set_fontweight("bold")
    return legend


#: The gap between the panels and a figure legend under or beside them, in inches (3 mm).
_LEGEND_PAD = 0.12


def _fit_line_labels(fig: Any) -> None:
    """Keep the direct labels of threshold lines inside their panel, apart and off the data.

    A label stands above or below its line (the side of an optional third item,
    "bottom" or "top", first): at the right end, at the left end, or at one of
    the eighths along the line. The first place inside
    the panel, clear of the labels before and over no data point wins; with no
    such place, the place over the fewest points. A label with no place inside
    the panel, or with its line outside the panel, goes.
    """
    from matplotlib.collections import PathCollection

    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        items = getattr(ax, "_eigen_line_labels", ())
        if not items:
            continue
        frame = ax.get_window_extent(renderer)
        low, high = ax.get_xlim()
        points, radius = [], 0.0
        for collection in ax.collections:
            offsets = np.asarray(collection.get_offsets(), dtype=float).reshape(-1, 2)
            if isinstance(collection, PathCollection) and len(offsets):
                points.append(collection.get_offset_transform().transform(offsets))
                sizes = collection.get_sizes()
                if len(sizes):
                    radius = max(radius, float(np.sqrt(np.max(sizes))) / 2 / 72 * fig.dpi)
        shown = np.vstack(points) if points else np.empty((0, 2))
        placed: list[Any] = []
        for label, level, *side in items:
            y = ax.transData.transform((0.0, level))[1]
            label.set_visible(frame.y0 <= y <= frame.y1)  # a hidden text has no extent
            if not label.get_visible():
                continue
            first = side[0] if side else "bottom"
            other = "top" if first == "bottom" else "bottom"
            spots = [(1.0, "right"), (0.0, "left")]  # the ends, then eighths along the line
            spots += [(k / 8, "center") for k in (7, 1, 6, 2, 5, 3, 4)]
            best: tuple[int, float, str, str] | None = None
            for share, ha in spots:
                for va in (first, other):
                    label.set_x(low + share * (high - low))
                    label.set_horizontalalignment(ha)
                    label.set_verticalalignment(va)
                    box = label.get_window_extent(renderer)
                    inside = frame.y0 <= box.y0 and box.y1 <= frame.y1
                    if not inside or any(box.overlaps(o) for o in placed):
                        continue
                    x, y_points = shown[:, 0], shown[:, 1]
                    covered = int(
                        np.sum(
                            (x > box.x0 - radius)
                            & (x < box.x1 + radius)
                            & (y_points > box.y0 - radius)
                            & (y_points < box.y1 + radius)
                        )
                    )
                    if best is None or covered < best[0]:
                        best = (covered, share, ha, va)
                    if covered == 0:
                        break
                if best is not None and best[0] == 0:
                    break
            if best is None:
                label.set_visible(False)
                continue
            _, share, ha, va = best
            label.set_x(low + share * (high - low))
            label.set_horizontalalignment(ha)
            label.set_verticalalignment(va)
            placed.append(label.get_window_extent(renderer))


def _text_wrapper(fig: Any, renderer: Any) -> Callable[..., list[str]]:
    """A wrap of one line of text, measured with *renderer* in the font of a model text.

    ``balanced(line, limit_mm, like, lines=None)`` wraps *line* to *limit_mm*
    (or into *lines* lines) with the shortest longest line: a word is never cut,
    and no short last word stands alone. Math text ($...$) breaks only at
    spaces outside it.
    """
    from matplotlib.text import Text

    from eigenradiomics.plotting import _glue_symbols

    to_mm = 25.4 / fig.dpi
    probe = Text(0, 0, "")
    probe.set_figure(fig)

    def width_mm(words: str, like: Any) -> float:
        """The drawn width of *words* in the font of the text *like*, unturned."""
        probe.update_from(like)
        probe.set_rotation(0)
        probe.set_text(words)
        return float(probe.get_window_extent(renderer).width * to_mm)

    def words_of(line: str) -> list[str]:
        """The words of a line; a space inside math text ($...$) does not split."""
        words: list[str] = []
        current, math = "", False
        for char in line:
            math = not math if char == "$" else math
            if char == " " and not math:
                words, current = ([*words, current] if current else words), ""
            else:
                current += char
        return _glue_symbols([*words, current] if current else words)

    def greedy(words: list[tuple[str, str]], limit: float, like: Any) -> list[str]:
        """Fill lines with (piece, glue) items; the glue joins a piece to the one before."""
        lines: list[str] = []
        current = ""
        for piece, glue in words:
            trial = f"{current}{glue}{piece}" if current else piece
            if current and width_mm(trial, like) > limit:
                lines.append(current)
                current = piece
            else:
                current = trial
        return [*lines, current] if current else lines

    def pieces(line: str, limit: float, like: Any) -> list[tuple[str, str]]:
        """The words of a line; a word wider than *limit* breaks after its underscores."""
        out: list[tuple[str, str]] = []
        for word in words_of(line):
            glue = " "
            parts = word.split("_") if width_mm(word, like) > limit else [word]
            for k, part in enumerate(parts):
                out.append((part + ("_" if k < len(parts) - 1 else ""), glue))
                glue = ""
        return out

    def balanced(line: str, limit: float, like: Any, lines: int | None = None) -> list[str]:
        """Wrap a line to *limit* mm (or into *lines* lines) with the shortest longest line.

        A word is never cut, except after an underscore when it is wider than the
        line; no short last word stands alone.
        """
        if lines is None and width_mm(line, like) <= limit:
            return [line]
        words = pieces(line, limit if lines is None else np.inf, like)
        if not words:
            return [line]
        if lines is None:
            lines = len(greedy(words, limit, like))
            high = limit
        else:
            high = width_mm(line, like)
        low = max(width_mm(piece, like) for piece, _ in words)
        if low >= high:
            return greedy(words, high, like)
        for _ in range(14):
            middle = (low + high) / 2
            if len(greedy(words, middle, like)) <= lines:
                high = middle
            else:
                low = middle
        return greedy(words, high, like)

    return balanced


def _wrap_wide_text(fig: Any) -> bool:
    """Wrap a title or an axis title that would touch a neighbour panel or the figure edge.

    A centred title or x-axis title may take its panel width and half of the
    free room to the panel beside it on each side (up to the figure edge for an
    outer panel), less a pad; a y-axis title may take the panel height. Only a
    wider text wraps: each explicit line on its own, into lines of about equal
    width, so that no short last word stands alone. The titles of one row then
    get the same number of lines where their words allow it (two words or more
    for each line). A centred title keeps clear of a panel letter at its left
    (on its first line, where the letter stands). Widths come from the
    renderer, and math text ($...$) breaks only at spaces outside it. Return
    True when a text changed.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_mm = 25.4 / fig.dpi
    pad, edge = 1.5, 1.0  # mm: between two texts, and to the figure edge
    shown = [ax for ax in fig.axes if ax.get_visible()]
    frames = {ax: ax.get_window_extent(renderer) for ax in shown}

    def side_room(ax: Any) -> float:
        """The room (mm) that a centred text may take on each side of its panel."""
        frame = frames[ax]
        row = [
            o for o in shown if o is not ax and frames[o].y0 < frame.y1 and frames[o].y1 > frame.y0
        ]
        left = [frames[o].x1 for o in row if frames[o].x1 <= frame.x0 + 1]
        right = [frames[o].x0 for o in row if frames[o].x0 >= frame.x1 - 1]
        # Half of the gap to a neighbour less half a pad; up to the edge less a margin.
        room_left = (
            (frame.x0 - max(left)) / 2 * to_mm - pad / 2 if left else frame.x0 * to_mm - edge
        )
        room_right = (
            (min(right) - frame.x1) / 2 * to_mm - pad / 2
            if right
            else (fig.bbox.width - frame.x1) * to_mm - edge
        )
        return float(max(min(room_left, room_right), 0.0))

    balanced = _text_wrapper(fig, renderer)

    def plain(text: Any) -> bool:
        return bool(text.get_text().strip()) and text.get_visible()

    changed = False
    letters: dict[Any, str] = {}
    for ax in shown:
        frame = frames[ax]
        width = frame.width * to_mm
        room = width + 2 * side_room(ax)
        letter = ax._left_title.get_text().strip()
        first_room = room  # the first line of a title shares its line with a panel letter
        if letter and len(letter) <= 2 and ax.title.get_text().strip():
            letters[ax] = letter  # a centred first line clear of the letter on both sides
            first_room = width - 2 * (
                ax._left_title.get_window_extent(renderer).width * to_mm + 1.5
            )
        texts = [(ax.title, first_room, room), (ax._left_title, width, width)]
        if ax.axison:
            texts += [(ax.xaxis.label, room, room)]
            along = frame.height * to_mm  # a y-axis title may take the panel height
            texts += [(ax.yaxis.label, along, along)]
        for text, head_mm, rest_mm in texts:
            if not plain(text):
                continue
            box = text.get_window_extent(renderer)
            length = (box.height if text is ax.yaxis.label else box.width) * to_mm
            if length <= min(head_mm, rest_mm) + 0.3:
                continue
            label = text.get_text()
            head, *rest = label.split("\n")
            wrapped = balanced(head, max(head_mm, 5.0), text)
            for line in rest:
                wrapped += balanced(line, max(rest_mm, 5.0), text)
            if wrapped != label.split("\n"):
                text.set_text("\n".join(wrapped))
                changed = True
    # The titles of one row: the same number of lines where the words allow it.
    rows: dict[int, list[Any]] = {}
    for ax in shown:
        if plain(ax.title):
            rows.setdefault(round(frames[ax].y1), []).append(ax)
    for members in rows.values():
        most = max(len(ax.title.get_text().split("\n")) for ax in members)
        for ax in members:
            label = ax.title.get_text()
            if "\n" in label or len(label.split()) < 2 * most:
                continue
            wrapped = balanced(label, 0.0, ax.title, lines=most)
            if wrapped != [label]:
                ax.title.set_text("\n".join(wrapped))
                changed = True
    title = getattr(fig, "_suptitle", None)  # a figure title wider than the figure wraps
    if title is not None and plain(title):
        room = fig.bbox.width * to_mm - 2 * edge
        lines = [
            part for line in title.get_text().split("\n") for part in balanced(line, room, title)
        ]
        if lines != title.get_text().split("\n"):
            title.set_text("\n".join(lines))
            changed = True
    for ax, letter in letters.items():  # the letter on the first line of its title
        ax._left_title.set_text(letter + "\n" * (len(ax.title.get_text().split("\n")) - 1))
    return changed


def _clear_corner_labels(fig: Any) -> None:
    """Blank the y tick label 0 of every panel whose y-axis starts at 0 and has x tick labels.

    In such a panel (for example -log10 p from 0) the first x tick label and
    the y label 0 can meet at the corner. The rule does not look at the ticks,
    so every figure of a series looks the same. A panel marked with
    ``_eigen_from_zero`` counts as starting at 0: its small margin under 0
    only keeps a marker at 0 whole.
    """
    from matplotlib.ticker import Formatter

    from eigenradiomics.comparison import _labelled_ticks

    class BlankAt(Formatter):
        """A formatter that leaves one tick value without a label."""

        def __init__(self, inner: Any, value: float) -> None:
            self.inner, self.value = inner, value

        def __call__(self, x: float, pos: int | None = None) -> str:
            return "" if np.isclose(x, self.value) else str(self.inner(x, pos))

        def format_ticks(self, values: Any) -> list[str]:
            labels = self.inner.format_ticks(values)
            return [
                "" if np.isclose(v, self.value) else t for v, t in zip(values, labels, strict=True)
            ]

        def get_offset(self) -> str:
            return str(self.inner.get_offset())

    fig.canvas.draw()
    for ax in fig.axes:
        if not (ax.get_visible() and ax.axison) or not _labelled_ticks(ax.xaxis):
            continue
        formatter = ax.yaxis.get_major_formatter()
        from_zero = ax.get_ylim()[0] == 0 or getattr(ax, "_eigen_from_zero", False)
        if from_zero and not getattr(formatter, "_eigen_blank", False):
            blank = BlankAt(formatter, 0.0)
            blank._eigen_blank = True  # type: ignore[attr-defined]
            ax.yaxis.set_major_formatter(blank)


def _hold_by_top(legend: Any) -> None:
    """Anchor a legend by its top edge, so that the gap above it is the same at any dpi."""
    if hasattr(legend, "set_loc"):  # matplotlib 3.8 and later
        legend.set_loc("upper center")
    else:
        legend._loc = 9  # "upper center"


def _place_suptitle(fig: Any, dpi: float | None = None) -> None:
    """Put the figure title a fixed gap (``_LEGEND_PAD``) above the panels, measured at *dpi*."""
    title = getattr(fig, "_suptitle", None)
    if title is None or not title.get_text():
        return
    before = fig.dpi
    if dpi is not None:
        fig.set_dpi(dpi)
    try:
        fig.canvas.draw()
        grid = _panel_extent(fig, fig.canvas.get_renderer())
        title.set_verticalalignment("bottom")
        title.set_y((grid.y1 + _LEGEND_PAD * fig.dpi) / fig.bbox.height)
    finally:
        fig.set_dpi(before)


def _fit_panel_notes(fig: Any) -> None:
    """Keep the notes of a panel (texts placed in axes coordinates) inside the panel.

    A note that crosses its panel wraps, each line into balanced lines, to the
    room from its anchor to the far side of the panel; a note that is then still
    too wide or higher than the panel gets a smaller font, down to 5 pt.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    balanced = _text_wrapper(fig, renderer)
    to_mm = 25.4 / fig.dpi
    for ax in fig.axes:
        if not (ax.get_visible() and ax.axison):  # a diagram without axes places its own texts
            continue
        frame = ax.get_window_extent(renderer)
        for text in ax.texts:
            if text.get_transform() is not ax.transAxes or not text.get_visible():
                continue
            if not text.get_text().strip():
                continue
            box = text.get_window_extent(renderer)
            inside = frame.x0 - 1 <= box.x0 and box.x1 <= frame.x1 + 1
            if inside and frame.y0 - 1 <= box.y0 and box.y1 <= frame.y1 + 1:
                continue
            x = ax.transAxes.transform(text.get_position())[0]
            rooms = {"left": frame.x1 - x, "right": x - frame.x0}
            room_px = rooms.get(text.get_horizontalalignment(), 2 * min(rooms.values()))
            room = room_px * to_mm - 1.0
            original, start = text.get_text(), float(text.get_fontsize())
            size, fits = start, False
            while size >= 5.0 and not fits:
                text.set_fontsize(size)
                lines = [
                    part for line in original.split("\n") for part in balanced(line, room, text)
                ]
                text.set_text("\n".join(lines))
                box = text.get_window_extent(renderer)
                fits = box.width * to_mm <= room + 0.5 and box.height <= frame.height
                size -= 0.5
            if not fits:  # no readable form fits: the note stays as it was
                text.set_text(original)
                text.set_fontsize(start)
                warnings.warn(
                    "A note does not fit its panel, even at 5 pt; use a larger figsize or a "
                    "smaller fontsize.",
                    stacklevel=4,
                )


def _finish_panels(fig: Any) -> None:
    """The checks after the layout: panel notes, line labels, crowded and corner tick labels."""
    from eigenradiomics.comparison import _clear_tick_labels

    _fit_panel_notes(fig)
    fig.canvas.draw()
    _fit_line_labels(fig)
    _clear_tick_labels(fig, [ax for ax in fig.axes if ax.get_visible() and ax.axison])
    _clear_corner_labels(fig)


def _panel_extent(fig: Any, renderer: Any) -> Any:
    """The union of the drawn extents (tight boxes) of the visible axes of a figure."""
    from matplotlib.transforms import Bbox

    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    return Bbox.union([box for box in boxes if box is not None])


def _fit_square_panels(
    fig: Any, rect: Callable[[], tuple[float, float, float, float]] | None
) -> None:
    """Give square panels the figure height that they need, so that no white band stays.

    A panel with a box aspect is smaller than its cell of the layout and stands
    in the middle of the cell. The width of the figure stays: each round makes
    the figure lower by the free height of each row, or higher until the panels
    fill the width of their cells, and lays it out again in *rect* (a function
    of the current figure size); with ``rect=None`` a constrained layout lays it
    out again at the next draw.
    """
    square = [ax for ax in fig.axes if ax.get_visible() and ax.get_box_aspect() is not None]
    for _ in range(6 if square else 0):
        fig.canvas.draw()
        cells = [ax.get_position(original=True) for ax in square]
        boxes = [ax.get_position() for ax in square]
        width, height = fig.get_size_inches()
        free_w = max(c.width - b.width for c, b in zip(cells, boxes, strict=True)) * width
        free_h = max(c.height - b.height for c, b in zip(cells, boxes, strict=True)) * height
        rows = len({round(c.y0, 3) for c in cells})
        aspect = max(float(ax.get_box_aspect()) for ax in square)
        if free_h > 0.01:  # inches
            fig.set_size_inches(width, height - rows * free_h)
        elif free_w > 0.01:
            fig.set_size_inches(width, height + rows * free_w * aspect)
        else:
            return
        if rect is not None:
            fig.tight_layout(rect=rect())


def _move_legend(
    fig: Any,
    legend: Any,
    target: Callable[[Any, Any], tuple[float, float]],
    dpi: float | None = None,
) -> None:
    """Shift a legend by the display offset *target(legend box, panel extent)* gives.

    The anchor is kept in figure coordinates, so the place holds at any dpi. Text
    sizes round to whole pixels, so the shift is measured at *dpi* (the dpi of
    the file), where the gap is then exact.
    """
    from matplotlib.transforms import Bbox

    before = fig.dpi
    if dpi is not None:
        fig.set_dpi(dpi)
    try:
        for _ in range(2):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            dx, dy = target(legend.get_window_extent(renderer), _panel_extent(fig, renderer))
            if abs(dx) < 0.5 and abs(dy) < 0.5:
                return
            anchor = legend.get_bbox_to_anchor()
            moved = Bbox(anchor.get_points() + np.array([dx, dy]))
            legend.set_bbox_to_anchor(
                fig.transFigure.inverted().transform_bbox(moved), transform=fig.transFigure
            )
    finally:
        fig.set_dpi(before)


def _hold_legend_under(fig: Any, legend: Any, dpi: float | None = None) -> None:
    """Freeze a constrained layout and hold its bottom legend a fixed gap under the panels.

    A constrained layout puts an outside legend right under the panels. The
    panels move up into the figure (their heights shrink by the share of the
    gap), so that the figure keeps its size; then the top of the legend moves to
    the gap (``_LEGEND_PAD``) under the lowest drawn artist, measured at *dpi*.
    """
    fig.canvas.draw()
    fig.set_layout_engine("none")
    shown = fig.dpi
    fig.set_dpi(dpi or shown)  # the sizes of the file: text heights change with the dpi
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    grid = _panel_extent(fig, renderer)
    box = legend.get_window_extent(renderer)
    # The room under the panels, as shares of the figure: the gap, the legend and a
    # margin of 1.5 mm, so that the legend stays inside the figure.
    margin = 1.5 / 25.4 * fig.dpi / fig.bbox.height
    legend_h = box.height / fig.bbox.height
    need = _LEGEND_PAD * fig.dpi / fig.bbox.height + legend_h + margin
    extra = max(need - grid.y0 / fig.bbox.height, 0.0)
    low = margin + legend_h  # the top of the legend at the bottom of the figure
    fig.set_dpi(shown)
    if extra > 0 and low + extra < 1:
        scale = (1 - low - extra) / (1 - low)
        for ax in fig.axes:
            pos = ax.get_position()
            ax.set_position(
                (pos.x0, low + extra + (pos.y0 - low) * scale, pos.width, pos.height * scale)
            )
    _hold_by_top(legend)
    _move_legend(
        fig,
        legend,
        lambda box, grid: (
            (grid.x0 + grid.x1 - box.x0 - box.x1) / 2,
            grid.y0 - _LEGEND_PAD * fig.dpi - box.y1,
        ),
        dpi,
    )


def _place_legend(fig: Any, legend: Any, dpi: float | None = None) -> None:
    """Put a figure legend a fixed gap (``_LEGEND_PAD``) under the panels.

    The panels are laid out above a band for the legend; a legend taller than a
    third of the figure makes the figure taller by its own height, so that the
    panels keep their size and the legend never covers them. Square panels then
    get a figure that fits them (no white band between rows or columns). Last,
    the top of the legend moves to the fixed gap under the lowest drawn artist
    of the panels, centred under them; the tight save crops the room under it.
    So the gap is the same for every figure size, tick label and number of
    panels; it is measured at *dpi*, the dpi of the file.
    """
    fig.tight_layout()
    if _wrap_wide_text(fig):
        fig.tight_layout()
    fig.canvas.draw()
    legend_h = legend.get_window_extent().height / fig.dpi  # inches
    width, height = fig.get_size_inches()
    if legend_h > height / 3:
        fig.set_size_inches(width, height + legend_h)

    def rect() -> tuple[float, float, float, float]:
        room = (legend_h + _LEGEND_PAD) / fig.get_size_inches()[1] + 0.01
        return (0.0, min(room, 0.9), 1.0, 1.0)

    fig.tight_layout(rect=rect())
    _fit_square_panels(fig, rect)
    _finish_panels(fig)
    _hold_by_top(legend)
    _move_legend(
        fig,
        legend,
        lambda box, grid: (
            (grid.x0 + grid.x1 - box.x0 - box.x1) / 2,
            grid.y0 - _LEGEND_PAD * fig.dpi - box.y1,
        ),
        dpi,
    )
    _place_suptitle(fig, dpi)


def _place_legend_beside(
    fig: Any, axes: Sequence[Any], make_legend: Callable[..., Any], dpi: float | None = None
) -> None:
    """Square panels: the legend right of the panels when it fits there, else below them.

    The legend fits when it is no wider than the room that the square panels
    leave free across the figure, and no taller than the panels. At the right,
    it stands a fixed gap (``_LEGEND_PAD``) from the rightmost drawn artist of
    the panels, centred on them; below, :func:`_place_legend` places it.
    """
    from matplotlib.transforms import Bbox

    fig.tight_layout()
    if _wrap_wide_text(fig):
        fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad = _LEGEND_PAD * fig.dpi
    grid = Bbox.union([ax.get_tightbbox(renderer) for ax in axes])
    trial = make_legend(loc="center left", anchor=(0.0, 0.5), columns=1)
    box = trial.get_window_extent(renderer)
    trial.remove()
    if box.width + 2 * pad > fig.bbox.width - grid.width or box.height > grid.height:
        _place_legend(fig, make_legend(), dpi)
        return
    legend_w = box.width / fig.dpi  # inches

    def rect() -> tuple[float, float, float, float]:
        return (0.0, 0.0, 1 - (legend_w + _LEGEND_PAD) / fig.get_size_inches()[0], 1.0)

    fig.tight_layout(rect=rect())
    _fit_square_panels(fig, rect)
    _finish_panels(fig)
    legend = make_legend(loc="center left", anchor=(0.0, 0.5), columns=1)
    _move_legend(
        fig,
        legend,
        lambda box, grid: (
            grid.x1 + _LEGEND_PAD * fig.dpi - box.x0,
            (grid.y0 + grid.y1 - box.y0 - box.y1) / 2,
        ),
        dpi,
    )
    _place_suptitle(fig, dpi)


#: The gap between two square panels of a millimetre grid (mm).
_GRID_GAP = 3.0


def _square_grid(
    fig: Any,
    panels: Sequence[Any],
    n_columns: int,
    page: tuple[float, float | None, bool],
    legend: Any,
    set_texts: Callable[[float], None],
    advice: str,
) -> Callable[[Any, Any], tuple[float, float]]:
    """Lay out square panels in rows of *n_columns* on a millimetre page, above a legend.

    The panels fill the page width and shrink under the height limit of the page,
    to 30 mm at the least; a figure that still needs more height warns with
    *advice*. *set_texts(side)* sets the titles and axis labels for a panel side
    of *side* mm (they may wrap to it). The room that they take around the panels
    is measured at that side, so a few rounds settle the layout. A page that is
    not fixed narrows to the panels and the legend. Return the shift for
    :func:`_move_legend` that puts the legend a fixed gap (``_LEGEND_PAD``) under
    the panels, centred on them and inside the page.
    """
    width, limit, fixed = page
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    mm = 25.4 / fig.dpi
    legend_box = legend.get_window_extent(renderer)
    legend_h, legend_w = legend_box.height * mm, legend_box.width * mm
    margin, gap_y, smallest = 2.0, 3.0, 30.0
    n = len(panels)
    n_rows = -(-n // n_columns)

    def rooms(side: float) -> tuple[list[float], list[float], list[float], list[float]]:
        """Set the texts for a panel side of *side* mm; return the room (mm) of each
        column at the left and the right, and of each row above and under."""
        fig_w, fig_h = fig.get_size_inches() * 25.4
        for ax in panels:
            x0, y0, _, _ = ax.get_position().bounds  # measure at the size the panel gets
            ax.set_position((x0, y0, side / fig_w, side / fig_h))
        set_texts(side)
        fig.canvas.draw()
        boxes = [(ax.get_window_extent(renderer), ax.get_tightbbox(renderer)) for ax in panels]
        left, right = [0.0] * n_columns, [0.0] * n_columns
        above, under = [0.0] * n_rows, [0.0] * n_rows
        for index, (frame, tight) in enumerate(boxes):
            row, column = divmod(index, n_columns)
            left[column] = max(left[column], (frame.x0 - tight.x0) * mm)
            right[column] = max(right[column], (tight.x1 - frame.x1) * mm)
            above[row] = max(above[row], (tight.y1 - frame.y1) * mm)
            under[row] = max(under[row], (frame.y0 - tight.y0) * mm)
        return left, right, above, under

    def height(side: float, above: list[float], under: list[float]) -> float:
        rows = sum(above) + sum(under) + n_rows * side + (n_rows - 1) * gap_y
        return float(2 * margin + rows + _LEGEND_PAD * 25.4 + legend_h)

    # The panels fill the page width and shrink under a page limit; the titles
    # wrap to the panels, so a few rounds.
    left, right, above, under = rooms(50.0)
    side = 0.0
    for _ in range(4):
        free = width - 2 * margin - sum(left) - sum(right) - (n_columns - 1) * _GRID_GAP
        new = free / n_columns
        while limit is not None and height(new, above, under) > limit and new > smallest:
            new = max(new - 1.0, smallest)
        if abs(new - side) < 0.05:
            break
        side = new
        left, right, above, under = rooms(side)
    total_h = height(side, above, under)
    if limit is not None and total_h > limit + 0.5:
        warnings.warn(
            f"The figure needs {total_h:.0f} mm, more than the {limit:.0f} mm of the page; use "
            f"{advice}.",
            stacklevel=3,
        )
    content_w = sum(left) + sum(right) + n_columns * side + (n_columns - 1) * _GRID_GAP
    figure_w = width if fixed else min(width, max(content_w, legend_w) + 2 * margin)
    figure_h = max(limit, total_h) if fixed and limit is not None else total_h
    fig.set_size_inches(figure_w / 25.4, figure_h / 25.4)
    start_x = (figure_w - content_w) / 2
    top = (figure_h - total_h) / 2 + margin
    for row in range(n_rows):
        x = start_x
        for column in range(n_columns):
            index = row * n_columns + column
            x += left[column]
            if index < n:
                y = top + above[row]
                panels[index].set_position(
                    (x / figure_w, 1 - (y + side) / figure_h, side / figure_w, side / figure_h)
                )
            x += side + right[column] + _GRID_GAP
        top += above[row] + side + under[row] + gap_y

    def legend_shift(box: Any, _: Any) -> tuple[float, float]:
        """The top of the legend a fixed gap under the lowest x label, centred, inside the page."""
        edge, page_w = margin / 25.4 * fig.dpi, fig.bbox.width
        if box.width > page_w - 2 * edge:
            dx = page_w / 2 - (box.x0 + box.x1) / 2
        else:
            dx = (start_x + content_w / 2) / figure_w * page_w - (box.x0 + box.x1) / 2
            dx = min(max(dx, edge - box.x0), page_w - edge - box.x1)
        bottom = min(ax.get_tightbbox().y0 for ax in panels)
        return dx, bottom - _LEGEND_PAD * fig.dpi - box.y1

    return legend_shift


def _in_order(categories: Sequence[str], preferred: Mapping[str, Any]) -> list[str]:
    """The categories in the key order of *preferred*, then the rest sorted."""
    first = [c for c in preferred if c in categories]
    return first + sorted(c for c in categories if c not in preferred)


def _is_nested(table: pd.DataFrame, inner: str, outer: str) -> bool:
    """True when each value of *inner* occurs with one value of *outer* only."""
    pairs = table[[inner, outer]].dropna().astype(str).drop_duplicates()
    return bool(len(pairs)) and not pairs[inner].duplicated().any()


#: The places of a label around its point, nearest first, and their text alignment.
_AROUND = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
_ALIGN_X = {1.0: "left", -1.0: "right", 0.0: "center"}
_ALIGN_Y = {1.0: "bottom", -1.0: "top", 0.0: "center"}
_RINGS = [(r * dx, r * dy) for r in (4, 10, 18, 28) for dx, dy in _AROUND]
_FEW = 15  # the most points that get a name each by default


def _crowd(box: Any, frame_box: Any, placed: Sequence[Any], points: np.ndarray) -> float:
    """The points under a label box; inf when it leaves the frame or meets a placed label."""
    if (
        box.x0 < frame_box.x0
        or box.x1 > frame_box.x1
        or box.y0 < frame_box.y0
        or box.y1 > frame_box.y1
        or any(box.overlaps(other) for other in placed)
    ):
        return float(np.inf)
    inside = (points[:, 0] > box.x0) & (points[:, 0] < box.x1)
    inside &= (points[:, 1] > box.y0) & (points[:, 1] < box.y1)
    return float(inside.sum())


def _box_distance(box: Any, xy: np.ndarray) -> np.ndarray:
    """The distance (display units) of each point of *xy* to the box; 0 inside it."""
    xy = np.atleast_2d(xy)
    dx = np.maximum(np.maximum(box.x0 - xy[:, 0], xy[:, 0] - box.x1), 0.0)
    dy = np.maximum(np.maximum(box.y0 - xy[:, 1], xy[:, 1] - box.y1), 0.0)
    return np.asarray(np.hypot(dx, dy))


def _nearest_to(box: Any, anchor: np.ndarray, others: np.ndarray) -> bool:
    """True when the point at *anchor* is nearer to *box* than each point of *others*."""
    return not len(others) or bool(
        _box_distance(box, anchor)[0] < _box_distance(box, others).min()
    )


def _name_points(
    ax: Any,
    spots: Sequence[tuple[float, float]],
    names: Sequence[Any],
    renderer: Any,
    fontsize: float,
    placed: list[Any],
    points: np.ndarray,
    *,
    bold: bool = False,
    own: bool = True,
) -> None:
    """Name points in data units, in order, so that no two labels meet.

    Each name takes the nearest of 32 places around its point (4 rings of 8
    directions) that stays inside the axes and clear of the boxes in *placed*,
    with no point of *points* (display units) under it; else the least crowded
    place. With *own* (the names of points, not of groups), a name stands next
    to its point (closer than 18 pt) only where its point is the nearest point
    to the name, so that a reader can never take the name for a neighbour's.
    A name 18 pt or more from its point, or nearer to another point, gets a thin
    leader line. The text is 1 pt under *fontsize*, near black with a white
    halo; *placed* grows.
    """
    from matplotlib import patheffects

    frame_box = ax.get_window_extent(renderer)
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    style = {
        "fontsize": fontsize - 1,
        "fontweight": "bold" if bold else "normal",
        "color": "0.1",
        "zorder": 6,
    }
    for name, spot in zip(names, spots, strict=True):
        anchor = ax.transData.transform(spot)
        others = points[np.hypot(*(points - anchor).T) > 0.5] if own else points[:0]
        probe = ax.annotate(
            str(name), xy=spot, xytext=_RINGS[0], textcoords="offset points", **style
        )
        tries: list[tuple[float, tuple[int, int]]] = []
        for offset in _RINGS:
            probe.xyann = offset
            probe.set_horizontalalignment(_ALIGN_X[np.sign(offset[0])])
            probe.set_verticalalignment(_ALIGN_Y[np.sign(offset[1])])
            box = probe.get_window_extent(renderer)
            crowd = _crowd(box, frame_box, placed, points)
            if (
                crowd == 0
                and max(abs(v) for v in offset) < 18
                and not _nearest_to(box, anchor, others)
            ):
                crowd = 0.5  # clear, but nearer to another point: not next to its own
            tries.append((crowd, offset))
            if crowd == 0:
                break  # the first clear place, the closest to the point
        offset = min(tries, key=lambda t: t[0])[1]
        probe.xyann = offset
        probe.set_horizontalalignment(_ALIGN_X[np.sign(offset[0])])
        probe.set_verticalalignment(_ALIGN_Y[np.sign(offset[1])])
        box = probe.get_window_extent(renderer)
        far = max(abs(v) for v in offset) >= 18 or not _nearest_to(box, anchor, others)
        probe.remove()
        label = ax.annotate(
            str(name),
            xy=spot,
            xytext=offset,
            textcoords="offset points",
            ha=_ALIGN_X[np.sign(offset[0])],
            va=_ALIGN_Y[np.sign(offset[1])],
            path_effects=halo,
            arrowprops={"arrowstyle": "-", "color": "0.3", "linewidth": 0.5} if far else None,
            **style,
        )
        label.set_in_layout(False)
        placed.append(label.get_window_extent(renderer))


def _group_colouring(
    frame: pd.DataFrame,
    keys: pd.Series | pd.Index,
    color_by: str | pd.Series | Mapping[Any, Any] | None,
    palette: Mapping[str, Any] | None,
) -> tuple[pd.DataFrame, str | None, Mapping[str, Any] | None]:
    """Colour by a mapping of outcome to group (for example modules), not only by a column.

    A Series or mapping as *color_by* adds the group of each row (by *keys*) as the
    column ``_group``, with the module colours as the default palette. A column
    name or None stays as it is.
    """
    if color_by is None or isinstance(color_by, str):
        return frame, color_by, palette
    from eigenradiomics.plotting import module_color_map

    group_of = pd.Series(color_by)
    groups = pd.Series(np.asarray(keys), index=frame.index).map(group_of)
    frame = frame.assign(_group=groups.astype(object).where(groups.notna(), None))
    if palette is None:
        palette = {str(k): v for k, v in module_color_map(group_of.dropna()).items()}
    return frame, "_group", palette


def _name_few(
    ax: Any,
    xs: pd.Series,
    ys: pd.Series,
    names: pd.Series | Sequence[Any],
    label_points: bool | None,
    fontsize: float,
) -> None:
    """Name the points of a panel: by default when it has 15 or fewer (see _name_points)."""
    if not len(xs) or not (label_points if label_points is not None else len(xs) <= _FEW):
        return
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x = np.clip(np.asarray(xs, dtype=float), *ax.get_xlim())
    y = np.asarray(ys, dtype=float)
    points = ax.transData.transform(np.column_stack([x, y]))
    _name_points(ax, list(zip(x, y, strict=True)), list(names), renderer, fontsize, [], points)


def _draw_points(
    ax: Any,
    frame: pd.DataFrame,
    x: str,
    color_by: str | None,
    marker_by: str | None,
    color_map: Mapping[str, Any],
    marker_map: Mapping[str, str],
    fontsize: float,
) -> None:
    """Scatter the rows of *frame* (columns *x*, ``_y`` and ``_sig``) as the volcano does.

    A significant point is filled in the colour of its category, with an outline
    in a deeper shade; the others are open grey markers.
    """
    frame = frame.assign(
        _marker=(
            frame[marker_by].astype(str).map(marker_map).fillna("o")
            if (marker_by and marker_map)
            else "o"
        ),
        _colour=(
            frame[color_by].astype(str).map(color_map).fillna(_NONSIG_COLOR)
            if (color_map and color_by)
            else _SIG_HIGHLIGHT
        ),
    )
    size = 2.0 * fontsize
    for (marker, significant), part in frame.groupby(["_marker", "_sig"], sort=False):
        if significant:
            ax.scatter(
                part[x],
                part["_y"],
                marker=marker,
                s=size,
                c=part["_colour"].tolist(),
                edgecolors=[outline_color(colour) for colour in part["_colour"]],
                linewidths=0.4,
                alpha=0.9,
                zorder=3,
            )
        else:
            ax.scatter(
                part[x],
                part["_y"],
                marker=marker,
                s=size,
                facecolors="none",
                edgecolors=_NONSIG_EDGE,
                linewidths=0.6,
                alpha=0.8,
                zorder=2,
            )


def _draw_volcano_panel(
    ax: Any,
    data: pd.DataFrame,
    tier: str,
    color_by: str | None,
    marker_by: str | None,
    color_map: Mapping[str, Any],
    marker_map: Mapping[str, str],
    fdr_alpha: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    x_label: str,
    fontsize: float = 8,
    threshold_lines: bool = True,
) -> None:
    ax.set_title(tier)
    ax.set_xlabel(x_label)
    if data.empty:
        ax.text(0.5, 0.5, "no fitted features", ha="center", va="center", transform=ax.transAxes)
        return
    frame = data.assign(_xc=np.clip(data["_x"].to_numpy(), xlim[0], xlim[1]))
    _draw_points(ax, frame, "_xc", color_by, marker_by, color_map, marker_map, fontsize)
    ax.axvline(0, color="black", linestyle="-", linewidth=0.6, alpha=0.6, zorder=1)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    if not threshold_lines:
        return
    nominal = -np.log10(fdr_alpha)
    ax.axhline(nominal, color=_NONSIG_EDGE, linestyle=":", linewidth=1.0, zorder=1)
    significant_p = data.loc[data["_sig"], "p_value"]
    label_size = fontsize - 1
    labels = []
    if len(significant_p):
        cut = -np.log10(max(float(significant_p.max()), np.nextafter(0, 1)))
        ax.axhline(cut, color="black", linestyle="--", linewidth=0.9, zorder=1)
        fdr_text = f"FDR = {fdr_alpha:g} "
        labels.append((ax.text(xlim[1], cut, fdr_text, ha="right", fontsize=label_size), cut))
    p_text = ax.text(
        xlim[1], nominal, f"p = {fdr_alpha:g} ", ha="right", fontsize=label_size, color="0.3"
    )
    labels.append((p_text, nominal))
    ax._eigen_line_labels = labels  # placed by _fit_line_labels after the layout


def _clear_touching_ticks(fig: Any) -> None:
    """Blank a y tick label that touches a text of another axes (thin stacked tracks).

    The tick keeps its mark; the label goes, so that the titles and the labels
    of the axes next to it stay readable.
    """
    from matplotlib.ticker import FixedFormatter, FixedLocator

    from eigenradiomics.comparison import _labelled_ticks

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    shown = [ax for ax in fig.axes if ax.get_visible() and ax.axison]

    def texts_of(ax: Any) -> list[Any]:
        found = [ax.title, ax.xaxis.label, ax.yaxis.label]
        found += [tick.label1 for axis in (ax.xaxis, ax.yaxis) for tick in _labelled_ticks(axis)]
        return [text.get_window_extent(renderer) for text in found if text.get_text().strip()]

    boxes = {ax: texts_of(ax) for ax in shown}
    for ax in shown:
        ticks = _labelled_ticks(ax.yaxis)
        others = [box for other in shown if other is not ax for box in boxes[other]]
        labels = [tick.label1.get_text() for tick in ticks]
        touching = [
            any(tick.label1.get_window_extent(renderer).overlaps(box) for box in others)
            for tick in ticks
        ]
        if any(touching):
            ax.yaxis.set_major_locator(FixedLocator([tick.get_loc() for tick in ticks]))
            ax.yaxis.set_major_formatter(
                FixedFormatter(
                    ["" if hit else label for label, hit in zip(labels, touching, strict=True)]
                )
            )


def _shrink_crowded_texts(fig: Any, ax: Any, smallest: float = 5.0) -> None:
    """Make the texts of a diagram panel (axes off) smaller until no two touch, to 5 pt."""
    from matplotlib.text import Text

    def touching() -> bool:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [Text.get_window_extent(text, renderer) for text in ax.texts if text.get_text()]
        return any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])

    while touching():
        sizes = [float(text.get_fontsize()) for text in ax.texts]
        if max(sizes, default=0.0) <= smallest:
            return
        for text, size in zip(ax.texts, sizes, strict=True):
            text.set_fontsize(max(size - 0.5, smallest))


def _stagger_tick_labels(fig: Any, axis: Any, gap_mm: float = 1.0) -> None:
    """Put a flat x tick label that would touch the one before it on a lower line.

    Each label takes the first line where it keeps *gap_mm* from the label
    before it on that line, so close labels alternate between lines.
    """
    from eigenradiomics.comparison import _labelled_ticks

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ticks = sorted(_labelled_ticks(axis), key=lambda tick: tick.get_loc())
    if len(ticks) < 2 or any(tick.label1.get_rotation() % 180 for tick in ticks):
        return
    gap = gap_mm / 25.4 * fig.dpi
    ends: list[float] = []  # the right end of the last label on each line
    lines = []
    for tick in ticks:
        box = tick.label1.get_window_extent(renderer)
        line = next((k for k, end in enumerate(ends) if box.x0 >= end + gap), len(ends))
        if line == len(ends):
            ends.append(-np.inf)
        ends[line] = box.x1
        lines.append(line)
    if max(lines) == 0:
        return
    size = ticks[0].label1.get_fontsize()
    labels = [
        "\n" * line + tick.label1.get_text() for tick, line in zip(ticks, lines, strict=True)
    ]
    axis.set_ticks([tick.get_loc() for tick in ticks], labels, fontsize=size)


_BAR_MM = 3.0  # the thickness of a lying colour bar under the plots
_BAR_GAP = 0.06  # inches between the lowest text above that bar and the bar


def _place_bar_under(fig: Any, bar: Any, host: Any) -> None:
    """Show a lying colour bar centred under *host*, a fixed gap under the lowest artist.

    The bar is a fifth of the width of *host*. The lowest artist is the lowest
    drawn box of the other axes over the span of the bar, for example the turned
    feature names under a panel, so that the bar never covers them. When the bar
    and its headings do not fit under it, the grid of *host* moves up by the
    missing room; the figure keeps its size.
    """
    bar.set_visible(True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    whole, frame = bar.get_tightbbox(renderer), bar.get_window_extent(renderer)
    below = frame.y1 - whole.y0  # pixels from the top of the bar to its lowest heading
    gap = _BAR_GAP * fig.dpi

    def span() -> tuple[float, float, float]:  # the x of the bar, its length, the lowest artist
        main = host.get_position()
        x0, length = main.x0 + 0.4 * main.width, 0.2 * main.width
        left, right = x0 * fig.bbox.width, (x0 + length) * fig.bbox.width
        others = [ax for ax in fig.axes if ax is not bar and ax.get_visible()]
        boxes = [ax.get_tightbbox(renderer) for ax in others]
        return x0, length, min(box.y0 for box in boxes if box.x0 < right and box.x1 > left)

    x0, length, lowest = span()
    missing = below + 2 * gap - lowest
    if missing > 0:
        grid = host.get_subplotspec().get_gridspec()
        grid.update(bottom=grid.get_subplot_params(fig).bottom + missing / fig.bbox.height)
        fig.canvas.draw()
        x0, length, lowest = span()
    top = (lowest - gap) / fig.bbox.height
    bar.set_position(
        (x0, top - frame.height / fig.bbox.height, length, frame.height / fig.bbox.height)
    )


def plot_rwas_manhattan(
    result: FeatureAssociationResult | pd.DataFrame,
    catalog: FeatureCatalog | pd.DataFrame | None = None,
    *,
    tier: str | None = None,
    group_by: str = "family",
    order: Sequence[str] | None = None,
    strips: Sequence[Strip] | None = None,
    bars: Sequence[Bar] | None = None,
    corr_panel: CorrPanel | None = None,
    fdr_alpha: float = 0.05,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot an RWAS Manhattan plot of feature associations.

    Features are plotted on the horizontal axis grouped by their catalog family
    or group, with alternating shading and labels. The vertical axis represents
    the -log10 association p-value. A p-value of 0 (underflow) is plotted at
    ``-log10`` of the smallest positive float (about 323.3). Only rows with the
    status ``"ok"`` are plotted. Custom tracks
    (categorical strips, numeric bars, and correlation panels) can be aligned
    horizontally under the plot.

    Parameters
    ----------
    result : FeatureAssociationResult or pandas.DataFrame
        Output of `compute_feature_associations`.
    catalog : FeatureCatalog or pandas.DataFrame, optional
        Used to resolve feature groups/families.
    tier : str, optional
        Which model tier to show (default: first tier in results).
    group_by : str, default="family"
        Catalog column to group features by on the horizontal axis.
    order : sequence of str, optional
        Custom ordering of features. If None, features are ordered by group_by
        then by feature name.
    strips : sequence of Strip, optional
        Categorical annotation strips to draw below the plot.
    bars : sequence of Bar, optional
        Numeric annotation bars to draw below the plot.
    corr_panel : CorrPanel, optional
        A feature-by-variable correlation panel to draw transposed below the plot.
    fdr_alpha : float, default=0.05
        FDR threshold for "significant" points and the reference lines. The grey
        dashed line is at the nominal p = ``fdr_alpha``. The black dotted line is at
        the largest p-value with FDR < ``fdr_alpha`` (the FDR cut).
    figsize : tuple of float, optional
        Figure size.
    title : str, optional
        Figure title.
    path : str or Path, optional
        If set, save the figure to this file path.
    dpi : int, default=300
        The resolution in dots per inch (DPI) for saving the image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy of the plot. Enabled globally by the
        ``SAVE_PDF`` environment variable.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy of the plot. Enabled globally by the
        ``SAVE_TIFF`` environment variable. DPI is set by the ``TIFF_DPI`` environment
        variable (falling back to ``dpi``).

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch

    from eigenradiomics._colors import family_colors
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics.plotting import (
        _assign_colors,
        _draw_bottom_bars,
        _draw_top_strips,
    )

    # Resolve DataFrame
    if isinstance(result, FeatureAssociationResult):
        _single_term(result)
    df = result.table.copy() if isinstance(result, FeatureAssociationResult) else result.copy()

    # Annotate catalog
    if catalog is not None:
        df = _annotate_catalog(df, catalog)

    if group_by not in df.columns:
        df[group_by] = "All Features"

    # Handle tier
    if "model" in df.columns:
        if tier is None:
            available_tiers = list(df["model"].dropna().unique())
            if len(available_tiers) > 0:
                tier = available_tiers[0]
        if tier is not None:
            df = df[df["model"] == tier]

    df = df[df["status"].eq("ok") & df["p_value"].notna()].copy()

    if df.empty:
        raise ValueError("No fitted features available to plot.")

    # Determine unique features in this subset
    all_features = df["feature"].unique()

    # Determine ordering of features
    if order is not None:
        order_names = [feat for feat in order if feat in all_features]
    else:
        if group_by == "family":
            IBSI_FAMILY_ORDER = [
                "morphology",
                "intensity",
                "histogram",
                "ivh",
                "glcm",
                "glrlm",
                "glszm",
                "gldzm",
                "ngtdm",
                "ngldm",
            ]
            present_families = df[group_by].dropna().unique()
            existing_cats = [c for c in IBSI_FAMILY_ORDER if c in present_families]
            other_cats = sorted(c for c in present_families if c not in existing_cats)
            full_order = existing_cats + other_cats
            df_sorted = df.copy()
            df_sorted[group_by] = pd.Categorical(
                df_sorted[group_by], categories=full_order, ordered=True
            )
            df_sorted = df_sorted.sort_values(by=[group_by, "feature"])
        else:
            df_sorted = df.sort_values(by=[group_by, "feature"])
        order_names = list(df_sorted["feature"].unique())

    if not order_names:
        raise ValueError("No features match the specified order or are present in results.")

    n = len(order_names)

    # Reindex df to order_names
    df_ordered = df.set_index("feature").reindex(order_names).reset_index()
    df_ordered["_y"] = -np.log10(df_ordered["p_value"].clip(lower=np.nextafter(0, 1)))
    df_ordered["_sig"] = df_ordered["p_fdr"].lt(fdr_alpha)

    # Assign group colors
    if isinstance(df_ordered[group_by].dtype, pd.CategoricalDtype):
        unique_groups = list(df_ordered[group_by].dropna().unique().categories)
        present = set(df_ordered[group_by].dropna().unique())
        unique_groups = [g for g in unique_groups if g in present]
    else:
        unique_groups = sorted(df_ordered[group_by].dropna().unique())
    family = family_colors(unique_groups)  # family groups and families: the group colours
    group_colors = (
        {group: family[group] for group in unique_groups}
        if family
        else _assign_colors(unique_groups, None)
    )

    # Color map for the points
    colors = []
    for _, row in df_ordered.iterrows():
        if row["_sig"]:
            colors.append(group_colors.get(row[group_by], "#B8B8B8"))
        else:
            colors.append("#B8B8B8")

    # Layout dimensions
    n_strips = len(strips) if strips else 0
    n_bars = len(bars) if bars else 0
    has_corr = corr_panel is not None

    # Calculate grid ratios
    height_ratios = [10.0]  # Manhattan plot
    for _ in range(n_strips):
        height_ratios.append(0.32)
    for _ in range(n_bars):
        height_ratios.append(1.1)
    if corr_panel is not None:
        n_vars = corr_panel.data.shape[1]
        height_ratios.append(max(1.0, 0.3 * n_vars))
    else:
        height_ratios.append(1.0)  # room for the tick labels

    # Determine grid columns (main + legend)
    strip_color_maps: list[dict[Any, Any]] = []
    legend_blocks: list[tuple[str, dict[Any, Any]]] = []
    if strips:
        for index, strip in enumerate(strips):
            ordered_cats = strip.data.reindex(order_names)
            unique_cats = list(dict.fromkeys(ordered_cats.dropna()))
            explicit = strip.colors if strip.colors is not None else family_colors(unique_cats)
            color_map = _assign_colors(unique_cats, explicit)
            strip_color_maps.append(color_map)
            legend_blocks.append((strip.title or f"strip {index + 1}", color_map))

    if group_colors:
        legend_blocks.append((group_by.capitalize(), group_colors))

    has_legend = bool(legend_blocks)
    width_ratios = [10.0]
    if has_legend:
        width_ratios.append(2.6)

    # Subplots configuration
    apply_science_style()
    if figsize is None:
        width = 7.0 + (2.6 if has_legend else 0.0)
        height = 4.0 + 0.32 * n_strips + 1.1 * n_bars + (1.5 if has_corr else 0.0)
        figsize = (width, height)

    fig = plt.figure(figsize=figsize)
    bar_axes: Any = None  # the colour bar of the panel
    grid = fig.add_gridspec(
        len(height_ratios),
        len(width_ratios),
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        wspace=0.02,
        hspace=0.08,
    )

    # 1. Main Manhattan Plot
    ax_main = fig.add_subplot(grid[0, 0])

    # Shade alternating groups (contiguous blocks of family)
    boundaries = []
    current_family = None
    start_idx = 0
    for idx, _name in enumerate(order_names):
        fam = df_ordered.loc[idx, group_by]
        if idx == 0:
            current_family = fam
        elif fam != current_family:
            boundaries.append((current_family, start_idx, idx - 1))
            current_family = fam
            start_idx = idx
    boundaries.append((current_family, start_idx, n - 1))

    for i, (_fam, start, end) in enumerate(boundaries):
        if i % 2 == 1:
            ax_main.axvspan(start - 0.5, end + 0.5, color="#F5F5F5", alpha=0.6, zorder=1)

    # Plot scatter
    x_coords = np.arange(n)
    y_coords = df_ordered["_y"].to_numpy()

    ax_main.scatter(
        x_coords,
        y_coords,
        c=[to_rgba(color, 0.8) for color in colors],
        s=18,
        edgecolors=[  # a deeper shade of its own colour for each significant point
            to_rgba(outline_color(color), 0.8) if sig else (0.0, 0.0, 0.0, 0.0)
            for color, sig in zip(colors, df_ordered["_sig"], strict=True)
        ],
        linewidths=0.4,
        zorder=3,
    )

    # Draw reference lines
    ax_main.axhline(-np.log10(fdr_alpha), color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    sig_df = df_ordered[df_ordered["_sig"]]
    if not sig_df.empty:
        max_sig_p = max(sig_df["p_value"].max(), np.nextafter(0, 1))
        ax_main.axhline(
            -np.log10(max_sig_p), color="black", linestyle=":", linewidth=1.0, alpha=0.8
        )

    # Decoration
    ax_main.set_xlim(-0.5, n - 0.5)
    ax_main.set_ylim(0, max(1.5, float(df_ordered["_y"].max()) * 1.1))
    ax_main.set_ylabel(r"$-\log_{10}$ p")

    # Ticks for families (centered on each block)
    tick_positions = [(start + end) / 2 for _, start, end in boundaries]
    tick_labels_main = [_format_family_name(str(fam)) for fam, _, _ in boundaries]
    ax_main.set_xticks(tick_positions)
    ax_main.set_xticklabels(tick_labels_main, fontsize=7)

    # Hide ticks and bottom spine if there are bottom tracks to avoid overlap
    if n_strips > 0 or n_bars > 0 or has_corr:
        ax_main.tick_params(labelbottom=False)

    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)

    # Determine tick labels for features (if small enough)
    tick_labels = order_names if n <= 60 else None

    # 2. Draw categorical strips
    if strips is not None and len(strips) > 0:
        _draw_top_strips(
            fig=fig,
            grid=grid,
            strips=strips,
            strip_color_maps=strip_color_maps,
            order_names=order_names,
            col_idx=0,
            row_offset=1,
        )

    # 3. Draw numeric bars
    if bars is not None and len(bars) > 0:
        tick_labels_bars = tick_labels if corr_panel is None else None
        _draw_bottom_bars(
            fig=fig,
            grid=grid,
            row_offset=1 + n_strips,
            bars=bars,
            labels_series=None,
            module_color_map=None,
            order_names=order_names,
            col_idx=0,
            tick_labels=tick_labels_bars,
        )

    # 4. Draw correlation panel (feature-by-variable correlation heatmap)
    if corr_panel is not None:
        corr_row = 1 + n_strips + n_bars
        panel = corr_panel.data.reindex(order_names).T
        ax_corr = fig.add_subplot(grid[corr_row, 0])
        corr_image = ax_corr.imshow(
            panel.to_numpy(dtype=float),
            aspect="auto",
            cmap=corr_panel.cmap,
            vmin=corr_panel.vmin,
            vmax=corr_panel.vmax,
            interpolation="nearest",
            origin="upper",
        )
        ax_corr.set_yticks(range(panel.shape[0]))
        ax_corr.set_yticklabels(list(panel.index), fontsize=7)
        ax_corr.set_xlim(-0.5, n - 0.5)

        if tick_labels is not None:
            ax_corr.set_xticks(range(n))
            ax_corr.set_xticklabels(tick_labels, rotation=90, fontsize=7)
        else:
            ax_corr.set_xticks([])

        # The colour bar of the panel stays out of the grid: it goes under the
        # feature names once the layout is done (see _place_bar_under).
        from eigenradiomics import _heatmap_layout as hl
        from eigenradiomics.plotting import _colorbar_heading

        bar_axes = fig.add_axes((0.0, 0.0, 0.2, _BAR_MM / 25.4 / fig.get_figheight()))
        corr_bar = fig.colorbar(corr_image, cax=bar_axes, orientation="horizontal")
        heading, subtitle = hl.split_title(corr_panel.label, corr_panel.subtitle)
        _colorbar_heading(corr_bar, heading, [subtitle] if subtitle else [], 7)
        bar_axes.set_visible(False)  # out of the layout steps until it is placed

    # 5. Right-side stacked legend column
    if has_legend:
        legend_gs = grid[:, 1].subgridspec(
            len(legend_blocks),
            1,
            height_ratios=[len(block_map) + 1.5 for _, block_map in legend_blocks],
        )
        for block_index, (block_title, color_map) in enumerate(legend_blocks):
            ax_legend = fig.add_subplot(legend_gs[block_index])
            handles = [
                Patch(facecolor=color, edgecolor="0.3", label=str(category))
                for category, color in color_map.items()
            ]
            ax_legend.legend(
                handles=handles,
                title=block_title,
                loc="center left",
                frameon=False,
                fontsize=7,
                title_fontsize=7,
                handlelength=1.0,
            )
            ax_legend.axis("off")

    if title:
        fig.suptitle(title, weight="bold")

    fig.tight_layout()
    if _wrap_wide_text(fig):  # a long title or axis title
        fig.tight_layout()
    from eigenradiomics.comparison import _clear_tick_labels

    for ax in fig.axes:  # family names that would touch go to a lower line
        if ax.get_visible() and ax.axison:
            _stagger_tick_labels(fig, ax.xaxis)
    _clear_tick_labels(fig, [ax for ax in fig.axes if ax.get_visible() and ax.axison])
    fig.tight_layout()
    _clear_corner_labels(fig)  # the y label 0 against the first family name
    _clear_touching_ticks(fig)  # thin tracks of a small figure
    if bar_axes is not None:
        _place_bar_under(fig, bar_axes, ax_main)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)

    return fig


@dataclass
class _Mark:
    """One effect with its CI in a forest panel."""

    row: Any
    offset: float  # the place in its row: 0 in the middle, +0.3 higher, -0.3 lower
    effect: float
    low: float
    high: float
    filled: bool
    colour: Any
    marker: str = "o"


def _forest_panels(
    rows: Sequence[Any],
    names: Mapping[Any, str],
    panels: Sequence[tuple[str, str, Sequence[_Mark]]],
    *,
    subtitles: Mapping[Any, str] | None,
    swatches: Mapping[Any, Any] | None,
    legend_blocks: Sequence[Sequence[Any]],
    fontsize: float,
    page: Any,
    title: str | None = None,
    side_texts: Sequence[Mapping[Any, str]] | None = None,
    marks_per_row: int = 1,
    dpi: float | None = None,
    side_bold: Sequence[Collection[Any]] | None = None,
    side_title: str | None = None,
) -> Any:
    """Draw forest panels side by side on a millimetre page: one row per outcome.

    The rows stand in the given order, each with its name (after a swatch of its
    group colour) and an optional subtitle in normal weight under it, left of the
    first panel. Each panel has its own x scale, x label and title (both wrap to
    the panel), a dashed zero line and light bands on every other row. A filled
    marker in the group colour means FDR < alpha, an open grey marker FDR >=
    alpha; the CI is a line through the marker. *side_texts* gives each panel a
    column of texts at its right (for example the shares), in the page width,
    with the rows of *side_bold* in bold and *side_title* as a heading over
    each column (it wraps to the column). When the panels would get narrower
    than 20 mm, each text breaks before its bracket onto a second line, and then
    a long row name or subtitle wraps onto balanced lines, at most a quarter of
    the page wide; a page that is still too narrow makes the figure wider and
    warns. The legend stands a fixed gap under the panels.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics.plotting import _wrap_balanced

    apply_science_style(base_size=fontsize)
    width, limit, fixed = hl.page_size(page)
    small = fontsize - 1
    line = small * 1.3 * 25.4 / 72  # one line of a row name (mm)
    margin, gap = 2.0, 4.0
    swatch_of = dict(swatches or {})
    subtitle_of = dict(subtitles or {})
    swatch = hl.SWATCH if swatch_of else 0.0
    indent = swatch + 1.0 if swatch else 0.0
    two_lines = any(subtitle_of.get(r) for r in rows)
    label_w = max(hl.text_width([names[r]], small) for r in rows) + indent
    if two_lines:
        label_w = max(
            label_w, hl.text_width([subtitle_of.get(r, "") for r in rows], small) + indent
        )
    texts = list(side_texts) if side_texts is not None else [{} for _ in panels]
    header: list[str] = []  # the heading of each side column, on balanced lines
    if side_title and any(texts):
        widest = max(hl.text_width([t], small) for found in texts for t in found.values())
        word = max(hl.text_width([w], small) for w in side_title.split())
        header = _wrap_balanced(side_title, max(widest, word), small)

    def side_widths() -> list[float]:
        """The width (mm) of the column of texts right of each panel, with its heading."""
        heading = hl.text_width(header, small) if header else 0.0
        return [
            (max(heading, *(hl.text_width([t.get(r, "")], small) for r in rows)) + 1.5)
            if t
            else 0.0
            for t in texts
        ]

    side_w = side_widths()
    fig: Any = plt.figure(figsize=(width / 25.4, 250 / 25.4))
    axes = []
    for _, x_label, marks in panels:
        ax = fig.add_axes((0.3, 0.3, 0.3, 0.4))
        for i in range(0, len(rows), 2):  # light bands on every other row
            ax.axhspan(-i - 0.5, -i + 0.5, color="#F2F2F2", linewidth=0, zorder=0)
        position = {row: -k for k, row in enumerate(rows)}
        ends = [0.0]
        for mark in marks:
            if mark.row not in position or not np.isfinite(mark.effect):
                continue
            y = position[mark.row] + mark.offset
            edge = outline_color(mark.colour) if mark.filled else _NONSIG_EDGE
            if np.isfinite(mark.low) and np.isfinite(mark.high):
                ax.plot([mark.low, mark.high], [y, y], color=edge, linewidth=1.0, zorder=2)
                ends += [mark.low, mark.high]
            ends.append(mark.effect)
            ax.plot(
                mark.effect,
                y,
                mark.marker,
                markersize=0.62 * fontsize,
                markerfacecolor=mark.colour if mark.filled else "white",
                markeredgecolor=edge,
                markeredgewidth=0.8,
                zorder=3,
            )
        low, high = min(ends), max(ends)
        span = max(high - low, 1e-9)
        ax.axvline(0.0, color="0.3", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_xlim(low - 0.06 * span, high + 0.06 * span)
        ax.set_ylim(-len(rows) + 0.5, 0.5)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(x_label)
        axes.append(ax)
    legend = _block_legend(fig, legend_blocks, fontsize, loc="upper center", anchor=(0.5, 0.5))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    mm = 25.4 / fig.dpi
    legend_h = legend.get_window_extent(renderer).height * mm
    title_lines = (
        _wrap_balanced(title, width - 2 * margin, fontsize + 1, bold=True) if title else []
    )
    title_h = len(title_lines) * (fontsize + 1) * 1.3 * 25.4 / 72 + (1.5 if title else 0.0)

    label_size = axes[0].xaxis.label.get_fontsize()

    def rooms(panel_w: float) -> tuple[float, float, float]:
        """Set the panel titles and x labels for a panel width; return the room (mm)
        above, under and right of the panels."""
        for ax, (panel_title, x_label, _) in zip(axes, panels, strict=True):
            lines = _wrap_balanced(panel_title, panel_w, fontsize, bold=True)
            ax.set_title("\n".join(lines), fontsize=fontsize, fontweight="bold", pad=3)
            ax.set_xlabel("\n".join(_wrap_balanced(x_label, panel_w, label_size)))
        fig.canvas.draw()
        boxes = [(ax.get_window_extent(renderer), ax.get_tightbbox(renderer)) for ax in axes]
        above = max((t.y1 - f.y1) * mm for f, t in boxes)
        under = max((f.y0 - t.y0) * mm for f, t in boxes)
        right = max((boxes[-1][1].x1 - boxes[-1][0].x1) * mm, 0.0)
        return above, under, right

    above, under, right = rooms(50.0)

    def room() -> float:
        """The width (mm) of each panel when the panels share what the texts leave free."""
        free = width - 2 * margin - label_w - gap - sum(side_w) - (len(panels) - 1) * gap - right
        return free / len(panels)

    if room() < 20.0 and any(" (" in t for found in texts for t in found.values()):
        # Too narrow: each side text breaks before its bracket (a share over its CI).
        texts = [{r: t.replace(" (", "\n(", 1) for r, t in found.items()} for found in texts]
        side_w = side_widths()
    name_lines = {r: [names[r]] for r in rows}  # each name and subtitle on one line,
    note_lines = {r: [subtitle_of[r]] if subtitle_of.get(r) else [] for r in rows}
    if room() < 20.0:  # unless the panels are still too narrow: then they wrap onto
        room_w = width / 4 - indent  # balanced lines, at most a quarter of the page wide
        name_lines = {r: _wrap_balanced(names[r], room_w, small) for r in rows}
        note_lines = {
            r: _wrap_balanced(subtitle_of[r], room_w, small) if subtitle_of.get(r) else []
            for r in rows
        }
        label_w = indent + hl.text_width(
            [t for r in rows for t in name_lines[r] + note_lines[r]], small
        )
    # The lines of each row name: its name, then its subtitle (a blank line in a figure
    # with subtitles), centred on the row.
    blocks = {r: name_lines[r] + (note_lines[r] or ([""] if two_lines else [])) for r in rows}
    panel_w = 50.0
    for _ in range(3):
        panel_w = max(room(), 20.0)
        above, under, right = rooms(panel_w)
    if header:  # the heading of the side columns stands over the rows
        above = max(above, len(header) * line + 1.0)
    needed_w = width + len(panels) * (panel_w - room())
    if needed_w > width + 0.5:  # the panels keep 20 mm: the figure grows past the page
        warnings.warn(
            f"The figure needs {needed_w:.0f} mm, more than the {width:.0f} mm width of the "
            "page; use a wider page, fewer panels or shorter row names.",
            stacklevel=3,
        )
        width = needed_w
    deepest = max(
        [
            2 if two_lines else 1,
            *(len(block) for block in blocks.values()),
            *(t.count("\n") + 1 for f in texts for t in f.values()),
        ]
    )
    pitch = max(deepest * line, marks_per_row * 2.4) + 1.6  # mm per row: the most lines
    rows_h = len(rows) * pitch
    total_h = 2 * margin + title_h + above + rows_h + under + _LEGEND_PAD * 25.4 + legend_h
    if limit is not None and total_h > limit + 0.5:
        warnings.warn(
            f"The figure needs {total_h:.0f} mm, more than the {limit:.0f} mm of the page; use "
            "a larger page or fewer rows.",
            stacklevel=3,
        )
    figure_h = max(limit, total_h) if fixed and limit is not None else total_h
    fig.set_size_inches(width / 25.4, figure_h / 25.4)
    top = (figure_h - total_h) / 2 + margin + title_h + above  # the top of the rows
    x = margin + label_w + gap
    for k, ax in enumerate(axes):
        ax.set_position(
            (x / width, 1 - (top + rows_h) / figure_h, panel_w / width, rows_h / figure_h)
        )
        for i, row in enumerate(rows):  # the texts right of the panel
            if texts[k].get(row):
                bold = side_bold is not None and row in side_bold[k]
                fig.text(
                    (x + panel_w + 1.5) / width,
                    1 - (top + (i + 0.5) * pitch) / figure_h,
                    texts[k][row],
                    ha="left",
                    va="center",
                    fontsize=small,
                    **({"fontweight": "bold"} if bold else {}),
                )
        if header and texts[k]:
            fig.text(
                (x + panel_w + 1.5) / width,
                1 - (top - 0.5) / figure_h,
                "\n".join(header),
                ha="left",
                va="bottom",
                fontsize=small,
            )
        x += panel_w + side_w[k] + gap
    for i, row in enumerate(rows):  # the names, after their swatches, and the subtitles
        middle = top + (i + 0.5) * pitch
        block = blocks[row]
        lines_y = [middle + (j - (len(block) - 1) / 2) * line for j in range(len(block))]
        name_y = lines_y[0]
        if row in swatch_of:
            colour = swatch_of[row]
            fig.patches.append(
                Rectangle(
                    (margin / width, 1 - (name_y + swatch / 2) / figure_h),
                    swatch / width,
                    swatch / figure_h,
                    transform=fig.transFigure,
                    facecolor=colour,
                    edgecolor=outline_color(colour),
                    linewidth=0.4,
                )
            )
        for j, text in enumerate(block):  # the name in dark grey, the subtitle lighter
            if text:
                fig.text(
                    (margin + indent) / width,
                    1 - lines_y[j] / figure_h,
                    text,
                    ha="left",
                    va="center",
                    fontsize=small,
                    color="0.1" if j < len(name_lines[row]) else "0.25",
                )
    if title_lines:
        fig.text(
            0.5,
            1 - margin / figure_h,
            "\n".join(title_lines),
            ha="center",
            va="top",
            fontsize=fontsize + 1,
            fontweight="bold",
        )

    def legend_shift(box: Any, _: Any) -> tuple[float, float]:
        """The top of the legend a fixed gap under the panels, centred on them, inside the page."""
        edge, page_w = margin / 25.4 * fig.dpi, fig.bbox.width
        left = (margin + label_w + gap) / width * page_w
        right_end = (x - gap) / width * page_w
        dx = (left + right_end) / 2 - (box.x0 + box.x1) / 2
        dx = min(max(dx, edge - box.x0), page_w - edge - box.x1)
        bottom = min(ax.get_tightbbox().y0 for ax in axes)
        return dx, bottom - _LEGEND_PAD * fig.dpi - box.y1

    _move_legend(fig, legend, legend_shift, dpi)
    return fig


def _forest_point(marker: str, face: Any, edge: Any, label: str, fontsize: float) -> Any:
    """A legend entry of a forest marker."""
    from matplotlib.lines import Line2D

    return Line2D(
        [0],
        [0],
        marker=marker,
        linestyle="",
        markersize=0.62 * fontsize,
        markerfacecolor=face,
        markeredgecolor=edge,
        markeredgewidth=0.8,
        label=label,
    )


def _forest_panel_layout(
    result: FeatureAssociationResult | Mapping[str, FeatureAssociationResult],
    *,
    tier: str | None,
    tiers: Sequence[str] | None,
    features: Sequence[str] | None,
    label_by: str | Callable[[pd.Series], str],
    panels: str | None,
    terms: Sequence[Any] | None,
    interaction_term: Any,
    groups: pd.Series | Mapping[Any, Any] | None,
    group_colors: Mapping[Any, Any] | None,
    subtitles: Mapping[Any, str] | None,
    fdr_alpha: float,
    x_label: str | Mapping[str, str] | None,
    fontsize: float,
    page: Any,
    title: str | None,
    dpi: float | None,
) -> Any:
    """The panel layouts of :func:`plot_forest`: one panel per tier, or per result."""
    from matplotlib.lines import Line2D

    from eigenradiomics.plotting import module_color_map

    if interaction_term is not None and terms is None:
        raise ValueError("interaction_term goes with terms, the level terms of each row.")

    if isinstance(result, Mapping):
        if panels not in (None, "results"):
            raise ValueError("a mapping of results gives one panel per result; panels='results'.")
        if not result:
            raise ValueError("results is empty.")
        sources = []
        for name, each in result.items():
            chosen = tier if tier is not None else each.tiers[0]
            if chosen not in each.tiers:
                raise ValueError(f"unknown tier {chosen!r} in {name!r}; available: {each.tiers}.")
            sources.append((str(name), each, chosen))
    else:
        if panels != "tiers":
            raise ValueError("panels must be 'tiers' for one result, or 'results' for a mapping.")
        chosen_tiers = list(tiers) if tiers is not None else list(result.tiers)
        for name in chosen_tiers:
            if name not in result.tiers:
                raise ValueError(f"unknown tier {name!r}; available: {result.tiers}.")
        sources = [(name, result, name) for name in chosen_tiers]
    shown: list[Any] = [None] if terms is None else list(terms)  # the marks of each row
    wanted = shown + ([interaction_term] if interaction_term is not None else [])
    tables = []  # for each panel, the rows of each term
    for name, each, chosen in sources:
        part = each.table[(each.table["model"] == chosen) & (each.table["status"] == "ok")]
        if terms is None:
            _single_term(each)
            tables.append({None: part.drop_duplicates("feature").set_index("feature")})
            continue
        known = list(dict.fromkeys(each.table["term"])) if "term" in each.table else []
        missing = [term for term in wanted if term not in known]
        if missing:
            raise ValueError(f"the result {name!r} has no term(s) {missing}; its terms: {known}.")
        tables.append(
            {
                term: part[part["term"] == term].drop_duplicates("feature").set_index("feature")
                for term in wanted
            }
        )
    rows = list(features) if features is not None else list(tables[0][shown[0]].index)
    absent = [row for row in rows if not any(row in table[shown[0]].index for table in tables)]
    if absent or not rows:
        raise ValueError(f"no usable fit for outcome(s): {absent[:5]}." if absent else "no rows.")
    first = tables[0][shown[0]]

    def name_of(row: Any) -> str:
        if row not in first.index:
            return str(row)
        record = first.loc[row].copy()
        record["feature"] = row
        return str(label_by(record)) if callable(label_by) else str(record.get(label_by, row))

    names = {row: name_of(row) for row in rows}
    swatches: dict[Any, Any] = {}
    if groups is not None:
        group_of = pd.Series(groups).reindex(rows)
        colours = {**module_color_map(group_of.dropna()), **(group_colors or {})}
        swatches = {row: colours[group_of[row]] for row in rows if pd.notna(group_of[row])}
    labels = x_label if isinstance(x_label, Mapping) else {}
    offsets = np.linspace(0.18, -0.18, len(shown)) if len(shown) > 1 else np.zeros(1)
    shapes = ["o", "s", "^", "D"]  # the shape names the term (the level) of a mark
    panel_list = []
    for (panel_title, _, _), by_term in zip(sources, tables, strict=True):
        marks = [
            _Mark(
                row,
                float(offsets[j]),
                float(table.at[row, "effect"]),
                float(table.at[row, "ci_low"]),
                float(table.at[row, "ci_high"]),
                bool(table.at[row, "p_fdr"] < fdr_alpha),
                swatches.get(row, "0.2"),
                shapes[j % len(shapes)],
            )
            for j, table in enumerate(by_term[term] for term in shown)
            for row in rows
            if row in table.index
        ]
        default = x_label if isinstance(x_label, str) else "Effect (95% CI)"
        panel_list.append((panel_title, labels.get(panel_title, default), marks))
    side_texts: list[dict[Any, str]] | None = None
    side_bold: list[set[Any]] | None = None
    if interaction_term is not None:  # the p of the difference term of each row
        side_texts, side_bold = [], []
        for by_term in tables:
            table = by_term[interaction_term].reindex(rows)
            known_p = table["p_value"].notna()
            side_texts.append(
                {row: _p_text(table.at[row, "p_value"]) for row in table.index[known_p]}
            )
            side_bold.append(set(table.index[table["p_fdr"] < fdr_alpha]))
    filled = "FDR < {:g} (filled{})".format(fdr_alpha, ", group colour" if swatches else "")
    blocks = [
        [
            _forest_point("o", "0.3", "0.1", filled, fontsize),
            _forest_point("o", "white", _NONSIG_EDGE, f"FDR ≥ {fdr_alpha:g} (open)", fontsize),
        ]
    ]
    if terms is not None:  # one shape for each term, drawn open
        blocks.insert(
            0,
            [
                _forest_point(shapes[j % len(shapes)], "white", "0.1", str(term), fontsize)
                for j, term in enumerate(shown)
            ],
        )
    if interaction_term is not None:
        note = f"Bold p for interaction: FDR < {fdr_alpha:g}"
        blocks.append([Line2D([0], [0], linestyle="", marker="", label=note)])
    return _forest_panels(
        rows,
        names,
        panel_list,
        subtitles=subtitles,
        swatches=swatches or None,
        legend_blocks=blocks,
        fontsize=fontsize,
        page=page,
        title=title,
        side_texts=side_texts,
        marks_per_row=len(shown),
        dpi=dpi,
        side_bold=side_bold,
        side_title="p for interaction" if interaction_term is not None else None,
    )


def _p_text(p: float) -> str:
    """A p-value for a table column: "< 0.001", "0.012" or "0.12"."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def plot_forest(
    result: FeatureAssociationResult | Mapping[str, FeatureAssociationResult],
    *,
    tier: str | None = None,
    tiers: Sequence[str] | None = None,
    terms: Sequence[Any] | None = None,
    interaction_term: Any = None,
    features: Sequence[str] | None = None,
    top: int = 20,
    one_per: str | None = None,
    label_by: str | Callable[[pd.Series], str] = "feature",
    group_by: str | None = None,
    group_order: Sequence[str] | None = None,
    fdr_alpha: float = 0.05,
    x_label: str | Mapping[str, str] | None = None,
    panels: str | None = None,
    groups: pd.Series | Mapping[Any, Any] | None = None,
    group_colors: Mapping[Any, Any] | None = None,
    subtitles: Mapping[Any, str] | None = None,
    page: Any = "full",
    fontsize: float = 8,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Draw the effect and 95% CI of selected features or outcomes, one row each.

    Significance does not depend on colour: a row with an FDR below *fdr_alpha*
    gets a filled marker, the others an open one. With several *tiers*, each row
    shows one marker per tier, with its own shape, from top to bottom in tier order.

    Two panel layouts serve a few outcomes, such as module scores: one panel per
    model tier of one result (``panels="tiers"``, the counterpart of the volcano
    of several tiers), or one panel per result for one tier (a mapping of title
    to result, the counterpart of the volcano grid). Each panel has its own x
    scale and x label, which wraps to the panel; the rows are all outcomes in
    table order (or *features*), each name after a swatch of its group colour
    (*groups*), with an optional *subtitle*. A filled marker in the group colour
    means FDR < *fdr_alpha*, an open grey marker FDR >= *fdr_alpha*. The layout
    is in millimetres on *page*, with the legend a fixed gap under the panels.

    Parameters
    ----------
    result : FeatureAssociationResult
        The fitted models.
    tier : str, optional
        The model tier that chooses and orders the rows (default: the first).
    tiers : sequence of str, optional
        The model tiers drawn in each row (default: only *tier*).
    terms : sequence, optional
        In a panel layout, the level terms of a modifier model (for example
        ``["Men", "Women"]``, see :func:`compute_exposure_effects`): each row
        then has one mark per term with its 95% CI, a little apart in the row,
        and the marker shape names the term (in the legend). Filled means the
        FDR of that term is below *fdr_alpha*; the colour is the group.
    interaction_term : optional
        With *terms*, the difference term (``"interaction"``): a column right of
        each panel, headed "p for interaction", gives its p for each row, in
        bold when its FDR is below *fdr_alpha*.
    features : sequence of str, optional
        The features to show, in this order. Default: the *top* rows of *tier*
        with the lowest p-values (status ``"ok"``).
    top : int
        The number of rows without *features*.
    one_per : str, optional
        Keep only the lowest-p feature of each value of this column, for example
        ``"feature_name"`` for one row per base feature across its bin settings.
    label_by : str or callable
        The table column used as row label (for example ``"feature_name"``), or a
        function that makes the label from a table row.
    group_by : str, optional
        A column (for example ``"family_group"``) that splits the rows into
        sections, each under a bold heading.
    group_order : sequence of str, optional
        The order of the sections (default: by the lowest p-value in each).
    fdr_alpha : float
        The FDR threshold for a filled marker.
    x_label : str or mapping, optional
        The x-axis label (default ``"effect (95% CI)"``); in a panel layout, a
        mapping of panel title to label gives each panel its own.
    panels : {"tiers", "results"}, optional
        The panel layout: ``"tiers"`` for one panel per tier of one result;
        ``"results"`` (or a mapping as *result*) for one panel per result.
    groups : Series or mapping, optional
        In a panel layout, the group of each outcome (for example its module):
        the colour of its swatch and of its filled markers.
    group_colors : mapping, optional
        The colour of each group (default: :func:`~eigenradiomics.module_color_map`).
    subtitles : mapping, optional
        In a panel layout, a second line under the name of an outcome, in
        normal weight (for example its hub feature and its number of features).
    page : str, float or (float, float), default="full"
        In a panel layout, a page preset, a width in mm, or a fixed (width,
        height) in mm.
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
    figsize, title, path, dpi, save_pdf, save_tiff
        Figure size, title and saving, as in :func:`plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from eigenradiomics._plotting import apply_science_style

    if isinstance(result, Mapping) or panels is not None:  # the panel layouts, in mm
        panel_fig: plt.Figure = _forest_panel_layout(
            result,
            tier=tier,
            tiers=tiers,
            features=features,
            label_by=label_by,
            panels=panels,
            terms=terms,
            interaction_term=interaction_term,
            groups=groups,
            group_colors=group_colors,
            subtitles=subtitles,
            fdr_alpha=fdr_alpha,
            x_label=x_label,
            fontsize=fontsize,
            page=page,
            title=title,
            dpi=dpi,
        )
        _save_figure(panel_fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
        return panel_fig
    if terms is not None or interaction_term is not None:
        raise ValueError("terms and interaction_term need a panel layout ('results' or 'tiers').")
    _single_term(result)
    tier = tier if tier is not None else result.tiers[0]
    shown_tiers = list(tiers) if tiers is not None else [tier]
    for name in [tier, *shown_tiers]:
        if name not in result.tiers:
            raise ValueError(f"unknown tier {name!r}; available: {result.tiers}.")
    fitted = result.table[result.table["status"] == "ok"]
    rows = fitted[fitted["model"] == tier]
    if features is not None:
        chosen = rows.set_index("feature").reindex(list(features))
        absent = chosen.index[chosen["effect"].isna()].tolist()
        if absent:
            raise ValueError(f"no usable fit for feature(s): {absent[:5]}.")
        rows = chosen.reset_index()
    else:
        rows = rows.sort_values("p_value")
        if one_per is not None:
            rows = rows.drop_duplicates(one_per)
        rows = rows.head(top)
    if rows.empty:
        raise ValueError("no rows to draw.")
    if group_by is not None:
        order = (
            list(group_order) if group_order is not None else list(dict.fromkeys(rows[group_by]))
        )
        rank = {group: i for i, group in enumerate(order)}
        rows = rows.assign(_rank=rows[group_by].map(rank).fillna(len(rank))).sort_values(
            "_rank", kind="stable"
        )

    labels = rows.apply(label_by, axis=1) if callable(label_by) else rows[label_by].astype(str)
    positions: list[float] = []
    tick_labels: list[str] = []
    headings: list[int] = []  # the positions that hold a section heading
    feature_y: list[float] = []
    y = 0.0
    previous = object()
    for (_, row), label in zip(rows.iterrows(), labels, strict=True):
        if group_by is not None and row[group_by] != previous:
            if positions:
                y -= 0.4
            positions.append(y)
            tick_labels.append(str(row[group_by]))
            headings.append(len(positions) - 1)
            previous = row[group_by]
            y -= 1
        positions.append(y)
        tick_labels.append(label)
        feature_y.append(y)
        y -= 1

    apply_science_style(base_size=fontsize)
    n_tiers = len(shown_tiers)
    height = 0.28 * fontsize / 10 * len(positions) * (1 + 0.25 * (n_tiers - 1)) + 1.6
    fig, ax = plt.subplots(figsize=figsize or (7.0, height))
    for index, y_row in enumerate(feature_y):
        if index % 2 == 0:
            ax.axhspan(y_row - 0.5, y_row + 0.5, color="#F0F0F0", zorder=0, linewidth=0)
    offsets = np.linspace(0.27, -0.27, n_tiers) if n_tiers > 1 else np.zeros(1)
    markers = ["o", "s", "^", "D", "v", "P"]
    by_tier = {name: fitted[fitted["model"] == name].set_index("feature") for name in shown_tiers}
    size = 0.6 * fontsize
    for j, name in enumerate(shown_tiers):
        part = by_tier[name].reindex(rows["feature"])
        ys = np.array(feature_y) + offsets[j]
        usable = part["effect"].notna().to_numpy()
        ax.hlines(
            ys[usable],
            part["ci_low"][usable],
            part["ci_high"][usable],
            color="black",
            linewidth=1,
            zorder=2,
        )
        significant = (part["p_fdr"] < fdr_alpha).to_numpy() & usable
        for flag, face in ((True, "black"), (False, "white")):
            mask = (significant == flag) & usable
            ax.plot(
                part["effect"].to_numpy()[mask],
                ys[mask],
                markers[j % len(markers)],
                markersize=size,
                markerfacecolor=face,
                markeredgecolor="black",
                markeredgewidth=1,
                linestyle="",
                zorder=3,
            )
    ax.axvline(0, color="0.3", linestyle="--", linewidth=0.8, zorder=1)
    ax.set_yticks(positions, tick_labels)
    ax.tick_params(axis="y", length=0)
    for index in headings:
        ax.get_yticklabels()[index].set_fontweight("bold")
    ax.set_ylim(min(positions) - 0.7, max(positions) + 0.7)
    ax.set_xlabel(x_label if isinstance(x_label, str) else "effect (95% CI)")
    ax.grid(axis="y", visible=False)

    def point(marker: str, face: str, label: str) -> Line2D:
        return Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="",
            markersize=size,
            markerfacecolor=face,
            markeredgecolor="black",
            label=label,
        )

    filled, open_ = f"FDR < {fdr_alpha:g}", f"FDR ≥ {fdr_alpha:g}"
    if n_tiers > 1:  # the shapes name the tiers; the legend title explains the fill
        handles = [
            point(markers[j % len(markers)], "black", name) for j, name in enumerate(shown_tiers)
        ]
        legend_title = f"Filled marker: {filled}. Open marker: {open_}."
    else:
        handles = [point("o", "black", filled), point("o", "white", open_)]
        legend_title = None
    # One block: in one row when it fits the figure, else in one column.
    legend = _block_legend(fig, [handles], fontsize)
    if legend_title:
        legend.set_title(legend_title, prop={"size": fontsize - 1})
    if title:
        ax.set_title(title, weight="bold")
    _place_legend(fig, legend, dpi)
    names = [label for label in ax.get_yticklabels() if label.get_text()]
    if names:  # a row lower than its name: the names of neighbouring rows touch
        fig.canvas.draw()
        pitch = ax.get_window_extent().height / abs(float(np.diff(ax.get_ylim())[0]))
        if pitch < 1.1 * float(names[0].get_fontsize()) / 72 * fig.dpi:
            warnings.warn(
                "The rows are lower than their names, so the names touch; use a taller "
                "figsize, a smaller fontsize or fewer features.",
                stacklevel=2,
            )
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig
