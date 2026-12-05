"""Is the effect of a continuous exposure on a feature a straight line?

:func:`compute_exposure_linearity` adds a restricted cubic spline of the exposure to
the ANCOVA of :func:`~eigenradiomics.compute_exposure_effects` and tests the
spline terms. :func:`plot_exposure_curves` draws the spline curve next to the
straight line, one panel per feature.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from eigenradiomics._influence import most_influential_rows
from eigenradiomics._plotting import apply_science_style
from eigenradiomics._stats import _fdr_correct
from eigenradiomics._utils import _save_figure
from eigenradiomics.feature_models import _align, _import_statsmodels

#: Knot positions (quantiles of the exposure) for 3 to 5 knots (Harrell, *Regression
#: Modeling Strategies*, 2nd ed., table 2.3).
_KNOT_QUANTILES = {
    3: (0.10, 0.50, 0.90),
    4: (0.05, 0.35, 0.65, 0.95),
    5: (0.05, 0.275, 0.50, 0.725, 0.95),
}


def restricted_cubic_spline(x: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    """The nonlinear terms of a restricted cubic spline (linear beyond the outer knots).

    Returns one column per inner knot (``len(knots) - 2`` columns); the linear term is
    *x* itself. Harrell's form, divided by the squared knot range for stable numbers.
    """
    t = np.asarray(knots, dtype=float)
    k = len(t)
    if k < 3:
        raise ValueError(f"a restricted cubic spline needs at least 3 knots, got {k}.")
    x = np.asarray(x, dtype=float)

    def cube(values: np.ndarray) -> np.ndarray:
        return np.asarray(np.clip(values, 0, None) ** 3)

    scale = (t[-1] - t[0]) ** 2
    terms = [
        (
            cube(x - t[j])
            - cube(x - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2])
            + cube(x - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2])
        )
        / scale
        for j in range(k - 2)
    ]
    return np.column_stack(terms)


@dataclass
class LinearityResult:
    """The output of :func:`compute_exposure_linearity`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per feature: ``n``, the straight-line ``slope`` with its 95% CI
        and ``p_linear``, ``p_nonlinear`` (the Wald test of the spline terms, HC3)
        and ``p_nonlinear_fdr`` (Benjamini-Hochberg over the features tested).
        With an influence check, also ``left_out``, ``p_nonlinear_without`` and
        ``p_nonlinear_fdr_without``.
    curves : pandas.DataFrame
        The curves on a grid of exposure values: ``feature``, ``exposure``,
        ``spline``, ``spline_low``, ``spline_high`` and ``linear``, all as
        differences from the *reference* exposure value.
    exposure : pandas.Series
        The exposure values used, for a rug in the plot.
    knots : list of float
        The knot positions.
    reference : float
        The exposure value at which every curve is 0.
    """

    table: pd.DataFrame
    curves: pd.DataFrame
    exposure: pd.Series
    knots: list[float]
    reference: float


def compute_exposure_linearity(
    followup: pd.DataFrame,
    exposure: pd.Series,
    *,
    baseline: pd.DataFrame | None = None,
    adjust_for: Sequence[str] = (),
    covariate_data: pd.DataFrame | None = None,
    n_knots: int = 3,
    reference: float | None = None,
    grid_size: int = 50,
    leave_out_influential: int = 0,
) -> LinearityResult:
    """Test whether a continuous exposure acts on each feature in a straight line.

    For each feature, two linear models with HC3 robust standard errors:
    feature ~ exposure + covariates (the straight line), and the same with the
    nonlinear terms of a restricted cubic spline of the exposure. The p-value for
    nonlinearity is the Wald test of the spline terms. With *baseline*, both models
    have the baseline value of the feature as a covariate (the ANCOVA form).

    Parameters
    ----------
    followup : pandas.DataFrame
        The follow-up value of each feature to test, one row per patient.
    exposure : pandas.Series
        The continuous exposure, aligned to *followup* by index.
    baseline : pandas.DataFrame, optional
        The baseline values of the same features.
    adjust_for : sequence of str
        Columns of *covariate_data* to adjust for.
    covariate_data : pandas.DataFrame, optional
        The covariates, aligned by index.
    n_knots : {3, 4, 5}
        The number of knots, at Harrell's quantiles of the exposure.
    reference : float, optional
        The exposure value at which the curves are 0 (default: the median).
    grid_size : int
        The number of exposure values in each curve.
    leave_out_influential : int, default=0
        An influence check. For each feature, leave out this many units: the
        ones whose removal changes the spline terms the most (found one at a
        time), and test the spline terms again with the same knots. A bend that
        rests on one or two units at the end of the exposure range then goes.

    Returns
    -------
    LinearityResult
    """
    sm = _import_statsmodels()
    if leave_out_influential < 0:
        raise ValueError(f"leave_out_influential must be 0 or more, got {leave_out_influential}.")
    if n_knots not in _KNOT_QUANTILES:
        raise ValueError(f"n_knots must be 3, 4 or 5, got {n_knots}.")
    index = followup.index
    exposure = _align(pd.to_numeric(exposure, errors="raise"), index, "exposure")
    columns = list(adjust_for)
    covariates = pd.DataFrame(index=index)
    if columns:
        if covariate_data is None:
            raise ValueError("covariate_data is needed for adjust_for.")
        covariates = _align(covariate_data[columns], index, "covariate data").apply(
            pd.to_numeric, errors="raise"
        )
    if baseline is not None:
        baseline = _align(baseline[followup.columns], index, "baseline")
    used = exposure.notna() & covariates.notna().all(axis=1)
    x = exposure[used]
    knots = np.quantile(x, _KNOT_QUANTILES[n_knots]).tolist()
    if len(set(knots)) < n_knots:
        raise ValueError(f"the exposure has too few distinct values for {n_knots} knots.")
    reference = float(np.median(x)) if reference is None else float(reference)
    grid = np.linspace(x.min(), x.max(), grid_size)
    shift = np.column_stack([grid, restricted_cubic_spline(grid, knots)]) - np.concatenate(
        [[reference], restricted_cubic_spline(np.array([reference]), knots)[0]]
    )

    rows, curves = [], []
    for feature in followup.columns:
        frame = pd.concat(
            [followup.loc[used, feature].rename("__y__"), x.rename("__x__"), covariates[used]],
            axis=1,
        )
        if baseline is not None:
            frame["__baseline__"] = baseline.loc[used, feature]
        frame = frame.dropna()
        others = frame.drop(columns=["__y__", "__x__"]).to_numpy(dtype=float)
        spline = restricted_cubic_spline(frame["__x__"].to_numpy(), knots)
        y = frame["__y__"].to_numpy(dtype=float)
        linear_design = sm.add_constant(
            np.column_stack([frame["__x__"], others]), has_constant="add"
        )
        spline_design = sm.add_constant(
            np.column_stack([frame["__x__"], spline, others]), has_constant="add"
        )
        linear = sm.OLS(y, linear_design).fit(cov_type="HC3", use_t=True)
        curved = sm.OLS(y, spline_design).fit(cov_type="HC3", use_t=True)
        terms = list(range(2, 2 + spline.shape[1]))  # the spline columns after the constant and x
        restriction = np.eye(spline_design.shape[1])[terms]
        test = curved.wald_test(restriction, scalar=True)
        low, high = linear.conf_int()[1]
        row = {
            "feature": feature,
            "n": len(frame),
            "slope": linear.params[1],
            "slope_ci_low": low,
            "slope_ci_high": high,
            "p_linear": linear.pvalues[1],
            "p_nonlinear": float(test.pvalue),
        }
        if leave_out_influential:
            out = most_influential_rows(spline_design, y, terms, leave_out_influential)
            keep = np.setdiff1d(np.arange(len(y)), out)
            again = sm.OLS(y[keep], spline_design[keep]).fit(cov_type="HC3", use_t=True)
            row["left_out"] = ", ".join(str(label) for label in frame.index[out])
            row["p_nonlinear_without"] = float(again.wald_test(restriction, scalar=True).pvalue)
        rows.append(row)
        coefficients = curved.params[1 : 2 + spline.shape[1]]
        covariance = curved.cov_params()[1 : 2 + spline.shape[1], 1 : 2 + spline.shape[1]]
        estimate = shift @ coefficients
        error = np.sqrt(np.einsum("gi,ij,gj->g", shift, covariance, shift))
        t_value = stats.t.ppf(0.975, curved.df_resid)
        curves.append(
            pd.DataFrame(
                {
                    "feature": feature,
                    "exposure": grid,
                    "spline": estimate,
                    "spline_low": estimate - t_value * error,
                    "spline_high": estimate + t_value * error,
                    "linear": linear.params[1] * (grid - reference),
                }
            )
        )
    table = pd.DataFrame(rows)
    table["p_nonlinear_fdr"] = _fdr_correct(table["p_nonlinear"].to_numpy()) if len(table) else []
    if leave_out_influential and len(table):
        table["p_nonlinear_fdr_without"] = _fdr_correct(table["p_nonlinear_without"].to_numpy())
    return LinearityResult(table, pd.concat(curves, ignore_index=True), x, knots, reference)


def plot_exposure_curves(
    result: LinearityResult,
    *,
    features: Sequence[str] | None = None,
    label_by: Mapping[str, str] | Callable[[str], str] | None = None,
    ncols: int = 4,
    x_label: str = "exposure",
    y_label: str = "difference in the feature",
    fontsize: float = 8,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Draw the spline curve and the straight line of each feature, one panel each.

    The spline is a solid line with a grey 95% CI band; the straight line is
    dashed, so the two differ without colour. Ticks at the bottom show the exposure
    values (a rug); the panel title gives the p-value for nonlinearity.

    Parameters
    ----------
    result : LinearityResult
        The output of :func:`compute_exposure_linearity`.
    features : sequence of str, optional
        The features to draw, in order (default: all, in table order).
    label_by : mapping or callable, optional
        A panel title for each feature (default: the feature name).
    ncols : int
        The number of panels in a row.
    x_label, y_label : str
        The axis labels (shown on the outer panels).
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
    figsize, title, path, dpi, save_pdf, save_tiff
        Figure size, title and saving, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from eigenradiomics.feature_models import _block_legend, _place_legend

    chosen = list(features) if features is not None else result.table["feature"].tolist()
    absent = [feature for feature in chosen if feature not in set(result.table["feature"])]
    if absent:
        raise ValueError(f"feature(s) not in the result: {absent[:5]}.")
    if not chosen:
        raise ValueError("no features to draw.")
    apply_science_style(base_size=fontsize)
    ncols = min(ncols, len(chosen))  # no empty column
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize or (3.0 * ncols, 2.6 * nrows + 0.8),
        squeeze=False,
        sharex=True,
    )
    p_values = result.table.set_index("feature")["p_nonlinear"]
    for ax, feature in zip(axes.ravel(), chosen, strict=False):
        curve = result.curves[result.curves["feature"] == feature]
        ax.fill_between(
            curve["exposure"], curve["spline_low"], curve["spline_high"], color="0.85", linewidth=0
        )
        ax.plot(curve["exposure"], curve["spline"], color="black", linewidth=1.6)
        ax.plot(curve["exposure"], curve["linear"], color="black", linewidth=1.2, linestyle="--")
        ax.axhline(0, color="0.5", linewidth=0.6)
        ax.plot(
            result.exposure,
            np.zeros(len(result.exposure)),
            "|",
            color="0.3",
            markersize=5,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
        label = label_by(feature) if callable(label_by) else (label_by or {}).get(feature, feature)
        ax.set_title(f"{label}\np nonlinear = {p_values[feature]:.2g}", fontsize=fontsize - 1)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(chosen) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(y_label)
    for column in range(ncols):
        visible = [ax for ax in axes[:, column] if ax.get_visible()]
        if visible:
            visible[-1].set_xlabel(x_label)
            visible[-1].tick_params(labelbottom=True)
    handles = [
        Line2D([0], [0], color="black", linewidth=1.6, label="Spline"),
        Patch(facecolor="0.85", label="Spline 95% CI"),
        Line2D([0], [0], color="black", linewidth=1.2, linestyle="--", label="Straight line"),
    ]
    legend = _block_legend(fig, [[handle] for handle in handles], fontsize)  # fits the width
    if title:
        fig.suptitle(title, weight="bold")
    _place_legend(fig, legend, dpi)  # a fixed gap under the panels; titles and labels wrap
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig
