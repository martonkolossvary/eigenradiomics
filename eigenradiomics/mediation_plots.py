"""Figures for a mediation analysis of many features (see :func:`compute_mediation_effects`).

Three figures, each readable whether the indirect effect is large, partial, null or
of the opposite sign:

* :func:`plot_mediation_example`: the anatomy of one feature: the overlap of the
  mediator between the exposure groups, the outcome against the mediator within
  each group (a partial-residual plot), and a path diagram with the estimates.
* :func:`plot_mediation_geometry`: why a result looks as it does, one square panel
  per outcome: the two groups, the line inside each group, the group centres and
  the split of the total effect into its part through the mediator and the
  direct part.
* :func:`plot_mediation_summary`: all features at once, one row per result: the
  indirect against the total effect, with the summary share as a line and its CI as
  a wedge, and a volcano plot of the indirect effects (joint-significance test).
* :func:`plot_mediation_map`: the share of each feature's total effect that runs
  through the mediator: the indirect against the total effect, both turned so
  that the total is positive, in the colours of the feature groups.
* :func:`plot_mediation_forest`: the total, direct and indirect effect of a few
  outcomes (for example module scores), one panel per mediator.
* :func:`plot_mediation_groups`: the median total, direct and indirect effect of
  groups of features (for example families), with bootstrap CIs.
* :func:`plot_mediation_qq`: q-q plots of the p-values of a path against the uniform
  distribution, one panel per result: points on the diagonal mean calibrated tests
  without signal, an early lift above it means signal.

Colour is never the only cue: the exposure groups differ in lightness and fill,
the feature groups in shape and colour, the three effects in shape, and significance
in fill. The exposure groups are neutral greys, so that they clash with no family,
module or diverging colour.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eigenradiomics._colors import family_color, luminance, outline_color
from eigenradiomics._plotting import apply_science_style, minus
from eigenradiomics._utils import _save_figure
from eigenradiomics.comparison import _LETTERS, _place_legend
from eigenradiomics.feature_models import (
    _FEW,
    _block_legend,
    _crowd,
    _marker_map,
    _name_points,
    _shrink_crowded_texts,
)
from eigenradiomics.mediation import MediationResult, describe_mediator_overlap

#: The two exposure groups (unexposed, exposed): mid-grey open circles with a mid-grey
#: line (#767676, 4.5:1 on white), and dark charcoal filled circles with a dark line.
#: Neutral greys clash with no family, module or diverging colour, and fill and
#: lightness repeat the meaning.
_GROUP_STYLE = (
    {"face": "none", "edge": "#767676", "line": "#767676", "marker": "o"},
    {"face": "#2B2B2B", "edge": "#2B2B2B", "line": "#2B2B2B", "marker": "o"},
)
_OPEN_EDGE = "#767676"
_SEPARATOR_ENDS = re.compile(r"^\s*·\s*|\s*·\s*$")  # a separator at a line end
_EFFECTS = (
    ("total", "o", "Total effect"),
    ("direct", "s", "Direct effect"),
    ("indirect", "^", "Indirect effect"),
)


def _group_handle(style: Mapping[str, str], label: str) -> Any:
    """The legend entry of an exposure group: its marker and its line."""
    from matplotlib.lines import Line2D

    return Line2D(
        [],
        [],
        marker=style["marker"],
        color=style["line"],
        markerfacecolor=style["face"],
        markeredgecolor=style["edge"],
        label=label,
    )


def _title(ax: Any, index: int, text: str) -> None:
    """A bold title at the left that starts with the panel letter."""
    ax.set_title(f"{_LETTERS[index % len(_LETTERS)]}   {text}", loc="left", fontweight="bold")


def _check_result(result: Any, name: str = "result") -> None:
    if not isinstance(result, MediationResult):
        raise TypeError(f"{name} must be a MediationResult from compute_mediation_effects.")


def _indirect_rows(result: MediationResult) -> pd.DataFrame:
    return result.table[result.table["model"] == "Indirect effect"].set_index("feature")


def _number(value: float) -> str:
    """A number with 2 decimals, without a minus sign on 0 (-0.004 gives "0.00")."""
    return minus(f"{value:.2f}") if round(value, 2) != 0 else "0.00"


def _format_ci(value: float, low: float, high: float) -> str:
    return f"{_number(value)} ({_number(low)} to {_number(high)})"


def _percent(value: float) -> str:
    """A share as a whole percent, without a minus sign on 0 (-0.4% gives "0%")."""
    return minus(f"{value:.0%}") if round(value * 100) != 0 else "0%"


def _format_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def plot_mediation_example(
    followup: pd.DataFrame,
    baseline: pd.DataFrame | None,
    exposure: pd.Series,
    mediator: pd.Series,
    result: MediationResult,
    feature: str,
    *,
    adjust_for: Sequence[str] = (),
    covariate_data: pd.DataFrame | None = None,
    group_labels: Sequence[str] = ("Unexposed", "Exposed"),
    mediator_label: str = "Mediator",
    feature_label: str | None = None,
    central: float = 0.5,
    fontsize: float = 8,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Show how one feature splits into a direct and an indirect effect.

    A: the mediator of each unit by exposure group, with the central range of each
    group (thick bar, with the median) and the number of units of each group inside
    the central range of the other. With little overlap, the natural effects rest on
    extrapolation by the model.

    B: the follow-up value of *feature* against the mediator, adjusted for the
    baseline value and the covariates (a partial-residual plot of the outcome model
    of :func:`compute_mediation_effects`), with the fitted line of each group. The
    slope of the lines is path *b*: flat lines mean no link of the mediator with the
    feature at the same exposure, sloped lines an indirect path; the gap between the
    lines is the direct effect. The dashed line, fitted over both groups, mixes the
    two.

    C: a path diagram with path *a* and path *b* (HC3 95% CIs and p-values), and
    the direct, indirect and total effect with their bootstrap 95% CIs from *result*.

    Parameters
    ----------
    followup, baseline, exposure, mediator, adjust_for, covariate_data
        The data given to :func:`compute_mediation_effects` (*exposure* with the
        values 0 and 1).
    result : MediationResult
        The output of :func:`compute_mediation_effects` for these data.
    feature : str
        The feature to show.
    group_labels : sequence of two str
        The names of the unexposed and the exposed group.
    mediator_label, feature_label : str
        The axis label of the mediator and the name of the feature (the title).
    central : float
        The central share of each group in panel A (0.5: the middle half).
    fontsize, figsize, path, dpi, save_pdf, save_tiff
        Figure size and saving, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    _check_result(result)
    if feature not in followup.columns:
        raise ValueError(f"feature {feature!r} is not a column of followup.")
    indirect = _indirect_rows(result)
    if feature not in indirect.index:
        raise ValueError(f"feature {feature!r} is not in the result.")
    columns = list(adjust_for)
    if columns and covariate_data is None:
        raise ValueError("covariate_data is needed for adjust_for.")
    parts = [followup[feature].rename("__y__"), exposure.rename("__x__"), mediator.rename("__m__")]
    if columns and covariate_data is not None:  # the second test only narrows the type
        parts.append(covariate_data[columns].reindex(followup.index))
    if baseline is not None:
        parts.append(baseline[feature].rename("__baseline__"))
    frame = pd.concat(parts, axis=1).dropna()
    levels = sorted(frame["__x__"].unique())
    if levels != [0, 1]:
        raise ValueError("the exposure must have the values 0 and 1.")

    apply_science_style(base_size=fontsize)
    fig = plt.figure(figsize=figsize or (11.0, 7.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    small = fontsize - 1

    # A. Overlap of the mediator.
    ax = axes[0]
    overlap = describe_mediator_overlap(frame["__x__"], frame["__m__"], central=central)
    rng = np.random.default_rng(0)
    for row, (level, style) in enumerate(zip(levels, _GROUP_STYLE, strict=True)):
        values = frame.loc[frame["__x__"] == level, "__m__"]
        ax.scatter(
            values,
            row + rng.uniform(-0.18, 0.18, len(values)),
            s=12,
            marker=style["marker"],
            facecolor=style["face"],
            edgecolor=style["edge"],
            linewidth=0.6,
            alpha=0.8,
        )
        info = overlap.iloc[row]
        ax.plot(
            [info["range_low"], info["range_high"]],
            [row + 0.32] * 2,
            color="black",
            linewidth=3,
            solid_capstyle="butt",
        )
        ax.plot([info["median"]] * 2, [row + 0.25, row + 0.39], color="black", linewidth=1.5)
    counts = overlap["n"].to_list()
    ticks = [f"{name}\n(n = {n})" for name, n in zip(group_labels, counts, strict=True)]
    ax.set_yticks([0, 1], ticks)
    ax.set_ylim(-0.4, 2.6)
    ax.set_xlabel(mediator_label)
    middle = "middle half" if central == 0.5 else f"central {central:.0%}"
    lines = [f"Inside the {middle} of the other group:"] + [
        f"{group_labels[i]}: {overlap['inside_other_range'].iloc[i]} of {counts[i]}"
        for i in (0, 1)
    ]
    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=small)
    _title(ax, 0, "Overlap of the mediator")

    # B. Partial-residual plot of the outcome model.
    ax = axes[1]
    others = [c for c in frame.columns if c not in ("__y__", "__x__", "__m__")]
    design = np.column_stack(
        [np.ones(len(frame)), frame[["__x__", *others, "__m__"]].to_numpy(float)]
    )
    y = frame["__y__"].to_numpy(float)
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    # The outcome without the parts of the intercept, the baseline value and the covariates.
    adjusted = y - design[:, 2:-1] @ coef[2:-1] - coef[0]
    adjusted = adjusted - adjusted.mean()
    m = frame["__m__"].to_numpy(float)
    for level, style in zip(levels, _GROUP_STYLE, strict=True):
        in_group = frame["__x__"].to_numpy() == level
        ax.scatter(
            m[in_group],
            adjusted[in_group],
            s=12,
            marker=style["marker"],
            facecolor=style["face"],
            edgecolor=style["edge"],
            linewidth=0.6,
            alpha=0.8,
        )
        ends = np.quantile(m[in_group], [0.02, 0.98])
        centre = adjusted[in_group].mean() - coef[-1] * m[in_group].mean()
        ax.plot(ends, centre + coef[-1] * ends, color=style["line"], linewidth=2.4)
    pooled = np.polyfit(m, adjusted, 1)
    ends = np.array([m.min(), m.max()])
    ax.plot(ends, np.polyval(pooled, ends), color="black", linewidth=1.2, linestyle="--")
    ax.set_xlabel(mediator_label)
    ax.set_ylabel("Follow-up value, adjusted")
    _title(ax, 1, "Feature against the mediator")

    # C. Path diagram.
    ax = axes[2]
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    tiers = result.table[result.table["feature"] == feature].set_index("model")
    row = indirect.loc[feature]
    centres = {"Exposure": (0.13, 0.40), "Mediator": (0.50, 0.86), "Feature": (0.87, 0.40)}
    width, height = 0.2, 0.2
    for name, (x, y0) in centres.items():
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y0 - height / 2),
                width,
                height,
                boxstyle="round,pad=0.01",
                facecolor="white",
                edgecolor="black",
                linewidth=1,
            )
        )
        ax.text(x, y0, name, ha="center", va="center", fontsize=fontsize)

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=14, color="black", linewidth=1.3
            )
        )

    arrow((0.18, 0.51), (0.40, 0.80))
    arrow((0.60, 0.80), (0.82, 0.51))
    arrow((0.23, 0.40), (0.77, 0.40))
    for letter, name, x, align in [
        ("a", "exposure_to_mediator", 0.235, "right"),
        ("b", "mediator_to_feature", 0.765, "left"),
    ]:
        estimate = _format_ci(row[name], row[f"{name}_ci_low"], row[f"{name}_ci_high"])
        text = f"{letter} = {estimate}\n{_format_p(row[f'{name}_p'])}"
        ax.text(x, 0.70, text, ha=align, va="center", fontsize=small)
    direct, total, ind = (
        tiers.loc[t] for t in ("Direct effect", "Total effect", "Indirect effect")
    )
    direct_text = _format_ci(direct["effect"], direct["ci_low"], direct["ci_high"])
    indirect_text = _format_ci(ind["effect"], ind["ci_low"], ind["ci_high"])
    total_text = _format_ci(total["effect"], total["ci_low"], total["ci_high"])
    ax.text(
        0.50, 0.24, f"Direct effect (c'): {direct_text}", ha="center", va="center", fontsize=small
    )
    ax.text(
        0.50,
        0.04,
        f"Indirect effect (a × b): {indirect_text}      Total effect: {total_text}",
        ha="center",
        va="center",
        fontsize=small,
    )
    _title(ax, 2, "Paths, with 95% CIs")
    handles = [
        _group_handle(style, f"{name}: units and line within the group")
        for style, name in zip(_GROUP_STYLE, group_labels, strict=True)
    ] + [Line2D([], [], color="black", linestyle="--", label="One line over both groups")]
    legend = _block_legend(fig, [[handle] for handle in handles], fontsize)  # fits the width
    if feature_label:
        fig.suptitle(feature_label, fontsize=fontsize + 1)
    _place_legend(fig, legend, dpi)
    _shrink_crowded_texts(fig, axes[2])  # the path labels of a small diagram, down to 5 pt
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def _signed(value: float) -> str:
    """A number with 2 decimals and its sign, without a sign on 0: "+0.25", "-0.40", "0.00"."""
    return minus(f"{value:+.2f}") if round(value, 2) != 0 else "0.00"


def _geometry(frame: pd.DataFrame) -> dict[str, Any]:
    """The adjusted mediator and outcome, and the effects, of one outcome.

    The linear models of :func:`compute_mediation_effects` on the rows of *frame*
    (columns ``__y__``, ``__x__``, ``__m__`` and the adjustment columns z):
    mediator ~ x + z gives *a*, outcome ~ x + z the total effect, and
    outcome ~ x + m + z the direct effect and *b*. The mediator is adjusted for z
    with the mediator model, and the outcome with the total model. So the group
    centres lie *a* apart on x and the total effect apart on y, and the points of
    each group scatter around a line of slope *b*.
    """
    x = frame["__x__"].to_numpy(float)
    m = frame["__m__"].to_numpy(float)
    y = frame["__y__"].to_numpy(float)
    z = frame.drop(columns=["__y__", "__x__", "__m__"]).to_numpy(float)
    z = z - z.mean(axis=0)
    base = np.column_stack([np.ones(len(x)), x, z])
    to_m = np.linalg.lstsq(base, m, rcond=None)[0]
    to_y = np.linalg.lstsq(base, y, rcond=None)[0]
    full = np.linalg.lstsq(np.column_stack([base, m]), y, rcond=None)[0]
    adjusted = y - z @ to_y[2:]
    adjusted = adjusted - adjusted[x == 0].mean()
    a, b = to_m[1], full[-1]
    return {
        "x": x,
        "m": m - z @ to_m[2:],
        "y": adjusted,
        "a": a,
        "b": b,
        "total": to_y[1],
        "direct": full[1],
        "indirect": a * b,
    }


def plot_mediation_geometry(
    followup: pd.DataFrame,
    exposure: pd.Series,
    mediator: pd.Series,
    *,
    baseline: pd.DataFrame | None = None,
    adjust_for: Sequence[str] = (),
    covariate_data: pd.DataFrame | None = None,
    outcomes: Sequence[str] | None = None,
    result: MediationResult | None = None,
    panel_titles: Mapping[str, str] | None = None,
    panel_colors: Mapping[str, Any] | None = None,
    significant: Mapping[str, bool] | None = None,
    effect_bar: str = "axis",
    group_labels: Sequence[str] = ("Unexposed", "Exposed"),
    mediator_label: str = "Mediator",
    y_label: str = "Follow-up value, adjusted",
    max_columns: int = 3,
    fontsize: float = 8,
    page: Any = "full",
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Show why a mediation result looks as it does: one square panel per outcome.

    Each panel uses the linear models of :func:`compute_mediation_effects` (no
    interaction). x is the mediator and y the outcome at follow-up, both adjusted
    for the baseline value and the covariates (the mediator with its own model, the
    outcome with the total-effect model), and y is centred on the unexposed group.
    So the picture adds up exactly:

    * the patients of each group as points, and the line inside each group with
      the common slope *b*;
    * the two group centres (diamonds), *a* apart on x and the total effect apart
      on y;
    * a dashed line through both centres, over the span of the data: with full
      mediation, the group lines would lie on it;
    * a bar in a slim strip next to the y-axis, from the unexposed centre (0) to
      the exposed centre (the total effect): the part through the mediator (*a* ×
      *b*, hatched) and the direct part (solid black);
    * one line under the panel title: the total, the indirect effect (with its
      share of the total) and the direct effect, from *result* when it is given
      (its table keeps the CIs); a line never ends with the separator "·".

    Under the x-axis, a slim bar for each group shows the middle half and the
    median of the mediator, so that the overlap of the groups shows: x
    information stands along the x-axis and y information along the y-axis. All panels
    share their axes. The layout is in millimetres, and the file has the size of
    the figure: at most 180 mm wide and 170 mm high for ``page="full"``. The
    panels fill the page width and shrink to fit the height, to 30 mm; then the
    figure grows and warns. A page with a fixed size keeps that size and centres
    the content. The titles, the axis labels and the texts wrap to the panels,
    and the legend stands a fixed gap under the panels.

    Parameters
    ----------
    followup, exposure, mediator, baseline, adjust_for, covariate_data
        The data of :func:`compute_mediation_effects` (*exposure* with the values
        0 and 1).
    outcomes : sequence of str, optional
        The columns of *followup* to show, one panel each (default: all).
    result : MediationResult, optional
        The result of :func:`compute_mediation_effects` for these data; the text
        then gives its estimates and bootstrap CIs.
    panel_titles : mapping, optional
        The title of each panel (default: the outcome).
    panel_colors : mapping, optional
        A colour for each outcome, as a strip above its panel (for example
        :func:`~eigenradiomics.module_color_map` for module scores, which gives
        the grey of the features in no module). A pale strip gets a thin edge.
    significant : mapping of str to bool, optional
        A flag for each outcome, for example FDR < 0.05 of its indirect effect.
        A panel with False gets open centre diamonds, "not significant" at
        the start of its line of numbers and no share of the indirect effect
        (the share of a total near 0 is noise); the others get filled diamonds.
    effect_bar : {"axis", "inside"}, default="axis"
        Where the bar of the effects stands: in a strip next to the y-axis, or
        at the right edge inside the panel.
    group_labels : sequence of two str
        The names of the unexposed and the exposed group.
    mediator_label, y_label : str
        The axis labels.
    max_columns : int, default=3
        The most panels in a row.
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
    page : str, float or (float, float), default="full"
        A page preset, a width in mm, or a fixed (width, height) in mm.
    figsize : tuple, optional
        A fixed figure size in inches, instead of *page*.
    path, dpi, save_pdf, save_tiff
        Save the figure, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import warnings

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics.feature_models import _LEGEND_PAD, _block_legend, _move_legend
    from eigenradiomics.plotting import _wrap_balanced, _wrap_to_lines

    outcomes = list(followup.columns) if outcomes is None else list(outcomes)
    absent = [o for o in outcomes if o not in followup.columns]
    if absent or not outcomes:
        raise ValueError(f"outcomes must name columns of followup; unknown: {absent}.")
    if result is not None:
        _check_result(result)
    if isinstance(max_columns, bool) or not isinstance(max_columns, int) or max_columns < 1:
        raise ValueError(f"max_columns must be a positive integer, got {max_columns!r}.")
    if effect_bar not in ("axis", "inside"):
        raise ValueError(f"effect_bar must be 'axis' or 'inside', got {effect_bar!r}.")
    inside = effect_bar == "inside"
    columns = list(adjust_for)
    if columns and covariate_data is None:
        raise ValueError("covariate_data is needed for adjust_for.")
    shared = [exposure.rename("__x__"), mediator.rename("__m__")]
    if columns and covariate_data is not None:  # the second test only narrows the type
        shared.append(covariate_data[columns].reindex(followup.index))
    fits = {}
    for outcome in outcomes:
        parts = [followup[outcome].rename("__y__"), *shared]
        if baseline is not None:
            parts.append(baseline[outcome].rename("__baseline__"))
        frame = pd.concat(parts, axis=1).reindex(followup.index).dropna()
        if sorted(frame["__x__"].unique()) != [0, 1]:
            raise ValueError("the exposure must have the values 0 and 1.")
        fits[outcome] = _geometry(frame)
    estimates: dict[str, dict[str, tuple[float, float, float]]] = {}
    if result is not None:
        rows = result.table.set_index(["feature", "model"])
        for outcome in outcomes:
            estimates[outcome] = {
                key: (
                    float(rows.at[(outcome, tier), "effect"]),
                    float(rows.at[(outcome, tier), "ci_low"]),
                    float(rows.at[(outcome, tier), "ci_high"]),
                )
                for key, tier in (
                    ("total", "Total effect"),
                    ("indirect", "Indirect effect"),
                    ("direct", "Direct effect"),
                )
                if (outcome, tier) in rows.index
            }

    # The shared axes (with room at the right for a bar inside the panel).
    all_m = np.concatenate([fit["m"] for fit in fits.values()])
    all_y = np.concatenate([fit["y"] for fit in fits.values()])
    m_low, m_high = float(all_m.min()), float(all_m.max())
    span = max(m_high - m_low, 1e-9)
    x_lim = (m_low - 0.04 * span, m_high + (0.16 if inside else 0.04) * span)
    y_low, y_high = float(all_y.min()), float(all_y.max())
    pad = 0.08 * max(y_high - y_low, 1e-9)
    y_lim = (y_low - pad, y_high + pad)
    width_bar = 0.035 * span

    # Draw once at provisional places, then measure the text.
    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = hl.page_size(page)
    apply_science_style(base_size=fontsize)
    small = fontsize - 1
    fig: Any = plt.figure(figsize=(width / 25.4, 150 / 25.4))
    n_columns = min(max_columns, len(outcomes))
    n_rows = -(-len(outcomes) // n_columns)
    notes: list[list[str]] = []
    numbers: list[Any] = []  # the line of numbers under each title
    panels: list[Any] = []
    rugs: list[Any] = []
    strips: list[Any] = []
    ybars: list[Any] = []  # the strips of the effect bars, next to the y-axis
    hatch = "/////"
    for index, outcome in enumerate(outcomes):
        fit = fits[outcome]
        ax = fig.add_axes((0.1 + 0.3 * (index % n_columns), 0.5, 0.2, 0.2))
        rug = fig.add_axes((0.1 + 0.3 * (index % n_columns), 0.4, 0.2, 0.03), sharex=ax)
        strip = fig.add_axes((0.1, 0.9, 0.2, 0.01))
        colour = (panel_colors or {}).get(outcome)
        if colour is None:
            strip.set_axis_off()
        else:
            strip.set_facecolor(colour)
            strip.set_xticks([])
            strip.set_yticks([])
        pale_strip = colour is not None and 1.05 / (luminance(colour) + 0.05) < 1.6
        for spine in strip.spines.values():  # a pale strip (the grey of no module) gets an edge
            spine.set_visible(pale_strip)
            spine.set_linewidth(0.4)
            spine.set_edgecolor("0.45")
        open_centre = not (significant or {}).get(outcome, True)
        x, m, y = fit["x"], fit["m"], fit["y"]
        centres = [(m[x == g].mean(), y[x == g].mean()) for g in (0, 1)]
        for g, style in enumerate(_GROUP_STYLE):
            group = x == g
            ax.scatter(
                m[group],
                y[group],
                s=7,
                marker=style["marker"],
                facecolor=style["face"],
                edgecolor=style["edge"],
                linewidth=0.5,
                alpha=0.5,
                zorder=2,
            )
            ends = np.quantile(m[group], [0.02, 0.98])
            ax.plot(
                ends,
                centres[g][1] + fit["b"] * (ends - centres[g][0]),
                color=style["line"],
                linewidth=1.6,
                zorder=4,
            )
        (cx0, cy0), (cx1, cy1) = centres
        if abs(cx1 - cx0) > 1e-12:  # full mediation: the group lines on one line
            slope = (cy1 - cy0) / (cx1 - cx0)
            ends = np.quantile(m, [0.02, 0.98])  # over the span of the data
            ax.plot(
                ends,
                cy0 + slope * (ends - cx0),
                color="0.35",
                linestyle=(0, (4, 3)),
                linewidth=1.0,
                zorder=3,
            )
        for g, style in enumerate(_GROUP_STYLE):  # filled; open in a panel that is not significant
            ax.scatter(
                *centres[g],
                s=40,
                marker="D",
                facecolor="white" if open_centre else style["line"],
                edgecolor=style["line"] if open_centre else "white",
                linewidth=1.4 if open_centre else 0.9,
                zorder=5,
            )
        # The bar from the unexposed to the exposed centre: through the mediator
        # (hatched), then direct (black); in the strip next to the y-axis, or inside.
        step = cy0 + fit["indirect"]
        holder, bar_x, bar_w = ax, x_lim[1] - 2.5 * width_bar, width_bar
        if not inside:
            holder, bar_x, bar_w = fig.add_axes((0.05, 0.5, 0.02, 0.2), sharey=ax), 0.1, 0.4
            holder.set_xlim(0.0, 1.0)
            holder.set_xticks([])
            holder.grid(False)
            for edge in ("right", "top", "bottom"):
                holder.spines[edge].set_visible(False)
            ybars.append(holder)
        for left_x, low, high, face, pattern in (
            (bar_x, cy0, step, "white", hatch),
            (bar_x + bar_w, step, cy1, "black", None),
        ):
            holder.add_patch(
                Rectangle(
                    (left_x, min(low, high)),
                    bar_w,
                    abs(high - low),
                    facecolor=face,
                    edgecolor="black",
                    hatch=pattern,
                    linewidth=0.6,
                    zorder=6,
                )
            )
        for cx, cy in centres:  # from each centre to the bar
            ax.plot(
                [cx, bar_x if inside else x_lim[0]],
                [cy, cy],
                color="0.55",
                linewidth=0.6,
                linestyle=":",
                zorder=3 if inside else 1.5,
            )
        values = estimates.get(outcome, {})
        total, indirect, direct = (
            values.get(key, (fit[key],))[0] for key in ("total", "indirect", "direct")
        )
        # The share, not in a panel that is not significant: there it is mostly noise.
        share = f" ({_percent(indirect / total)})" if total and not open_centre else ""
        parts = [f"total {_signed(total)}", f"indirect {_signed(indirect)}{share}"]
        parts.append(f"direct {_signed(direct)}")
        notes.append(["not significant", *parts] if open_centre else parts)
        numbers.append(
            ax.annotate(
                "",
                xy=(0.5, 1.0),
                xycoords="axes fraction",
                xytext=(0.0, 2.0),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=small,
            )
        )
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.tick_params(labelbottom=False)
        if not inside:  # the y ticks stand on the strip next to the y-axis
            ax.tick_params(labelleft=False)
        if index % n_columns:
            (ax if inside else holder).tick_params(labelleft=False)
        # The middle half and the median of the mediator in each group.
        for g, style in enumerate(_GROUP_STYLE):
            low, middle, high = np.quantile(m[x == g], [0.25, 0.5, 0.75])
            rug.plot(
                [low, high], [1 - g] * 2, color=style["line"], linewidth=3.2, solid_capstyle="butt"
            )
            rug.plot([middle] * 2, [1 - g - 0.42, 1 - g + 0.42], color="black", linewidth=1.0)
        rug.set_ylim(-0.7, 1.7)
        rug.set_yticks([])
        rug.grid(False)
        for edge in ("left", "right", "top"):
            rug.spines[edge].set_visible(False)
        panels.append(ax)
        rugs.append(rug)
        strips.append(strip)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    mm = 25.4 / fig.dpi
    margin, pad, gap_y, strip_h, rug_h, smallest = 2.0, 1.2, 3.0, 2.4, 3.6, 30.0
    ystrip_w = 0.0 if inside else rug_h  # the strip of the effect bar: the mirror of the rug
    titles = [str((panel_titles or {}).get(outcome, str(outcome))) for outcome in outcomes]
    lowest = [  # a panel with no panel under it gets the x label
        index // n_columns == n_rows - 1 or index + n_columns >= len(outcomes)
        for index in range(len(outcomes))
    ]

    def box_of(ax: Any) -> Any:
        return ax.get_window_extent(renderer)

    def drawn(ax: Any) -> Any:
        return ax.get_tightbbox(renderer) or box_of(ax)

    tick_below = max((box_of(rug).y0 - drawn(rug).y0) * mm for rug in rugs)
    overhang = max(max((drawn(rug).x1 - box_of(rug).x1) * mm, 0.0) for rug in rugs)
    gap_x = max(2 * overhang, 2.0) + 2.0
    right_room = max(overhang, (gap_x - pad) / 2)  # the last tick label, or a title

    def set_texts(side: float) -> tuple[float, list[float], float]:
        """Wrap the titles and the axis labels to a panel side of *side* mm.

        Return the room (mm) left of the panels, above them and under the
        lowest tick labels.
        """
        room = side + gap_x - pad
        label_size = rugs[0].xaxis.label.get_fontsize()  # the style draws labels larger
        wrapped = [_wrap_balanced(title, room, fontsize, bold=True) for title in titles]
        for row in range(n_rows):  # the titles of one row: the same number of lines
            members = range(row * n_columns, min((row + 1) * n_columns, len(titles)))
            most = max(len(wrapped[i]) for i in members)
            for i in members:
                if len(wrapped[i]) < most and len(titles[i].split()) >= 2 * most:
                    wrapped[i] = _wrap_to_lines(titles[i], most, fontsize, bold=True)
        for note, parts in zip(numbers, notes, strict=True):  # within the panel; parts stay whole
            marked = [f"{part} ·" for part in parts[:-1]] + parts[-1:]
            lines = hl.balanced_wrap(marked, side, small)
            if hl.text_width(lines, small) > side:  # a part wider than the panel breaks too
                lines = hl.balanced_wrap(" ".join(marked), side, small)
            note.set_text("\n".join(_SEPARATOR_ENDS.sub("", line) for line in lines))
        fig.canvas.draw()
        for index, (ax, lines) in enumerate(zip(panels, wrapped, strict=True)):
            # The title baseline over the numbers: their height, the offset, a gap, the descent.
            lift = numbers[index].get_window_extent(renderer).height * 72 / fig.dpi
            lift += 3.0 + 0.3 * fontsize
            ax.set_title("\n".join(lines), fontsize=fontsize, fontweight="bold", pad=lift)
            if index % n_columns == 0:
                (ax if inside else ybars[index]).set_ylabel(
                    "\n".join(_wrap_balanced(y_label, side, label_size))
                )
        label = "\n".join(_wrap_balanced(mediator_label, room, label_size))
        for rug, low in zip(rugs, lowest, strict=True):
            rug.set_xlabel(label if low else "")
        fig.canvas.draw()
        left = ystrip_w + max(  # the y ticks and label stand left of the strip (or the panel)
            (box_of(ax).x0 - (ax.yaxis.get_tightbbox(renderer) or box_of(ax)).x0) * mm
            for ax in (panels if inside else ybars)
        )
        above = [  # the room of the tallest title of each row
            max(
                max(ax.title.get_window_extent(renderer).y1 - box_of(ax).y1, 0.0)
                for ax in panels[row * n_columns : (row + 1) * n_columns]
            )
            for row in range(n_rows)
        ]
        under = max(
            (box_of(rug).y0 - drawn(rug).y0) * mm
            for rug, low in zip(rugs, lowest, strict=True)
            if low
        )
        return left, [room * mm for room in above], under - tick_below

    handles = [
        [
            _group_handle(style, str(name))  # the handle shows the point and the line
            for style, name in zip(_GROUP_STYLE, group_labels, strict=True)
        ],
        [
            Line2D(
                [],
                [],
                marker="D",
                linestyle="",
                markerfacecolor="0.3",
                markeredgecolor="white",
                label="Group centre",
            ),
            *[
                Line2D(
                    [],
                    [],
                    marker="D",
                    linestyle="",
                    markerfacecolor="white",
                    markeredgecolor="0.3",
                    label="Group centre, not significant",
                )
                for _ in range(any(not (significant or {}).get(o, True) for o in outcomes))
            ],
            Line2D(
                [],
                [],
                color="0.35",
                linestyle=(0, (4, 3)),
                label="Full mediation line",
            ),
        ],
        [
            Patch(
                facecolor="white",
                edgecolor="black",
                hatch=hatch,
                label="Indirect effect (hatched)",
            ),
            Patch(facecolor="black", edgecolor="black", label="Direct effect (solid)"),
        ],
        [
            Line2D(
                [],
                [],
                color="0.4",
                linewidth=3.2,
                solid_capstyle="butt",  # the thick line ends at its handle, clear of its text
                label="Middle half and median of the mediator",
            )
        ],
    ]
    legend = _block_legend(fig, handles, fontsize, loc="upper center", anchor=(0.5, 0.5))
    legend_box = legend.get_window_extent(renderer)
    legend_h, legend_w = legend_box.height * mm, legend_box.width * mm

    def height(side: float, title_rooms: list[float], x_label_h: float) -> float:
        per_row = strip_h + side + rug_h + tick_below
        return float(
            margin
            + n_rows * per_row
            + sum(title_rooms)
            + (n_rows - 1) * gap_y
            + x_label_h
            + _LEGEND_PAD * 25.4
            + legend_h
            + margin
        )

    # The panels fill the page width, and shrink under a page limit; the texts
    # wrap to the panels, and their room sets the size, so a few rounds.
    left, title_rooms, x_label_h = set_texts(50.0)
    side = 0.0
    for _ in range(4):
        free = width - 2 * margin - left - right_room
        new = (free - (max_columns - 1) * (gap_x + ystrip_w)) / max_columns
        while limit is not None and height(new, title_rooms, x_label_h) > limit and new > smallest:
            new = max(new - 1.0, smallest)
        if abs(new - side) < 0.05:
            break
        side = new
        left, title_rooms, x_label_h = set_texts(side)
    total_h = height(side, title_rooms, x_label_h)
    if limit is not None and total_h > limit + 0.5:
        warnings.warn(
            f"The figure needs {total_h:.0f} mm, more than the {limit:.0f} mm of the page; use "
            "a larger page, fewer outcomes or a smaller fontsize.",
            stacklevel=2,
        )
    elif side < smallest - 0.5:
        warnings.warn(
            f"The panels are {side:.0f} mm wide, less than {smallest:.0f} mm; use a wider page "
            "or a smaller max_columns.",
            stacklevel=2,
        )
    grid_w = n_columns * side + (n_columns - 1) * (gap_x + ystrip_w)
    content_w = left + grid_w + right_room
    figure_w = width if fixed else min(width, max(content_w, legend_w) + 2 * margin)
    figure_h = max(limit, total_h) if fixed and limit is not None else total_h
    fig.set_size_inches(figure_w / 25.4, figure_h / 25.4)

    def place(ax: Any, x: float, y: float, w: float, h: float) -> None:
        ax.set_position((x / figure_w, 1 - (y + h) / figure_h, w / figure_w, h / figure_h))

    # A page with a fixed size centres the content.
    start = (figure_w - content_w) / 2 + left
    first = (figure_h - total_h) / 2 + margin
    tops = [first]  # each row as high as its own tallest title needs
    for room in title_rooms[:-1]:
        tops.append(tops[-1] + strip_h + room + side + rug_h + tick_below + gap_y)
    for index in range(len(outcomes)):
        row, column = divmod(index, n_columns)
        x0 = start + column * (side + gap_x + ystrip_w)
        top, title_room = tops[row], title_rooms[row]
        place(strips[index], x0, top, side, strip_h - 0.8)
        place(panels[index], x0, top + strip_h + title_room, side, side)
        place(rugs[index], x0, top + strip_h + title_room + side, side, rug_h)
        if not inside:
            place(ybars[index], x0 - ystrip_w, top + strip_h + title_room, ystrip_w, side)

    def legend_shift(box: Any, _: Any) -> tuple[float, float]:
        """The top of the legend a fixed gap under the lowest x label, centred, inside the page."""
        edge, page_w = margin / 25.4 * fig.dpi, fig.bbox.width
        if box.width > page_w - 2 * edge:
            dx = page_w / 2 - (box.x0 + box.x1) / 2
        else:
            dx = (start + grid_w / 2) / figure_w * page_w - (box.x0 + box.x1) / 2
            dx = min(max(dx, edge - box.x0), page_w - edge - box.x1)
        bottom = min(rug.get_tightbbox().y0 for rug in rugs)
        return dx, bottom - _LEGEND_PAD * fig.dpi - box.y1

    _move_legend(fig, legend, legend_shift, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


def plot_mediation_summary(
    results: Mapping[str, MediationResult],
    *,
    summary_group: str | None = None,
    fdr_alpha: float = 0.05,
    effect_label: str = "Total effect",
    fontsize: float = 8,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Show the mediation of all features, one row per result (for example per feature set).

    Left: each feature as a point, the indirect against the total effect. The solid
    line is "no indirect effect", the dotted line "all of the effect is indirect".
    With *summary_group* (a group of ``result.summary``), the dashed line has the
    median share as its slope, and the grey wedge its bootstrap 95% CI: a wedge that
    holds the solid line means a share not different from 0. Features with a total
    effect at FDR < *fdr_alpha* (HC3) are filled.

    Right: a volcano plot of the indirect effects: the indirect effect against
    -log10 of the joint-significance p-value (``p_hc3``); features at FDR <
    *fdr_alpha* are filled. With no mediation, all points stay low and open.

    Parameters
    ----------
    results : mapping of str to MediationResult
        The row title of each result, and the result.
    summary_group : str, optional
        The group of ``result.summary`` that gives the share line and wedge.
    fdr_alpha : float
        The FDR threshold for the fill.
    effect_label : str
        The x-axis label of the left panels.
    fontsize, figsize, path, dpi, save_pdf, save_tiff
        Figure size and saving, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not results:
        raise ValueError("results is empty.")
    for name, result in results.items():
        _check_result(result, f"results[{name!r}]")
    apply_science_style(base_size=fontsize)
    n = len(results)
    fig, axes = plt.subplots(
        n,
        2,
        figsize=figsize or (11.0, 3.3 * n + 0.8),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    small = fontsize - 1
    groups = sorted(
        {
            g
            for result in results.values()
            for g in _indirect_rows(result).get("family_group", pd.Series(dtype=str)).dropna()
        }
    )
    shapes = _marker_map(groups, {})  # the shape rule of every feature figure
    for i, (name, result) in enumerate(results.items()):
        table = result.table
        total = table[table["model"] == "Total effect"].set_index("feature")
        indirect = _indirect_rows(result)
        frame = pd.DataFrame(
            {
                "total": total["effect"],
                "total_fdr": total["p_fdr_hc3"],
                "indirect": indirect["effect"],
                "p": indirect["p_hc3"],
                "fdr": indirect["p_fdr_hc3"],
                "group": indirect.get("family_group", "Feature"),
            }
        ).dropna(subset=["total", "indirect"])
        ax = axes[i, 0]
        x_limit = float(np.nanmax(np.abs(frame["total"]))) * 1.08
        y_limit = max(float(np.nanmax(np.abs(frame["indirect"]))) * 1.15, x_limit * 0.15)
        grid = np.array([-x_limit, x_limit])
        ax.axhline(0, color="0.45", linewidth=0.9)
        ax.plot(grid, grid, color="black", linestyle=":", linewidth=1)
        if summary_group is not None and result.summary is not None:
            match = result.summary[result.summary["group"] == summary_group]
            if len(match):
                s = match.iloc[0]
                ax.fill_between(
                    grid,
                    s["share_ci_low"] * grid,
                    s["share_ci_high"] * grid,
                    color="0.85",
                    linewidth=0,
                    zorder=0,
                )
                ax.plot(grid, s["share"] * grid, color="black", linestyle="--", linewidth=1.1)
                ax.text(
                    0.02,
                    0.97,
                    f"Share: {_percent(s['share'])} (95% CI {_percent(s['share_ci_low'])} to "
                    f"{_percent(s['share_ci_high'])}), median of {int(s['n_features'])} features",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=small,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1},
                )
        for group, part in frame.groupby("group"):
            marker = shapes.get(group, "o")
            colour = family_color(group) or "#4D4D4D"
            clear = part["total_fdr"] < fdr_alpha
            ax.scatter(
                part.loc[clear, "total"],
                part.loc[clear, "indirect"],
                marker=marker,
                s=14,
                facecolor=colour,
                edgecolor=outline_color(colour),
                linewidth=0.4,
                zorder=3,
            )
            ax.scatter(
                part.loc[~clear, "total"],
                part.loc[~clear, "indirect"],
                marker=marker,
                s=14,
                facecolor="white",
                edgecolor=_OPEN_EDGE,
                linewidth=0.7,
                zorder=3,
            )
        ax.set_xlim(-x_limit, x_limit)
        ax.set_ylim(-y_limit, y_limit)
        ax.set_ylabel("Indirect effect")
        if i == n - 1:
            ax.set_xlabel(effect_label)
        _title(ax, 2 * i, name)
        ax = axes[i, 1]
        log_p = -np.log10(frame["p"].clip(lower=1e-300))
        for group, part in frame.assign(log_p=log_p).groupby("group"):
            marker = shapes.get(group, "o")
            colour = family_color(group) or "#4D4D4D"
            hit = part["fdr"] < fdr_alpha
            ax.scatter(
                part.loc[hit, "indirect"],
                part.loc[hit, "log_p"],
                marker=marker,
                s=14,
                facecolor=colour,
                edgecolor=outline_color(colour),
                linewidth=0.4,
            )
            ax.scatter(
                part.loc[~hit, "indirect"],
                part.loc[~hit, "log_p"],
                marker=marker,
                s=14,
                facecolor="white",
                edgecolor=_OPEN_EDGE,
                linewidth=0.7,
            )
        ax.axvline(0, color="0.45", linewidth=0.9)
        ax.set_xlim(-y_limit, y_limit)
        ax.set_ylim(0, max(float(log_p.max()) * 1.1, 2.0))
        ax.set_ylabel(r"$-\log_{10}$ p (joint test)")
        hits = int((frame["fdr"] < fdr_alpha).sum())
        ax.text(
            0.98,
            0.97,
            f"{hits} of {len(frame)} features at FDR < {fdr_alpha:g}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=small,
        )
        if i == n - 1:
            ax.set_xlabel("Indirect effect")
        _title(ax, 2 * i + 1, "Indirect effects")
    handles = [
        Line2D(
            [],
            [],
            marker=shapes.get(g, "o"),
            linestyle="",
            markerfacecolor=family_color(g) or "#4D4D4D",
            markeredgecolor=outline_color(family_color(g) or "#4D4D4D"),
            label=g,
        )
        for g in groups
    ]
    handles += [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor=_OPEN_EDGE,
            label=f"Open: FDR ≥ {fdr_alpha:g} (left: total; right: indirect effect)",
        ),
        Line2D([], [], color="black", linestyle=":", label="All of the effect indirect"),
        Line2D([], [], color="black", linestyle="--", label="Median share (grey: 95% CI)"),
    ]
    legend = _block_legend(fig, [[handle] for handle in handles], fontsize)  # fits the width
    _place_legend(fig, legend, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_mediation_map(
    results: Mapping[str, MediationResult],
    groups: pd.Series | Mapping[str, Any] | None = None,
    *,
    group_colors: Mapping[Any, Any] | None = None,
    unassigned_label: Any = "grey",
    marker_by: str | pd.Series | Mapping[Any, Any] | None = "family_group",
    alpha: float = 0.05,
    shared_scale: bool = False,
    label_points: bool | None = None,
    x_label: str = "|Total effect|",
    y_label: str = "Indirect effect × sign of the total effect",
    max_columns: int = 3,
    fontsize: float = 8,
    page: Any = "full",
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Map, feature by feature, the share of the total effect that runs through the mediator.

    One square panel per result (for example per mediator). Each feature is a
    point: x is the size of its total effect, |total|, and y its indirect
    effect turned the same way, indirect × sign(total). So the slope from the
    origin to a point is the share of its total effect that runs through the
    mediator: the dashed line y = x is full mediation, the solid line y = 0 no
    mediation, and a point under it has an indirect effect against its total
    effect. The dotted line has the pooled share as its slope (the sum of y
    over the sum of x), with its value next to it. Both axes of a panel have
    one scale, so y = x is the diagonal.

    A point has the colour of its group (for example its module) when its
    indirect effect has FDR < *alpha* (``p_fdr_hc3``, the joint-significance
    test of :func:`compute_mediation_effects`, as in
    :func:`plot_mediation_summary`) and is an open grey marker otherwise. Its
    shape shows *marker_by*, with the shape rule of the volcano and hub
    figures. The name of each group stands next to its coloured points, so that
    colour is not the only cue.

    The layout is in millimetres, as in :func:`plot_mediation_geometry`: the
    panels fill the page width and shrink to fit the height, to 30 mm; then the
    figure grows and warns. A page with a fixed size keeps that size and
    centres the content. The legend stands a fixed gap under the panels.

    Parameters
    ----------
    results : mapping of str to MediationResult
        The panel title of each result, and the result.
    groups : Series or mapping, optional
        The group of each feature, for example its module. Without it, the
        points with FDR < *alpha* get one highlight colour and no names.
    group_colors : mapping, optional
        The colour of each group (default:
        :func:`~eigenradiomics.module_color_map`).
    unassigned_label : default="grey"
        The group of the features in no module.
    marker_by : str, Series or mapping, optional
        The category that sets the marker shape: a column of the result tables
        (default ``"family_group"``, used when the tables have it) or the
        category of each feature.
    alpha : float, default=0.05
        The FDR threshold of the indirect effect.
    shared_scale : bool, default=False
        One scale for all panels; by default each panel has its own.
    label_points : bool, optional
        Name each point (an outcome), instead of the groups. By default the
        points of a panel get names when it has 15 or fewer, as for module
        scores; True or False forces the names on or off.
    x_label, y_label : str
        The axis labels.
    max_columns : int, default=3
        The most panels in a row.
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
    page : str, float or (float, float), default="full"
        A page preset, a width in mm, or a fixed (width, height) in mm.
    figsize : tuple, optional
        A fixed figure size in inches, instead of *page*.
    path, dpi, save_pdf, save_tiff
        Save the figure, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import warnings

    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics.catalog import IBSI_FAMILY_LABELS
    from eigenradiomics.feature_models import (
        _LEGEND_PAD,
        _NONSIG_EDGE,
        _SIG_HIGHLIGHT,
        _move_legend,
    )
    from eigenradiomics.plotting import _module_order, _wrap_balanced, module_color_map

    if not results:
        raise ValueError("results is empty.")
    for name, result in results.items():
        _check_result(result, f"results[{name!r}]")
    if isinstance(max_columns, bool) or not isinstance(max_columns, int) or max_columns < 1:
        raise ValueError(f"max_columns must be a positive integer, got {max_columns!r}.")

    # The points of each result: x = |total|, y = indirect x sign(total).
    frames: dict[str, pd.DataFrame] = {}
    for name, result in results.items():
        table = result.table
        total = table[table["model"] == "Total effect"].set_index("feature")
        indirect = _indirect_rows(result)
        frame = pd.DataFrame(
            {
                "total": total["effect"],
                "indirect": indirect["effect"],
                "fdr": indirect["p_fdr_hc3"],
            }
        ).dropna(subset=["total", "indirect"])
        frame["x"] = frame["total"].abs()
        frame["y"] = frame["indirect"] * np.sign(frame["total"])
        frames[str(name)] = frame
    features = list(dict.fromkeys(f for frame in frames.values() for f in frame.index))
    if groups is None:  # one highlight colour, no names
        group_of = pd.Series("", index=features, dtype=object)
        colors: dict[Any, Any] = {"": _SIG_HIGHLIGHT}
        names: list[Any] = [""]
    else:
        group_of = pd.Series(groups).reindex(features).astype(object)
        group_of = group_of.where(group_of.notna(), unassigned_label)
        colors = {**module_color_map(group_of, unassigned_label=unassigned_label)}
        colors.update(group_colors or {})
        names = _module_order(group_of, unassigned_label)
    # The shape of each feature, with the shape rule of every feature figure.
    category: pd.Series | None = None
    if isinstance(marker_by, str):
        found = [
            r.table.drop_duplicates("feature").set_index("feature")[marker_by]
            for r in results.values()
            if marker_by in r.table.columns
        ]
        category = pd.concat(found).groupby(level=0).first() if found else None
    elif marker_by is not None:
        category = pd.Series(marker_by)
    kinds = [] if category is None else sorted(category.dropna().astype(str).unique())
    kind_labels = IBSI_FAMILY_LABELS if kinds and set(kinds) <= set(IBSI_FAMILY_LABELS) else {}
    shapes = _marker_map(kinds, kind_labels)
    shape_of = pd.Series("o", index=features, dtype=object)
    if category is not None:
        known = category.reindex(features).dropna().astype(str)
        shape_of[known.index] = known.map(shapes)

    def limits(chosen: Sequence[pd.DataFrame]) -> tuple[tuple[float, float], tuple[float, float]]:
        """One span on both axes, so that y = x is the diagonal of the square panel."""
        xs = np.concatenate([f["x"].to_numpy() for f in chosen])
        ys = np.concatenate([f["y"].to_numpy() for f in chosen])
        low, high = min(float(ys.min(initial=0.0)), 0.0), max(float(ys.max(initial=0.0)), 0.0)
        span = max(float(xs.max(initial=0.0)), high - low, 1e-9) * 1.12
        return (-0.04 * span, 0.96 * span), (low - 0.04 * span, low + 0.96 * span)

    together = limits(list(frames.values()))
    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = hl.page_size(page)
    apply_science_style(base_size=fontsize)
    small = fontsize - 1
    fig: Any = plt.figure(figsize=(width / 25.4, 300 / 25.4))  # room to measure at any side
    n = len(frames)
    n_columns = min(max_columns, n)
    n_rows = -(-n // n_columns)
    size = float(np.clip(2500.0 / max(len(features), 1), 6.0, 18.0))
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    panels: list[Any] = []
    shares: list[float] = []
    for index, frame in enumerate(frames.values()):
        ax = fig.add_axes((0.1 + 0.3 * (index % n_columns), 0.5, 0.2, 0.2))
        x_lim, y_lim = together if shared_scale else limits([frame])
        ends = np.array([0.0, x_lim[1]])
        share = float(frame["y"].sum() / frame["x"].sum()) if frame["x"].sum() > 0 else 0.0
        shares.append(share)
        ax.axhline(0.0, color="0.3", linewidth=0.8, zorder=1)  # no mediation
        ax.plot(ends, ends, color="0.2", linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
        ax.plot(ends, share * ends, color="0.2", linestyle=":", linewidth=1.2, zorder=1)
        for group in names:
            members = frame.index[group_of.reindex(frame.index).to_numpy() == group]
            if not len(members):
                continue
            colour = colors.get(group, "lightgrey")
            x, y = frame.loc[members, "x"].to_numpy(), frame.loc[members, "y"].to_numpy()
            passed = (frame.loc[members, "fdr"] < alpha).to_numpy()
            marks = shape_of.loc[members].to_numpy()
            for shape in dict.fromkeys(marks):
                own = marks == shape
                ax.scatter(
                    x[passed & own],
                    y[passed & own],
                    s=size,
                    marker=shape,
                    color=colour,
                    edgecolor=outline_color(colour),
                    linewidth=0.3,
                    zorder=3,
                )
                ax.scatter(
                    x[~passed & own],
                    y[~passed & own],
                    s=size,
                    marker=shape,
                    facecolor="none",
                    edgecolor=_NONSIG_EDGE,
                    linewidth=0.4,
                    zorder=2,
                )
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        below = index + n_columns < n
        if shared_scale and below:  # the x ticks stand under the lowest panel of a column
            ax.tick_params(labelbottom=False)
        if shared_scale and index % n_columns:
            ax.tick_params(labelleft=False)
        panels.append(ax)

    handles = [
        [
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor="0.3",
                markeredgecolor="0.1",
                label=f"Indirect effect FDR < {alpha:g} (filled, group colour)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor="none",
                markeredgecolor=_NONSIG_EDGE,
                label=f"FDR ≥ {alpha:g} (open)",
            ),
        ],
        [
            Line2D(
                [],
                [],
                marker=shape,
                linestyle="",
                markerfacecolor="0.45",
                markeredgecolor="0.2",
                label=str(kind_labels.get(kind, kind)),
            )
            for kind, shape in shapes.items()
        ],
        [
            Line2D([], [], color="0.2", linestyle=(0, (4, 3)), label="Full mediation (y = x)"),
            Line2D([], [], color="0.3", linewidth=0.8, label="No mediation (y = 0)"),
            Line2D([], [], color="0.2", linestyle=":", linewidth=1.2, label="Pooled share"),
        ],
    ]
    legend = _block_legend(
        fig, [block for block in handles if block], fontsize, loc="upper center", anchor=(0.5, 0.5)
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    mm = 25.4 / fig.dpi
    legend_box = legend.get_window_extent(renderer)
    legend_h, legend_w = legend_box.height * mm, legend_box.width * mm
    margin, gap, gap_y, smallest = 2.0, 3.0, 3.0, 30.0
    titles = list(frames)

    def rooms(side: float) -> tuple[list[float], list[float], list[float], list[float]]:
        """Set the texts for a panel side of *side* mm; return the room (mm) of each
        column at the left and the right, and of each row above and under."""
        label_size = panels[0].xaxis.label.get_fontsize()
        fig_w, fig_h = fig.get_size_inches() * 25.4
        for index, (ax, title) in enumerate(zip(panels, titles, strict=True)):
            x0, y0, _, _ = ax.get_position().bounds  # measure at the size the panel gets
            ax.set_position((x0, y0, side / fig_w, side / fig_h))
            lines = _wrap_balanced(title, side + gap, fontsize, bold=True)
            ax.set_title("\n".join(lines), fontsize=fontsize, fontweight="bold", pad=3)
            lowest = index + n_columns >= n
            ax.set_xlabel("\n".join(_wrap_balanced(x_label, side, label_size)) if lowest else "")
            first = index % n_columns == 0
            ax.set_ylabel("\n".join(_wrap_balanced(y_label, side, label_size)) if first else "")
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
        free = width - 2 * margin - sum(left) - sum(right) - (n_columns - 1) * gap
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
            "a larger page, fewer results or a smaller fontsize.",
            stacklevel=2,
        )
    content_w = sum(left) + sum(right) + n_columns * side + (n_columns - 1) * gap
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
            x += side + right[column] + gap
        top += above[row] + side + under[row] + gap_y

    # The labels inside the panels: the pooled share on its line, then the name of
    # each group next to its coloured points. Each label takes, of the places that
    # stay inside the panel and clear of the labels before it, the one with the
    # fewest points under it.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, frame, share in zip(panels, frames.values(), shares, strict=True):
        points = ax.transData.transform(frame[["x", "y"]].to_numpy(dtype=float))
        frame_box = ax.get_window_extent(renderer)
        placed: list[Any] = []

        x1, (y0, y1) = ax.get_xlim()[1], ax.get_ylim()
        edge = y1 if share >= 0 else y0
        end_x = min(x1, edge / share if share else x1) * 0.95
        label = ax.annotate(
            f"pooled share {_percent(share)}",
            xy=(end_x, share * end_x),
            xytext=(0.0, 2.0),
            textcoords="offset points",
            ha="right",
            fontsize=small,
            color="0.2",
            path_effects=halo,
            zorder=6,
        )
        label.set_in_layout(False)
        tries: list[tuple[float, float, float]] = []
        for fraction in (1.0, 0.85, 0.7, 0.55, 0.4):  # along its line, over or under it
            for lift in (2.0, -2.0, 9.0, -9.0, 16.0, -16.0):
                label.xy = (end_x * fraction, share * end_x * fraction)
                label.xyann = (0.0, lift)
                label.set_verticalalignment("bottom" if lift > 0 else "top")
                box = label.get_window_extent(renderer)
                tries.append((_crowd(box, frame_box, placed, points), fraction, lift))
        _, fraction, lift = min(tries, key=lambda t: t[0])
        label.xy = (end_x * fraction, share * end_x * fraction)
        label.xyann = (0.0, lift)
        label.set_verticalalignment("bottom" if lift > 0 else "top")
        placed.append(label.get_window_extent(renderer))
        if label_points if label_points is not None else len(frame) <= _FEW:  # name each point
            spots = list(zip(frame["x"], frame["y"], strict=True))
            _name_points(ax, spots, list(frame.index), renderer, fontsize, placed, points)
            continue
        if groups is None:
            continue
        hits_of = {
            group: frame.loc[members][frame.loc[members, "fdr"] < alpha]
            for group in names
            if len(members := frame.index[group_of.reindex(frame.index).to_numpy() == group])
        }
        order = [g for g in sorted(hits_of, key=lambda g: -len(hits_of[g])) if len(hits_of[g])]
        spots = [(float(hits_of[g]["x"].median()), float(hits_of[g]["y"].median())) for g in order]
        _name_points(ax, spots, order, renderer, fontsize, placed, points, bold=True)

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

    _move_legend(fig, legend, legend_shift, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


def plot_mediation_forest(
    results: Mapping[str, MediationResult],
    *,
    outcomes: Sequence[str] | None = None,
    groups: pd.Series | Mapping[Any, Any] | None = None,
    group_colors: Mapping[Any, Any] | None = None,
    subtitles: Mapping[Any, str] | None = None,
    alpha: float = 0.05,
    show_share: bool = False,
    x_label: str | Mapping[str, str] = "Effect (95% CI)",
    fontsize: float = 8,
    page: Any = "full",
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Show the total, direct and indirect effect of a few outcomes, one panel per mediator.

    The counterpart of :func:`~eigenradiomics.plot_miami` for a few outcomes, such
    as module scores. Each outcome is a row; in it, the total effect (circle, top),
    the direct effect (square) and the indirect effect (triangle, bottom), each
    with its bootstrap 95% CI. A marker is filled in the group colour when its
    effect has FDR < *alpha* (``p_fdr_hc3``: the HC3 test of the total and the
    direct effect, the joint-significance test of the indirect effect, as in
    :func:`plot_mediation_map`) and is open grey otherwise. The rows have the
    names, swatches and subtitles of :func:`~eigenradiomics.plot_forest`, and each
    panel its own x scale.

    Parameters
    ----------
    results : mapping of str to MediationResult
        The panel title of each result (for example per mediator), and the result.
    outcomes : sequence of str, optional
        The outcomes, in this order (default: all, in the order of the table).
    groups : Series or mapping, optional
        The group of each outcome (for example its module): the colour of its
        swatch and of its filled markers.
    group_colors : mapping, optional
        The colour of each group (default: :func:`~eigenradiomics.module_color_map`).
    subtitles : mapping, optional
        A second line under the name of an outcome, in normal weight.
    alpha : float, default=0.05
        The FDR threshold of a filled marker.
    show_share : bool, default=False
        Write the share of the total effect that runs through the mediator, with
        its bootstrap 95% CI, right of each panel; only where the total effect has
        FDR < *alpha* (the share of a total near 0 is noise).
    x_label : str or mapping, default="Effect (95% CI)"
        The x label, or a mapping of panel title to label.
    fontsize : float, default=8
        The base of the type scale in points.
    page : str, float or (float, float), default="full"
        A page preset, a width in mm, or a fixed (width, height) in mm.
    title : str, optional
        The figure title.
    path, dpi, save_pdf, save_tiff
        Save the figure, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from eigenradiomics.feature_models import _forest_panels, _forest_point, _Mark
    from eigenradiomics.plotting import module_color_map

    if not results:
        raise ValueError("results is empty.")
    for name, result in results.items():
        _check_result(result, f"results[{name!r}]")
    tables = {
        name: result.table[result.table["status"] == "ok"].set_index(["model", "feature"])
        for name, result in results.items()
    }
    first = next(iter(results.values())).table
    rows = list(outcomes) if outcomes is not None else list(dict.fromkeys(first["feature"]))
    if not rows:
        raise ValueError("no outcomes to draw.")
    swatches: dict[Any, Any] = {}
    if groups is not None:
        group_of = pd.Series(groups).reindex(rows)
        colours = {**module_color_map(group_of.dropna()), **(group_colors or {})}
        swatches = {row: colours[group_of[row]] for row in rows if pd.notna(group_of[row])}
    labels = x_label if isinstance(x_label, Mapping) else {}
    panels = []
    shares: list[dict[Any, str]] = []
    for name, table in tables.items():
        marks = []
        texts: dict[Any, str] = {}
        for row in rows:
            for (key, marker, _), offset in zip(_EFFECTS, (0.27, 0.0, -0.27), strict=True):
                tier = {"total": "Total effect", "direct": "Direct effect"}.get(
                    key, "Indirect effect"
                )
                if (tier, row) not in table.index:
                    continue
                record = table.loc[(tier, row)]
                marks.append(
                    _Mark(
                        row,
                        offset,
                        float(record["effect"]),
                        float(record["ci_low"]),
                        float(record["ci_high"]),
                        bool(record.get("p_fdr_hc3", np.nan) < alpha),
                        swatches.get(row, "0.2"),
                        marker,
                    )
                )
            if show_share and ("Indirect effect", row) in table.index:
                total = (
                    table.loc[("Total effect", row)]
                    if ("Total effect", row) in table.index
                    else None
                )
                record = table.loc[("Indirect effect", row)]
                if total is not None and total.get("p_fdr_hc3", np.nan) < alpha:
                    low = record.get("proportion_mediated_ci_low", np.nan)
                    high = record.get("proportion_mediated_ci_high", np.nan)
                    text = f"share {_percent(float(record['proportion_mediated']))}"
                    if np.isfinite(low) and np.isfinite(high):
                        text += f" ({_percent(float(low))} to {_percent(float(high))})"
                    texts[row] = text
        panels.append(
            (
                str(name),
                labels.get(str(name), x_label if isinstance(x_label, str) else "Effect (95% CI)"),
                marks,
            )
        )
        shares.append(texts)
    blocks = [
        [_forest_point(marker, "0.45", "0.2", label, fontsize) for _, marker, label in _EFFECTS],
        [
            _forest_point(
                "o",
                "0.3",
                "0.1",
                f"FDR < {alpha:g} (filled{', group colour' if swatches else ''})",
                fontsize,
            ),
            _forest_point("o", "white", _OPEN_EDGE, f"FDR ≥ {alpha:g} (open)", fontsize),
        ],
    ]
    fig = _forest_panels(
        rows,
        {row: str(row) for row in rows},
        panels,
        subtitles=subtitles,
        swatches=swatches or None,
        legend_blocks=blocks,
        fontsize=fontsize,
        page=page,
        title=title,
        side_texts=shares if show_share else None,
        marks_per_row=3,
        dpi=dpi,
    )
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


def plot_mediation_groups(
    results: Mapping[str, MediationResult],
    *,
    groups: Sequence[str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    x_label: str = "Median effect, in the direction of the total effect",
    fontsize: float = 8,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Show the median total, direct and indirect effect of groups of features.

    One panel per result, one row per group of ``result.summary`` (for example all
    features with a clear total effect, then each family), with the bootstrap 95%
    CIs. Each effect is aligned to the sign of the total effect of its feature, so a
    positive indirect effect points the same way as the total effect. An indirect
    effect with a CI that holds 0 means no clear mediation in that group; a direct
    effect near the total effect means that little runs through the mediator.

    Parameters
    ----------
    results : mapping of str to MediationResult
        The panel title of each result, and the result (with a ``summary``).
    groups : sequence of str, optional
        The groups to show, in order (default: the order of the first summary).
    group_labels : mapping, optional
        A display name for each group.
    x_label : str
        The x-axis label, shared by the panels.
    fontsize, figsize, path, dpi, save_pdf, save_tiff
        Figure size and saving, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not results:
        raise ValueError("results is empty.")
    summaries: dict[str, pd.DataFrame] = {}
    for name, result in results.items():
        _check_result(result, f"results[{name!r}]")
        if result.summary is None or result.summary.empty:
            raise ValueError(f"results[{name!r}] has no summary; pass summary_groups.")
        summaries[name] = result.summary
    first = next(iter(summaries.values()))
    order = list(groups) if groups is not None else list(first["group"])
    labels = dict(group_labels or {})
    apply_science_style(base_size=fontsize)
    n = len(results)
    fig, axes = plt.subplots(
        1,
        n,
        figsize=figsize or (3.6 * n + 2.4, 0.42 * len(order) + 1.8),
        squeeze=False,
        sharey=True,
    )
    offsets = {"total": -0.22, "direct": 0.0, "indirect": 0.22}
    for i, (name, frame) in enumerate(summaries.items()):
        ax = axes[0, i]
        summary = frame.set_index("group")
        for row, group in enumerate(order):
            if row % 2 == 0:
                ax.axhspan(row - 0.5, row + 0.5, color="#F0F0F0", zorder=0, linewidth=0)
            if group not in summary.index:
                continue
            s = summary.loc[group]
            for effect, marker, _ in _EFFECTS:
                y = row + offsets[effect]
                ax.plot(
                    [s[f"{effect}_ci_low"], s[f"{effect}_ci_high"]],
                    [y, y],
                    color="black",
                    linewidth=1,
                )
                ax.plot(s[effect], y, marker=marker, color="black", markersize=5.5, linestyle="")
        ax.axvline(0, color="0.45", linewidth=0.9)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_yticks(range(len(order)), [labels.get(g, g) for g in order])
        _title(ax, i, name)
        if i == n // 2:
            ax.set_xlabel(x_label)
    handles = [
        Line2D([], [], marker=marker, color="black", linestyle="-", label=f"{label} (95% CI)")
        for _, marker, label in _EFFECTS
    ]
    legend = _block_legend(fig, [[handle] for handle in handles], fontsize)  # fits the width
    _place_legend(fig, legend, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_mediation_qq(
    results: Mapping[str, MediationResult],
    *,
    column: str = "mediator_to_feature_p",
    ci_level: float = 0.95,
    label: str = "path b (mediator → feature)",
    fontsize: float = 8,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Q-q plots of mediation p-values against the uniform distribution, one panel per result.

    Each panel shows -log10 of the observed p-values of *column* (from the indirect
    rows; default path b) against -log10 of the expected p-values under the null, with
    the line of equality and a pointwise band (the *ci_level* interval of the order
    statistics of uniform p-values). With no signal the points lie on the line; with
    signal they lift away from it early. When path a is clearly not 0, the path-b
    p-values are the right ones to check (Du et al., *Genet Epidemiol*, 2023).
    Correlated features move together, so the points can leave the band as a group
    even without signal: read the band as a guide, not a test.

    The x-axis spans the expected values and the y-axis the observed ones, so a strong
    signal stays readable; the two axes then have different scales.

    Parameters
    ----------
    results : mapping of str to MediationResult
        The panel title of each result, and the result.
    column : str
        A p-value column of the indirect rows (``"mediator_to_feature_p"``,
        ``"p_hc3"``, ``"interaction_p"``, ...).
    ci_level : float
        The level of the pointwise band.
    label : str
        What the p-values test, for the axis labels.
    fontsize, figsize, path, dpi, save_pdf, save_tiff
        Figure size and saving, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from scipy import stats

    from eigenradiomics.feature_models import _finish_panels, _wrap_wide_text

    if not results:
        raise ValueError("results is empty.")
    for name, result in results.items():
        _check_result(result, f"results[{name!r}]")
        if column not in result.table.columns:
            raise ValueError(f"results[{name!r}] has no column {column!r}.")
    apply_science_style(base_size=fontsize)
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=figsize or (3.4 * n + 0.6, 3.6), squeeze=False)
    for i, (name, result) in enumerate(results.items()):
        ax = axes[0, i]
        p = np.sort(_indirect_rows(result)[column].dropna().to_numpy())
        m = len(p)
        rank = np.arange(1, m + 1)
        expected = -np.log10(rank / (m + 1))
        tail = (1 - ci_level) / 2
        low = -np.log10(stats.beta.ppf(1 - tail, rank, m - rank + 1))
        high = -np.log10(stats.beta.ppf(tail, rank, m - rank + 1))
        observed = -np.log10(np.clip(p, np.finfo(float).tiny, 1.0))  # a p of 0 underflowed
        ax.fill_between(expected, low, high, color="0.85", linewidth=0)
        right = float(expected.max()) * 1.05 if m else 1.0
        top = max(
            right, float(observed.max()) * 1.05 if m else 1.0, float(high.max()) if m else 1.0
        )
        ax.plot([0, right], [0, right], color="black", linewidth=0.9)
        ax.scatter(expected, observed, s=10, facecolor="white", edgecolor="black", linewidth=0.6)
        ax.set_xlim(0, right)
        ax.set_ylim(0, top)
        ax.set_xlabel(r"Expected $-\log_{10}$ p")
        if i == 0:
            ax.set_ylabel(f"Observed $-\\log_{{10}}$ p,\n{label}")
        _title(ax, i, name)
    fig.tight_layout()
    if _wrap_wide_text(fig):  # titles and axis titles that would touch a neighbour
        fig.tight_layout()
    _finish_panels(fig)  # the corner tick label 0
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig
