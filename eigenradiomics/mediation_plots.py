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

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eigenradiomics._colors import family_color, outline_color
from eigenradiomics._plotting import apply_science_style
from eigenradiomics._utils import _save_figure
from eigenradiomics.comparison import _LETTERS, _place_legend
from eigenradiomics.feature_models import _block_legend, _shrink_crowded_texts
from eigenradiomics.mediation import MediationResult, describe_mediator_overlap

#: The two exposure groups (unexposed, exposed): light grey open circles with a light
#: grey line, and dark charcoal filled circles with a dark line. Neutral greys clash
#: with no family, module or diverging colour, and fill repeats the meaning.
_GROUP_STYLE = (
    {"face": "none", "edge": "#9A9A9A", "line": "#9A9A9A", "marker": "o"},
    {"face": "#2B2B2B", "edge": "#2B2B2B", "line": "#2B2B2B", "marker": "o"},
)
_OPEN_EDGE = "#767676"
_FEATURE_MARKERS = {"Intensity": "o", "Texture": "^", "Morphology": "s"}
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
    return f"{value:.2f}" if round(value, 2) != 0 else "0.00"


def _format_ci(value: float, low: float, high: float) -> str:
    return f"{_number(value)} ({_number(low)} to {_number(high)})"


def _percent(value: float) -> str:
    """A share as a whole percent, without a minus sign on 0 (-0.4% gives "0%")."""
    return f"{value:.0%}" if round(value * 100) != 0 else "0%"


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
    fontsize: float = 10,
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
    small = fontsize - 2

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
    legend = _block_legend(fig, [[handle] for handle in handles], small + 1)  # fits the width
    if feature_label:
        fig.suptitle(feature_label, fontsize=fontsize + 1)
    _place_legend(fig, legend, dpi)
    _shrink_crowded_texts(fig, axes[2])  # the path labels of a small diagram, down to 5 pt
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def _signed(value: float) -> str:
    """A number with 2 decimals and its sign, without a sign on 0: "+0.25", "-0.40", "0.00"."""
    return f"{value:+.2f}" if round(value, 2) != 0 else "0.00"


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
    * a dashed line through both centres: with full mediation, the group lines
      would lie on it;
    * a bar at the right edge from the unexposed to the exposed centre: the part
      through the mediator (*a* × *b*, hatched) and the direct part (solid black);
    * a text box with the total effect, the part through the mediator (with its
      share of the total) and the direct effect, each with its bootstrap 95% CI
      when *result* is given.

    Under the x-axis, a slim bar for each group shows the middle half and the
    median of the mediator, so that the overlap of the groups shows. All panels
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
        :func:`~eigenradiomics.module_color_map` for module scores).
    group_labels : sequence of two str
        The names of the unexposed and the exposed group.
    mediator_label, y_label : str
        The axis labels.
    max_columns : int, default=3
        The most panels in a row.
    fontsize : float, default=8
        The base font size in points.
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
    from eigenradiomics.plotting import _wrap_balanced, _wrap_mm, _wrap_to_lines

    outcomes = list(followup.columns) if outcomes is None else list(outcomes)
    absent = [o for o in outcomes if o not in followup.columns]
    if absent or not outcomes:
        raise ValueError(f"outcomes must name columns of followup; unknown: {absent}.")
    if result is not None:
        _check_result(result)
    if isinstance(max_columns, bool) or not isinstance(max_columns, int) or max_columns < 1:
        raise ValueError(f"max_columns must be a positive integer, got {max_columns!r}.")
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

    # The shared axes, with room at the right for the bars.
    all_m = np.concatenate([fit["m"] for fit in fits.values()])
    all_y = np.concatenate([fit["y"] for fit in fits.values()])
    m_low, m_high = float(all_m.min()), float(all_m.max())
    span = max(m_high - m_low, 1e-9)
    x_lim = (m_low - 0.04 * span, m_high + 0.16 * span)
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
    panels: list[Any] = []
    rugs: list[Any] = []
    strips: list[Any] = []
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
        for spine in strip.spines.values():
            spine.set_visible(False)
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
            ends = np.array([m_low, m_high])
            ax.plot(
                ends,
                cy0 + slope * (ends - cx0),
                color="0.35",
                linestyle=(0, (4, 3)),
                linewidth=1.0,
                zorder=3,
            )
        for g, style in enumerate(_GROUP_STYLE):
            ax.scatter(
                *centres[g],
                s=40,
                marker="D",
                facecolor="white",
                edgecolor=style["line"],
                linewidth=1.4,
                zorder=5,
            )
        # The bar at the right edge: through the mediator (hatched), then direct (black).
        right = x_lim[1] - 1.5 * width_bar
        step = cy0 + fit["indirect"]
        ax.add_patch(
            Rectangle(
                (right - width_bar, min(cy0, step)),
                width_bar,
                abs(step - cy0),
                facecolor="white",
                edgecolor="black",
                hatch=hatch,
                linewidth=0.6,
                zorder=6,
            )
        )
        ax.add_patch(
            Rectangle(
                (right, min(step, cy1)),
                width_bar,
                abs(cy1 - step),
                facecolor="black",
                edgecolor="black",
                linewidth=0.6,
                zorder=6,
            )
        )
        for cx, cy in centres:
            ax.plot(
                [cx, right - width_bar],
                [cy, cy],
                color="0.55",
                linewidth=0.6,
                linestyle=":",
                zorder=3,
            )
        values = estimates.get(outcome, {})
        lines = []
        for key, label in (
            ("total", "total"),
            ("indirect", "through the mediator"),
            ("direct", "direct"),
        ):
            value, low, high = values.get(key, (fit[key], np.nan, np.nan))
            text = f"{label} {_signed(value)}"
            if key == "indirect":
                total = values.get("total", (fit["total"],))[0]
                text += f" ({_percent(value / total)})" if total else ""
            if np.isfinite(low):
                text += f" ({_number(low)} to {_number(high)})"
            lines.append(text)
        notes.append(lines)
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.tick_params(labelbottom=False)
        if index % n_columns:
            ax.tick_params(labelleft=False)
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
        wrapped = [_wrap_balanced(title, room, fontsize) for title in titles]
        for row in range(n_rows):  # the titles of one row: the same number of lines
            members = range(row * n_columns, min((row + 1) * n_columns, len(titles)))
            most = max(len(wrapped[i]) for i in members)
            for i in members:
                if len(wrapped[i]) < most and len(titles[i].split()) >= 2 * most:
                    wrapped[i] = _wrap_to_lines(titles[i], most, fontsize)
        for index, (ax, lines) in enumerate(zip(panels, wrapped, strict=True)):
            ax.set_title("\n".join(lines), fontsize=fontsize, pad=2)
            if index % n_columns == 0:
                ax.set_ylabel("\n".join(_wrap_balanced(y_label, side, label_size)))
        label = "\n".join(_wrap_balanced(mediator_label, room, label_size))
        for rug, low in zip(rugs, lowest, strict=True):
            rug.set_xlabel(label if low else "")
        fig.canvas.draw()
        left = max(
            (box_of(ax).x0 - (ax.yaxis.get_tightbbox(renderer) or box_of(ax)).x0) * mm
            for ax in panels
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
                markerfacecolor="white",
                markeredgecolor="0.3",
                label="Group centre",
            ),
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
                label="Through the mediator (hatched)",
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
        new = (free - (max_columns - 1) * gap_x) / max_columns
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
    grid_w = n_columns * side + (n_columns - 1) * gap_x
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
        x0 = start + column * (side + gap_x)
        top, title_room = tops[row], title_rooms[row]
        place(strips[index], x0, top, side, strip_h - 0.8)
        place(panels[index], x0, top + strip_h + title_room, side, side)
        place(rugs[index], x0, top + strip_h + title_room + side, side, rug_h)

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
    # The text of each panel, wrapped to the panel: a line that is too wide breaks
    # before its CI, and a part that is still too wide wraps. A text taller than
    # 60% of the panel gets a smaller font, down to 5 pt.
    note_w = 0.94 * side - 1.0
    indent = "   "

    def wrap_note(lines: list[str], size: float) -> list[str]:
        wrapped = []
        for line in lines:
            head, _, tail = line.rpartition(" (")
            short = hl.text_width([line], size) <= note_w
            pieces = [line] if short or not head else [head, f"({tail}"]
            for k, piece in enumerate(pieces):
                parts = (
                    [piece]
                    if short
                    else _wrap_mm(piece, note_w - hl.text_width([indent], size), size)
                )
                wrapped += [(indent if k or j else "") + part for j, part in enumerate(parts)]
        return wrapped

    for ax, lines in zip(panels, notes, strict=True):
        size = small
        wrapped = wrap_note(lines, size)
        while size > 5.0 and len(wrapped) * 1.3 * size * 25.4 / 72 + 1.0 > 0.6 * side:
            size -= 0.5
            wrapped = wrap_note(lines, size)
        ax.text(
            0.03,
            0.97,
            "\n".join(wrapped),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=size,
            linespacing=1.3,
            zorder=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
        )
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


def plot_mediation_summary(
    results: Mapping[str, MediationResult],
    *,
    summary_group: str | None = None,
    fdr_alpha: float = 0.05,
    effect_label: str = "Total effect",
    fontsize: float = 10,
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
    small = fontsize - 2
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
            marker = _FEATURE_MARKERS.get(group, "o")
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
            marker = _FEATURE_MARKERS.get(group, "o")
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
    groups = sorted(
        {
            g
            for result in results.values()
            for g in _indirect_rows(result).get("family_group", pd.Series(dtype=str)).dropna()
        }
    )
    handles = [
        Line2D(
            [],
            [],
            marker=_FEATURE_MARKERS.get(g, "o"),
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
    legend = _block_legend(fig, [[handle] for handle in handles], small + 1)  # fits the width
    _place_legend(fig, legend, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_mediation_groups(
    results: Mapping[str, MediationResult],
    *,
    groups: Sequence[str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    x_label: str = "Median effect, in the direction of the total effect",
    fontsize: float = 10,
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
    legend = _block_legend(fig, [[handle] for handle in handles], fontsize - 1)  # fits the width
    _place_legend(fig, legend, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_mediation_qq(
    results: Mapping[str, MediationResult],
    *,
    column: str = "mediator_to_feature_p",
    ci_level: float = 0.95,
    label: str = "path b (mediator → feature)",
    fontsize: float = 10,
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
