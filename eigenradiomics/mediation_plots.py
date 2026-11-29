"""Figures for a mediation analysis of many features (see :func:`compute_mediation_effects`).

Three figures, each readable whether the indirect effect is large, partial, null or
of the opposite sign:

* :func:`plot_mediation_example`: the anatomy of one feature: the overlap of the
  mediator between the exposure groups, the outcome against the mediator within
  each group (a partial-residual plot), and a path diagram with the estimates.
* :func:`plot_mediation_summary`: all features at once, one row per result: the
  indirect against the total effect, with the summary share as a line and its CI as
  a wedge, and a volcano plot of the indirect effects (joint-significance test).
* :func:`plot_mediation_groups`: the median total, direct and indirect effect of
  groups of features (for example families), with bootstrap CIs.
* :func:`plot_mediation_qq`: q-q plots of the p-values of a path against the uniform
  distribution, one panel per result: points on the diagonal mean calibrated tests
  without signal, an early lift above it means signal.

Colour is never the only cue: the exposure groups differ in marker shape, the
feature groups in shape and colour, the three effects in shape, and significance in
fill.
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
from eigenradiomics.mediation import MediationResult, describe_mediator_overlap

#: The two exposure groups: colour and marker (unexposed, exposed). The pair passes
#: 3:1 against white and the colour-vision checks; the shapes repeat the meaning.
_GROUP_STYLE = (("#D55E00", "^"), ("#0072B2", "o"))
_EDGE = "#1A1A1A"
_OPEN_EDGE = "#767676"
_FEATURE_MARKERS = {"Intensity": "o", "Texture": "^", "Morphology": "s"}
_EFFECTS = (
    ("total", "o", "Total effect"),
    ("direct", "s", "Direct effect"),
    ("indirect", "^", "Indirect effect"),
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
    for row, (level, (colour, marker)) in enumerate(zip(levels, _GROUP_STYLE, strict=True)):
        values = frame.loc[frame["__x__"] == level, "__m__"]
        ax.scatter(
            values,
            row + rng.uniform(-0.18, 0.18, len(values)),
            s=12,
            marker=marker,
            facecolor=colour,
            edgecolor=_EDGE,
            linewidth=0.4,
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
    for level, (colour, marker) in zip(levels, _GROUP_STYLE, strict=True):
        in_group = frame["__x__"].to_numpy() == level
        ax.scatter(
            m[in_group],
            adjusted[in_group],
            s=12,
            marker=marker,
            facecolor=colour,
            edgecolor=_EDGE,
            linewidth=0.4,
            alpha=0.8,
        )
        ends = np.quantile(m[in_group], [0.02, 0.98])
        centre = adjusted[in_group].mean() - coef[-1] * m[in_group].mean()
        ax.plot(ends, centre + coef[-1] * ends, color=colour, linewidth=2.4)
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
        Line2D(
            [],
            [],
            marker=marker,
            color=colour,
            markeredgecolor=_EDGE,
            label=f"{name}: units and line within the group",
        )
        for (colour, marker), name in zip(_GROUP_STYLE, group_labels, strict=True)
    ] + [Line2D([], [], color="black", linestyle="--", label="One line over both groups")]
    legend = fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=small)
    if feature_label:
        fig.suptitle(feature_label, fontsize=fontsize + 1)
    _place_legend(fig, legend)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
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
    legend = fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=small)
    _place_legend(fig, legend)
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
    legend = fig.legend(
        handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=fontsize - 2
    )
    _place_legend(fig, legend)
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
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig
