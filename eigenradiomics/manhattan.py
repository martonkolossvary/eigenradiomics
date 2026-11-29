"""Manhattan and Miami tracks of feature p-values along groups of features, such as modules."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _track_columns(name: str, table: pd.DataFrame) -> tuple[str, str]:
    """The p-value and the FDR column of a track table."""
    p_column = "p_value" if "p_value" in table.columns else "p"
    if p_column not in table.columns or "p_fdr" not in table.columns:
        raise ValueError(f"track {name!r} needs a p_value (or p) column and a p_fdr column.")
    return p_column, "p_fdr"


def plot_miami(
    tracks: Mapping[str, pd.DataFrame],
    groups: pd.Series | Mapping[str, Any],
    *,
    order: pd.Series | Mapping[str, float] | None = None,
    group_colors: Mapping[Any, Any] | None = None,
    unassigned_label: Any = "grey",
    alpha: float = 0.05,
    x_label: str | None = None,
    fontsize: float = 8,
    page: Any = "full",
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Plot -log10 p of each feature along groups of features: Manhattan or Miami tracks.

    One track gives a Manhattan plot, two give a Miami plot (the second track
    mirrored downward), and more tracks stack; all share the x-axis and one
    y-scale, with positive numbers on both halves. The features stand in groups
    (for example modules: the largest group first, the unassigned features last),
    with a small gap and a light tint of the group colour between groups, and in
    each group by *order* (largest first, for example |kME|). The group names
    stand in their colour between the halves (below the plot for one track or
    more than two).

    A point has the colour of its group at FDR < *alpha* and is an open grey
    marker otherwise. A dashed line in each track marks the FDR threshold: at the
    largest p-value with FDR < *alpha*, or, when no feature passes, at the lowest
    Benjamini-Hochberg threshold (alpha / number of features), with the label
    "(none pass)".

    The layout is in millimetres: 180 mm wide and at most 170 mm high for
    ``page="full"``. The tracks are 45 mm high and shrink to 22 mm to fit; then
    the figure grows and warns.

    Parameters
    ----------
    tracks : mapping of str to DataFrame
        The name and the table of each track, in order. A table is indexed by
        feature and has a ``p_value`` (or ``p``) column and a ``p_fdr`` column,
        for example ``result.table`` of one tier with ``set_index("feature")``.
    groups : Series or mapping
        The group of each feature, for example its module.
    order : Series or mapping, optional
        A sort key of each feature within its group, largest first (for example
        |kME|). Without it, the features keep the order of the first track.
    group_colors : mapping, optional
        The colour of each group (default: :func:`~eigenradiomics.module_color_map`,
        so that the modules keep their colours).
    unassigned_label : default="grey"
        The group of the features in no module; it comes last, in grey.
    alpha : float, default=0.05
        The FDR threshold.
    x_label : str, optional
        The label under the plot (default: from the names of *groups* and
        *order*).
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
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics._colors import line_color, outline_color
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics._utils import _save_figure
    from eigenradiomics.feature_models import _NONSIG_EDGE
    from eigenradiomics.plotting import _module_order, _wrap_mm, module_color_map

    if not tracks:
        raise ValueError("tracks needs one or more tables.")
    columns = {name: _track_columns(name, table) for name, table in tracks.items()}
    first = next(iter(tracks.values()))
    features = list(dict.fromkeys([f for table in tracks.values() for f in table.index]))
    group_of = pd.Series(groups).reindex(features).astype(object)
    group_of = group_of.where(group_of.notna(), unassigned_label)
    key = pd.Series(order, dtype=float).reindex(features) if order is not None else None
    rank = {f: i for i, f in enumerate(dict.fromkeys([*first.index, *features]))}
    names = _module_order(group_of, unassigned_label)
    colors = (
        module_color_map(group_of, unassigned_label=unassigned_label)
        if group_colors is None
        else {**module_color_map(group_of, unassigned_label=unassigned_label), **group_colors}
    )
    gap = max(2.0, round(0.015 * len(features)))
    position: dict[Any, float] = {}
    spans = {}
    start = 0.0
    for name in names:
        members = [f for f in features if group_of[f] == name]
        if key is not None:
            members.sort(key=lambda f: (-np.nan_to_num(key[f], nan=-np.inf), rank[f]))
        else:
            members.sort(key=lambda f: rank[f])
        for k, feature in enumerate(members):
            position[feature] = start + k
        spans[name] = (start, start + len(members) - 1)
        start += len(members) + gap
    x_max = start - gap

    tiny = np.nextafter(0, 1)
    heights = {
        name: -np.log10(table[columns[name][0]].astype(float).clip(lower=tiny))
        for name, table in tracks.items()
    }
    y_max = max(
        float(np.nanmax(h.to_numpy())) if h.notna().any() else 1.0 for h in heights.values()
    )
    y_max = max(y_max, 1.0) * 1.08
    miami = len(tracks) == 2

    # The layout, in millimetres.
    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = hl.page_size(page)
    margin, track_h, smallest, between = 2.0, 45.0, 22.0, 1.5
    line_h = 1.3 * fontsize * 25.4 / 72
    tick_w = hl.text_width([f"{y_max:.0f}"], fontsize - 1) + 2.0
    plot_w = width - 2 * margin - tick_w - 3 * line_h  # a first guess, for the group names
    widths_mm = {n: hl.text_width([str(n)], fontsize, bold=True) for n in names}
    ends: list[float] = []  # the right end of the last name in each row of names
    rows_of: dict[Any, int] = {}
    for name in names:
        centre = ((spans[name][0] + spans[name][1]) / 2 + gap / 2) / (x_max + gap) * plot_w
        half = widths_mm[name] / 2 + 1.0
        row = next((r for r, end in enumerate(ends) if centre - half >= end), len(ends))
        if row == len(ends):
            ends.append(-np.inf)
        ends[row] = centre + half
        rows_of[name] = row
    names_h = max(len(ends), 1) * line_h + 1.0
    x_label_h = 1.4 * fontsize * 25.4 / 72
    legend_h = 1.6 * fontsize * 25.4 / 72 + 2.0
    fixed_h = margin + names_h + x_label_h + legend_h + 2 * margin
    fixed_h += 0.0 if miami else between * len(tracks)
    if limit is not None and fixed_h + len(tracks) * track_h > limit:
        track_h = max((limit - fixed_h) / len(tracks), smallest)
    total_h = fixed_h + len(tracks) * track_h
    if limit is not None and total_h > limit + 0.5:
        warnings.warn(
            f"The figure needs {total_h:.0f} mm, more than the {limit:.0f} mm of the page; use "
            "a larger page or fewer tracks.",
            stacklevel=2,
        )
    figure_h = limit if fixed and limit is not None else total_h
    # A track name wraps to the height of its track; its lines stand left of the ticks.
    labels = {
        name: "\n".join([*_wrap_mm(str(name), track_h - 2.0, fontsize), "−log10 p"])
        for name in tracks
    }
    label_w = max(label.count("\n") + 1 for label in labels.values()) * line_h + 1.0
    left = margin + label_w + tick_w
    plot_w = width - left - margin
    apply_science_style(base_size=fontsize)
    fig = plt.figure(figsize=(width / 25.4, figure_h / 25.4))

    def axes_at(y: float, h: float) -> Any:
        return fig.add_axes((left / width, 1 - (y + h) / figure_h, plot_w / width, h / figure_h))

    size = float(np.clip(3000.0 / max(len(features), 1), 4.0, 16.0))
    top = margin
    axes = []
    for index, (name, table) in enumerate(tracks.items()):
        if miami and index == 1:
            top += names_h
        ax = axes_at(top, track_h)
        sign = -1.0 if miami and index == 1 else 1.0
        values = heights[name]
        fdr = table[columns[name][1]].astype(float)
        for group in names:
            members = [f for f in table.index if group_of.get(f) == group and f in position]
            if not members:
                continue
            colour = colors.get(group, "lightgrey")
            ax.axvspan(
                spans[group][0] - gap / 2,
                spans[group][1] + gap / 2,
                color=colour,
                alpha=0.08,
                linewidth=0,
                zorder=0,
            )
            x = np.array([position[f] for f in members])
            y = sign * values.loc[members].to_numpy()
            passed = (fdr.loc[members] < alpha).to_numpy()
            ax.scatter(
                x[passed],
                y[passed],
                s=size,
                color=colour,
                edgecolor=outline_color(colour),
                linewidth=0.3,
                zorder=3,
            )
            ax.scatter(
                x[~passed],
                y[~passed],
                s=size,
                facecolor="none",
                edgecolor=_NONSIG_EDGE,
                linewidth=0.4,
                zorder=2,
            )
        p = table[columns[name][0]].astype(float)
        passing = p[fdr < alpha]
        cut = float(passing.max()) if len(passing) else alpha / max(int(p.notna().sum()), 1)
        level = sign * -np.log10(max(cut, tiny))
        ax.axhline(level, color="0.3", linestyle="--", linewidth=0.7, zorder=1)
        label = f"FDR {alpha:g}" if len(passing) else f"FDR {alpha:g} (none pass)"
        ax.text(
            x_max + gap / 2,
            level,
            label,
            ha="right",
            va="bottom" if sign > 0 else "top",
            fontsize=fontsize - 1,
            color="0.3",
            zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.6},
        )
        ax.set_xlim(-gap / 2, x_max + gap / 2)
        ax.set_ylim((0.0, y_max) if sign > 0 else (-y_max, 0.0))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))
        ax.set_ylabel(labels[name])
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        axes.append(ax)
        top += track_h + (0.0 if miami and index == 0 else between)
    # The group names, in their colour: between the halves, or below the last track.
    names_top = margin + track_h if miami else top
    for group in names:
        centre = (spans[group][0] + spans[group][1]) / 2
        y = names_top + 0.5 + rows_of[group] * line_h
        fig.text(
            (left + (centre + gap / 2) / (x_max + gap) * plot_w) / width,
            1 - y / figure_h,
            str(group),
            ha="center",
            va="top",
            fontsize=fontsize,
            fontweight="bold",
            color=line_color(colors.get(group, "lightgrey")),
        )
    bottom = (margin + 2 * track_h + names_h) if miami else (top + names_h)
    if x_label is None:
        by = getattr(pd.Series(groups), "name", None)
        sort = getattr(order, "name", None) if order is not None else None
        x_label = "Features, grouped" + (f" by {by}" if by else "")
        x_label += f" and ordered by {sort} (largest first)" if sort else ""
    fig.text(0.5, 1 - (bottom + 0.5) / figure_h, x_label, ha="center", va="top", fontsize=fontsize)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=4,
            markerfacecolor="0.3",
            markeredgecolor="0.1",
            label=f"FDR < {alpha:g} (filled, group colour)",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=4,
            markerfacecolor="none",
            markeredgecolor=_NONSIG_EDGE,
            label=f"FDR ≥ {alpha:g} (open)",
        ),
        Line2D([], [], color="0.3", linestyle="--", linewidth=0.7, label="FDR threshold"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=fontsize - 1,
        bbox_to_anchor=(0.5, margin / figure_h),
    )
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig
