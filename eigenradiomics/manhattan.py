"""Manhattan and Miami tracks of feature p-values along groups of features, such as modules."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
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
    marker_by: str | pd.Series | Mapping[Any, Any] | None = None,
    unassigned_label: Any = "grey",
    alpha: float = 0.05,
    x_label: str | None = None,
    show_module_edges: bool = True,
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
    each group by *order* (largest first, for example |kME|). A strong line
    marks each border between two groups in every track, in the edge style of
    :func:`~eigenradiomics.plot_clustered_heatmap`. The group names
    stand in near black between the halves (below the plot for one track or
    more than two), each after a small swatch of its group colour, so that text
    keeps its contrast whatever the colour.

    A point has the colour of its group at FDR < *alpha* and is an open grey
    marker otherwise; its shape shows *marker_by*, with the shape rule of the
    volcano and hub figures. A dashed line in each track marks the FDR threshold: at the
    largest p-value with FDR < *alpha*, or, when no feature passes, at the lowest
    Benjamini-Hochberg threshold (alpha / number of features), with the label
    "(none pass)".

    The layout is in millimetres, and the file has the size of the figure: 180
    mm wide and at most 170 mm high for ``page="full"``. The tracks are 45 mm
    high and shrink to 22 mm to fit; then the figure grows and warns. A page
    with a fixed size keeps that size and centres the content. The y-scale
    holds the threshold lines, whose labels stay inside their track, and the
    legend stands a fixed gap under the x label.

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
    marker_by : str, Series or mapping, optional
        The category that sets the marker shape of each feature: a column of the
        track tables (for example ``"family_group"``: a circle for Intensity, a
        triangle for Morphology, a square for Texture) or the category of each
        feature. Without it, every point is a circle.
    unassigned_label : default="grey"
        The group of the features in no module; it comes last, in grey.
    alpha : float, default=0.05
        The FDR threshold.
    x_label : str, optional
        The label under the plot (default: from the names of *groups* and
        *order*).
    show_module_edges : bool, default=True
        Draw the border between two groups in every track: 0.8 pt, near black,
        with a thin white halo, as the module edges of
        :func:`~eigenradiomics.plot_clustered_heatmap`. False leaves only the
        tints.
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
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics._colors import outline_color
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics._utils import _save_figure
    from eigenradiomics.catalog import IBSI_FAMILY_LABELS
    from eigenradiomics.feature_models import (
        _LEGEND_PAD,
        _NONSIG_EDGE,
        _block_legend,
        _fit_line_labels,
        _marker_map,
        _move_legend,
    )
    from eigenradiomics.plotting import (
        _EDGE,
        _EDGE_WIDTH,
        _draw_edges,
        _module_order,
        _wrap_balanced,
        module_color_map,
    )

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
    # The shape of each feature: its marker_by category, with the shape rule of
    # every feature figure; a feature without a category is a circle.
    category: pd.Series | None = None
    if isinstance(marker_by, str):
        found = [table[marker_by] for table in tracks.values() if marker_by in table.columns]
        if not found:
            raise ValueError(f"marker_by {marker_by!r} is not a column of the track tables.")
        category = pd.concat(found).groupby(level=0).first()
    elif marker_by is not None:
        category = pd.Series(marker_by)
    kinds = [] if category is None else sorted(category.dropna().astype(str).unique())
    kind_labels = IBSI_FAMILY_LABELS if kinds and set(kinds) <= set(IBSI_FAMILY_LABELS) else {}
    shapes = _marker_map(kinds, kind_labels)
    shape_of = pd.Series("o", index=features, dtype=object)
    if category is not None:
        known = category.reindex(features).dropna().astype(str)
        shape_of[known.index] = known.map(shapes)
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
    # The FDR threshold of each track: the largest p with FDR < alpha, else the
    # lowest Benjamini-Hochberg threshold. The y-scale holds the data and the lines.
    levels: dict[str, tuple[float, bool]] = {}
    for name, table in tracks.items():
        p = table[columns[name][0]].astype(float)
        passing = p[table[columns[name][1]].astype(float) < alpha]
        cut = float(passing.max()) if len(passing) else alpha / max(int(p.notna().sum()), 1)
        levels[name] = (float(-np.log10(max(cut, tiny))), bool(len(passing)))
    y_max = max(
        float(np.nanmax(h.to_numpy())) if h.notna().any() else 1.0 for h in heights.values()
    )
    y_max = max(y_max, *(level for level, _ in levels.values()), 1.0) * 1.08
    miami = len(tracks) == 2

    # The layout, in millimetres. The style comes first: it sets the font of each measure.
    apply_science_style(base_size=fontsize)
    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = hl.page_size(page)
    margin, largest, smallest, between = 2.0, 45.0, 22.0, 1.5
    line_h = 1.3 * fontsize * 25.4 / 72

    def y_axis(ax: Any) -> None:
        """Integer-friendly ticks with positive labels on both halves, at any track height."""
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))

    # The room of the tick labels and the legend, measured once.
    fig: Any = plt.figure(figsize=(width / 25.4, 100 / 25.4))
    probe = fig.add_axes((0.3, 0.3, 0.4, 0.4))
    probe.set_ylim(0.0, y_max)
    y_axis(probe)
    probe.tick_params(axis="x", bottom=False, labelbottom=False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_mm = 25.4 / fig.dpi
    tick_w = (
        probe.get_window_extent(renderer).x0 - probe.yaxis.get_tightbbox(renderer).x0
    ) * to_mm
    probe.remove()
    point: dict[str, Any] = {"marker": "o", "linestyle": "", "markersize": 4}
    handles = [
        [
            Line2D(
                [],
                [],
                **point,
                markerfacecolor="0.3",
                markeredgecolor="0.1",
                label=f"FDR < {alpha:g} (filled, group colour)",
            ),
            Line2D(
                [],
                [],
                **point,
                markerfacecolor="none",
                markeredgecolor=_NONSIG_EDGE,
                label=f"FDR ≥ {alpha:g} (open)",
            ),
        ],
        [Line2D([], [], color="0.3", linestyle="--", linewidth=0.7, label="FDR threshold")],
    ]
    if shapes:  # the shapes of the marker_by categories
        handles.append(
            [
                Line2D(
                    [],
                    [],
                    **{**point, "marker": shape},
                    markerfacecolor="0.45",
                    markeredgecolor="0.2",
                    label=str(kind_labels.get(kind, kind)),
                )
                for kind, shape in shapes.items()
            ]
        )
    legend = _block_legend(fig, handles, fontsize, loc="upper center", anchor=(0.5, 0.5))
    legend_h = legend.get_window_extent(renderer).height * to_mm
    if x_label is None:
        by = getattr(pd.Series(groups), "name", None)
        sort = getattr(order, "name", None) if order is not None else None
        x_label = "Features, grouped" + (f" by {by}" if by else "")
        x_label += f" and ordered by {sort} (largest first)" if sort else ""
    swatch = 2.0  # the swatch of the group colour before each group name (mm)
    name_size = fontsize - 1  # the group names: the step of the tick labels
    widths_mm = {n: swatch + 0.8 + hl.text_width([str(n)], name_size, bold=True) for n in names}

    def layout(track_h: float) -> SimpleNamespace:
        """The sizes (mm) at a track height of *track_h* mm.

        A track name wraps to the height of its track and stands left of the
        ticks. The group names stand at the middle of their group, inside the
        page; a name that would touch the one before goes to a lower row.
        """
        labels = {
            name: "\n".join(
                [*_wrap_balanced(str(name), track_h - 2.0, fontsize), r"$-\log_{10}$ p"]
            )
            for name in tracks
        }
        label_w = max(label.count("\n") + 1 for label in labels.values()) * line_h + 1.0
        left = margin + label_w + tick_w
        plot_w = width - left - margin
        ends: list[float] = []  # the right end of the last name in each row of names
        rows_of, centres = {}, {}
        for name in names:
            middle = (spans[name][0] + spans[name][1]) / 2 + gap / 2
            half = widths_mm[name] / 2
            centre = left + middle / (x_max + gap) * plot_w
            centre = min(max(centre, margin + half), width - margin - half)
            row = next((r for r, end in enumerate(ends) if centre - half - 1.0 >= end), len(ends))
            if row == len(ends):
                ends.append(-np.inf)
            ends[row] = centre + half
            rows_of[name], centres[name] = row, centre
        names_h = max(len(ends), 1) * line_h + 1.0
        x_lines = _wrap_balanced(x_label, plot_w, fontsize)
        fixed_h = margin + names_h + 0.5 + len(x_lines) * line_h
        fixed_h += _LEGEND_PAD * 25.4 + legend_h + margin
        fixed_h += 0.0 if miami else between * len(tracks)
        return SimpleNamespace(
            labels=labels,
            left=left,
            plot_w=plot_w,
            rows_of=rows_of,
            centres=centres,
            names_h=names_h,
            x_lines=x_lines,
            fixed_h=fixed_h,
        )

    # The tracks are 45 mm high and shrink to fit the page, to 22 mm; the track
    # names wrap to their track, so the size comes from a few rounds.
    track_h = largest
    for _ in range(4):
        fit = layout(track_h)
        wanted = largest
        if limit is not None and fit.fixed_h + len(tracks) * largest > limit:
            wanted = max((limit - fit.fixed_h) / len(tracks), smallest)
        if abs(wanted - track_h) < 0.05:
            break
        track_h = wanted
    fit = layout(track_h)
    total_h = fit.fixed_h + len(tracks) * track_h
    if limit is not None and total_h > limit + 0.5:
        warnings.warn(
            f"The figure needs {total_h:.0f} mm, more than the {limit:.0f} mm of the page; use "
            "a larger page or fewer tracks.",
            stacklevel=2,
        )
    figure_h = max(limit, total_h) if fixed and limit is not None else total_h
    fig.set_size_inches(width / 25.4, figure_h / 25.4)
    left, plot_w = fit.left, fit.plot_w

    def axes_at(y: float, h: float) -> Any:
        return fig.add_axes((left / width, 1 - (y + h) / figure_h, plot_w / width, h / figure_h))

    size = float(np.clip(3000.0 / max(len(features), 1), 4.0, 16.0))
    first_top = (figure_h - total_h) / 2 + margin  # a page with a fixed size centres the content
    top = first_top
    axes = []
    for index, (name, table) in enumerate(tracks.items()):
        if miami and index == 1:
            top += fit.names_h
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
        level, any_pass = levels[name]
        ax.axhline(sign * level, color="0.3", linestyle="--", linewidth=0.7, zorder=1)
        label = ax.text(
            x_max + gap / 2,
            sign * level,
            f"FDR {alpha:g}" if any_pass else f"FDR {alpha:g} (none pass)",
            ha="right",
            fontsize=fontsize - 1,
            color="0.3",
            zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.6},
        )
        # The label of the line on the side of the strong p-values, inside the track.
        ax._eigen_line_labels = [(label, sign * level, "bottom" if sign > 0 else "top")]
        if show_module_edges:  # each border halfway between two groups, as in the heatmap
            borders = [
                (spans[a][1] + spans[b][0]) / 2 for a, b in zip(names, names[1:], strict=False)
            ]
            _draw_edges(
                [ax], borders, rows=False, cols=True, color=_EDGE, width=_EDGE_WIDTH, halo=True
            )
        ax.set_xlim(-gap / 2, x_max + gap / 2)
        ax.set_ylim((0.0, y_max) if sign > 0 else (-y_max, 0.0))
        y_axis(ax)
        ax.set_ylabel(fit.labels[name], fontsize=fontsize)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        axes.append(ax)
        top += track_h + (0.0 if miami and index == 0 else between)
    # The group names in near black, each after a swatch of its colour: between
    # the halves, or below the last track.
    names_top = first_top + track_h if miami else top
    for group in names:
        start_x = fit.centres[group] - widths_mm[group] / 2
        middle_y = names_top + 0.5 + (fit.rows_of[group] + 0.5) * line_h
        colour = colors.get(group, "lightgrey")
        fig.patches.append(
            Rectangle(
                (start_x / width, 1 - (middle_y + swatch / 2) / figure_h),
                swatch / width,
                swatch / figure_h,
                transform=fig.transFigure,
                facecolor=colour,
                edgecolor=outline_color(colour),
                linewidth=0.4,
            )
        )
        fig.text(
            (start_x + swatch + 0.8) / width,
            1 - middle_y / figure_h,
            str(group),
            ha="left",
            va="center",
            fontsize=name_size,
            fontweight="bold",
            color="0.1",
        )
    bottom = (first_top + 2 * track_h + fit.names_h) if miami else (top + fit.names_h)
    x_text = fig.text(
        (left + plot_w / 2) / width,
        1 - (bottom + 0.5) / figure_h,
        "\n".join(fit.x_lines),
        ha="center",
        va="top",
        fontsize=fontsize,
    )
    fig.canvas.draw()
    _fit_line_labels(fig)

    def legend_shift(box: Any, _: Any) -> tuple[float, float]:
        """The top of the legend a fixed gap under the x label, centred, inside the page."""
        edge, page_w = margin / 25.4 * fig.dpi, fig.bbox.width
        if box.width > page_w - 2 * edge:
            dx = page_w / 2 - (box.x0 + box.x1) / 2
        else:
            dx = (left + plot_w / 2) / width * page_w - (box.x0 + box.x1) / 2
            dx = min(max(dx, edge - box.x0), page_w - edge - box.x1)
        return dx, x_text.get_window_extent().y0 - _LEGEND_PAD * fig.dpi - box.y1

    _move_legend(fig, legend, legend_shift, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig
