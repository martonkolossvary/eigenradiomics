"""Compare the feature results of several exposures side by side.

Each function takes a mapping from a name (for example "Statin vs no statin") to a
:class:`~eigenradiomics.feature_models.FeatureAssociationResult` of the same features
and model tiers, for example the primary, secondary and tertiary comparisons of a
trial analysis.

* :func:`significance_overlap`: for one tier, which results find each feature
  significant (FDR), with the effects.
* :func:`plot_volcano_grid`: one volcano panel per result (column) and tier (row).
* :func:`plot_significance_upset`: an UpSet chart of the number of features that
  pass the FDR in each combination of results, one panel per tier.
* :func:`plot_effect_agreement`: the effects of one result against those of
  another, one panel per pair (column) and tier (row).

The results share patients when they come from one cohort, so an overlap shows
consistency, not an independent replication.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eigenradiomics._utils import _save_figure
from eigenradiomics.feature_models import (
    _NONSIG_EDGE,
    _X_LABELS,
    FeatureAssociationResult,
    _check_outlier_strategy,
    _draw_volcano_panel,
    _place_legend,
    _symmetric_xlim,
    _volcano_encodings,
    _volcano_legend,
    _volcano_points,
)

#: Catalog columns copied from the first result into the overlap table.
_CATALOG_COLUMNS = ("family_group", "family", "feature_name")
#: Bar colour of the UpSet chart (8.4:1 against white).
_BAR_COLOR = "#4D4D4D"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _check_results(results: Mapping[str, FeatureAssociationResult], tiers: Sequence[str]) -> None:
    if len(results) < 2:
        raise ValueError(f"results needs at least two entries, got {len(results)}.")
    for name, result in results.items():
        missing = [tier for tier in tiers if tier not in result.tiers]
        if missing:
            raise ValueError(f"result {name!r} lacks the tier(s) {missing}.")


def _on_plot_scale(result: FeatureAssociationResult, effect: pd.Series) -> pd.Series:
    """The effect as plotted: log2 for ratios (binary and survival outcomes)."""
    if result.outcome_type in ("survival", "binary"):
        return np.log2(effect.clip(lower=np.finfo(float).tiny))
    return effect


def _letter(ax: Any, index: int, lines: int = 1) -> None:
    """A bold panel letter at the top left, on the first line of a title of *lines* lines."""
    ax.set_title(
        _LETTERS[index % len(_LETTERS)] + "\n" * (lines - 1), loc="left", fontweight="bold"
    )


def significance_overlap(
    results: Mapping[str, FeatureAssociationResult],
    tier: str,
    *,
    fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    """Which results find each feature significant, in one model tier.

    Parameters
    ----------
    results : mapping of str to FeatureAssociationResult
        Two or more results of the same features, keyed by a name.
    tier : str
        The model tier, present in every result.
    fdr_alpha : float
        A feature is significant in a result when its FDR is below this value.

    Returns
    -------
    pandas.DataFrame
        One row per feature fitted (status ``"ok"``) in every result, indexed by
        ``feature``: the catalog columns of the first result (``family_group``,
        ``family``, ``feature_name``, when present), then for each name the columns
        ``"<name> effect"``, ``"<name> p_fdr"`` and ``"<name> significant"``, and
        ``pattern``: the names with a significant feature, joined by ``" + "``, or
        ``"none"``.
    """
    _check_results(results, [tier])
    names = list(results)
    frames = []
    for name, result in results.items():
        table = result.table
        rows = table[(table["model"] == tier) & (table["status"] == "ok")].set_index("feature")
        frames.append(
            pd.DataFrame(
                {
                    f"{name} effect": rows["effect"],
                    f"{name} p_fdr": rows["p_fdr"],
                    f"{name} significant": rows["p_fdr"] < fdr_alpha,
                }
            )
        )
    overlap = pd.concat(frames, axis=1, join="inner")
    first = next(iter(results.values())).table
    catalog = [column for column in _CATALOG_COLUMNS if column in first.columns]
    if catalog:
        info = first.drop_duplicates("feature").set_index("feature")[catalog]
        overlap = info.reindex(overlap.index).join(overlap)
    flags = overlap[[f"{name} significant" for name in names]].to_numpy()
    overlap["pattern"] = [
        " + ".join(name for name, flag in zip(names, row, strict=True) if flag) or "none"
        for row in flags
    ]
    overlap.index.name = "feature"
    return overlap


def plot_volcano_grid(
    results: Mapping[str, FeatureAssociationResult],
    tiers: Sequence[str],
    *,
    x_labels: Mapping[str, str] | None = None,
    row_labels: Mapping[str, str] | None = None,
    color_by: str | None = "family_group",
    marker_by: str | None = None,
    palette: Mapping[str, Any] | None = None,
    category_labels: Mapping[str, str] | None = None,
    fdr_alpha: float = 0.05,
    outlier_strategy: str = "include",
    core_percentile: float = 99.0,
    panel_letters: bool = True,
    fontsize: float = 10,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Volcano plots of several results: one column per result, one row per model tier.

    Each column has its own x-axis, shared by its rows, because the effects of the
    results can have different units. All panels share one y-axis (minus log10 of
    the nominal p-value), so heights compare across the grid. The markers follow
    :func:`~eigenradiomics.feature_models.plot_volcano` without threshold lines:
    filled markers pass the FDR in their own result and tier, open grey markers do
    not, and colour and marker shape show *color_by* and *marker_by*.

    Parameters
    ----------
    results : mapping of str to FeatureAssociationResult
        Two or more results; the names are the column titles.
    tiers : sequence of str
        The model tiers, one row each, present in every result.
    x_labels : mapping, optional
        The x-axis label of each result (default: from the outcome type).
    row_labels : mapping, optional
        A short label for a tier, put before the y-axis label of its row.
    color_by, marker_by, palette, category_labels, fdr_alpha
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.
    outlier_strategy : {"include", "clip"}
        ``"include"`` (default) shows the full x-range; ``"clip"`` bounds it to
        ``core_percentile`` of \\|effect\\| and pins the rest to the edge.
    core_percentile : float
        Percentile of \\|effect\\| used for the "clip" x-limit.
    panel_letters : bool
        Put a bold letter (A, B, ...) at the top left of each panel, row by row.
    fontsize : float
        The base font size in points.
    figsize : tuple, optional
        Figure size in inches.
    path, dpi, save_pdf, save_tiff
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from eigenradiomics._plotting import apply_science_style

    tiers = list(tiers)
    _check_results(results, tiers)
    _check_outlier_strategy(outlier_strategy)
    names = list(results)
    points = {name: _volcano_points(result, tiers, fdr_alpha) for name, result in results.items()}
    everything = pd.concat(points.values(), ignore_index=True)
    color_map, marker_map, labels = _volcano_encodings(
        everything, color_by, marker_by, palette, category_labels
    )
    x_labels = x_labels or {}
    row_labels = row_labels or {}

    rows, cols = len(tiers), len(names)
    apply_science_style(base_size=fontsize)
    fig, axes = plt.subplots(
        rows, cols, figsize=figsize or (cols * 3.0, rows * 2.8 + 0.8), squeeze=False
    )
    ylim = (0.0, float(everything["_y"].max()) * 1.08 if len(everything) else 1.0)
    for col, name in enumerate(names):
        data = points[name]
        xlim = _symmetric_xlim(data["_x"].to_numpy(), outlier_strategy, core_percentile)
        x_label = x_labels.get(name, _X_LABELS[results[name].outcome_type])
        for row, tier in enumerate(tiers):
            ax = axes[row, col]
            _draw_volcano_panel(
                ax,
                data[data["model"].eq(tier)],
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
                threshold_lines=False,
            )
            ax.set_title(name if row == 0 else "")
            if panel_letters:  # on the first line of a column title, clear of a wide second line
                _letter(ax, row * cols + col, name.count("\n") + 1 if row == 0 else 1)
            if row < rows - 1:
                ax.set_xlabel("")
            if col == 0:
                ax.set_ylabel(f"{row_labels.get(tier, tier)}\n" + r"$-\log_{10}$(p-value)")
            else:
                ax.tick_params(labelleft=False)
    legend = _volcano_legend(
        fig, everything, color_by, marker_by, color_map, marker_map, labels, fdr_alpha, fontsize
    )
    _place_legend(fig, legend)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_significance_upset(
    results: Mapping[str, FeatureAssociationResult],
    tiers: Sequence[str],
    *,
    set_labels: Mapping[str, str] | None = None,
    tier_labels: Mapping[str, str] | None = None,
    fdr_alpha: float = 0.05,
    show_empty: bool = True,
    panel_letters: bool = True,
    fontsize: float = 10,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """UpSet chart of the features that pass the FDR in each combination of results.

    One panel per model tier. Each bar gives the number of features (fitted in every
    result) that pass the FDR in exactly one combination of the results, with the
    count printed above the bar. The dot grid below shows the combination: a filled
    black dot for a result in which the features pass, an open grey dot for one in
    which they do not, and a line that joins the filled dots. All panels keep one
    order of combinations: all results first, then fewer, and last the features that
    pass in none. A combination with no feature in any panel is left out. The label
    of each dot row gives the number of features that pass in that result.

    Parameters
    ----------
    results : mapping of str to FeatureAssociationResult
        Two or more results of the same features, keyed by a name.
    tiers : sequence of str
        The model tiers, one panel each.
    set_labels : mapping, optional
        A short label for each result, used for the dot rows.
    tier_labels : mapping, optional
        A panel title for each tier (default: the tier name).
    fdr_alpha : float
        The FDR threshold.
    show_empty : bool
        Show the bar of the features that pass in no result.
    panel_letters : bool
        Put a bold letter (A, B, ...) at the top left of each panel.
    fontsize : float
        The base font size in points.
    figsize : tuple, optional
        Figure size in inches.
    path, dpi, save_pdf, save_tiff
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.layout_engine import ConstrainedLayoutEngine

    from eigenradiomics._plotting import apply_science_style

    tiers = list(tiers)
    _check_results(results, tiers)
    names = list(results)
    set_labels = {**{name: name for name in names}, **(set_labels or {})}
    tier_labels = tier_labels or {}
    overlaps = {tier: significance_overlap(results, tier, fdr_alpha=fdr_alpha) for tier in tiers}
    combos = [
        combo
        for size in range(len(names), -1, -1)
        for combo in itertools.combinations(names, size)
    ]
    if not show_empty:
        combos = [combo for combo in combos if combo]
    keys = [" + ".join(combo) or "none" for combo in combos]
    counts = (
        pd.DataFrame({tier: overlaps[tier]["pattern"].value_counts() for tier in tiers})
        .reindex(keys)
        .fillna(0)
        .astype(int)
    )
    used = (counts.sum(axis=1) > 0).to_numpy()
    combos = [combo for combo, keep in zip(combos, used, strict=True) if keep]
    counts = counts[used]

    apply_science_style(base_size=fontsize)
    fig = plt.figure(
        figsize=figsize or (len(tiers) * (0.45 * len(combos) + 2.4), 2.6 + 0.4 * len(names)),
        layout=ConstrainedLayoutEngine(hspace=0.0, h_pad=0.02),
    )
    grid = fig.add_gridspec(2, len(tiers), height_ratios=[3.0, 0.45 * len(names) + 0.2])
    x = np.arange(len(combos))
    top = max(int(counts.to_numpy().max()), 1) * 1.15
    rows = len(names)
    for index, tier in enumerate(tiers):
        bars = fig.add_subplot(grid[0, index])
        dots = fig.add_subplot(grid[1, index], sharex=bars)
        values = counts[tier].to_numpy()
        bars.bar(x, values, width=0.62, color=_BAR_COLOR, zorder=2)
        for xi, value in zip(x.tolist(), values, strict=True):
            bars.text(xi, value, f"{value}", ha="center", va="bottom", fontsize=fontsize - 1)
        bars.set_ylim(0, top)
        bars.set_title(tier_labels.get(tier, tier))
        if panel_letters:
            _letter(bars, index)
        bars.set_ylabel("Number of features" if index == 0 else "")
        bars.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        bars.grid(axis="x", visible=False)
        for side in ("top", "right"):
            bars.spines[side].set_visible(False)

        size = 3.2 * fontsize
        for row, name in enumerate(names):
            y = rows - 1 - row  # the first result on top
            member = np.array([name in combo for combo in combos])
            dots.scatter(x[member], np.full(member.sum(), y), s=size, color="black", zorder=3)
            dots.scatter(
                x[~member],
                np.full((~member).sum(), y),
                s=size,
                facecolors="white",  # the joining line passes behind it
                edgecolors=_NONSIG_EDGE,
                linewidths=0.8,
                zorder=3,
            )
        for xi, combo in zip(x.tolist(), combos, strict=True):
            ys = [rows - 1 - names.index(name) for name in combo]
            if len(ys) > 1:
                dots.plot([xi, xi], [min(ys), max(ys)], color="black", linewidth=1.6, zorder=2)
        passing = overlaps[tier]
        dots.set_yticks(range(rows))
        dots.set_yticklabels(
            [
                f"{set_labels[name]} ({int(passing[f'{name} significant'].sum())})"
                for name in reversed(names)
            ]
        )
        dots.set_ylim(-0.6, rows - 0.4)
        dots.set_xlim(-0.6, len(combos) - 0.4)
        dots.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        dots.tick_params(axis="y", which="both", left=False, right=False)
        dots.grid(False)
        for spine in dots.spines.values():
            spine.set_visible(False)
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


def plot_effect_agreement(
    results: Mapping[str, FeatureAssociationResult],
    tiers: Sequence[str],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    axis_labels: Mapping[str, str] | None = None,
    units: Mapping[str, str] | None = None,
    tier_labels: Mapping[str, str] | None = None,
    color_by: str | None = "family_group",
    marker_by: str | None = "family_group",
    palette: Mapping[str, Any] | None = None,
    category_labels: Mapping[str, str] | None = None,
    fdr_alpha: float = 0.05,
    panel_letters: bool = True,
    legend_columns: int | None = None,
    fontsize: float = 10,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """The effects of one result against those of another, per pair and model tier.

    One column per pair of results, one row per tier. Each point is a feature fitted
    in both results. Filled markers pass the FDR in both results; open grey markers
    pass in one or in none. Colour and marker shape show *color_by* and *marker_by*,
    as in :func:`~eigenradiomics.feature_models.plot_volcano`. Each panel prints the
    Pearson correlation r of the effects. When *units* gives the two results the same
    unit, a dashed line shows equal effects; otherwise a solid line shows the
    least-squares fit of the y effects on the x effects. Thin lines mark 0 on both
    axes. A result has the same axis limits in every panel. Ratios (binary and
    survival outcomes) are plotted on the log2 scale.

    Parameters
    ----------
    results : mapping of str to FeatureAssociationResult
        Two or more results of the same features, keyed by a name.
    tiers : sequence of str
        The model tiers, one row each.
    pairs : sequence of (str, str), optional
        The (x, y) results of each column (default: every pair, in the order of
        *results*).
    axis_labels : mapping, optional
        The axis label of each result (default: the name).
    units : mapping, optional
        The unit of the effect of each result. Equal units give the line of equal
        effect.
    tier_labels : mapping, optional
        A panel title for each tier (default: the tier name).
    color_by, marker_by, palette, category_labels
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.
    fdr_alpha : float
        The FDR threshold.
    panel_letters : bool
        Put a bold letter (A, B, ...) at the top left of each panel, row by row.
    legend_columns : int, optional
        The most legend columns. The entries come in groups: the colour
        categories, the marker categories, the significance pair and the lines.
        A group is never split: with fewer columns than entries, each group gets
        its own column, and whole groups stack when there are fewer columns than
        groups, or when the legend is wider than the figure. The default puts
        all entries in one row when they fit the figure, else one group in each
        column.
    fontsize : float
        The base font size in points.
    figsize : tuple, optional
        Figure size in inches.
    path, dpi, save_pdf, save_tiff
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    from eigenradiomics._plotting import apply_science_style

    tiers = list(tiers)
    _check_results(results, tiers)
    names = list(results)
    pairs = (
        [(a, b) for a, b in pairs] if pairs is not None else list(itertools.combinations(names, 2))
    )
    unknown = sorted({name for pair in pairs for name in pair} - set(names))
    if unknown:
        raise KeyError(f"pairs name unknown result(s): {', '.join(unknown)}.")
    axis_labels = {**{name: name for name in names}, **(axis_labels or {})}
    units = units or {}
    tier_labels = tier_labels or {}
    # Each pair on its own: a panel shows the features fitted in its two results, even
    # when other results have other features (for example another plaque component).
    overlaps = {
        (tier, a, b): significance_overlap(
            {a: results[a], b: results[b]}, tier, fdr_alpha=fdr_alpha
        )
        for tier in tiers
        for a, b in pairs
    }

    def effects(table: pd.DataFrame, name: str) -> pd.Series:
        return _on_plot_scale(results[name], table[f"{name} effect"])

    limits = {
        name: _symmetric_xlim(
            np.concatenate(
                [
                    effects(table, name).to_numpy()
                    for key, table in overlaps.items()
                    if name in key[1:]
                ]
            ),
            "include",
            100.0,
        )
        for name in {name for pair in pairs for name in pair}
    }
    panels = {}
    for tier in tiers:
        for a, b in pairs:
            table = overlaps[tier, a, b]
            frame = pd.DataFrame(
                {
                    "_x": effects(table, a),
                    "_y": effects(table, b),
                    "_sig": table[f"{a} significant"] & table[f"{b} significant"],
                }
            )
            for column in {color_by, marker_by} - {None}:
                if column in table.columns:
                    frame[column] = table[column]
            panels[tier, a, b] = frame
    everything = pd.concat(panels.values(), ignore_index=True)
    color_map, marker_map, labels = _volcano_encodings(
        everything, color_by, marker_by, palette, category_labels
    )

    rows, cols = len(tiers), len(pairs)
    apply_science_style(base_size=fontsize)
    fig, axes = plt.subplots(
        rows, cols, figsize=figsize or (cols * 3.0, rows * 3.0 + 0.9), squeeze=False
    )
    lines = {}
    for row, tier in enumerate(tiers):
        for col, (a, b) in enumerate(pairs):
            ax = axes[row, col]
            frame = panels[tier, a, b]
            _draw_volcano_panel(
                ax,
                frame,
                tier_labels.get(tier, tier),
                color_by,
                marker_by,
                color_map,
                marker_map,
                fdr_alpha,
                limits[a],
                limits[b],
                axis_labels[a] if row == rows - 1 else "",
                fontsize,
                threshold_lines=False,
            )
            ax.axhline(0, color="black", linestyle="-", linewidth=0.6, alpha=0.6, zorder=1)
            known = frame[["_x", "_y"]].dropna()
            if units.get(a) is not None and units.get(a) == units.get(b):
                low = max(limits[a][0], limits[b][0])
                high = min(limits[a][1], limits[b][1])
                ax.plot(
                    [low, high],
                    [low, high],
                    color="black",
                    linestyle="--",
                    linewidth=1.0,
                    zorder=4,
                )
                lines["equal"] = Line2D(
                    [0], [0], color="black", linestyle="--", label="Equal effect (dashed)"
                )
            elif len(known) > 1:
                slope, intercept = np.polyfit(known["_x"], known["_y"], 1)
                ends = np.array(limits[a])
                ax.plot(ends, intercept + slope * ends, color="black", linewidth=1.0, zorder=4)
                lines["fit"] = Line2D([0], [0], color="black", label="Least-squares line (solid)")
            if len(known) > 1:
                r = known["_x"].corr(known["_y"])
                ax.text(
                    0.04,
                    0.96,
                    f"r = {r:.3f}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=fontsize - 1,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                    zorder=5,
                )
            ax.set_xlim(limits[a])
            ax.set_ylim(limits[b])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
            ax.set_ylabel(axis_labels[b])
            if panel_letters:
                _letter(ax, row * cols + col)
    legend = _volcano_legend(
        fig,
        everything,
        color_by,
        marker_by,
        color_map,
        marker_map,
        labels,
        fdr_alpha,
        fontsize,
        significance_labels=(f"FDR < {fdr_alpha:g} in both (filled)", "Otherwise (open)"),
        extra=[lines[key] for key in ("equal", "fit") if key in lines],
        columns=legend_columns,
    )
    _place_legend(fig, legend)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig
