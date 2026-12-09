"""Compare the feature results of several exposures side by side.

Each function takes a mapping from a name (for example "Treated vs untreated") to a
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
* :func:`plot_agreement_overview`: for one tier, the UpSet chart above the effect
  agreement of each pair, with one legend.

The results share patients when they come from one cohort, so an overlap shows
consistency, not an independent replication.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eigenradiomics._colors import outline_color
from eigenradiomics._plotting import minus
from eigenradiomics._utils import _save_figure
from eigenradiomics.feature_models import (
    _FEW,
    _GRID_GAP,
    _LEGEND_PAD,
    _NONSIG_COLOR,
    _NONSIG_EDGE,
    _SIG_HIGHLIGHT,
    _X_LABELS,
    FeatureAssociationResult,
    _block_legend,
    _check_outlier_strategy,
    _draw_volcano_panel,
    _group_colouring,
    _hold_legend_under,
    _move_legend,
    _name_few,
    _place_legend,
    _single_term,
    _square_grid,
    _symmetric_xlim,
    _text_wrapper,
    _volcano_encodings,
    _volcano_legend,
    _volcano_points,
    _volcano_ylim,
    _wrap_wide_text,
)

#: Catalog columns copied from the first result into the overlap table.
_CATALOG_COLUMNS = ("family_group", "family", "feature_name")
#: Bar colour of the UpSet chart without categories (8.4:1 against white).
_BAR_COLOR = "#4D4D4D"
#: Filled dots and joining lines of the UpSet chart (12.6:1 against white).
_DOT_COLOR = "#333333"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _check_results(results: Mapping[str, FeatureAssociationResult], tiers: Sequence[str]) -> None:
    if len(results) < 2:
        raise ValueError(f"results needs at least two entries, got {len(results)}.")
    for name, result in results.items():
        _single_term(result)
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


def _line_handle(kind: str) -> Any:
    """The legend entry of the line of equal effect ("equal") or of the fitted line ("fit")."""
    from matplotlib.lines import Line2D

    if kind == "equal":
        return Line2D([0], [0], color="black", linestyle="--", label="Equal effect (dashed)")
    return Line2D([0], [0], color="black", label="Least-squares line (solid)")


def _labelled_ticks(axis: Any) -> list[Any]:
    """The major ticks of an axis inside its view, with a visible label."""
    low, high = sorted(axis.get_view_interval())
    margin = 1e-9 * (high - low)
    return [
        tick
        for tick in axis.get_major_ticks()
        if low - margin <= tick.get_loc() <= high + margin
        and tick.label1.get_visible()
        and tick.label1.get_text()
    ]


def _clear_tick_labels(fig: Any, axes: Sequence[Any], gap_mm: float = 1.0) -> None:
    """Thin the tick labels of the axes until no two neighbours are closer than *gap_mm*.

    A coarser 1-2-5 step often leaves only the tick at 0 inside symmetric limits
    (a step of 0.5 inside +-0.49), so the tick marks stay. Each round removes
    every second label, counted from 0: 0 keeps its label, and the labels stay
    symmetric.
    """
    from matplotlib.ticker import FixedFormatter, FixedLocator

    renderer = fig.canvas.get_renderer()
    gap = gap_mm * fig.dpi / 25.4
    for _ in range(6):
        fig.canvas.draw()
        changed = False
        for ax in axes:
            for axis, start, end in ((ax.xaxis, "x0", "x1"), (ax.yaxis, "y0", "y1")):
                ticks = _labelled_ticks(axis)
                boxes = sorted(
                    (tick.label1.get_window_extent(renderer) for tick in ticks),
                    key=lambda box: getattr(box, start),
                )
                if all(
                    getattr(b, start) - getattr(a, end) >= gap
                    for a, b in zip(boxes, boxes[1:], strict=False)
                ):
                    continue
                changed = True
                zero = int(np.argmin([abs(tick.get_loc()) for tick in ticks]))
                hidden = {tick for i, tick in enumerate(ticks) if (i - zero) % 2}
                every = axis.get_major_ticks()
                axis.set_major_locator(FixedLocator([tick.get_loc() for tick in every]))
                axis.set_major_formatter(
                    FixedFormatter(
                        ["" if tick in hidden else tick.label1.get_text() for tick in every]
                    )
                )
        if not changed:
            return


def _check_pairs(
    pairs: Sequence[tuple[str, str]] | None, names: list[str]
) -> list[tuple[str, str]]:
    """The pairs of results (default: every pair, in the order of the names)."""
    chosen = (
        [(a, b) for a, b in pairs] if pairs is not None else list(itertools.combinations(names, 2))
    )
    unknown = sorted({name for pair in chosen for name in pair} - set(names))
    if unknown:
        raise KeyError(f"pairs name unknown result(s): {', '.join(unknown)}.")
    return chosen


def _upset_counts(
    overlaps: Mapping[str, pd.DataFrame],
    names: list[str],
    show_empty: bool,
    color_by: str | None,
) -> tuple[list[tuple[str, ...]], dict[str, pd.DataFrame]]:
    """The combinations with features, and for each tier the counts by combination and category.

    The combinations keep one order: all results first, then fewer, and last none.
    A combination with no feature in any tier is left out. The columns of a count
    table are the *color_by* categories ("" for a feature without one).
    """
    combos = [
        combo
        for size in range(len(names), -1, -1)
        for combo in itertools.combinations(names, size)
        if combo or show_empty
    ]
    keys = [" + ".join(combo) or "none" for combo in combos]
    tables = {}
    for tier, overlap in overlaps.items():
        if color_by and color_by in overlap.columns:
            category = overlap[color_by].where(overlap[color_by].notna(), "").astype(str)
        else:
            category = pd.Series("", index=overlap.index)
        tables[tier] = pd.crosstab(overlap["pattern"], category).reindex(keys, fill_value=0)
    used = np.any([table.sum(axis=1).to_numpy() > 0 for table in tables.values()], axis=0)
    combos = [combo for combo, keep in zip(combos, used, strict=True) if keep]
    return combos, {tier: table[used] for tier, table in tables.items()}


def _draw_upset(
    bars: Any,
    dots: Any,
    combos: list[tuple[str, ...]],
    table: pd.DataFrame,
    color_map: Mapping[str, Any],
    names: list[str],
    labels: Mapping[str, str],
    passing: Mapping[str, int],
    fontsize: float,
    top: float,
) -> None:
    """One UpSet chart: the bars over the dot grid.

    A bar stacks its *color_by* categories in the legend order, with the point
    colours and their own-colour outlines (one colour without categories). The bar
    of the features that pass in no result is open, as the open markers.
    """
    order = [*color_map, *(column for column in table.columns if column not in color_map)]
    x = np.arange(len(combos))
    for xi, combo in zip(x.tolist(), combos, strict=True):
        row = table.iloc[xi]
        total = int(row.sum())
        if not combo:
            bars.bar(
                xi,
                total,
                width=0.62,
                facecolor="white",
                edgecolor=_NONSIG_EDGE,
                linewidth=0.8,
                zorder=2,
            )
        elif not color_map:
            bars.bar(xi, total, width=0.62, color=_BAR_COLOR, zorder=2)
        else:
            bottom = 0
            for category in order:
                value = int(row.get(category, 0))
                if value:
                    face = color_map.get(category, _NONSIG_COLOR)
                    bars.bar(
                        xi,
                        value,
                        bottom=bottom,
                        width=0.62,
                        facecolor=face,
                        edgecolor=outline_color(face),
                        linewidth=0.6,
                        zorder=2,
                    )
                    bottom += value
        bars.text(xi, total, f"{total}", ha="center", va="bottom", fontsize=fontsize - 1)
    bars.set_ylim(0, top)
    bars.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    bars.grid(axis="x", visible=False)
    for side in ("top", "right"):
        bars.spines[side].set_visible(False)
    rows = len(names)
    size = 3.2 * fontsize
    for row_number, name in enumerate(names):
        y = rows - 1 - row_number  # the first result on top
        member = np.array([name in combo for combo in combos], dtype=bool)
        dots.scatter(x[member], np.full(member.sum(), y), s=size, color=_DOT_COLOR, zorder=3)
        dots.scatter(
            x[~member],
            np.full((~member).sum(), y),
            s=size,
            facecolors="white",
            edgecolors=_NONSIG_EDGE,
            linewidths=0.8,
            zorder=3,
        )
    for xi, combo in zip(x.tolist(), combos, strict=True):
        ys = [rows - 1 - names.index(name) for name in combo]
        if len(ys) > 1:
            dots.plot([xi, xi], [min(ys), max(ys)], color=_DOT_COLOR, linewidth=1.6, zorder=2)
    dots.set_yticks(range(rows))
    dots.set_yticklabels([f"{labels[name]} ({passing[name]})" for name in reversed(names)])
    dots.set_ylim(-0.6, rows - 0.4)
    dots.set_xlim(-0.6, len(combos) - 0.4)
    dots.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    dots.tick_params(axis="y", which="both", left=False, right=False)
    dots.grid(False)
    for spine in dots.spines.values():
        spine.set_visible(False)


def _agreement_frames(
    results: Mapping[str, FeatureAssociationResult],
    tier: str,
    pairs: list[tuple[str, str]],
    color_by: str | None,
    marker_by: str | None,
    fdr_alpha: float,
    filled: str = "both",
) -> dict[tuple[str, str], pd.DataFrame]:
    """The points of each pair: the plotted effects, the filled flags and the categories.

    A point is filled when it passes the FDR in both results (*filled* "both"), in
    one of them at least ("either"), or in the result of the x or the y axis.

    Each pair on its own: a panel shows the features fitted in its two results,
    even when other results have other features (for example another lesion
    component). Ratios are on the log2 scale.
    """
    frames = {}
    for a, b in pairs:
        table = significance_overlap({a: results[a], b: results[b]}, tier, fdr_alpha=fdr_alpha)
        x_sig, y_sig = table[f"{a} significant"], table[f"{b} significant"]
        flags = {"both": x_sig & y_sig, "either": x_sig | y_sig, "x": x_sig, "y": y_sig}
        frame = pd.DataFrame(
            {
                "_x": _on_plot_scale(results[a], table[f"{a} effect"]),
                "_y": _on_plot_scale(results[b], table[f"{b} effect"]),
                "_sig": flags[filled],
            }
        )
        for column in {color_by, marker_by} - {None}:
            if column in table.columns:
                frame[column] = table[column]
        frames[a, b] = frame
    return frames


def _intervals(result: FeatureAssociationResult, tier: str) -> pd.DataFrame:
    """The 95% CI of each feature in *tier*, on the plot scale (log2 for ratios)."""
    table = result.table
    rows = table[(table["model"] == tier) & (table["status"] == "ok")]
    rows = rows.drop_duplicates("feature").set_index("feature")
    if not {"ci_low", "ci_high"} <= set(rows.columns):  # a table without CIs: no crosses
        return pd.DataFrame({"low": np.nan, "high": np.nan}, index=rows.index)
    return pd.DataFrame(
        {
            "low": _on_plot_scale(result, rows["ci_low"]),
            "high": _on_plot_scale(result, rows["ci_high"]),
        }
    )


def _draw_crosses(
    ax: Any, frame: pd.DataFrame, color_by: str | None, color_map: Mapping[str, Any]
) -> None:
    """The 95% CI of each point on both axes, in its colour (grey when not significant)."""
    for _, row in frame.iterrows():
        if not np.isfinite(row["_x"]) or not np.isfinite(row["_y"]):
            continue
        colour = _NONSIG_EDGE
        if row["_sig"]:
            group = row[color_by] if color_by and color_by in frame else None
            colour = outline_color(color_map.get(str(group), _SIG_HIGHLIGHT))
        for xs, ys in (
            ([row.get("_xlo", np.nan), row.get("_xhi", np.nan)], [row["_y"]] * 2),
            ([row["_x"]] * 2, [row.get("_ylo", np.nan), row.get("_yhi", np.nan)]),
        ):
            if np.all(np.isfinite(xs + ys)):
                ax.plot(xs, ys, color=colour, linewidth=0.7, zorder=2)


def _agreement_limits(
    frames: Mapping[Any, pd.DataFrame],
) -> dict[str, tuple[float, float]]:
    """One axis range for each result, over every panel that shows it (the last two key parts)."""
    values: dict[str, list[Any]] = {}
    for key, frame in frames.items():
        a, b = key[-2:]
        values.setdefault(a, []).append(frame["_x"].to_numpy())
        values.setdefault(b, []).append(frame["_y"].to_numpy())
    return {
        name: _symmetric_xlim(np.concatenate(parts), "include", 100.0)
        for name, parts in values.items()
    }


def _draw_agreement(
    ax: Any,
    frame: pd.DataFrame,
    pair: tuple[str, str],
    limits: Mapping[str, tuple[float, float]],
    units: Mapping[str, str],
    title: str,
    x_label: str,
    y_label: str,
    encoding: tuple[str | None, str | None, Mapping[str, Any], Mapping[str, str]],
    fdr_alpha: float,
    fontsize: float,
) -> str | None:
    """One effect agreement panel; return the kind of its line ("equal", "fit" or None)."""
    from matplotlib.ticker import MaxNLocator

    a, b = pair
    color_by, marker_by, color_map, marker_map = encoding
    _draw_volcano_panel(
        ax,
        frame,
        title,
        color_by,
        marker_by,
        color_map,
        marker_map,
        fdr_alpha,
        limits[a],
        limits[b],
        x_label,
        fontsize,
        threshold_lines=False,
    )
    ax.axhline(0, color="black", linestyle="-", linewidth=0.6, alpha=0.6, zorder=1)
    known = frame[["_x", "_y"]].dropna()
    kind = None
    if units.get(a) is not None and units.get(a) == units.get(b):
        low, high = max(limits[a][0], limits[b][0]), min(limits[a][1], limits[b][1])
        ax.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1.0, zorder=4)
        kind = "equal"
    elif len(known) > 1:
        slope, intercept = np.polyfit(known["_x"], known["_y"], 1)
        ends = np.array(limits[a])
        ax.plot(ends, intercept + slope * ends, color="black", linewidth=1.0, zorder=4)
        kind = "fit"
    if len(known) > 1:
        ax.text(
            0.04,
            0.96,
            minus(f"r = {known['_x'].corr(known['_y']):.3f}"),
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
    ax.set_ylabel(y_label)
    return kind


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
    fontsize: float = 8,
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
        A short label for a tier, put before the y-axis label of its row. An
        empty label (for example with one tier) gives only the y-axis label.
    color_by, marker_by, palette, category_labels, fdr_alpha
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.
    outlier_strategy : {"include", "clip"}
        ``"include"`` (default) shows the full x-range; ``"clip"`` bounds it to
        ``core_percentile`` of \\|effect\\| and pins the rest to the edge.
    core_percentile : float
        Percentile of \\|effect\\| used for the "clip" x-limit.
    panel_letters : bool
        Put a bold letter (A, B, ...) at the top left of each panel, row by row.
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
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
    ylim = _volcano_ylim(everything["_y"])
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
            ax._eigen_from_zero = True  # the corner rule: the margin under 0 does not count
            ax.set_title(name if row == 0 else "")
            if panel_letters:  # on the first line of a column title, clear of a wide second line
                _letter(ax, row * cols + col, name.count("\n") + 1 if row == 0 else 1)
            if row < rows - 1:
                ax.set_xlabel("")
            if col == 0:
                label = row_labels.get(tier, tier)
                ax.set_ylabel((f"{label}\n" if label else "") + r"$-\log_{10}$ p")
            else:
                ax.tick_params(labelleft=False)
    legend = _volcano_legend(
        fig, everything, color_by, marker_by, color_map, marker_map, labels, fdr_alpha, fontsize
    )
    _place_legend(fig, legend, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_significance_upset(
    results: Mapping[str, FeatureAssociationResult],
    tiers: Sequence[str],
    *,
    set_labels: Mapping[str, str] | None = None,
    tier_labels: Mapping[str, str] | None = None,
    color_by: str | None = "family_group",
    palette: Mapping[str, Any] | None = None,
    category_labels: Mapping[str, str] | None = None,
    fdr_alpha: float = 0.05,
    show_empty: bool = True,
    panel_letters: bool = True,
    fontsize: float = 8,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """UpSet chart of the features that pass the FDR in each combination of results.

    One panel per model tier. Each bar gives the number of features (fitted in every
    result) that pass the FDR in exactly one combination of the results, with the
    count printed above the bar. A bar stacks its *color_by* categories in the
    legend order, with the point colours of the other figures and their own-colour
    outlines; without *color_by*, all bars have one colour. The bar of the features
    that pass in no result is open (white with a grey outline), as the open markers
    of the other figures: filled passes, open does not. The dot grid below shows the
    combination: a filled dark dot for a result in which the features pass, an open
    grey dot for one in which they do not, and a line that joins the filled dots.
    All panels keep one order of combinations: all results first, then fewer, and
    last the features that pass in none. A combination with no feature in any panel
    is left out. The label of each dot row gives the number of features that pass
    in that result.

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
    color_by, palette, category_labels
        As in :func:`~eigenradiomics.feature_models.plot_volcano`: the column
        that splits the bars, and its colours.
    fdr_alpha : float
        The FDR threshold.
    show_empty : bool
        Show the bar of the features that pass in no result.
    panel_letters : bool
        Put a bold letter (A, B, ...) at the top left of each panel.
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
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
    from matplotlib.patches import Patch

    from eigenradiomics._plotting import apply_science_style

    tiers = list(tiers)
    _check_results(results, tiers)
    names = list(results)
    set_labels = {**{name: name for name in names}, **(set_labels or {})}
    tier_labels = tier_labels or {}
    overlaps = {tier: significance_overlap(results, tier, fdr_alpha=fdr_alpha) for tier in tiers}
    combos, tables = _upset_counts(overlaps, names, show_empty, color_by)
    color_map = _upset_colors(overlaps.values(), color_by, palette, category_labels)

    apply_science_style(base_size=fontsize)
    fig = plt.figure(
        figsize=figsize or (len(tiers) * (0.45 * len(combos) + 2.4), 2.6 + 0.4 * len(names)),
        layout=ConstrainedLayoutEngine(hspace=0.0, h_pad=0.02),
    )
    grid = fig.add_gridspec(2, len(tiers), height_ratios=[3.0, 0.45 * len(names) + 0.2])
    top = max(max(int(table.sum(axis=1).max()) for table in tables.values()), 1) * 1.15
    for index, tier in enumerate(tiers):
        bars = fig.add_subplot(grid[0, index])
        dots = fig.add_subplot(grid[1, index], sharex=bars)
        passing = {name: int(overlaps[tier][f"{name} significant"].sum()) for name in names}
        _draw_upset(
            bars, dots, combos, tables[tier], color_map, names, set_labels, passing, fontsize, top
        )
        bars.set_title(tier_labels.get(tier, tier))
        if panel_letters:
            _letter(bars, index)
        bars.set_ylabel("Number of features" if index == 0 else "")
    _wrap_wide_text(fig)  # a y-axis title longer than its panel, a long title
    balanced = _text_wrapper(fig, fig.canvas.get_renderer())  # type: ignore[attr-defined]
    for ax in fig.axes:  # the y title of the bars ends 1.5 mm before the set labels below
        label = ax.yaxis.label
        if ax.get_visible() and ax.axison and label.get_text().strip():
            room = ax.get_window_extent().height * 25.4 / fig.dpi - 3.0
            label.set_text(
                "\n".join(
                    part
                    for line in label.get_text().split("\n")
                    for part in balanced(line, room, label)
                )
            )
    if color_map:
        handles = [
            Patch(facecolor=colour, edgecolor=outline_color(colour), label=str(category))
            for category, colour in color_map.items()
        ]
        # One row when it fits the figure width, else as many columns as fit.
        legend = _block_legend(
            fig, [[handle] for handle in handles], fontsize, loc="outside lower center"
        )
        _hold_legend_under(fig, legend, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


def _upset_colors(
    overlaps: Any,
    color_by: str | None,
    palette: Mapping[str, Any] | None,
    category_labels: Mapping[str, str] | None,
) -> dict[str, Any]:
    """The colour of each *color_by* category of the features that pass in some result."""
    frames = [
        pd.DataFrame({"_sig": overlap["pattern"] != "none", color_by: overlap[color_by]})
        for overlap in overlaps
        if color_by and color_by in overlap.columns
    ]
    if not frames:
        return {}
    shown = pd.concat(frames, ignore_index=True)
    return _volcano_encodings(shown, color_by, None, palette, category_labels)[0]


def plot_effect_agreement(
    results: Mapping[str, FeatureAssociationResult],
    tiers: Sequence[str],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    set_labels: Mapping[str, str] | None = None,
    axis_labels: Mapping[str, str] | None = None,
    units: Mapping[str, str] | None = None,
    tier_labels: Mapping[str, str] | None = None,
    color_by: str | pd.Series | Mapping[Any, Any] | None = "family_group",
    marker_by: str | None = "family_group",
    palette: Mapping[str, Any] | None = None,
    category_labels: Mapping[str, str] | None = None,
    fdr_alpha: float = 0.05,
    filled: str = "both",
    label_points: bool | None = None,
    panel_letters: bool = True,
    legend_columns: int | None = None,
    fontsize: float = 8,
    page: Any = "full",
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """The effects of one result against those of another, per pair and model tier.

    One column per pair of results, one row per tier. Each point is a feature fitted
    in both results. By default, filled markers pass the FDR in both results, and
    open grey markers pass in one or in none (see *filled*). Colour and marker shape
    show *color_by* and *marker_by*,
    as in :func:`~eigenradiomics.feature_models.plot_volcano`. Each panel prints the
    Pearson correlation r of the effects. When *units* gives the two results the same
    unit, a dashed line shows equal effects; otherwise a solid line shows the
    least-squares fit of the y effects on the x effects. Thin lines mark 0 on both
    axes. A result has the same axis limits in every panel. Ratios (binary and
    survival outcomes) are plotted on the log2 scale.

    The layout is in millimetres, as in :func:`plot_agreement_overview`: square
    panels of one size fill the page width and shrink to fit under the height
    limit of the page, to 30 mm at the least (then the figure warns). The titles
    and the axis labels wrap to the panels, and the legend stands a fixed gap
    under them.

    Parameters
    ----------
    results : mapping of str to FeatureAssociationResult
        Two or more results of the same features, keyed by a name.
    tiers : sequence of str
        The model tiers, one row each.
    pairs : sequence of (str, str), optional
        The (x, y) results of each column (default: every pair, in the order of
        *results*).
    set_labels : mapping, optional
        A short label for each result (default: the name). With one tier, each
        panel has the title "<short x> vs <short y>"; with several tiers, the
        panels keep the tier titles.
    axis_labels : mapping, optional
        The axis label of each result (default: the name).
    units : mapping, optional
        The unit of the effect of each result. Equal units give the line of equal
        effect.
    tier_labels : mapping, optional
        A panel title for each tier (default: the tier name), with several tiers.
    color_by, marker_by, palette, category_labels
        As in :func:`~eigenradiomics.feature_models.plot_volcano`; *color_by* may
        also be a Series or mapping of feature to group (for example modules,
        in the module colours).
    fdr_alpha : float
        The FDR threshold.
    filled : {"both", "either", "x", "y"}, default="both"
        The results that decide a filled marker: FDR < *fdr_alpha* in both, in
        one at least, or in the result of the x or the y axis, for example
        when the smaller of two subgroups has no feature at that FDR. The
        legend says the rule, with the *set_labels* of the pair when the figure
        has one pair ("FDR < 0.05 in Men or Women").
    label_points : bool, optional
        Name each point and draw its 95% CI on both axes as a cross. By default
        a panel with 15 or fewer points does (for example module scores); True
        or False forces it. When each point has its name and a group of its own
        in *color_by* (one module per score), the legend lists no group.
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
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
    page : str, float or (float, float)
        A page preset of the clustered heatmap ("full": 180 mm wide, at most
        170 mm high; "one-and-half", "a4-text", "a5-landscape"), a width in mm,
        or a fixed (width, height) in mm.
    figsize : tuple, optional
        A fixed figure size in inches, instead of *page*.
    path, dpi, save_pdf, save_tiff
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from eigenradiomics._heatmap_layout import page_size, text_width
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics.plotting import _wrap_balanced

    if filled not in ("both", "either", "x", "y"):
        raise ValueError(f"filled must be 'both', 'either', 'x' or 'y', got {filled!r}.")
    tiers = list(tiers)
    _check_results(results, tiers)
    names = list(results)
    pairs = _check_pairs(pairs, names)
    set_labels = {**{name: name for name in names}, **(set_labels or {})}
    axis_labels = {**{name: name for name in names}, **(axis_labels or {})}
    x_name, y_name = (set_labels[name] for name in pairs[0])
    one_pair = len(pairs) == 1  # then the rule can name the two results
    rule = {
        "both": "in both",
        "either": f"in {x_name} or {y_name}" if one_pair else "in at least one result",
        "x": f"in {x_name}" if one_pair else "on the x axis",
        "y": f"in {y_name}" if one_pair else "on the y axis",
    }[filled]
    units = units or {}
    tier_labels = tier_labels or {}
    group_map = None if color_by is None or isinstance(color_by, str) else color_by
    column = color_by if isinstance(color_by, str) else None  # the colour column
    panels = {
        (tier, a, b): frame
        for tier in tiers
        for (a, b), frame in _agreement_frames(
            results, tier, pairs, column, marker_by, fdr_alpha, filled
        ).items()
    }
    if group_map is not None:  # colour by a mapping of feature to group
        chosen = palette
        for key, frame in panels.items():
            panels[key], column, chosen = _group_colouring(frame, frame.index, group_map, palette)
        palette = chosen
    crosses = {  # few points: the 95% CI on both axes
        (tier, a, b): label_points if label_points is not None else len(frame) <= _FEW
        for (tier, a, b), frame in panels.items()
    }
    # Each point has its name and a group of its own (for example module scores):
    # the names key the groups, so the legend lists none, not only the filled ones.
    own_groups = group_map is not None and all(
        crosses[key] and not frame[column].dropna().duplicated().any()
        for key, frame in panels.items()
    )
    for (tier, a, b), frame in panels.items():
        if crosses[tier, a, b]:
            for axis, name in (("x", a), ("y", b)):
                bounds = _intervals(results[name], tier).reindex(frame.index)
                frame[f"_{axis}lo"], frame[f"_{axis}hi"] = bounds["low"], bounds["high"]
    limits = _agreement_limits(
        {
            key: pd.DataFrame(
                {
                    "_x": pd.concat([frame[c] for c in ("_x", "_xlo", "_xhi") if c in frame]),
                    "_y": pd.concat([frame[c] for c in ("_y", "_ylo", "_yhi") if c in frame]),
                }
            )
            for key, frame in panels.items()
        }
    )
    everything = pd.concat(panels.values(), ignore_index=True)
    color_map, marker_map, labels = _volcano_encodings(
        everything, column, marker_by, palette, category_labels
    )

    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = page_size(page)
    rows, cols = len(tiers), len(pairs)
    apply_science_style(base_size=fontsize)
    fig: Any = plt.figure(figsize=(width / 25.4, 300 / 25.4))  # room to measure at any side
    axes: list[Any] = []
    texts: list[tuple[str, str, str]] = []  # the title and the axis labels of each panel
    kinds = set()
    for row, tier in enumerate(tiers):
        for col, (a, b) in enumerate(pairs):
            ax = fig.add_axes((0.1 + 0.3 * col, 0.5, 0.2, 0.2))
            title = (
                f"{set_labels[a]} vs {set_labels[b]}" if rows == 1 else tier_labels.get(tier, tier)
            )
            texts.append((title, axis_labels[a] if row == rows - 1 else "", axis_labels[b]))
            kinds.add(
                _draw_agreement(
                    ax,
                    panels[tier, a, b],
                    (a, b),
                    limits,
                    units,
                    *texts[-1],
                    (column, marker_by, color_map, marker_map),
                    fdr_alpha,
                    fontsize,
                )
            )
            if crosses[tier, a, b]:
                _draw_crosses(ax, panels[tier, a, b], column, color_map)
            axes.append(ax)
    legend = _volcano_legend(
        fig,
        everything,
        None if own_groups else column,
        marker_by,
        color_map,
        marker_map,
        labels,
        fdr_alpha,
        fontsize,
        significance_labels=(f"FDR < {fdr_alpha:g} {rule} (filled)", "Otherwise (open)"),
        extra=[_line_handle(kind) for kind in ("equal", "fit") if kind in kinds],
        columns=legend_columns,
        loc="upper center",
        anchor=(0.5, 0.5),
    )
    # A centred title stays clear of the panel letter at its left, on both sides.
    letter_room = text_width(["M"], fontsize, bold=True) + 1.5 if panel_letters else 0.0
    label_size = axes[0].xaxis.label.get_fontsize()

    def set_texts(side: float) -> None:
        """The titles, panel letters and axis labels for a panel side of *side* mm."""
        room = side - 2 * letter_room if panel_letters else side + _GRID_GAP
        for index, (ax, (title, x_label, y_label)) in enumerate(zip(axes, texts, strict=True)):
            lines = _wrap_balanced(title, room, fontsize, bold=True)
            ax.set_title("\n".join(lines))
            if panel_letters:  # on the first line of the title
                _letter(ax, index, len(lines))
            ax.set_xlabel("\n".join(_wrap_balanced(x_label, side, label_size)) if x_label else "")
            ax.set_ylabel("\n".join(_wrap_balanced(y_label, side, label_size)))

    legend_shift = _square_grid(
        fig,
        axes,
        cols,
        (width, limit, fixed),
        legend,
        set_texts,
        "a larger page, fewer pairs or tiers, or a smaller fontsize",
    )
    _clear_tick_labels(fig, axes)
    for ax, frame in zip(axes, panels.values(), strict=True):  # few points: each gets its name
        _name_few(ax, frame["_x"], frame["_y"], frame.index, label_points, fontsize)
    _move_legend(fig, legend, legend_shift, dpi)
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


def plot_agreement_overview(
    results: Mapping[str, FeatureAssociationResult],
    tier: str,
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    set_labels: Mapping[str, str] | None = None,
    axis_labels: Mapping[str, str] | None = None,
    units: Mapping[str, str] | None = None,
    color_by: str | None = "family_group",
    marker_by: str | None = "family_group",
    palette: Mapping[str, Any] | None = None,
    category_labels: Mapping[str, str] | None = None,
    fdr_alpha: float = 0.05,
    show_empty: bool = True,
    max_columns: int = 3,
    panel_letters: bool = True,
    fontsize: float = 8,
    page: Any = "full",
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """One figure for one model tier: the UpSet chart above the effect agreement of each pair.

    Panel A is the UpSet chart of the tier (as :func:`plot_significance_upset`).
    Panels B, C, ... show the effect agreement of each pair (as
    :func:`plot_effect_agreement`): square panels of one size, in rows of at most
    *max_columns*, each titled "<short x> vs <short y>" with the *set_labels*;
    the axes keep the long *axis_labels*. No title shows the tier. One legend
    serves all panels: it goes right of the UpSet chart when it fits there, and
    else into a band at the bottom, with the block rule of the other figures.
    The bold panel letters stand outside each panel, at its top left, on the
    title line.

    The layout is in millimetres. The page width is fixed, and the height follows
    from the content; above the height limit of the page, the pair panels shrink.
    When they would become smaller than 25 mm, the figure keeps them at 25 mm,
    grows above the limit and warns.

    Parameters
    ----------
    results : mapping of str to FeatureAssociationResult
        Two or more results of the same features, keyed by a name.
    tier : str
        The model tier, present in every result.
    pairs : sequence of (str, str), optional
        The (x, y) results of each pair panel (default: every pair).
    set_labels : mapping, optional
        A short label for each result: the dot rows and the pair titles.
    axis_labels : mapping, optional
        The axis label of each result (default: the name).
    units : mapping, optional
        The unit of the effect of each result. Equal units give the line of equal
        effect; other pairs get the least-squares line.
    color_by, marker_by, palette, category_labels
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.
    fdr_alpha : float
        The FDR threshold.
    show_empty : bool
        Show the bar of the features that pass in no result.
    max_columns : int
        The most pair panels in one row.
    panel_letters : bool
        Put a bold letter (A, B, ...) at the top left of each panel.
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
    page : str, float or (float, float)
        A page preset of the clustered heatmap ("full": 180 mm wide, at most
        170 mm high; "one-and-half", "a4-text", "a5-landscape"), a width in mm,
        or a fixed (width, height) in mm.
    figsize : tuple, optional
        A fixed figure size in inches, instead of *page*.
    path, dpi, save_pdf, save_tiff
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import warnings

    import matplotlib.pyplot as plt
    from matplotlib.transforms import offset_copy

    from eigenradiomics._heatmap_layout import page_size, text_width
    from eigenradiomics._plotting import apply_science_style

    _check_results(results, [tier])
    names = list(results)
    pairs = _check_pairs(pairs, names)
    if isinstance(max_columns, bool) or not isinstance(max_columns, int) or max_columns < 1:
        raise ValueError(f"max_columns must be a positive integer, got {max_columns!r}.")
    set_labels = {**{name: name for name in names}, **(set_labels or {})}
    axis_labels = {**{name: name for name in names}, **(axis_labels or {})}
    units = units or {}
    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = page_size(page)

    overlap = significance_overlap(results, tier, fdr_alpha=fdr_alpha)
    combos, tables = _upset_counts({tier: overlap}, names, show_empty, color_by)
    frames = _agreement_frames(results, tier, pairs, color_by, marker_by, fdr_alpha)
    limits = _agreement_limits(frames)
    points = pd.DataFrame({"_sig": overlap["pattern"] != "none"})
    if color_by and color_by in overlap.columns:
        points[color_by] = overlap[color_by]
    everything = pd.concat([*frames.values(), points], ignore_index=True)
    color_map, marker_map, labels = _volcano_encodings(
        everything, color_by, marker_by, palette, category_labels
    )

    # Draw everything once at provisional places, then measure the text.
    apply_science_style(base_size=fontsize)
    fig: Any = plt.figure(figsize=(width / 25.4, 150 / 25.4))
    bars = fig.add_axes((0.3, 0.75, 0.4, 0.2))
    dots = fig.add_axes((0.3, 0.62, 0.4, 0.1), sharex=bars)
    table = tables[tier]
    passing = {name: int(overlap[f"{name} significant"].sum()) for name in names}
    top = max(int(table.sum(axis=1).max()) if len(table) else 0, 1) * 1.15
    _draw_upset(bars, dots, combos, table, color_map, names, set_labels, passing, fontsize, top)
    bars.set_title(f"Features with FDR < {fdr_alpha:g}")
    bars.set_ylabel("Features")
    columns = min(max_columns, len(pairs))
    rows = -(-len(pairs) // columns)
    trial = (width - 4.0 - 25.0 * columns) / columns  # a provisional side
    axes = []
    kinds = set()
    for index, (a, b) in enumerate(pairs):
        ax = fig.add_axes((0.15 + 0.3 * (index % columns), 0.1, trial / width, trial / 150))
        kinds.add(
            _draw_agreement(
                ax,
                frames[a, b],
                (a, b),
                limits,
                units,
                f"{set_labels[a]} vs {set_labels[b]}",
                axis_labels[a],
                axis_labels[b],
                (color_by, marker_by, color_map, marker_map),
                fdr_alpha,
                fontsize,
            )
        )
        axes.append(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    mm = 25.4 / fig.dpi
    margin, pad, smallest = 2.0, 1.5, 30.0
    letter_w = text_width(["M"], fontsize, bold=True) if panel_letters else 0.0
    bars_h = 34.0 * fontsize / 11.0
    dots_h = len(names) * 1.2 * (fontsize - 1) * 1.25 * 25.4 / 72.0

    def extent(ax: Any) -> tuple[float, float, float, float, float]:
        """The room around an axes in mm: left, below, above, right, and the title width."""
        box = ax.get_window_extent(renderer)
        y_axis = ax.yaxis.get_tightbbox(renderer) or box  # an axis without text: no room
        x_axis = ax.xaxis.get_tightbbox(renderer) or box
        title = ax.title.get_window_extent(renderer)
        return (
            (box.x0 - y_axis.x0) * mm,
            (box.y0 - x_axis.y0) * mm,
            max(title.y1 - box.y1, 0.0) * mm,
            max(x_axis.x1 - box.x1, 0.0) * mm,
            title.width * mm,
        )

    make_legend = partial(
        _volcano_legend,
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
        extra=[_line_handle(kind) for kind in ("equal", "fit") if kind in kinds],
    )

    def legend_size(**place: Any) -> tuple[float, float]:
        """The width and height (mm) of the legend at a place."""
        trial_legend = make_legend(**place)
        box = trial_legend.get_window_extent(renderer)
        trial_legend.remove()
        return box.width * mm, box.height * mm

    def place(ax: Any, box: tuple[float, float, float, float], height: float) -> None:
        """Put an axes at x, y (mm from the top left) with width w and height h (mm)."""
        x, y, w, h = box
        ax.set_position((x / width, 1 - (y + h) / height, w / width, h / height))

    # Measure, lay out in millimetres, and measure again: the tick labels of the
    # final panels can differ from the provisional ones, and the titles and axis
    # titles wrap to the panels (always from their first text).
    used: tuple[float, ...] = ()
    grid: int | None = None
    texts = {ax: (ax.title.get_text(), ax.get_xlabel(), ax.get_ylabel()) for ax in axes}
    balanced = _text_wrapper(fig, renderer)

    def wrapped(text: str, room: float, like: Any) -> str:
        return "\n".join(part for line in text.split("\n") for part in balanced(line, room, like))

    for _ in range(4):
        rooms = [extent(ax) for ax in axes]
        y_room, x_room, title_room, overhang, title_w = (
            max(r[i] for r in rooms) for i in range(5)
        )
        bars_room, dots_room = extent(bars), extent(dots)
        upset_left = margin + max(bars_room[0], dots_room[0], letter_w) + pad
        upset_title = bars_room[2]
        measured = (y_room, x_room, title_room, overhang, upset_left, upset_title)
        if used and all(new <= old + 0.3 for new, old in zip(measured, used, strict=True)):
            break
        used = tuple(max(new, old) for new, old in zip(measured, used or measured, strict=True))
        y_room, x_room, title_room, overhang, upset_left, upset_title = used
        gap = y_room + overhang + 2 * pad
        first_left = margin + max(y_room, letter_w)
        free = width - first_left - margin - overhang

        # Fewer pair panels in a row when a panel gets smaller than 30 mm, or when a
        # centred title would reach the letter of the next panel.
        needed = max(smallest, title_w - 2 * (gap - y_room - pad))
        if grid is None:  # the grid comes from the texts as given, before any wrap
            columns = min(max_columns, len(pairs))
            while columns > 1 and (free - (columns - 1) * gap) / columns < needed:
                columns -= 1
            grid = columns
        columns = grid  # a wrap never changes the grid
        rows = -(-len(pairs) // columns)
        side = (free - (columns - 1) * gap) / columns

        # The legend: right of the UpSet chart when it fits, else in a bottom band.
        room_right = width - margin - upset_left - max(40.0, 7.0 * len(combos)) - 2 * pad
        legend_w, legend_h = (
            legend_size(loc="center left", anchor=(0.0, 0.5), max_width=room_right / width)
            if room_right > 10.0
            else (np.inf, np.inf)
        )
        right = legend_w <= room_right and legend_h <= upset_title + bars_h + 1.0 + dots_h
        band = 0.0 if right else legend_size()[1] + 2 * pad
        upset_w = width - margin - upset_left - (legend_w + 2 * pad if right else 0.0)

        # The height; above the limit of the page, the pair panels shrink.
        above = margin + upset_title + bars_h + 1.0 + dots_h + 2 * pad
        fixed_height = above + rows * (title_room + x_room) + (rows - 1) * pad + band + margin
        if limit is not None and fixed_height + rows * side > limit:
            side = max((limit - fixed_height) / rows, 25.0)
        needed_h = fixed_height + rows * side
        height = max(limit, needed_h) if fixed and limit is not None else needed_h
        shift_y = (height - needed_h) / 2  # a page with a fixed size centres the content
        fig.set_size_inches(width / 25.4, height / 25.4)

        place(bars, (upset_left, shift_y + margin + upset_title, upset_w, bars_h), height)
        place(
            dots,
            (upset_left, shift_y + margin + upset_title + bars_h + 1.0, upset_w, dots_h),
            height,
        )
        grid_w = columns * side + (columns - 1) * gap
        start = first_left + max((free - grid_w) / 2, 0.0)
        for index, ax in enumerate(axes):
            row, column = divmod(index, columns)
            y = shift_y + above + row * (title_room + side + x_room + pad) + title_room
            place(ax, (start + column * (side + gap), y, side, side), height)
        # A centred title clear of its own panel letter and of the next one; an x-axis
        # title up to the next panel; a y-axis title about as long as the panel.
        title_max = side + 2 * max(min(overhang + pad, y_room - letter_w - pad), 0.0)
        for ax in axes:
            title, x_label, y_label = texts[ax]
            ax.title.set_text(wrapped(title, max(title_max, 10.0), ax.title))
            ax.xaxis.label.set_text(wrapped(x_label, side + gap - pad, ax.xaxis.label))
            # A y-axis title may pass each end of its panel by 2 mm, short of the letter.
            ax.yaxis.label.set_text(wrapped(y_label, side + 4.0, ax.yaxis.label))
        fig.canvas.draw()
    if limit is not None and fixed_height + rows * side > limit + 0.5:
        warnings.warn(
            f"The figure needs {fixed_height + rows * side:.0f} mm, more than the "
            f"{limit:.0f} mm of the page; use a larger page, fewer pairs or a smaller fontsize.",
            stacklevel=2,
        )
    if right:
        center = shift_y + margin + upset_title + (bars_h + 1.0 + dots_h) / 2
        legend = make_legend(
            loc="center left",
            anchor=((upset_left + upset_w + 2 * pad) / width, 1 - center / height),
            max_width=room_right / width,
        )
    else:  # moved to a fixed gap under the panels at the end
        legend = make_legend(loc="upper center", anchor=(0.5, 0.5))
    _clear_tick_labels(fig, axes)

    if panel_letters:
        fig.canvas.draw()
        for index, ax in enumerate([bars, *axes]):
            box = ax.get_window_extent(renderer)
            left_mm = margin if index == 0 else box.x0 * mm - y_room
            on_title = offset_copy(
                ax.transAxes, fig=fig, y=plt.rcParams["axes.titlepad"], units="points"
            )
            letter = ax.text(
                (left_mm / mm - box.x0) / box.width,
                1.0,
                _LETTERS[index % len(_LETTERS)],
                transform=on_title,
                ha="left",
                va="baseline",
                fontweight="bold",
                fontsize=plt.rcParams["axes.titlesize"],
            )
            title = ax.title.get_window_extent(renderer)
            letter_box = letter.get_window_extent(renderer)
            if ax.get_title() and letter_box.x1 + pad / mm > title.x0:
                shift = letter_box.x1 + pad / mm - title.x0
                new_left = max(letter_box.x0 - shift, 0.0)
                letter.set_x((new_left - box.x0) / box.width)
                if new_left + letter_box.width + pad / mm > title.x0:
                    warnings.warn(
                        f"Panel letter {letter.get_text()} touches its title; shorten the "
                        "title or use a wider page.",
                        stacklevel=2,
                    )
    if not right:
        _move_legend(
            fig,
            legend,
            lambda box, grid: (
                (grid.x0 + grid.x1 - box.x0 - box.x1) / 2,
                grid.y0 - _LEGEND_PAD * fig.dpi - box.y1,
            ),
            dpi,
        )
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig
