"""Correlations of scores with each other and with variables: one long table and one figure.

The scores can be any per-sample scores: the eigenfeatures of a module reducer,
PCA components or factor scores. The score block is the eigengene network of
WGCNA, and the variable blocks are the module-trait relationships.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from eigenradiomics._stats import _fdr_correct
from eigenradiomics.clinical import _correlate_pairs

#: The block of the score pairs at baseline, and the block of the pairs of score changes.
SCORE_BLOCK = "Scores"
CHANGE_BLOCK = "Score changes"
_COLUMNS = ["score", "with", "block", "r", "p", "p_fdr", "n"]


def _numeric(frame: Any, name: str) -> pd.DataFrame:
    """Return the columns as floats; a column that is not numeric raises an error that names it."""
    frame = pd.DataFrame(frame)
    bad = [str(c) for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if bad:
        raise ValueError(
            f"{name} must be numeric; not numeric: {', '.join(bad[:5])}. Encode a category "
            "first, for example as 0 and 1."
        )
    return frame.astype(float)


def _cells(left: pd.DataFrame, right: pd.DataFrame, method: str, min_pairs: int) -> tuple:
    """r, p and the number of complete pairs of each column of *left* with each of *right*."""
    right = right.reindex(left.index)
    r, p = _correlate_pairs(left, right, method, min_pairs)
    n = left.notna().astype(int).T @ right.notna().astype(int)
    return r.to_numpy(), p.to_numpy(), n.to_numpy()


def compute_score_correlations(
    scores: pd.DataFrame,
    variables: pd.DataFrame | None = None,
    *,
    change_scores: pd.DataFrame | None = None,
    change_variables: pd.DataFrame | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
    method: str = "spearman",
    min_pairs: int = 10,
) -> pd.DataFrame:
    """Correlate scores with each other and with variables, in one long table.

    The blocks of the table, in this order:

    1. ``"Scores"``: each pair of scores at baseline, once.
    2. ``"Score changes"``: each pair of score changes, once (with
       *change_scores*).
    3. The variable blocks, in the order of *groups*: each score with each
       variable of the block. A variable of *variables* pairs with the scores,
       and a variable of *change_variables* with the score changes.

    Each correlation uses the samples where both values are present (pairwise
    complete cases); with fewer than *min_pairs* of them, or a constant value,
    r, p and the FDR stay empty. The Benjamini-Hochberg FDR is computed within
    each block, so the two halves of the score block are two separate blocks.

    Parameters
    ----------
    scores : DataFrame
        Samples x scores, for example module eigenfeatures, PCA components or
        factor scores.
    variables : DataFrame, optional
        Samples x variables, for example clinical variables; aligned by index.
        Every column must be numeric (0 and 1 for a yes/no variable).
    change_scores : DataFrame, optional
        The changes of the scores (for example follow-up minus baseline), with
        the columns of *scores*.
    change_variables : DataFrame, optional
        Variables that pair with the score changes, for example a volume change.
    groups : mapping of str to sequence of str, optional
        The name and the variables of each variable block. Without it, all
        *variables* form the block "Variables" and all *change_variables* the
        block "Change variables".
    method : {"spearman", "pearson"}, default="spearman"
        The correlation.
    min_pairs : int, default=10
        The fewest complete pairs of one correlation.

    Returns
    -------
    DataFrame
        One row for each cell: ``score``, ``with``, ``block``, ``r``, ``p``,
        ``p_fdr`` and ``n`` (the complete pairs). ``attrs["method"]`` holds the
        method, for the colour bar of :func:`plot_score_correlations`.
    """
    if method not in ("spearman", "pearson"):
        raise ValueError(f"method must be 'spearman' or 'pearson', got {method!r}.")
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, int) or min_pairs < 3:
        raise ValueError(f"min_pairs must be an integer of 3 or more, got {min_pairs!r}.")
    scores = _numeric(scores, "scores")
    if change_scores is not None:
        change_scores = _numeric(change_scores, "change_scores")
        if list(change_scores.columns) != list(scores.columns):
            raise ValueError("change_scores must have the columns of scores, in the same order.")
    if change_variables is not None and change_scores is None:
        raise ValueError("change_variables pair with change_scores; give change_scores too.")
    base = _numeric(variables, "variables") if variables is not None else pd.DataFrame()
    change = (
        _numeric(change_variables, "change_variables")
        if change_variables is not None
        else pd.DataFrame()
    )
    twice = sorted(set(map(str, base.columns)) & set(map(str, change.columns)))
    if twice:
        raise ValueError(
            f"{', '.join(twice[:5])} are in variables and in change_variables; use each name once."
        )
    if groups is None:
        groups = {
            name: list(frame.columns)
            for name, frame in (("Variables", base), ("Change variables", change))
            if len(frame.columns)
        }
    reserved = sorted({SCORE_BLOCK, CHANGE_BLOCK} & set(groups))
    if reserved:
        raise ValueError(f"{', '.join(reserved)} is the name of a score block; rename the group.")
    unknown = [
        str(v) for names in groups.values() for v in names if v not in base and v not in change
    ]
    if unknown:
        raise ValueError(f"groups name unknown variables: {', '.join(unknown[:5])}.")

    names = list(scores.columns)
    k = len(names)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    blocks: list[pd.DataFrame] = []
    halves = [(SCORE_BLOCK, scores)]
    if change_scores is not None:
        halves.append((CHANGE_BLOCK, change_scores))
    for block, frame in halves:
        r, p, n = _cells(frame, frame, method, min_pairs)
        blocks.append(
            pd.DataFrame(
                {
                    "score": [names[i] for i, _ in pairs],
                    "with": [names[j] for _, j in pairs],
                    "block": block,
                    "r": [r[i, j] for i, j in pairs],
                    "p": [p[i, j] for i, j in pairs],
                    "n": [n[i, j] for i, j in pairs],
                }
            )
        )
    for block, members in groups.items():
        members = list(members)
        from_base = [v for v in members if v in base]
        from_change = [v for v in members if v not in base]
        found: dict[Any, tuple[float, float, int]] = {}
        sources = [(scores, base, from_base), (change_scores, change, from_change)]
        for left, frame, right in sources:
            if not right:
                continue
            r, p, n = _cells(cast(pd.DataFrame, left), frame[right], method, min_pairs)
            for i in range(k):
                for j, variable in enumerate(right):
                    found[i, variable] = (r[i, j], p[i, j], n[i, j])
        cells = [(i, variable) for i in range(k) for variable in members]
        blocks.append(
            pd.DataFrame(
                {
                    "score": [names[i] for i, _ in cells],
                    "with": [variable for _, variable in cells],
                    "block": block,
                    "r": [found[cell][0] for cell in cells],
                    "p": [found[cell][1] for cell in cells],
                    "n": [found[cell][2] for cell in cells],
                }
            )
        )
    blocks = [part for part in blocks if len(part)]
    for part in blocks:
        part["p_fdr"] = _fdr_correct(part["p"].to_numpy(dtype=float))
    table = (
        pd.concat(blocks, ignore_index=True)[_COLUMNS]
        if blocks
        else pd.DataFrame(columns=_COLUMNS)
    )
    table = table.astype({"r": float, "p": float, "p_fdr": float, "n": int})
    table.attrs["method"] = method
    return table


def _value_text(r: float) -> str:
    """r with two decimals and without the leading zero: ".24", "-.60", "1.00"."""
    text = f"{r:.2f}"
    if text.startswith(("0.", "-0.")):
        text = text.replace("0.", ".", 1)
    return ".00" if text == "-.00" else text


def plot_score_correlations(
    table: pd.DataFrame,
    *,
    colors: Mapping[Any, Any] | None = None,
    sizes: Mapping[Any, int] | pd.Series | None = None,
    alpha: float = 0.05,
    mark: str = "fade",
    values: bool = True,
    order: str = "given",
    score_title: str = "Scores",
    fontsize: float = 8,
    page: Any = "full",
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Plot the score correlations of :func:`compute_score_correlations` in one figure.

    Each row is a score. The square score block comes first: above the
    diagonal the correlations of the scores at baseline, below it those of
    the score changes (empty without change scores); the diagonal shows the
    colour of each score with its size, or its name without *sizes*. The
    variable blocks follow side by side, with a small gap. All cells are square
    and of one size, coloured on one signed scale (:data:`DIVERGING_CMAP`, -1
    to 1), with the value in each cell (".24", "-.60"): white on a dark cell
    and black on a light one. Block titles stand above, the column names are
    turned on top, and the row names stand left. One legend band at the bottom
    gives the colour bar, the FDR rule and the halves of the score block.

    The layout is in millimetres: the page width is fixed, and the height
    follows from the content. The cells shrink to fit the page (at most 12 mm);
    below 4 mm, they keep that size, the figure grows and a warning says so.
    One score gives the variable blocks only, and a table without variables
    the score block only.

    Parameters
    ----------
    table : DataFrame
        The output of :func:`compute_score_correlations`.
    colors : mapping, optional
        The colour of each score on the diagonal (default:
        :func:`~eigenradiomics.module_color_map` of the score names).
    sizes : mapping or Series, optional
        The number of features of each score, written on the diagonal.
    alpha : float, default=0.05
        The FDR threshold.
    mark : {"fade", "box"}, default="fade"
        ``"fade"`` writes the values with FDR >= *alpha* in grey; ``"box"``
        draws a white or black box and bold text for FDR < *alpha*, as
        :func:`~eigenradiomics.plot_module_trait_heatmap`.
    values : bool, default=True
        Write r in the cells.
    order : {"given", "cluster"}, default="given"
        The order of the scores: as in the table, or the tree (average
        linkage of 1 - r) of the score correlations at baseline.
    score_title : str, default="Scores"
        The title of the score block, for example "Module scores".
    fontsize : float, default=8
        The base font size in points.
    page : str, float or (float, float), default="full"
        A page preset ("full": 180 mm wide, at most 170 mm high), a width in mm,
        or a fixed (width, height) in mm.
    figsize : tuple, optional
        A fixed figure size in inches, instead of *page*.
    path, dpi, save_pdf, save_tiff
        Save the figure, as in :func:`~eigenradiomics.plot_clustered_heatmap`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, to_rgb
    from matplotlib.patches import Rectangle

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics._colors import DIVERGING_CMAP
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics._utils import _save_figure
    from eigenradiomics.plotting import _wrap_mm, module_color_map

    absent = [c for c in ("score", "with", "block", "r", "p_fdr") if c not in table.columns]
    if absent:
        raise ValueError(
            f"table has no column {absent}; give the output of compute_score_correlations."
        )
    if mark not in ("fade", "box"):
        raise ValueError(f"mark must be 'fade' or 'box', got {mark!r}.")
    if order not in ("given", "cluster"):
        raise ValueError(f"order must be 'given' or 'cluster', got {order!r}.")
    halves = table["block"].isin([SCORE_BLOCK, CHANGE_BLOCK])
    names = list(dict.fromkeys([*table["score"], *table.loc[halves, "with"]]))
    if not names:
        raise ValueError("table has no rows; give two or more scores, or variables.")
    cell_of: dict[tuple[Any, Any, Any], tuple[float, float]] = {}
    fields = (table[c] for c in ("block", "score", "with", "r", "p_fdr"))
    for block, score, other, r, fdr in zip(*fields, strict=True):
        cell_of[block, score, other] = (r, fdr)
    for (block, score, other), value in list(cell_of.items()):
        if block in (SCORE_BLOCK, CHANGE_BLOCK):
            cell_of[block, other, score] = value
    has_change = bool((table["block"] == CHANGE_BLOCK).any())
    if order == "cluster" and len(names) > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        distance = np.array(
            [
                [
                    0.0
                    if a == b
                    else 1.0 - np.nan_to_num(cell_of.get((SCORE_BLOCK, a, b), (0.0,))[0])
                    for b in names
                ]
                for a in names
            ]
        )
        tree = linkage(squareform((distance + distance.T) / 2, checks=False), method="average")
        names = [names[i] for i in leaves_list(tree)]
    blocks: list[tuple[str, Any, list[Any]]] = []
    if len(names) > 1:
        blocks.append((score_title, None, names))
    for block in dict.fromkeys(table.loc[~halves, "block"]):
        blocks.append(
            (str(block), block, list(dict.fromkeys(table.loc[table["block"] == block, "with"])))
        )
    colors = module_color_map(names) if colors is None else colors
    method = table.attrs.get("method")
    bar_label = f"{str(method).capitalize()} r" if method else "r"

    # The layout, in millimetres.
    k = len(names)
    n_columns = sum(len(columns) for _, _, columns in blocks)
    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = hl.page_size(page)
    margin, pad, gap, smallest, largest = 2.0, 1.0, 2.5, 4.0, 12.0
    row_w = hl.text_width([str(n) for n in names], fontsize) + pad
    column_h = hl.text_width([str(c) for _, _, cols in blocks for c in cols], fontsize - 1) + pad
    title_h = 1.5 * fontsize * 25.4 / 72
    legend_w = min(50.0, width / 3)
    rule = (
        f"Grey values: FDR ≥ {alpha:g}." if mark == "fade" else f"Box and bold: FDR < {alpha:g}."
    )
    notes = [rule]
    if len(names) > 1:
        lower = "below it the changes" if has_change else "no change data below it"
        notes.append(f"{score_title}: above the diagonal at baseline, {lower}.")
        diagonal = "its number of features" if sizes is not None else "its name"
        notes.append(f"The diagonal gives the colour of each score and {diagonal}.")
    note_w = width - 2 * margin - legend_w - 8.0
    note_lines = [line for note in notes for line in _wrap_mm(note, note_w, fontsize - 1)]
    line_h = 1.3 * (fontsize - 1) * 25.4 / 72
    legend_h = max(4.0 + 2.5 + 4.0, len(note_lines) * line_h) + 2 * pad
    fixed_w = 2 * margin + row_w + (len(blocks) - 1) * gap
    fixed_h = margin + title_h + column_h + pad + 3 * pad + legend_h + margin
    cell = min(largest, (width - fixed_w) / n_columns)
    if limit is not None:
        cell = min(cell, (limit - fixed_h) / k)
    if cell < smallest:
        cell = smallest
        warnings.warn(
            f"The cells would be smaller than {smallest:g} mm, so the figure grows past the "
            "page; use fewer scores or variables, a larger page or a smaller fontsize.",
            stacklevel=2,
        )
    figure_w = max(width, fixed_w + n_columns * cell)
    figure_h = limit if fixed and limit is not None else fixed_h + k * cell
    apply_science_style(base_size=fontsize)
    fig = plt.figure(figsize=(figure_w / 25.4, figure_h / 25.4))
    norm = Normalize(-1.0, 1.0)
    value_size = min(fontsize - 1, 0.36 * cell * 72 / 25.4)

    def ink(colour: Any) -> str:
        red, green, blue = to_rgb(colour)
        return "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5 else "black"

    content_w = row_w + n_columns * cell + (len(blocks) - 1) * gap
    x = margin + max((figure_w - 2 * margin - content_w) / 2, 0.0) + row_w
    top = margin + title_h + column_h + pad
    axes = []
    for index, (title, block, columns) in enumerate(blocks):
        w = len(columns) * cell
        ax = fig.add_axes(
            (x / figure_w, 1 - (top + k * cell) / figure_h, w / figure_w, k * cell / figure_h)
        )
        ax.set_xlim(0, len(columns))
        ax.set_ylim(k, 0)
        for i, score in enumerate(names):
            for j, column in enumerate(columns):
                if block is None and i == j:  # the diagonal: the colour of the score
                    face = colors.get(score, "lightgrey")
                    ax.add_patch(
                        Rectangle((j, i), 1, 1, facecolor=face, edgecolor="white", linewidth=0.8)
                    )
                    label = (
                        str(int(sizes[score]))
                        if sizes is not None and score in sizes
                        else str(score)
                    )
                    size = value_size
                    while size > 4 and hl.text_width([label], size) > cell - 0.6:
                        size -= 0.5
                    if hl.text_width([label], size) <= cell - 0.6:
                        ax.text(
                            j + 0.5,
                            i + 0.5,
                            label,
                            ha="center",
                            va="center",
                            fontsize=size,
                            color=ink(face),
                        )
                    continue
                if block is None:
                    key = (SCORE_BLOCK, score, column) if j > i else (CHANGE_BLOCK, score, column)
                else:
                    key = (block, score, column)
                r, fdr = cell_of.get(key, (np.nan, np.nan))
                if not np.isfinite(r):
                    continue
                face = DIVERGING_CMAP(norm(r))
                ax.add_patch(
                    Rectangle((j, i), 1, 1, facecolor=face, edgecolor="white", linewidth=0.8)
                )
                significant = bool(fdr < alpha)
                if mark == "box" and significant:
                    ax.add_patch(
                        Rectangle(
                            (j + 0.08, i + 0.08),
                            0.84,
                            0.84,
                            fill=False,
                            edgecolor=ink(face),
                            linewidth=0.9,
                        )
                    )
                if values:
                    colour = ink(face) if significant or mark == "box" else "0.55"
                    weight = "bold" if mark == "box" and significant else "normal"
                    ax.text(
                        j + 0.5,
                        i + 0.5,
                        _value_text(r),
                        ha="center",
                        va="center",
                        fontsize=value_size,
                        color=colour,
                        fontweight=weight,
                    )
        ax.set_xticks(np.arange(len(columns)) + 0.5)
        ax.set_xticklabels([str(c) for c in columns], rotation=90, fontsize=fontsize - 1)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(k) + 0.5)
        ax.set_yticklabels([str(n) for n in names] if index == 0 else [], fontsize=fontsize)
        ax.tick_params(length=0, pad=2)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(
            (x + w / 2) / figure_w,
            1 - margin / figure_h,
            title,
            ha="center",
            va="top",
            fontsize=fontsize,
            fontweight="bold",
        )
        axes.append(ax)
        x += w + gap

    # The legend band: the colour bar, the FDR rule and the halves of the score block.
    band = top + k * cell + 3 * pad
    left = margin + max((figure_w - 2 * margin - content_w) / 2, 0.0)
    bar = fig.add_axes(
        (left / figure_w, 1 - (band + 4.0 + 2.5) / figure_h, legend_w / figure_w, 2.5 / figure_h)
    )
    fig.colorbar(ScalarMappable(norm=norm, cmap=DIVERGING_CMAP), cax=bar, orientation="horizontal")
    bar.set_title(bar_label, fontsize=fontsize, fontweight="bold", loc="left", pad=2)
    bar.tick_params(labelsize=fontsize - 1, length=2)
    for line_number, line in enumerate(note_lines):
        fig.text(
            (left + legend_w + 8.0) / figure_w,
            1 - (band + line_number * line_h) / figure_h,
            line,
            ha="left",
            va="top",
            fontsize=fontsize - 1,
        )
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig
