"""Correlations of scores with each other and with variables: one long table and one figure.

The scores can be any per-sample scores: the eigenfeatures of a module reducer,
PCA components or factor scores. The score block is the eigengene network of
WGCNA, and the variable blocks are the module-trait relationships.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd

from eigenradiomics._plotting import minus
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
    return ".00" if text == "-.00" else minus(text)


def plot_score_correlations(
    table: pd.DataFrame,
    *,
    colors: Mapping[Any, Any] | None = None,
    sizes: Mapping[Any, int] | pd.Series | None = None,
    alpha: float = 0.05,
    mark: str = "fade",
    values: bool = True,
    order: str = "given",
    score_block: str = "halves",
    score_title: str = "Scores",
    subtitles: Mapping[Any, str] | None = None,
    outline: int = 0,
    colorbar_label: str | None = None,
    colorbar_subtitle: str | None = None,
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
    the score changes (empty without change scores), or one full matrix (see
    *score_block*); the diagonal shows the colour of each score with its size,
    or its name without *sizes*. The variable blocks follow side by side,
    with a small gap. All cells are square and of one size, coloured on one
    signed scale (:data:`DIVERGING_CMAP`, -1 to 1), with the value in each
    cell (".24", "-.60") in black or white, whichever has the higher WCAG
    contrast to the cell. Block titles stand above, the column names are
    turned on top, and the row names stand left. One legend band at the
    bottom gives the colour bar, the FDR rule and the matrix of the score
    block.

    ``score_block="none"`` leaves out the score block, for a figure of scores
    against variables only: each row then starts with a swatch in the colour
    of its score and its name, with an optional subtitle under it. A long name
    or subtitle wraps onto balanced lines, so that the names take a quarter of
    the page width at most. A row can also be a single feature, with the
    colour of its module in *colors*.

    The layout is in millimetres: the page width is fixed, and the height
    follows from the content. The cells shrink to fit the page (at most 12 mm);
    below 4 mm (or the height of the lines of a row name), they keep that
    size, the figure grows and a warning says so. One score gives the variable
    blocks only, and a table without variables the score block only.

    Parameters
    ----------
    table : DataFrame
        The output of :func:`compute_score_correlations`.
    colors : mapping, optional
        The colour of each score: on the diagonal, or in the swatch of its row
        with ``score_block="none"`` (default:
        :func:`~eigenradiomics.module_color_map` of the score names). A row
        without a colour in the mapping gets no swatch.
    sizes : mapping or Series, optional
        The number of features of each score, written on the diagonal.
    alpha : float, default=0.05
        The FDR threshold.
    mark : {"fade", "box"}, default="fade"
        ``"fade"`` writes the values with FDR < *alpha* in bold and the others
        in a grey with a contrast of 4.5:1 or more to its cell, so that the
        rule does not depend on colour alone; ``"box"`` draws a white or black
        box and bold text for FDR < *alpha*, as
        :func:`~eigenradiomics.plot_module_trait_heatmap`.
    values : bool, default=True
        Write r in the cells.
    order : {"given", "cluster"}, default="given"
        The order of the scores: as in the table, or the tree (average
        linkage of 1 - r) of the score correlations at baseline (of the
        changes with ``score_block="change"``).
    score_block : {"halves", "baseline", "change", "none"}, default="halves"
        The cells of the score block: the baseline above the diagonal and the
        changes below it, or one full symmetric matrix of the scores at
        baseline or of the score changes; ``"none"`` leaves the score block
        out. The variable blocks stay the same.
    score_title : str, default="Scores"
        The title of the score block, for example "Module scores".
    subtitles : mapping, optional
        A second line under the name of a row, in normal weight, for example
        "higher: <main feature>"; with ``score_block="none"``.
    outline : int, default=0
        Frame the cells with the *outline* largest |r| in each row, over the
        variable blocks, in black or white (the higher contrast to the cell),
        so that the reader finds the strongest variables of each score.
    colorbar_label, colorbar_subtitle : str, optional
        The bold title of the colour bar (default: the method, for example
        "Spearman r") and an optional subtitle in normal weight under it, for
        example "at baseline". A label "Title (unit)" without a subtitle splits
        into the title and "unit".
    fontsize : float, default=8
        The base of the type scale in points: axis labels and panel titles;
        tick labels, legends and notes are 1 pt smaller.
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
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics._colors import DIVERGING_CMAP, grey_on, ink_on, outline_color
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics._utils import _save_figure
    from eigenradiomics.feature_models import _LEGEND_PAD
    from eigenradiomics.plotting import (
        _notice_figure,
        _wrap_balanced,
        _wrap_mm,
        module_color_map,
    )

    absent = [c for c in ("score", "with", "block", "r", "p_fdr") if c not in table.columns]
    if absent:
        raise ValueError(
            f"table has no column {absent}; give the output of compute_score_correlations."
        )
    if mark not in ("fade", "box"):
        raise ValueError(f"mark must be 'fade' or 'box', got {mark!r}.")
    if order not in ("given", "cluster"):
        raise ValueError(f"order must be 'given' or 'cluster', got {order!r}.")
    if score_block not in ("halves", "baseline", "change", "none"):
        raise ValueError(
            f"score_block must be 'halves', 'baseline', 'change' or 'none', got {score_block!r}."
        )
    if subtitles and score_block != "none":
        raise ValueError("subtitles stand under the row names of score_block='none'.")
    if isinstance(outline, bool) or not isinstance(outline, int) or outline < 0:
        raise ValueError(f"outline must be an integer of 0 or more, got {outline!r}.")
    halves = table["block"].isin([SCORE_BLOCK, CHANGE_BLOCK])
    if score_block == "none":  # the rows of the variable blocks only
        names = list(dict.fromkeys(table.loc[~halves, "score"]))
    else:
        names = list(dict.fromkeys([*table["score"], *table.loc[halves, "with"]]))
    if not names:
        return _notice_figure(
            "No correlation to show: give two or more scores, or variables.",
            page,
            figsize,
            fontsize,
            path,
            dpi,
            save_pdf,
            save_tiff,
        )
    cell_of: dict[tuple[Any, Any, Any], tuple[float, float]] = {}
    fields = (table[c] for c in ("block", "score", "with", "r", "p_fdr"))
    for block, score, other, r, fdr in zip(*fields, strict=True):
        cell_of[block, score, other] = (r, fdr)
    for (block, score, other), value in list(cell_of.items()):
        if block in (SCORE_BLOCK, CHANGE_BLOCK):
            cell_of[block, other, score] = value
    has_change = bool((table["block"] == CHANGE_BLOCK).any())
    if score_block == "change" and not has_change:
        raise ValueError(
            "score_block='change' needs the score changes; give change_scores to "
            "compute_score_correlations."
        )
    tree_block = CHANGE_BLOCK if score_block == "change" else SCORE_BLOCK
    if order == "cluster" and len(names) > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        distance = np.array(
            [
                [
                    0.0
                    if a == b
                    else 1.0 - np.nan_to_num(cell_of.get((tree_block, a, b), (0.0,))[0])
                    for b in names
                ]
                for a in names
            ]
        )
        tree = linkage(squareform((distance + distance.T) / 2, checks=False), method="average")
        names = [names[i] for i in leaves_list(tree)]
    blocks: list[tuple[str, Any, list[Any]]] = []
    has_block = len(names) > 1 and score_block != "none"
    if has_block:
        blocks.append((score_title, None, names))
    for block in dict.fromkeys(table.loc[~halves, "block"]):
        blocks.append(
            (str(block), block, list(dict.fromkeys(table.loc[table["block"] == block, "with"])))
        )
    colors = module_color_map(names) if colors is None else colors
    method = table.attrs.get("method")
    bar_label, bar_subtitle = hl.split_title(
        colorbar_label or (f"{str(method).capitalize()} r" if method else "r"), colorbar_subtitle
    )

    # The layout, in millimetres. The style comes first: it sets the font of each measure.
    apply_science_style(base_size=fontsize)
    k = len(names)
    n_columns = sum(len(columns) for _, _, columns in blocks)
    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = hl.page_size(page)
    margin, pad, gap, smallest, largest = 2.0, 1.0, 2.5, 4.0, 12.0
    small, note_gap, legend_pad = fontsize - 1, 4.0, _LEGEND_PAD * 25.4
    name_h, line_h = (1.3 * size * 25.4 / 72 for size in (fontsize, small))
    swatch_of = {n: colors[n] for n in names if n in colors} if score_block == "none" else {}
    indent = hl.SWATCH + 1.0 if swatch_of else 0.0  # the row names start after the swatch
    # Without the score block, a long name or subtitle wraps onto balanced lines, so
    # that the names take a quarter of the page at most, and a cell holds its lines.
    room = width / 4 - indent
    notes_of = {n: str(subtitles[n]) for n in names if subtitles and subtitles.get(n)}
    lines_of = {
        n: (
            _wrap_balanced(str(n), room, fontsize) if score_block == "none" else [str(n)],
            _wrap_balanced(notes_of[n], room, small) if n in notes_of else [],
        )
        for n in names
    }
    row_w = (
        indent
        + max(
            hl.text_width([t for head, _ in lines_of.values() for t in head], fontsize),
            hl.text_width([t for _, sub in lines_of.values() for t in sub] or [""], small),
        )
        + pad
    )
    if score_block == "none":
        rows_h = [len(head) * name_h + len(sub) * line_h for head, sub in lines_of.values()]
        smallest = max(smallest, *rows_h)
    column_hs = [hl.text_width([str(c) for c in cols], small) + pad for _, _, cols in blocks]
    title_line = 1.25 * fontsize * 25.4 / 72
    legend_w = min(50.0, width / 3)
    rule = (
        f"Bold: FDR < {alpha:g}. Grey: FDR ≥ {alpha:g}."
        if mark == "fade"
        else f"Box and bold: FDR < {alpha:g}."
    )
    notes = [rule]
    if outline:
        strongest = "largest |r|" if outline == 1 else f"{outline} largest |r|"
        notes.append(f"Frame: the {strongest} in each row.")
    if has_block and score_block == "halves":
        lower = "below it the changes" if has_change else "no change data below it"
        notes.append(f"{score_title}: above the diagonal at baseline, {lower}.")
    elif has_block:
        matrix = "at baseline" if score_block == "baseline" else "of the score changes"
        notes.append(f"{score_title}: the correlations {matrix}.")
    if has_block:
        diagonal = "its number of features" if sizes is not None else "its name"
        notes.append(f"The diagonal gives the colour of each score and {diagonal}.")
    framed: set[tuple[Any, Any, Any]] = set()  # the cells with the largest |r| of each row
    for score in names if outline else []:
        found = [
            (abs(cell_of[block, score, column][0]), block, column)
            for _, block, columns in blocks
            if block is not None
            for column in columns
            if np.isfinite(cell_of.get((block, score, column), (np.nan,))[0])
        ]
        found.sort(key=lambda item: -item[0])  # stable: a tie keeps the order of the columns
        framed |= {(block, score, column) for _, block, column in found[:outline]}

    norm = Normalize(-1.0, 1.0)

    def colour_bar(fig: Any, rect: tuple[float, float, float, float]) -> Any:
        bar = fig.add_axes(rect)
        fig.colorbar(
            ScalarMappable(norm=norm, cmap=DIVERGING_CMAP), cax=bar, orientation="horizontal"
        )
        if bar_subtitle:  # the subtitle over the bar, the bold title over the subtitle
            bar.set_title(
                bar_subtitle, fontsize=fontsize, fontweight="normal", loc="center", pad=2
            )
            bar.annotate(
                bar_label,
                xy=(0.5, 1.0),
                xycoords=bar.title,
                xytext=(0.0, 1.0),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="bold",
            )
        else:
            bar.set_title(bar_label, fontsize=fontsize, fontweight="bold", loc="center", pad=2)
        bar.tick_params(labelsize=small, length=2)
        return bar

    # The drawn box of the colour bar with its title and its tick labels.
    probe: Any = plt.figure(figsize=(width / 25.4, 100 / 25.4), dpi=dpi)  # the file dpi
    trial = colour_bar(probe, (0.3, 0.5, legend_w / width, 0.025))  # 2.5 mm high
    probe.canvas.draw()
    renderer = probe.canvas.get_renderer()
    frame, drawn = trial.get_window_extent(renderer), trial.get_tightbbox(renderer)
    to_mm = 25.4 / probe.dpi
    bar_left, bar_top = (frame.x0 - drawn.x0) * to_mm, (drawn.y1 - frame.y1) * to_mm
    bar_box_w, bar_box_h = drawn.width * to_mm, drawn.height * to_mm
    plt.close(probe)

    def legend_band(figure_w: float, band_left: float) -> tuple[list[str], float, bool]:
        """The note lines, the band height, and True when the notes stand beside the bar."""
        beside_w = figure_w - margin - band_left - bar_box_w - note_gap
        room, beside = (
            (beside_w, True) if beside_w >= 45.0 else (figure_w - margin - band_left, False)
        )
        lines = [line for note in notes for line in _wrap_mm(note, room, small)]
        if beside:
            return lines, max(bar_box_h, len(lines) * line_h), True
        return lines, bar_box_h + pad + len(lines) * line_h, False

    # Each block gets a slot that holds its cells and the widest word of its
    # title, which wraps to the slot and the gaps beside it.
    title_words = [
        max((hl.text_width([w], fontsize, bold=True) for w in str(title).split()), default=0.0)
        for title, _, _ in blocks
    ]

    def layout(cell: float) -> SimpleNamespace:
        """The sizes (mm) of the figure at a cell side of *cell* mm."""
        slots = [
            max(len(cols) * cell, word + pad - gap)
            for (_, _, cols), word in zip(blocks, title_words, strict=True)
        ]
        titles = [
            _wrap_balanced(title, slot + gap - pad, fontsize, bold=True)
            for (title, _, _), slot in zip(blocks, slots, strict=True)
        ]
        head_h = max(len(lines) for lines in titles) * title_line + pad + max(column_hs)
        content_w = row_w + sum(slots) + (len(blocks) - 1) * gap
        figure_w = width if fixed else min(width, max(content_w, bar_box_w) + 2 * margin)
        figure_w = max(figure_w, content_w + 2 * margin)
        content_left = (figure_w - content_w) / 2
        band_left = max(min(content_left, figure_w - margin - bar_box_w), margin)
        note_lines, band_h, beside = legend_band(figure_w, band_left)
        return SimpleNamespace(
            slots=slots,
            titles=titles,
            head_h=head_h,
            figure_w=figure_w,
            content_left=content_left,
            band_left=band_left,
            note_lines=note_lines,
            beside=beside,
            other_h=2 * margin + head_h + legend_pad + band_h,
        )

    # The cells shrink to fit the page; a narrower cell wraps the titles into
    # more lines, so the size comes from a few rounds.
    fixed_w = 2 * margin + row_w + (len(blocks) - 1) * gap
    cell = wanted = min(largest, (width - fixed_w) / n_columns)
    for _ in range(6):
        fit = layout(cell)
        extra = sum(fit.slots) - n_columns * cell  # the slot room beyond the cells
        wanted = min(largest, (width - fixed_w - extra) / n_columns)
        if limit is not None:
            wanted = min(wanted, (limit - fit.other_h) / k)
        if abs(max(wanted, smallest) - cell) < 0.01:
            break
        cell = max(wanted, smallest)
    fit = layout(cell)
    if wanted < smallest - 0.01:
        warnings.warn(
            f"The cells would be smaller than {smallest:g} mm, so the figure grows past the "
            "page; use fewer scores or variables, a larger page or a smaller fontsize.",
            stacklevel=2,
        )
    figure_w, needed_h = fit.figure_w, fit.other_h + k * cell
    figure_h = max(limit, needed_h) if fixed and limit is not None else needed_h
    fig = plt.figure(figsize=(figure_w / 25.4, figure_h / 25.4))
    value_size = min(fontsize - 1, 0.36 * cell * 72 / 25.4)

    top = (figure_h - needed_h) / 2 + margin + fit.head_h  # a fixed page centres
    x = fit.content_left + row_w
    for index, ((_, block, columns), slot) in enumerate(zip(blocks, fit.slots, strict=True)):
        w = len(columns) * cell
        left = x + (slot - w) / 2  # the cells in the middle of their slot
        ax = fig.add_axes(
            (left / figure_w, 1 - (top + k * cell) / figure_h, w / figure_w, k * cell / figure_h)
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
                            color=ink_on(face),
                        )
                    continue
                if block is None and score_block == "halves":
                    key = (SCORE_BLOCK, score, column) if j > i else (CHANGE_BLOCK, score, column)
                elif block is None:
                    key = (tree_block, score, column)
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
                            edgecolor=ink_on(face),
                            linewidth=0.9,
                        )
                    )
                if key in framed:  # a frame inside the cell, over the white edges
                    ax.add_patch(
                        Rectangle(
                            (j + 0.05, i + 0.05),
                            0.9,
                            0.9,
                            fill=False,
                            edgecolor=ink_on(face),
                            linewidth=1.5,
                            zorder=2,
                        )
                    )
                if values:
                    colour = ink_on(face) if significant or mark == "box" else grey_on(face)
                    weight = "bold" if significant else "normal"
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
        first = index == 0 and score_block != "none"  # else the names stand left with swatches
        ax.set_yticklabels([str(n) for n in names] if first else [], fontsize=fontsize)
        ax.tick_params(length=0, pad=2)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(  # one line for all titles, right above the tallest column names
            (x + slot / 2) / figure_w,
            1 - (top - max(column_hs) - pad) / figure_h,
            "\n".join(fit.titles[index]),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
        )
        x += slot + gap
    for i, score in enumerate(names if score_block == "none" else []):
        head, sub = lines_of[score]
        lines = [(t, fontsize, "black", name_h) for t in head]
        lines += [(t, small, "0.25", line_h) for t in sub]
        y = top + (i + 0.5) * cell - sum(h for *_, h in lines) / 2  # around the middle
        if score in swatch_of:  # on the first line of the name
            fig.patches.append(
                Rectangle(
                    (fit.content_left / figure_w, 1 - (y + name_h / 2 + hl.SWATCH / 2) / figure_h),
                    hl.SWATCH / figure_w,
                    hl.SWATCH / figure_h,
                    transform=fig.transFigure,
                    facecolor=swatch_of[score],
                    edgecolor=outline_color(swatch_of[score]),
                    linewidth=0.4,
                )
            )
        for text, size, colour, h in lines:
            fig.text(
                (fit.content_left + indent) / figure_w,
                1 - (y + h / 2) / figure_h,
                text,
                ha="left",
                va="center",
                fontsize=size,
                color=colour,
            )
            y += h

    # The legend band, a fixed gap under the cells: the colour bar, then the notes
    # beside it when they fit there, else under it.
    band_top = top + k * cell + legend_pad
    colour_bar(
        fig,
        (
            (fit.band_left + bar_left) / figure_w,
            1 - (band_top + bar_top + 2.5) / figure_h,
            legend_w / figure_w,
            2.5 / figure_h,
        ),
    )
    if fit.beside:
        note_x, note_y = fit.band_left + bar_box_w + note_gap, band_top
    else:
        note_x, note_y = fit.band_left, band_top + bar_box_h + pad
    for line_number, line in enumerate(fit.note_lines):
        fig.text(
            note_x / figure_w,
            1 - (note_y + line_number * line_h) / figure_h,
            line,
            ha="left",
            va="top",
            fontsize=fontsize - 1,
        )
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig
