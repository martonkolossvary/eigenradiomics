"""The page layout of the clustered heatmap: every part has a fixed place in millimetres.

Rules:

- The heatmap is square. Its side is the width that the fixed parts leave.
- Left of the heatmap: the tree (14% of the heatmap side) and the module strip.
  The top strips have the thickness of the module strip.
- Right of the heatmap: the feature names (up to 40 features), then the panel,
  one column per variable and an empty column between groups.
- Below the heatmap: the bottom tracks (11% of the heatmap side, 10 to 16 mm),
  or colour rows of 2.5 mm each. The rotated variable names of the panel use
  the same band.
- All row titles (top strips and bottom tracks) end on one vertical line.
- All legends sit in one band at the bottom, from the left edge of the tree (or
  of the row titles, when they reach further) to the right edge of the plots.
  The blocks of a row spread over the full width, and they wrap to a new row
  when the width is too small. The scales of the colour rows stay together.
- A colour bar title stands centred over its bar; a title wider than the bar
  widens its block, and a very long one wraps.
- The page width is fixed. Above the height limit of the page, the heatmap
  shrinks and the parts are centred across the width. A fixed page also
  centres them down the height. The text stays 7 pt on every page.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from matplotlib.ticker import MaxNLocator

#: Page presets: width (mm), height limit (mm), and whether the page has a fixed height.
PAGES: dict[str, tuple[float, float, bool]] = {
    "full": (180.0, 170.0, False),  # full-width journal figure
    "one-and-half": (120.0, 170.0, False),  # 1.5 columns
    "a4-text": (160.0, 240.0, False),  # the text width of an A4 page
    "a5-landscape": (210.0, 148.0, True),  # A5 landscape, edge to edge
}

MARGIN = 2.0
FONT = 7.0  # every text except the title (pt)
TITLE_FONT = 8.0
STRIP = 2.5  # module strip width = top strip height
GAP = 0.8  # tree to strip, strip to heatmap, strip to strip
TREE = 0.14  # tree width, share of the heatmap side
PANEL_GAP = 2.5  # heatmap (or feature names) to the panel
PANEL_CELL = 3.0  # one panel column
PANEL_CELL_MIN = 2.4
PANEL_SHARE = 0.35  # the panel may take this share of the page width
TRACK = 0.11  # bottom track height, share of the heatmap side
TRACK_MIN = 10.0
TRACK_MAX = 16.0
TRACK_GAP = 1.5
COLOR_ROW = 2.5  # one colour row of a bottom track
LEGEND_GAP = 0.12 * 25.4  # from the lowest text of the plots to the legend band (3 mm)
TICK_OVER = 0.58 * 7.0 * 25.4 / 72  # the half of a 7 pt tick label under its tick
SWATCH = 2.2
ROW_PITCH = 3.0  # one legend row
CBAR_LENGTH = 32.0
CBAR_THICKNESS = 2.2
CBAR_TITLE = 1.5 * CBAR_LENGTH  # a longer colour bar title wraps
BLOCK_GAP = 4.0
COLUMN_GAP = 2.0  # between the columns of a swatch block
ROW_GAP = 3.0  # between legend rows
LEGEND_ROWS = 4  # rows of a swatch block before a new column starts
LEGEND_ITEMS = 12  # more entries: "+ k more"
EDGE_LIMIT = 12  # module edges only up to this many modules
LABEL_LIMIT = 40  # feature names up to this many features
NAME_ROW = 2.6  # feature names need rows at least this high (the box of 7 pt text)
TITLE_GAP = 1.0  # between two group titles
MM_PER_PT = 25.4 / 72.0
MINUS = "\N{MINUS SIGN}"


def line_height(points: float = FONT) -> float:
    """Return the height of one text line in mm."""
    return points * 1.25 * MM_PER_PT


def text_width(labels: Sequence[Any], points: float = FONT, bold: bool = False) -> float:
    """Return the width in mm of the widest line of *labels*."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    lines = [line for label in labels for line in str(label).split("\n") if line]
    if not lines:
        return 0.0
    measure = TextToPath()
    font = FontProperties(size=points, weight="bold" if bold else "normal")
    widths = [measure.get_text_width_height_descent(line, font, ismath=False)[0] for line in lines]
    return max(widths) * MM_PER_PT


def balanced_wrap(text: str, room: float, points: float = FONT, bold: bool = False) -> list[str]:
    """Wrap *text* into lines of at most *room* mm and of about equal length."""
    lines = wrap(text, room, points, bold)
    if len(lines) > 1:  # the narrowest width with the same number of lines
        low = text_width(str(text).split(), points, bold)
        for _ in range(12):
            middle = (low + room) / 2
            fits = len(wrap(text, middle, points, bold)) <= len(lines)
            low, room = (low, middle) if fits else (middle, room)
        lines = wrap(text, room, points, bold)
    return lines


def wrap(text: str, width: float, points: float = FONT, bold: bool = False) -> list[str]:
    """Wrap *text* at spaces into lines of at most *width* mm (a long word keeps its line)."""
    lines: list[str] = []
    for part in str(text).split("\n"):
        current = ""
        for word in part.split():
            trial = f"{current} {word}".strip()
            if current and text_width([trial], points, bold) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
    return lines


def format_ticks(values: Sequence[float], fixed: bool) -> list[str]:
    """Format tick values with a true minus sign.

    ``fixed=True`` gives all values the same number of decimals (the fewest that
    keep them apart), as Matplotlib does; otherwise each value gets its own.
    """
    values = [float(v) for v in values]
    if not fixed:
        texts = [f"{v:g}" for v in values]
    else:
        decimals = 0
        while decimals < 8 and any(abs(v - round(v, decimals)) > 1e-9 for v in values):
            decimals += 1
        texts = [f"{v:.{decimals}f}" for v in values]
    texts = [text[1:] if text.startswith("-") and float(text) == 0 else text for text in texts]
    return [text.replace("-", MINUS) for text in texts]


def track_scale(
    values: np.ndarray, symmetric: bool, reference: float | None
) -> tuple[tuple[float, float], list[float], list[str]]:
    """Return the y limits, the tick values and the tick labels of a bottom track."""
    finite = values[np.isfinite(values)]
    ref = [] if reference is None else [abs(reference) if symmetric else reference]
    if symmetric:
        top = max([float(np.abs(finite).max()) if finite.size else 0.0, *ref])
        top = 1.05 * top if top > 0 else 1.0
        limits = (-top, top)
    else:
        low = min([0.0, float(finite.min()) if finite.size else 0.0, *ref])
        high = max([0.0, float(finite.max()) if finite.size else 0.0, *ref])
        pad = 0.05 * (high - low)
        limits = (low - pad if low < 0 else 0.0, high + pad if high > 0 else 0.0)
        if limits[0] == limits[1]:
            limits = (0.0, 1.0)
    ticks = MaxNLocator(nbins=4, symmetric=symmetric, min_n_ticks=3).tick_values(*limits)
    ticks = [float(t) for t in ticks if limits[0] - 1e-12 <= t <= limits[1] + 1e-12]
    return limits, ticks, format_ticks(ticks, fixed=True)


@dataclass
class Block:
    """One legend block: a colour bar or a list of swatches."""

    kind: str  # "colorbar" or "swatches"
    title: str
    items: list[tuple[str, Any]] = field(default_factory=list)  # swatches: (label, colour)
    cmap: Any = None
    ticks: list[float] = field(default_factory=list)
    tick_labels: list[str] = field(default_factory=list)
    vmin: float = 0.0
    vmax: float = 1.0
    lines: list[str] = field(default_factory=list)  # a colour bar: the lines of the title
    group: str | None = None  # the blocks of one group stay together in one row
    no_value: bool = False  # a colour bar: add a "No value" swatch
    fade: str | None = None  # a colour bar: add a swatch of the pale scale with this label
    fade_white: float = 0.0  # the share of white in the pale scale
    anchor: str | None = None  # "panel": a lone block in its row stands under the panel
    rows: int = 1
    col_w: float = 0.0  # swatches: one column with its gap
    bar_x: float = 0.0  # colour bar: the left end of the bar, from the block edge
    w: float = 0.0
    h: float = 0.0


def colorbar_block(
    title: str,
    cmap: Any,
    vmin: float,
    vmax: float,
    *,
    no_value: bool = False,
    anchor: str | None = None,
    fade: str | None = None,
    fade_white: float = 0.0,
    open_ends: tuple[bool, bool] = (False, False),
    group: str | None = None,
) -> Block:
    """Return a colour bar block with five ticks; the tick text may reach past the bar ends.

    The title stands centred over the bar: a title wider than the bar widens the
    block, and a title wider than 1.5 bars wraps into lines of about equal
    length. *fade* adds a swatch of the scale mixed with a share *fade_white* of
    white, with this label. An open end (values past it get the end colour)
    writes "≤" or "≥" before its end tick.
    """
    ticks = [
        float(t)
        for t in MaxNLocator(nbins=4).tick_values(vmin, vmax)
        if vmin - 1e-9 <= t <= vmax + 1e-9
    ]
    labels = format_ticks(ticks, fixed=False)
    if ticks and open_ends[0] and abs(ticks[0] - vmin) < 1e-9:
        labels[0] = "≤" + labels[0]
    if ticks and open_ends[1] and abs(ticks[-1] - vmax) < 1e-9:
        labels[-1] = "≥" + labels[-1]
    left = text_width(labels[:1]) / 2
    right = text_width(labels[-1:]) / 2
    lines = balanced_wrap(title, CBAR_TITLE, bold=True)
    title_w = text_width(lines, bold=True)
    centre = max(title_w / 2, left + CBAR_LENGTH / 2)  # the bar centre, from the block edge
    bar_x = centre - CBAR_LENGTH / 2
    width = max(centre + title_w / 2, bar_x + CBAR_LENGTH + right)
    height = len(lines) * line_height() + 0.6 + CBAR_THICKNESS + 0.6 + line_height()
    for entry in [fade, "No value" if no_value else None]:  # swatch rows under the bar
        if entry:
            width = max(width, bar_x + SWATCH + 1.0 + text_width([entry]))
            height += ROW_PITCH
    return Block(
        "colorbar",
        title,
        cmap=cmap,
        ticks=ticks,
        tick_labels=labels,
        vmin=vmin,
        vmax=vmax,
        no_value=no_value,
        lines=lines,
        group=group,
        fade=fade,
        fade_white=fade_white,
        anchor=anchor,
        bar_x=bar_x,
        w=width,
        h=height,
    )


def swatch_block(
    title: str, items: list[tuple[str, Any]], max_width: float, keep_last: bool = False
) -> Block:
    """Return a block of swatches in balanced columns (6 items: 2 columns of 3).

    More than ``LEGEND_ITEMS`` entries end with "+ k more"; with *keep_last*, the
    last entry (the unassigned label) stays after it.
    """
    if len(items) > LEGEND_ITEMS:
        tail = items[-1:] if keep_last else []
        head = items[: LEGEND_ITEMS - 1 - len(tail)]
        items = [*head, (f"+ {len(items) - len(head) - len(tail)} more", None), *tail]
    label_w = text_width([label for label, _ in items])
    col_w = SWATCH + 1.0 + label_w
    cols = math.ceil(len(items) / LEGEND_ROWS)
    cols = max(1, min(cols, int((max_width + COLUMN_GAP) // (col_w + COLUMN_GAP))))
    rows = math.ceil(len(items) / cols)
    width = max(cols * col_w + (cols - 1) * COLUMN_GAP, text_width([title], bold=True))
    height = line_height() + 0.6 + rows * ROW_PITCH
    return Block(
        "swatches", title, items=items, rows=rows, col_w=col_w + COLUMN_GAP, w=width, h=height
    )


def page_size(page: Any) -> tuple[float, float | None, bool]:
    """Return the width, the height limit and the fixed-page flag of *page*.

    *page* is a preset name, a width in mm (no height limit), or a
    ``(width, height)`` pair in mm (a fixed page).
    """
    if isinstance(page, str):
        if page not in PAGES:
            raise ValueError(f"page must be one of {sorted(PAGES)}, a width or (width, height).")
        return PAGES[page]
    if isinstance(page, (int, float)):
        width, height, fixed = float(page), None, False
    else:
        width, height = (float(value) for value in page)
        fixed = True
    if width < 60 or (height is not None and height < 40):
        raise ValueError("A page must be at least 60 mm wide and 40 mm high.")
    return width, height, fixed


def row_height(names: Sequence[Any]) -> float:
    """Return the height of one colour row: 2.5 mm, and a line more for each line of a name."""
    tallest = max([1, *(len(str(name).split("\n")) for name in names)])
    return COLOR_ROW + (tallest - 1) * 1.2 * FONT * MM_PER_PT


def place_titles(
    titles: Sequence[tuple[str, int, int]], cell: float, left_bound: float
) -> list[tuple[list[str], float, float]]:
    """Place the group titles of the panel so that they never overlap.

    Each title is ``(text, first column, last column)``. A title wider than its
    columns and the gap columns next to them (at least 20 mm) wraps at spaces,
    into lines of about equal length. Titles that still overlap move apart as
    little as possible (a cluster of titles centres on the mean of their wanted
    centres), and no title starts left of *left_bound*.

    Returns
    -------
    list of (lines, width, centre)
        The centre in mm from the left edge of the panel.
    """
    placed: list[tuple[list[str], float, float]] = []
    for text, first, last in titles:
        lines = balanced_wrap(text, max((last - first + 3) * cell - TITLE_GAP, 20.0))
        placed.append((lines, text_width(lines), (first + last + 1) / 2 * cell))
    widths = [width for _, width, _ in placed]
    wanted = [centre for _, _, centre in placed]
    clusters: list[list[int]] = []
    starts: list[float] = []

    def span(members: list[int]) -> float:
        return sum(widths[i] for i in members) + TITLE_GAP * (len(members) - 1)

    def best_start(members: list[int]) -> float:
        offsets, x = [], 0.0
        for i in members:
            offsets.append(x + widths[i] / 2)
            x += widths[i] + TITLE_GAP
        return max(
            left_bound,
            float(np.mean([wanted[i] - o for i, o in zip(members, offsets, strict=True)])),
        )

    for index in range(len(placed)):
        clusters.append([index])
        starts.append(best_start([index]))
        while len(clusters) > 1 and starts[-2] + span(clusters[-2]) + TITLE_GAP > starts[-1]:
            merged = clusters[-2] + clusters.pop()
            starts.pop()
            clusters[-1] = merged
            starts[-1] = best_start(merged)
    centres: list[float] = []
    for members, start in zip(clusters, starts, strict=True):
        x = start
        for i in members:
            centres.append(x + widths[i] / 2)
            x += widths[i] + TITLE_GAP
    return [
        (lines, width, centre) for (lines, width, _), centre in zip(placed, centres, strict=True)
    ]


@dataclass
class Parts:
    """The measured parts of one figure (all sizes in mm)."""

    title: str | None
    has_tree: bool
    has_strip: bool
    strip_titles: list[str]
    track_titles: list[str]  # one per bottom track ("" for a track of colour rows)
    track_tick_w: float
    panel_cols: int  # 0: no panel
    panel_cell: float
    panel_name_w: float  # the longest rotated variable name
    group_titles: list[tuple[list[str], float, float]]
    name_w: float  # the widest feature name (0: no names)
    blocks: list[Block]
    low_tick: float = 0.0  # the lowest tick of the last track, as a share of its height
    track_rows: list[list[str]] = field(default_factory=list)  # each track: its row names

    @property
    def rows_of(self) -> list[list[str]]:
        """The row names of each bottom track ([] for a bar track)."""
        return self.track_rows or [[] for _ in self.track_titles]

    @property
    def bar_titles(self) -> list[str]:
        return [t for t, rows in zip(self.track_titles, self.rows_of, strict=True) if not rows]

    @property
    def panel_w(self) -> float:
        return self.panel_cols * self.panel_cell

    @property
    def overhang(self) -> float:
        """The part of the group titles right of the panel."""
        ends = [centre + width / 2 for _, width, centre in self.group_titles]
        return max([0.0, *ends]) - self.panel_w if ends and max(ends) > self.panel_w else 0.0

    @property
    def title_lines(self) -> int:
        return max([1, *(len(lines) for lines, _, _ in self.group_titles)])


@dataclass
class Layout:
    """The boxes ``(x, y, w, h)`` in mm, with y down from the top edge of the page."""

    boxes: dict[str, tuple[float, float, float, float]]
    width: float
    height: float
    side: float  # the heatmap side
    title_right: float  # the row titles end here
    group_y: float  # the centre line of the last line of the group titles
    content_right: float


def compute_layout(
    parts: Parts,
    width: float,
    side: float | None = None,
    x_shift: float = 0.0,
    y_shift: float = 0.0,
) -> Layout:
    """Return the boxes of every part; *side* fixes the heatmap side."""
    m, line = MARGIN, line_height()
    row_names = [name for rows in parts.rows_of for name in rows]
    titles = parts.strip_titles + parts.bar_titles + row_names
    title_pad = parts.track_tick_w + 2.0 if parts.bar_titles else 1.0
    title_col = text_width(titles) + title_pad if titles else 0.0
    gutter = parts.name_w + 1.0 if parts.name_w else 0.0
    panel_w = parts.panel_w
    right = (PANEL_GAP + panel_w + parts.overhang if parts.panel_cols else 0.0) + gutter + m
    fixed = (GAP if parts.has_tree else 0.0) + (STRIP + GAP if parts.has_strip else 0.0)
    share = TREE if parts.has_tree else 0.0
    if side is None:
        side = (width - m - right - fixed) / (1.0 + share)
        if fixed + share * side < title_col:  # the row titles need more room than the tree
            side = width - m - right - title_col
    left = max(fixed + share * side, title_col)
    x_heat = m + x_shift + left
    x_panel = x_heat + side + gutter + PANEL_GAP
    boxes: dict[str, tuple[float, float, float, float]] = {}

    y = m + y_shift
    if parts.title:
        boxes["title"] = (m + x_shift, y, width - 2 * (m + x_shift), line_height(TITLE_FONT))
        y += line_height(TITLE_FONT) + 1.5
    groups = bool(parts.group_titles)
    n_lines = parts.title_lines if groups else 0
    if parts.strip_titles:
        # The group titles end on the line of the last top strip; lines above it
        # may need more room than the strips above give.
        above = (len(parts.strip_titles) - 1) * (STRIP + GAP) + STRIP / 2
        y += max(0.0, (n_lines - 0.5) * line + 0.3 - above)
        for index, _ in enumerate(parts.strip_titles):
            boxes[f"top{index}"] = (x_heat, y, side, STRIP)
            y += STRIP + GAP
        group_y = boxes[f"top{len(parts.strip_titles) - 1}"][1] + STRIP / 2
    elif groups:
        group_y = y + (n_lines - 0.5) * line
        y += n_lines * line + GAP
    else:
        group_y = y
    if groups:
        top = group_y - (n_lines - 0.5) * line
        first = min(0.0, *(centre - width / 2 for _, width, centre in parts.group_titles))
        span = panel_w + parts.overhang - first
        boxes["group_titles"] = (x_panel + first, top, span, n_lines * line)

    y_heat = y
    boxes["heat"] = (x_heat, y_heat, side, side)
    if parts.has_strip:
        boxes["strip"] = (x_heat - GAP - STRIP, y_heat, STRIP, side)
    if parts.has_tree:
        tree_w = share * side
        x_tree = x_heat - (GAP + STRIP if parts.has_strip else 0.0) - GAP - tree_w
        boxes["tree"] = (x_tree, y_heat, tree_w, side)
    if parts.panel_cols:
        boxes["panel"] = (x_panel, y_heat, panel_w, side)

    y = y_heat + side
    track_h = float(np.clip(TRACK * side, TRACK_MIN, TRACK_MAX))
    tallest = max([0, *(len(str(t).split("\n")) for t in parts.bar_titles)])
    track_h = max(track_h, tallest * line + 0.5)
    # The drawn extent under the heatmap: the tracks (with the half of the
    # lowest tick label), then the feature names (1 pt from their axes).
    under_heat, track_y = 0.0, y + TRACK_GAP
    for index, track_names in enumerate(parts.rows_of):
        h = len(track_names) * row_height(track_names) if track_names else track_h
        boxes[f"track{index}"] = (x_heat, track_y, side, h)
        under_heat = track_y + h - y
        track_y += h + TRACK_GAP
    names_h = parts.name_w + MM_PER_PT if parts.name_w else 0.0
    last_bar = bool(parts.rows_of) and not parts.rows_of[-1]
    tick_h = max(TICK_OVER - parts.low_tick * track_h, 0.0) if last_bar else 0.0
    under_heat += max(names_h, tick_h)
    under_panel = parts.panel_name_w + 1.5 * MM_PER_PT if parts.panel_cols else 0.0
    y += max(under_heat, under_panel) + LEGEND_GAP

    # The legend band: from the left edge of the tree (or of the row titles) to
    # the right edge of the plots.
    x0 = min(box[0] for key, box in boxes.items() if key in ("tree", "strip", "heat"))
    if titles:
        x0 = min(x0, x_heat - title_col)
    x_max = (x_panel + panel_w + parts.overhang) if parts.panel_cols else x_heat + side + gutter
    # Consecutive blocks of one group form one unit, BLOCK_GAP apart; a unit wider
    # than the band falls apart into single blocks.
    blocks = parts.blocks
    units: list[list[int]] = []
    for index, block in enumerate(blocks):
        if units and block.group is not None and blocks[units[-1][-1]].group == block.group:
            units[-1].append(index)
        else:
            units.append([index])

    def unit_width(unit: list[int]) -> float:
        return sum(blocks[i].w for i in unit) + BLOCK_GAP * (len(unit) - 1)

    units = [
        part
        for unit in units
        for part in ([unit] if x0 + unit_width(unit) <= x_max else [[i] for i in unit])
    ]
    rows: list[list[list[int]]] = []
    current: list[list[int]] = []
    used = 0.0
    for unit in units:
        need = unit_width(unit) if not current else used + BLOCK_GAP + unit_width(unit)
        if current and x0 + need > x_max:
            rows.append(current)
            current, need = [], unit_width(unit)
        current.append(unit)
        used = need
    if current:
        rows.append(current)
    for row in rows:
        spread = (x_max - x0 - sum(map(unit_width, row))) / (len(row) - 1) if len(row) > 1 else 0.0
        x = x0
        if len(row) == 1 and len(row[0]) == 1 and blocks[row[0][0]].anchor == "panel":
            x = max(x0, x_max - blocks[row[0][0]].w)  # a lone panel scale under the panel
        row_h = 0.0
        for unit in row:
            for i in unit:
                boxes[f"legend{i}"] = (x, y, blocks[i].w, blocks[i].h)
                x += blocks[i].w + BLOCK_GAP
                row_h = max(row_h, blocks[i].h)
            x += max(BLOCK_GAP, spread) - BLOCK_GAP
        y += row_h + ROW_GAP
    y += m - (ROW_GAP if rows else 0.0)
    return Layout(boxes, width, y, side, x_heat - title_pad, group_y, x_max)


def fit_layout(parts: Parts, page: Any) -> Layout:
    """Fit the layout to the page.

    Above the height limit, the heatmap shrinks (bisection). A page with a fixed
    size keeps its width and height and centres the parts; on any other page the
    figure is then as wide as its parts, so that no white margin stays.
    """
    width, limit, fixed = page_size(page)
    layout = compute_layout(parts, width)
    if layout.side < 5.0:
        raise ValueError(
            f"A page {width:.0f} mm wide leaves no room for the heatmap. Use a wider page, "
            "or a panel with fewer variables."
        )
    side, shift = layout.side, 0.0
    if limit is not None and layout.height > limit:
        low, high = 10.0, side
        for _ in range(40):
            middle = (low + high) / 2
            fits = compute_layout(parts, width, side=middle).height <= limit
            low, high = (middle, high) if fits else (low, middle)
        side = low
        layout = compute_layout(parts, width, side=side)
        if fixed:
            shift = max(0.0, (width - MARGIN - layout.content_right) / 2)
            layout = compute_layout(parts, width, side=side, x_shift=shift)
        else:
            title_w = text_width([parts.title], TITLE_FONT, bold=True) if parts.title else 0.0
            narrow = max(layout.content_right + MARGIN, title_w + 2 * MARGIN)
            layout = compute_layout(parts, min(width, narrow), side=side)
        if layout.height > limit + 0.01:
            warnings.warn(
                f"The figure needs {layout.height:.0f} mm of height; the page allows "
                f"{limit:.0f} mm. Use a larger page, or fewer legend entries.",
                UserWarning,
                stacklevel=3,
            )
    if fixed and limit is not None and layout.height < limit:
        offset = (limit - layout.height) / 2
        layout = compute_layout(parts, width, side=side, x_shift=shift, y_shift=offset)
        layout.height = limit
    if layout.side < 30.0:
        warnings.warn(
            f"The heatmap is only {layout.side:.0f} mm wide on this page. Use a wider page, "
            "or a panel with fewer variables.",
            UserWarning,
            stacklevel=3,
        )
    return layout
