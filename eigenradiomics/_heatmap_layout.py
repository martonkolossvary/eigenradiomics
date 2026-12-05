"""The page layout of the clustered heatmap: every part has a fixed place in millimetres.

Rules:

- The heatmap is square. Its side is the width that the fixed parts leave.
- Left of the heatmap: the tree (14% of the heatmap side) and the module strip.
  The top strips have the thickness of the module strip.
- Right of the heatmap: the feature names (up to 40 features), then the panel,
  one column per variable and an empty column between groups.
- Below the heatmap: the bottom tracks (11% of the heatmap side, 10 to 16 mm),
  or colour rows of 2.5 mm each. Consecutive tracks of colour rows join into
  one block, with no gap and one row pitch. The rotated variable names of the
  panel use the same band.
- All row titles (top strips and bottom tracks) end on one vertical line.
- All legends sit in one band at the bottom, from the left edge of the tree (or
  of the row titles, when they reach further) to the right edge of the plots,
  in one row: the colour bars get shorter (32 mm down to 18 mm, with fewer
  ticks) and the swatch blocks take fewer columns until the row fits. Only
  then a second row follows, with a warning. The blocks share the free room
  of the row evenly; the scales of the colour rows stay together, 4 mm apart.
- Every legend block has a bold title and an optional subtitle in normal
  weight. A title "Title (unit)" without a subtitle splits into the two. In a
  row of the band, the titles end on one baseline and the subtitles start on
  the next line, so the bars and the swatches start at one height. A long
  title or subtitle wraps. A colour bar heading stands centred over its bar;
  a line longer than the bar widens its block.
- Consecutive scales of colour rows with one title share it, centred over
  their bars. One block shows the pale marks: one line for each faded track,
  with a full and a pale bar, or with the pale scale of the rows.
- Two gaps: 0.8 mm between the heatmap and the parts that annotate its rows or
  columns (tree, module strip, top strips), and 2 mm between two plots (the
  panel, the bottom tracks) and under the title.
- The page width is fixed. Above the height limit of the page, the heatmap
  shrinks and the parts are centred across the width. A fixed page also
  centres them down the height. The text stays 7 pt (the title 9 pt) on every page.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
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
TITLE_FONT = 9.0
STRIP = 2.5  # module strip width = top strip height
GAP = 0.8  # tree to strip, strip to heatmap, strip to strip
PLOT_GAP = 2.0  # between two plots: heatmap and panel, heatmap and tracks, two tracks
TREE = 0.14  # tree width, share of the heatmap side
PANEL_GAP = PLOT_GAP  # heatmap (or feature names) to the panel
PANEL_CELL = 3.0  # one panel column
PANEL_CELL_MIN = 2.4
PANEL_SHARE = 0.35  # the panel may take this share of the page width
TRACK = 0.11  # bottom track height, share of the heatmap side
TRACK_MIN = 10.0
TRACK_MAX = 16.0
TRACK_GAP = PLOT_GAP
COLOR_ROW = 2.5  # one colour row of a bottom track
LEGEND_GAP = 0.12 * 25.4  # from the lowest text of the plots to the legend band (3 mm)
TICK_OVER = 0.58 * 7.0 * 25.4 / 72  # the half of a 7 pt tick label under its tick
SWATCH = 2.2
ROW_PITCH = 3.0  # one legend row
CBAR_LENGTH = 32.0
CBAR_MIN = 18.0  # the shortest colour bar, for a legend band in one row
CBAR_STEP = 2.0
CBAR_THICKNESS = 2.2
BLOCK_GAP = 4.0
COLUMN_GAP = 2.0  # between the columns of a swatch block
ROW_GAP = LEGEND_GAP  # between legend rows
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


def _font() -> tuple[Any, ...]:
    """The active font settings (they key the caches of the text measures)."""
    from matplotlib import rcParams

    return (tuple(rcParams["font.family"]), tuple(rcParams["font.sans-serif"]))


def text_width(labels: Sequence[Any], points: float = FONT, bold: bool = False) -> float:
    """Return the width in mm of the widest line of *labels*."""
    lines = [line for label in labels for line in str(label).split("\n") if line]
    if not lines:
        return 0.0
    return max(_line_width(line, points, bold, _font()) for line in lines)


def ascent(points: float = FONT, bold: bool = False) -> float:
    """Return the height in mm of the tallest common glyphs above their baseline.

    A line of text on the grid of the layout has its baseline this far under the
    top of the line, so that a bar or a bracket ends at the top.
    """
    return _lp_ascent(points, bold, _font())


@lru_cache(maxsize=64)
def _lp_ascent(points: float, bold: bool, font: tuple[Any, ...]) -> float:
    """The height in mm of the tallest common glyphs above their baseline in the active font."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    properties = FontProperties(size=points, weight="bold" if bold else "normal")
    sample = "lp|()"  # the tallest common glyphs: a bar and the brackets
    measure = TextToPath().get_text_width_height_descent
    _, height, descent = measure(sample, properties, ismath=False)
    return float(height - descent) * MM_PER_PT


@lru_cache(maxsize=8192)
def _line_width(line: str, points: float, bold: bool, font: tuple[Any, ...]) -> float:
    """The width in mm of one line in the active font (*font* keys the cache)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    properties = FontProperties(size=points, weight="bold" if bold else "normal")
    ismath = line.count("$") >= 2 and line.count("$") % 2 == 0  # math text, such as -log10 p
    width = TextToPath().get_text_width_height_descent(line, properties, ismath=ismath)[0]
    return float(width) * MM_PER_PT


def balanced_wrap(
    text: str | Sequence[str], room: float, points: float = FONT, bold: bool = False
) -> list[str]:
    """Wrap *text* into lines of at most *room* mm and of about equal length.

    A sequence of parts wraps only between the parts, so each part stays whole.
    """
    lines = wrap(text, room, points, bold)
    if len(lines) > 1:  # the narrowest width with the same number of lines
        low = text_width(_words(text) if isinstance(text, str) else list(text), points, bold)
        for _ in range(12):
            middle = (low + room) / 2
            fits = len(wrap(text, middle, points, bold)) <= len(lines)
            low, room = (low, middle) if fits else (middle, room)
        lines = wrap(text, room, points, bold)
    return lines


def _words(text: str) -> list[str]:
    """The words of *text*; a term between two bars, such as "|Spearman r|", is one word."""
    return re.findall(r"\|[^|\n]*\||\S+", text)


def wrap(
    text: str | Sequence[str], width: float, points: float = FONT, bold: bool = False
) -> list[str]:
    """Wrap *text* at spaces into lines of at most *width* mm (a long word keeps its line).

    A sequence of parts wraps only between the parts.
    """
    lines: list[str] = []
    for part in str(text).split("\n") if isinstance(text, str) else [None]:
        current = ""
        for word in _words(part) if part is not None else list(text):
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
class PaleBars:
    """The swatch of pale bars: a full bar and a pale bar of one colour, side by side."""

    color: Any
    white: float  # the share of white in the pale bar


@dataclass
class PaleCells:
    """The swatch of pale cells: the scale of a track of colour rows, mixed with white."""

    cmap: Any
    white: float


def split_title(label: Any, subtitle: str | None = None) -> tuple[str, str | None]:
    """Return the title and the subtitle of a legend block.

    A label "Title (unit)" without a subtitle splits into the title and the
    subtitle "unit" (the brackets that close the label, which may hold more
    brackets); a given subtitle wins.
    """
    text = str(label)
    if subtitle is None and text.endswith(")"):
        depth = 0
        for start in range(len(text) - 1, -1, -1):  # the bracket that opens the last one
            depth += (text[start] == ")") - (text[start] == "(")
            if depth == 0:
                break
        head, unit = text[:start], text[start + 1 : -1]
        if depth == 0 and head.endswith(" ") and head.strip() and unit.strip():
            return head.rstrip(), unit
    return text, subtitle


@dataclass
class Block:
    """One legend block: a bold title, a subtitle, then a colour bar or a list of swatches."""

    kind: str  # "colorbar" or "swatches"
    title: str
    # The subtitle, in normal weight: a unit or the rows (a tuple: parts that stay whole).
    subtitle: str | tuple[str, ...] | None = None
    items: list[tuple[str, Any]] = field(default_factory=list)  # swatches: (label, colour)
    cmap: Any = None
    ticks: list[float] = field(default_factory=list)
    tick_labels: list[str] = field(default_factory=list)
    vmin: float = 0.0
    vmax: float = 1.0
    lines: list[str] = field(default_factory=list)  # the lines of the title
    sublines: list[str] = field(default_factory=list)  # the lines of the subtitle
    share: str | None = None  # consecutive blocks with one share key get one title over them
    shared: int = 0  # the first block of a shared title: its number of blocks; -1: under one
    group: str | None = None  # the blocks of one group stay together in one row
    no_value: bool = False  # a colour bar: add a "No value" swatch
    anchor: str | None = None  # "panel": a lone block in its row stands under the panel
    open_ends: tuple[bool, bool] = (False, False)
    length: float = CBAR_LENGTH  # a colour bar: the length of the bar
    per_column: int = LEGEND_ROWS  # swatches: the rows of one column
    max_width: float = math.inf  # swatches: the widest block
    rows: int = 1
    col_x: list[float] = field(default_factory=list)  # swatches: the left edge of each column
    bar_x: float = 0.0  # colour bar: the left end of the bar, from the block edge
    w: float = 0.0
    body_h: float = 0.0  # the height under the title and the subtitle

    @property
    def title_lines(self) -> int:
        return len(self.lines)

    @property
    def subtitle_lines(self) -> int:
        return len(self.sublines)

    @property
    def h(self) -> float:
        """The height of the block alone: its title, its subtitle and its body."""
        return (self.title_lines + self.subtitle_lines) * line_height() + 0.6 + self.body_h

    def resized(self, length: float, per_column: int) -> Block:
        """Return this block with a colour bar of *length* mm, or *per_column* swatch rows."""
        if self.kind == "colorbar":
            return colorbar_block(
                self.title,
                self.cmap,
                self.vmin,
                self.vmax,
                subtitle=self.subtitle,
                no_value=self.no_value,
                anchor=self.anchor,
                open_ends=self.open_ends,
                group=self.group,
                share=self.share,
                length=length,
            )
        return swatch_block(
            self.title, self.items, self.max_width, per_column=per_column, subtitle=self.subtitle
        )


def _bar_ticks(
    vmin: float, vmax: float, length: float, open_ends: tuple[bool, bool]
) -> tuple[list[float], list[str]]:
    """Return up to five ticks of a colour bar: as many as fit it without touching."""
    for nbins in (4, 3, 2, 1):
        ticks = [
            float(t)
            for t in MaxNLocator(nbins=nbins).tick_values(vmin, vmax)
            if vmin - 1e-9 <= t <= vmax + 1e-9
        ]
        labels = format_ticks(ticks, fixed=False)
        if ticks and open_ends[0] and abs(ticks[0] - vmin) < 1e-9:
            labels[0] = "≤" + labels[0]
        if ticks and open_ends[1] and abs(ticks[-1] - vmax) < 1e-9:
            labels[-1] = "≥" + labels[-1]
        if len(ticks) < 2 or vmax <= vmin:
            break
        pitch = length * (ticks[1] - ticks[0]) / (vmax - vmin)
        widths = [text_width([label]) for label in labels]
        if all(pitch >= (a + b) / 2 + 1.0 for a, b in zip(widths, widths[1:], strict=False)):
            break
    return ticks, labels


def colorbar_block(
    title: str,
    cmap: Any,
    vmin: float,
    vmax: float,
    *,
    subtitle: str | tuple[str, ...] | None = None,
    no_value: bool = False,
    anchor: str | None = None,
    open_ends: tuple[bool, bool] = (False, False),
    group: str | None = None,
    share: str | None = None,
    length: float = CBAR_LENGTH,
) -> Block:
    """Return a colour bar block of *length* mm, with up to five ticks.

    The tick text may reach past the bar ends; a short bar gets fewer ticks, so
    that they never touch. The title and the subtitle stand centred over the
    bar: a title wider than the bar and its end ticks takes two lines (see
    :func:`_title_lines`), a subtitle wider than the block wraps, and a longer
    line widens the block. An open end (values past it get the end colour)
    writes "≤" or "≥" before its end tick.
    """
    ticks, labels = _bar_ticks(vmin, vmax, length, open_ends)

    def overhang(label: str, tick: float, end: float) -> float:  # how far a label passes the end
        inside = abs(tick - end) / (vmax - vmin) * length if vmax > vmin else 0.0
        return max(0.0, text_width([label]) / 2 - inside)

    left = overhang(labels[0], ticks[0], vmin) if ticks else 0.0
    right = overhang(labels[-1], ticks[-1], vmax) if ticks else 0.0
    room = left + length + right
    lines = _title_lines(title, room) if title else []
    title_w = text_width(lines, bold=True)
    sublines = balanced_wrap(subtitle, max(room, title_w)) if subtitle else []
    head_w = max(title_w, text_width(sublines))
    centre = max(head_w / 2, left + length / 2)  # the bar centre, from the block edge
    bar_x = centre - length / 2
    width = max(centre + head_w / 2, bar_x + length + right)
    body_h = CBAR_THICKNESS + 0.6 + line_height()
    if no_value:  # a swatch row under the bar
        width = max(width, bar_x + SWATCH + 1.0 + text_width(["No value"]))
        body_h += ROW_PITCH
    return Block(
        "colorbar",
        title,
        subtitle=subtitle,
        cmap=cmap,
        ticks=ticks,
        tick_labels=labels,
        vmin=vmin,
        vmax=vmax,
        no_value=no_value,
        lines=lines,
        sublines=sublines,
        share=share,
        group=group,
        anchor=anchor,
        open_ends=open_ends,
        length=length,
        bar_x=bar_x,
        w=width,
        body_h=body_h,
    )


def _title_lines(title: str, room: float) -> list[str]:
    """Return the lines of a colour bar title: one line when it fits *room*, else two.

    Of two lines, a unit in brackets takes the second; else the split is the one
    with the shortest longest line. A line longer than *room* widens the block.
    """
    title = str(title)
    if "\n" in title or text_width([title], bold=True) <= room:
        return title.split("\n")
    head, bracket, unit = title.rpartition(" (")
    if bracket and head:
        return [head, "(" + unit]
    words = _words(title)
    splits = [[" ".join(words[:k]), " ".join(words[k:])] for k in range(1, len(words))]
    return min(splits, key=lambda pair: text_width(pair, bold=True)) if splits else [title]


def _share_titles(blocks: Sequence[Block]) -> list[Block]:
    """Give each run of consecutive blocks with one share key one title over them.

    The title stands centred over the run; it may take two lines, and a title
    wider than the run widens its last block.
    """
    out = [replace(block) for block in blocks]
    start = 0
    while start < len(out):
        key, stop = out[start].share, start + 1
        while key is not None and stop < len(out) and out[stop].share == key:
            stop += 1
        if key is not None:
            run = out[start:stop]
            span = sum(block.w for block in run) + BLOCK_GAP * (len(run) - 1)
            lines = _title_lines(key, span)
            run[-1].w += max(0.0, text_width(lines, bold=True) - span)
            run[0].lines, run[0].shared = lines, len(run)
            for block in run[1:]:
                block.lines, block.shared = [], -1
        start = stop
    return out


def swatch_block(
    title: str,
    items: list[tuple[str, Any]],
    max_width: float,
    keep_last: bool = False,
    per_column: int = LEGEND_ROWS,
    subtitle: str | tuple[str, ...] | None = None,
) -> Block:
    """Return a block of swatches in balanced columns (6 items: 2 columns of 3).

    A column holds up to *per_column* rows. More than ``LEGEND_ITEMS`` entries
    end with "+ k more"; with *keep_last*, the last entry (the unassigned label)
    stays after it. A subtitle wider than the block wraps.
    """
    if len(items) > LEGEND_ITEMS:
        tail = items[-1:] if keep_last else []
        head = items[: LEGEND_ITEMS - 1 - len(tail)]
        items = [*head, (f"+ {len(items) - len(head) - len(tail)} more", None), *tail]
    label_w = text_width([label for label, _ in items])
    col_w = SWATCH + 1.0 + label_w
    cols = math.ceil(len(items) / per_column)
    cols = max(1, min(cols, int((max_width + COLUMN_GAP) // (col_w + COLUMN_GAP))))
    rows = math.ceil(len(items) / cols)
    col_x, x = [], 0.0  # each column as wide as its own widest entry
    for start in range(0, len(items), rows):
        col_x.append(x)
        entries = items[start : start + rows]  # "+ k more" has no swatch
        x += max(
            text_width([label]) + (SWATCH + 1.0 if color is not None else 0.0)
            for label, color in entries
        )
        x += COLUMN_GAP
    lines = [title] if title else []
    room = max(x - COLUMN_GAP, text_width(lines, bold=True))
    sublines = balanced_wrap(subtitle, room) if subtitle else []
    return Block(
        "swatches",
        title,
        subtitle=subtitle,
        items=items,
        lines=lines,
        sublines=sublines,
        rows=rows,
        col_x=col_x,
        per_column=per_column,
        max_width=max_width,
        w=max(room, text_width(sublines)),
        body_h=rows * ROW_PITCH,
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


def row_blocks(rows_of: Sequence[Sequence[str]], joins: Sequence[bool]) -> dict[int, int]:
    """Return the first track of the block of each track of colour rows.

    A track of colour rows that joins (``joins``) a track of colour rows right
    above it belongs to the block of that track.
    """
    first: dict[int, int] = {}
    for index, names in enumerate(rows_of):
        if names:
            joined = index > 0 and joins[index] and bool(rows_of[index - 1])
            first[index] = first[index - 1] if joined else index
    return first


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
    track_joins: list[bool] = field(default_factory=list)  # each track: joins the rows above

    @property
    def row_blocks(self) -> dict[int, int]:
        """The first track of the block of each track of colour rows."""
        return row_blocks(self.rows_of, self.track_joins or [False] * len(self.rows_of))

    @property
    def rows_of(self) -> list[list[str]]:
        """The row names of each bottom track ([] for a bar track)."""
        return self.track_rows or [[] for _ in self.track_titles]

    @property
    def bar_titles(self) -> list[str]:
        return [t for t, rows in zip(self.track_titles, self.rows_of, strict=True) if not rows]

    @cached_property
    def legend_levels(self) -> list[list[Block]]:
        """The legend blocks at each size, from the full size down to the smallest.

        The colour bars get shorter first (32 to 18 mm), then the swatch blocks
        take 5 and then 6 rows in a column (fewer columns).
        """
        lengths = np.arange(CBAR_LENGTH, CBAR_MIN - 1e-9, -CBAR_STEP)
        sizes = [(float(n), LEGEND_ROWS) for n in lengths] + [(CBAR_MIN, k) for k in (5, 6)]
        return [_share_titles([b.resized(*size) for b in self.blocks]) for size in sizes]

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
    blocks: list[Block] = field(default_factory=list)  # the legend blocks at their size
    legend_rows: int = 0
    heads: dict[int, tuple[int, int]] = field(default_factory=dict)  # title, subtitle lines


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
        y += line_height(TITLE_FONT) + PLOT_GAP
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
    # A block of joined colour rows: no gap, and one row pitch for all its rows.
    block_of = parts.row_blocks
    pitch = {
        start: row_height([n for i, f in block_of.items() if f == start for n in parts.rows_of[i]])
        for start in set(block_of.values())
    }
    under_heat, track_y = 0.0, y + TRACK_GAP
    for index, track_names in enumerate(parts.rows_of):
        if index in block_of and block_of[index] != index:
            track_y -= TRACK_GAP  # this track joins the colour rows above it
        h = len(track_names) * pitch[block_of[index]] if track_names else track_h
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
    # One row at the largest size that fits; else the full size in more rows.
    for blocks in parts.legend_levels:
        rows = _legend_rows(blocks, x_max - x0)
        if len(rows) <= 1:
            break
    else:
        blocks = parts.legend_levels[0]
        rows = _legend_rows(blocks, x_max - x0)

    def unit_width(unit: list[int]) -> float:
        return sum(blocks[i].w for i in unit) + BLOCK_GAP * (len(unit) - 1)

    # All titles of a legend row end on one line, and all subtitles stand on the
    # lines under it, so that every bar and swatch of the row starts at one height.
    heads: dict[int, tuple[int, int]] = {}
    for row in rows:
        spread = (x_max - x0 - sum(map(unit_width, row))) / (len(row) - 1) if len(row) > 1 else 0.0
        x = x0
        if len(row) == 1 and len(row[0]) == 1 and blocks[row[0][0]].anchor == "panel":
            x = max(x0, x_max - blocks[row[0][0]].w)  # a lone panel scale under the panel
        members = [i for unit in row for i in unit]
        head = max(blocks[i].title_lines for i in members)
        sub = max(blocks[i].subtitle_lines for i in members)
        row_h = 0.0
        for unit in row:
            for i in unit:
                h = (head + sub) * line + 0.6 + blocks[i].body_h
                boxes[f"legend{i}"] = (x, y, blocks[i].w, h)
                heads[i] = (head, sub)
                x += blocks[i].w + BLOCK_GAP
                row_h = max(row_h, h)
            x += max(BLOCK_GAP, spread) - BLOCK_GAP
        y += row_h + ROW_GAP
    y += m - (ROW_GAP if rows else 0.0)
    return Layout(
        boxes, width, y, side, x_heat - title_pad, group_y, x_max, blocks, len(rows), heads
    )


def _legend_rows(blocks: Sequence[Block], band: float) -> list[list[list[int]]]:
    """Pack the blocks into rows of units (lists of block indices) of the *band* width.

    Consecutive blocks of one group form one unit, BLOCK_GAP apart; a unit wider
    than the band falls apart into single blocks.
    """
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
        for part in ([unit] if unit_width(unit) <= band else [[i] for i in unit])
    ]
    rows: list[list[list[int]]] = []
    current: list[list[int]] = []
    used = 0.0
    for unit in units:
        need = unit_width(unit) if not current else used + BLOCK_GAP + unit_width(unit)
        if current and need > band:
            rows.append(current)
            current, need = [], unit_width(unit)
        current.append(unit)
        used = need
    if current:
        rows.append(current)
    return rows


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
    if layout.legend_rows > 1:
        warnings.warn(
            f"The legend band needs {layout.legend_rows} rows: its blocks do not fit one "
            f"row, even with colour bars of {CBAR_MIN:g} mm. Use a wider page, or fewer "
            "legend blocks.",
            UserWarning,
            stacklevel=3,
        )
    if layout.side < 30.0:
        warnings.warn(
            f"The heatmap is only {layout.side:.0f} mm wide on this page. Use a wider page, "
            "or a panel with fewer variables.",
            UserWarning,
            stacklevel=3,
        )
    return layout
