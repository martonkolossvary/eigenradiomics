"""Shared checks of the figure legends: where each entry is drawn."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def legend_cells(fig: Any) -> dict[str, tuple[int, int]]:
    """The (column, row) of each legend text, from the drawn positions, without the blanks.

    The texts of a column share their left edge. The texts of a row have centres
    within half a text height: a bracket reaches lower than a letter, so the
    lower edges of one row can differ by a pixel.
    """
    legend = fig.legends[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = {
        text.get_text(): text.get_window_extent(renderer)
        for text in legend.get_texts()
        if text.get_text()
    }
    xs = sorted({round(box.x0) for box in boxes.values()})
    height = min(box.height for box in boxes.values())
    centres = sorted({(box.y0 + box.y1) / 2 for box in boxes.values()}, reverse=True)
    rows = [0]
    for above, below in zip(centres, centres[1:], strict=False):
        rows.append(rows[-1] + (above - below > height / 2))
    row_of = dict(zip(centres, rows, strict=True))
    return {
        text: (xs.index(round(box.x0)), row_of[(box.y0 + box.y1) / 2])
        for text, box in boxes.items()
    }


def together(cells: dict[str, tuple[int, int]], texts: Sequence[str]) -> bool:
    """True when the texts follow each other in one column, or in one row, in this order."""
    places = [cells[text] for text in texts]
    columns = [column for column, _ in places]
    rows = [row for _, row in places]
    if len(set(columns)) == 1:
        return rows == list(range(rows[0], rows[0] + len(rows)))
    if len(set(rows)) == 1:
        return columns == list(range(columns[0], columns[0] + len(columns)))
    return False
