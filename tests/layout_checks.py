"""Layout measures of a figure, in millimetres at its saved size, for the layout tests.

The package saves most figures with ``savefig(bbox_inches="tight")``: the saved
area is the drawn extent of all artists plus ``savefig.pad_inches``. The figures
with a millimetre layout save the whole figure. :func:`measure` draws at the save
dpi (300 by default), because text sizes in pixels, and so the boxes, change a
little with the dpi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import matplotlib as mpl
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

from eigenradiomics.comparison import _labelled_ticks


def _mm(fig: Any, pixels: float) -> float:
    return float(pixels) / fig.dpi * 25.4


def _renderer(fig: Any) -> Any:
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def text_boxes(fig: Any) -> list[tuple[Any, Bbox, Any]]:
    """Every drawn text with content: (artist, box in pixels, owner axes, legend or figure).

    The box of an annotation is the box of its text, without its arrow.
    """
    renderer = _renderer(fig)
    found: list[tuple[Any, Bbox, Any]] = []

    probe = Text(0, 0, "")
    probe.set_figure(fig)

    def add(text: Any, owner: Any) -> None:
        if not (text.get_visible() and text.get_text().strip()):
            return
        box = (
            Text.get_window_extent(text, renderer)
            if isinstance(text, Annotation)
            else text.get_window_extent(renderer)
        )
        lines = text.get_text().split("\n")
        if len(lines) == 1 or text.get_rotation() % 360:
            found.append((text, box, owner))
            return
        # A text of several lines: one box for each line with ink, so that a short
        # line (or an empty line that only pads) never counts as wide as the longest.
        height = box.height / len(lines)
        probe.update_from(text)
        probe.set_rotation(0)
        for k, line in enumerate(lines):
            if not line.strip():
                continue
            probe.set_text(line)
            width = probe.get_window_extent(renderer).width
            align = text.get_horizontalalignment()
            x0 = {"left": box.x0, "right": box.x1 - width}.get(
                align, (box.x0 + box.x1 - width) / 2
            )
            top = box.y1 - k * height
            found.append((text, Bbox([[x0, top - height], [x0 + width, top]]), owner))

    for text in fig.texts:
        add(text, fig)
    legends = list(fig.legends)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for text in (ax.title, ax._left_title, ax._right_title):
            add(text, ax)
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                add(axis.label, ax)
                add(axis.get_offset_text(), ax)
        for text in ax.texts:
            add(text, ax)
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                for tick in _labelled_ticks(axis):
                    add(tick.label1, ax)
                    if tick.label2.get_visible():
                        add(tick.label2, ax)
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
    for legend in legends:
        for text in [*legend.get_texts(), legend.get_title()]:
            add(text, legend)
    return found


def _corners(text: Any, box: Bbox, renderer: Any) -> Any:
    """The four corners (pixels) of the turned box of a text whose axis-aligned box is *box*.

    The turned box has the size of the text without its turn, and the centre of
    *box*.
    """
    import numpy as np

    angle = text.get_rotation()
    text.set_rotation(0)
    plain = Text.get_window_extent(text, renderer)
    text.set_rotation(angle)
    theta = np.radians(angle)
    centre = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
    turn = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    w, h = plain.width, plain.height
    half = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    return centre + half @ turn.T


def _turned_overlap(a: Any, b: Any) -> float:
    """The smallest depth (pixels) by which two convex quads overlap (0: apart)."""
    import numpy as np

    depth = np.inf
    for quad in (a, b):
        for k in range(4):
            edge = quad[(k + 1) % 4] - quad[k]
            normal = np.array([-edge[1], edge[0]])
            length = np.hypot(*normal)
            if length == 0:
                continue
            normal = normal / length
            pa, pb = a @ normal, b @ normal
            depth = min(depth, min(pa.max(), pb.max()) - max(pa.min(), pb.min()))
            if depth <= 0:
                return 0.0
    return float(depth)


def text_overlaps(fig: Any, tolerance: float = 0.3) -> list[tuple[str, str, float, float]]:
    """Pairs of texts whose boxes overlap by more than *tolerance* mm in both directions.

    Two texts of one legend never count: the legend places them itself. Turned
    texts (not a multiple of 90 degrees) compare their turned boxes. A text that
    the bar of a colour bar covers counts too (paired with "colour bar"), unless
    it is a text of that colour bar.
    """
    boxes = text_boxes(fig)
    renderer = fig.canvas.get_renderer()
    found = []
    bars = [ax for ax in fig.axes if ax.get_visible() and hasattr(ax, "_colorbar")]
    for ax in bars:
        frame = ax.get_window_extent(renderer)
        for text, box, owner in boxes:
            width = _mm(fig, min(box.x1, frame.x1) - max(box.x0, frame.x0))
            height = _mm(fig, min(box.y1, frame.y1) - max(box.y0, frame.y0))
            if owner is not ax and width > tolerance and height > tolerance:
                found.append((text.get_text(), "colour bar", round(width, 2), round(height, 2)))
    for i, (a, box_a, owner_a) in enumerate(boxes):
        for b, box_b, owner_b in boxes[i + 1 :]:
            if a is b or (owner_a is owner_b and owner_a in fig.legends):
                continue  # two lines of one text, or two texts of one legend
            width = _mm(fig, min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0))
            height = _mm(fig, min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0))
            if width <= tolerance or height <= tolerance:
                continue
            if a.get_rotation() % 90 or b.get_rotation() % 90:
                quads = _corners(a, box_a, renderer), _corners(b, box_b, renderer)
                depth = _mm(fig, _turned_overlap(*quads))
                if depth <= tolerance:
                    continue
            found.append((a.get_text(), b.get_text(), round(width, 2), round(height, 2)))
    return found


def clipped_texts(fig: Any, tolerance: float = 0.3) -> list[str]:
    """Texts cut by their clip box (for example an axes) by more than *tolerance* mm."""
    found = []
    for text, box, _ in text_boxes(fig):
        clip = text.get_clip_box()
        if not text.get_clip_on() or clip is None:
            continue
        outside = max(clip.x0 - box.x0, box.x1 - clip.x1, clip.y0 - box.y0, box.y1 - clip.y1)
        if _mm(fig, outside) > tolerance:
            found.append(text.get_text())
    return found


def panel_extent(fig: Any) -> Bbox | None:
    """The union of the drawn extents of the visible axes (None without an axes)."""
    renderer = _renderer(fig)
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    boxes = [box for box in boxes if box is not None]
    return Bbox.union(boxes) if boxes else None


def legend_gaps(fig: Any) -> list[tuple[str, float]]:
    """The gap (mm) of each figure legend to the content: ("below", gap) or ("right", gap).

    The content is the drawn boxes of the visible axes and the figure texts (for
    example a shared x label); a legend under all of it is "below", one right of
    all of it is "right", and else "inside".
    """
    renderer = _renderer(fig)
    grid = panel_extent(fig)
    found: list[tuple[str, float]] = []
    if grid is None:
        return found
    texts = [t.get_window_extent(renderer) for t in fig.texts if t.get_text().strip()]
    for legend in fig.legends:
        box = legend.get_window_extent(renderer)
        above = [b.y0 for b in [grid, *texts] if b.y0 >= box.y1 - 1]
        beside = [b.x1 for b in [grid, *texts] if b.x1 <= box.x0 + 1]
        if box.y1 <= grid.y0 + 1 and above:
            found.append(("below", round(_mm(fig, min(above) - box.y1), 2)))
        elif box.x0 >= grid.x1 - 1 and beside:
            found.append(("right", round(_mm(fig, box.x0 - max(beside)), 2)))
        else:
            found.append(("inside", 0.0))
    return found


def content_boxes(fig: Any) -> list[Bbox]:
    """The drawn boxes of the visible axes, the figure legends and the figure texts."""
    renderer = _renderer(fig)
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    boxes += [legend.get_window_extent(renderer) for legend in fig.legends]
    boxes += [t.get_window_extent(renderer) for t in fig.texts if t.get_text().strip()]
    return [box for box in boxes if box is not None and box.width > 0 and box.height > 0]


def white_bands(fig: Any, smallest: float = 6.0) -> list[tuple[str, float]]:
    """Empty bands (mm) inside the saved area, across its whole width or height."""
    boxes = content_boxes(fig)
    found = []
    for direction, low, high in (("horizontal", "y0", "y1"), ("vertical", "x0", "x1")):
        if not boxes:
            break
        spans = sorted((getattr(b, low), getattr(b, high)) for b in boxes)
        reach = spans[0][1]
        for start, end in spans[1:]:
            if start > reach and _mm(fig, start - reach) >= smallest:
                found.append((direction, round(_mm(fig, start - reach), 2)))
            reach = max(reach, end)
    return found


def cut_by_figure(fig: Any, tolerance: float = 0.3) -> list[str]:
    """Texts more than *tolerance* mm past the figure edge (lost without a tight save)."""
    edge = fig.bbox
    found = []
    for text, box, _ in text_boxes(fig):
        outside = max(edge.x0 - box.x0, box.x1 - edge.x1, edge.y0 - box.y0, box.y1 - edge.y1)
        if _mm(fig, outside) > tolerance:
            found.append(text.get_text())
    return found


def saved_size(fig: Any) -> tuple[float, float]:
    """The width and the height (mm) of the file that ``savefig(bbox_inches="tight")`` writes."""
    renderer = _renderer(fig)
    box = fig.get_tightbbox(renderer)
    pad = mpl.rcParams["savefig.pad_inches"]
    return round((box.width + 2 * pad) * 25.4, 1), round((box.height + 2 * pad) * 25.4, 1)


def lone_words(fig: Any, share: float = 0.4) -> list[str]:
    """Wrapped texts whose last line is one word shorter than *share* of the longest line."""
    found = []
    for text in dict.fromkeys(text for text, _, _ in text_boxes(fig)):
        lines = text.get_text().split("\n")
        last = lines[-1].strip()
        short = len(last) < share * max(len(line) for line in lines)
        if len(lines) > 1 and len(last.split()) == 1 and short:
            found.append(text.get_text())
    return found


def line_label_points(fig: Any) -> list[tuple[str, int]]:
    """The direct labels of threshold lines that cover data points: (text, number of points)."""
    import numpy as np
    from matplotlib.collections import PathCollection

    renderer = _renderer(fig)
    found = []
    for ax in fig.axes:
        labels = [
            item[0] for item in getattr(ax, "_eigen_line_labels", ()) if item[0].get_visible()
        ]
        points = [
            c.get_offset_transform().transform(np.asarray(c.get_offsets(), float).reshape(-1, 2))
            for c in ax.collections
            if isinstance(c, PathCollection)
        ]
        if not labels or not points:
            continue
        xy = np.vstack(points)
        for label in labels:
            box = label.get_window_extent(renderer)
            inside = (xy[:, 0] > box.x0) & (xy[:, 0] < box.x1)
            inside &= (xy[:, 1] > box.y0) & (xy[:, 1] < box.y1)
            if inside.any():
                found.append((label.get_text(), int(inside.sum())))
    return found


def markers_under_the_frame(fig: Any, tolerance: float = 0.5) -> int:
    """The number of scatter markers that reach under the bottom of their axes."""
    import numpy as np
    from matplotlib.collections import PathCollection

    renderer = _renderer(fig)
    count = 0
    for ax in fig.axes:
        bottom = ax.get_window_extent(renderer).y0
        for points in ax.collections:
            if not isinstance(points, PathCollection) or not len(points.get_offsets()):
                continue
            xy = np.asarray(points.get_offsets(), float).reshape(-1, 2)
            y = points.get_offset_transform().transform(xy)[:, 1]
            reach = np.sqrt(points.get_sizes().max()) + points.get_linewidths().max()
            reach *= fig.dpi / 72 / 2  # the marker radius with its edge, in pixels
            count += int((y - reach < bottom - tolerance).sum())
    return count


def axes_legend_gaps(fig: Any) -> list[tuple[str, float]]:
    """The gap (mm) of each axes legend right of its axes to the rightmost drawn artist there.

    The artists are the frame, the texts of the axes (also outside the frame)
    and the x tick labels.
    """
    renderer = _renderer(fig)
    found = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None or not ax.get_visible():
            continue
        box, frame = legend.get_window_extent(renderer), ax.get_window_extent(renderer)
        if box.x0 < frame.x1 - 1:
            continue
        rights = [frame.x1]
        rights += [t.get_window_extent(renderer).x1 for t in ax.texts if t.get_text().strip()]
        rights += [
            tick.label1.get_window_extent(renderer).x1 for tick in _labelled_ticks(ax.xaxis)
        ]
        found.append(
            ("right", round(_mm(fig, box.x0 - max(r for r in rights if r <= box.x0 + 1)), 2))
        )
    return found


@dataclass
class Layout:
    """All measures of one figure."""

    size: tuple[float, float]
    legends: list[tuple[str, float]]
    overlaps: list[tuple[str, str, float, float]]
    clipped: list[str]
    bands: list[tuple[str, float]] = field(default_factory=list)
    cut: list[str] = field(default_factory=list)


def measure(fig: Any, smallest_band: float = 6.0, dpi: float = 300) -> Layout:
    """Measure a figure at *dpi*: saved size, legend gaps, overlaps, clipped texts, bands."""
    before = fig.dpi
    fig.set_dpi(dpi)
    try:
        return Layout(
            size=saved_size(fig),
            legends=legend_gaps(fig),
            overlaps=text_overlaps(fig),
            clipped=clipped_texts(fig),
            bands=white_bands(fig, smallest_band),
            cut=cut_by_figure(fig),
        )
    finally:
        fig.set_dpi(before)


__all__ = [
    "Layout",
    "axes_legend_gaps",
    "line_label_points",
    "lone_words",
    "clipped_texts",
    "content_boxes",
    "cut_by_figure",
    "legend_gaps",
    "measure",
    "panel_extent",
    "saved_size",
    "text_boxes",
    "text_overlaps",
    "white_bands",
]
