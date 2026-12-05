"""Describe the analysis cohort: a baseline table ("Table 1") and a flow diagram.

* :func:`baseline_table` gives one row per baseline variable with its summary in
  each group and a test of the group difference.
* :func:`plot_flow_diagram` draws a CONSORT-style diagram of how the cohort was
  selected, with the number of patients left out at each step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from eigenradiomics._plotting import apply_science_style
from eigenradiomics._utils import _save_figure

_Step = str | tuple[str, str]


def baseline_table(
    data: pd.DataFrame,
    group: str,
    variables: Mapping[str, str] | Sequence[str],
    *,
    group_labels: Mapping[Any, str] | None = None,
    categorical: Sequence[str] = (),
    decimals: int | Mapping[str, int] = 1,
) -> pd.DataFrame:
    """Summarize baseline variables per group, with a test of the group difference.

    * Continuous variables: median (first quartile to third quartile), compared
      with the Mann-Whitney U test (two groups) or the Kruskal-Wallis test (more).
    * Binary variables (only the values 0 and 1): the number and percent with the
      value 1, compared with the Fisher exact test (two groups) or the chi-square
      test (more).
    * Categorical variables (listed in *categorical*, or text): one row per level
      with the number and percent, compared with the chi-square test.

    Percentages use the patients with a value. Rows with no group value are left out.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per patient.
    group : str
        The column that holds the group of each patient.
    variables : mapping or sequence of str
        The columns to describe, in order. A mapping gives the row label of each
        column (for example ``{"age": "Age, years"}``).
    group_labels : mapping, optional
        The label of each group value, in column order (for example
        ``{0: "Usual care", 1: "CAC-informed"}``). Default: the sorted values.
    categorical : sequence of str
        Numeric columns to treat as categories (for example a center code).
    decimals : int or mapping
        Decimals of the continuous summaries, for all variables or per column.

    Returns
    -------
    pandas.DataFrame
        The columns ``characteristic``, ``level`` (the category, empty in other
        rows), one column per group named ``"<label> (n = <count>)"``,
        ``p_value``, ``test`` and ``missing`` (patients without a value).
    """
    labels = dict(variables) if isinstance(variables, Mapping) else {v: v for v in variables}
    absent = [column for column in [group, *labels] if column not in data.columns]
    if absent:
        raise ValueError(f"column(s) not in data: {absent}.")
    data = data[data[group].notna()]
    values = list(group_labels) if group_labels is not None else sorted(data[group].unique())
    names = dict(group_labels) if group_labels is not None else {v: str(v) for v in values}
    if len(values) < 2:
        raise ValueError(f"baseline_table needs at least two groups, got {len(values)}.")
    headers = {v: f"{names[v]} (n = {int((data[group] == v).sum())})" for v in values}

    rows: list[dict[str, Any]] = []
    for column, label in labels.items():
        series = data[column]
        parts = [series[data[group] == v].dropna() for v in values]
        missing = int(series.isna().sum())
        numeric = pd.api.types.is_numeric_dtype(series)
        if column in categorical or not numeric:
            rows.extend(_categorical_rows(label, series, data[group], values, headers, missing))
        elif set(series.dropna().unique()) <= {0, 1}:
            table = np.array([[int((part == 1).sum()), int((part == 0).sum())] for part in parts])
            row = {"characteristic": label, "level": ""}
            for v, part in zip(values, parts, strict=True):
                row[headers[v]] = _count_percent(int((part == 1).sum()), len(part))
            p_value, test = _test_counts(table)
            rows.append({**row, "p_value": p_value, "test": test, "missing": missing})
        else:
            places = decimals.get(column, 1) if isinstance(decimals, Mapping) else decimals
            row = {"characteristic": label, "level": ""}
            for v, part in zip(values, parts, strict=True):
                row[headers[v]] = _median_iqr(part, places)
            usable = [part for part in parts if len(part)]
            if len(usable) < 2 or pd.concat(usable).nunique() < 2:
                p_value, test = np.nan, ""
            elif len(values) == 2:
                p_value, test = stats.mannwhitneyu(*usable).pvalue, "Mann-Whitney U"
            else:
                p_value, test = stats.kruskal(*usable).pvalue, "Kruskal-Wallis"
            rows.append({**row, "p_value": float(p_value), "test": test, "missing": missing})
    columns = ["characteristic", "level", *headers.values(), "p_value", "test", "missing"]
    table = pd.DataFrame(rows, columns=columns)
    table["missing"] = table["missing"].astype("Int64")
    return table


def _categorical_rows(
    label: str,
    series: pd.Series,
    groups: pd.Series,
    values: list[Any],
    headers: dict[Any, str],
    missing: int,
) -> list[dict[str, Any]]:
    """A heading row with the test, and one row per level with counts and percents."""
    levels = sorted(series.dropna().unique(), key=lambda level: (str(type(level)), level))
    counts = np.array(
        [[int(((series == level) & (groups == v)).sum()) for level in levels] for v in values]
    )
    p_value, test = _test_counts(counts) if len(levels) > 1 else (np.nan, "")
    heading = {
        "characteristic": label,
        "level": "",
        "p_value": p_value,
        "test": test,
        "missing": missing,
    }
    rows = [{**heading, **{headers[v]: "" for v in values}}]
    totals = counts.sum(axis=1)
    for j, level in enumerate(levels):
        row = {
            "characteristic": label,
            "level": str(level),
            "p_value": np.nan,
            "test": "",
            "missing": np.nan,
        }
        for i, v in enumerate(values):
            row[headers[v]] = _count_percent(int(counts[i, j]), int(totals[i]))
        rows.append(row)
    return rows


def _test_counts(table: np.ndarray) -> tuple[float, str]:
    """Fisher exact test for a 2 x 2 table, else the chi-square test; NaN if it cannot run."""
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2 or (table.sum(axis=1) == 0).any():
        return np.nan, ""
    if table.shape == (2, 2):
        return float(stats.fisher_exact(table).pvalue), "Fisher exact"
    return float(stats.chi2_contingency(table).pvalue), "Chi-square"


def _count_percent(count: int, total: int) -> str:
    return f"{count} ({100 * count / total:.1f})" if total else "0 (-)"


def _median_iqr(values: pd.Series, places: int) -> str:
    if values.empty:
        return "-"
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return f"{median:.{places}f} ({q1:.{places}f} to {q3:.{places}f})"


def plot_flow_diagram(
    trunk: Sequence[_Step],
    branches: Mapping[str, Sequence[_Step]] | None = None,
    *,
    box_width: float | None = None,
    side_width: float | None = None,
    fontsize: float = 8,
    title: str | None = None,
    page: Any = "full",
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Draw a CONSORT-style flow diagram of the cohort selection.

    Each step is a box text, or a pair ``(box text, side text)``. The side text
    goes into a box to the right of the arrow below its box, for the patients left
    out at that point. Black text on white boxes with black outlines, so the
    diagram needs no colour. A text wraps at the box width into lines of about
    equal length, so that no word stands alone on the last line; ``"\\n"`` starts
    a new line. The trunk (the steps before the split) takes the page width.

    The layout is in millimetres, as in the other figures: the diagram takes at
    most the page width (180 mm for ``page="full"``) and its height (170 mm, else
    a warning), and the file has the size of the figure. The text is 7 pt and
    the title 9 pt, the type scale of the package at its final size.

    Parameters
    ----------
    trunk : sequence of steps
        The steps of the whole cohort, top to bottom.
    branches : mapping of str to sequence of steps, optional
        The groups (for example the treatment groups) that split from the last
        trunk box, each with its own steps. The key goes in bold into the first
        box of the column.
    box_width, side_width : float, optional
        The width (mm) of the step boxes and of the side boxes (default: the
        branch columns share the page width, at most 66 and 61 mm, and the trunk
        takes the page width).
    fontsize : float, default=8
        The base of the type scale in points: the text is 1 pt smaller, the
        title 1 pt larger.
    title : str, optional
        The title over the diagram.
    page : str, float or (float, float), default="full"
        A page preset, a width in mm, or a fixed (width, height) in mm.
    path, dpi, save_pdf, save_tiff
        Save the figure, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import warnings

    import matplotlib.pyplot as plt

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics.plotting import _wrap_balanced

    if not trunk:
        raise ValueError("trunk needs at least one step.")
    apply_science_style(base_size=fontsize)
    page_w, limit, fixed = hl.page_size(page)
    size = fontsize - 1  # the box text, as the notes of the type scale
    line = size * 1.3 * 25.4 / 72  # mm
    pad, gap, side_gap, column_gap, margin = 2.3, 9.0, 7.0, 10.0, 2.0
    groups = list(branches.items()) if branches else []
    n = max(1, len(groups))
    steps_all = [*trunk, *(step for _, steps in groups for step in steps)]
    sided = any(not isinstance(step, str) for step in steps_all)
    unit = (page_w - 2 * margin - (n - 1) * column_gap) / n - (side_gap if sided else 0.0)
    box_w = box_width if box_width is not None else min(0.52 * unit if sided else unit, 66.0)
    side_w = side_width if side_width is not None else min(unit - box_w, 61.0)
    if not sided:
        side_w = 0.0

    def wrap(text: str, width: float, bold: bool = False) -> str:
        """Wrap to the box width into lines of about equal length (no lone last word),
        by the drawn width; explicit breaks stay."""
        lines = hl.balanced_wrap(text, width - 2 * pad, size, bold)
        return "\n".join(part or " " for part in lines)

    def height(text: str) -> float:
        return text.count("\n") * line + line + 2 * pad

    # Each shape: kind ("box" or "side"), left x, top y, width, height, text, bold heading.
    shapes: list[tuple[str, float, float, float, float, str, str]] = []
    arrows: list[tuple[float, float, float, float]] = []
    lines: list[tuple[float, float, float, float]] = []

    def column(
        steps: Sequence[_Step],
        x: float,
        top: float,
        continues: bool,
        heading: str = "",
        widths: tuple[float, float] = (box_w, side_w),
    ) -> float:
        """Lay out one column of steps with its centre at x; return its lowest point.

        With *continues*, the line goes on below the last box (to the split into
        branches). A *heading* goes in bold into the first box. *widths* are the
        widths of the boxes and of the side boxes of the column.
        """
        box_w, side_w = widths
        for index, step in enumerate(steps):
            text, side = (step, None) if isinstance(step, str) else step
            text = wrap(text, box_w)
            title_line = wrap(heading, box_w, bold=True) if index == 0 and heading else ""
            box_height = height(text) + (
                line * (title_line.count("\n") + 1) if title_line else 0.0
            )
            shapes.append(("box", x - box_w / 2, top, box_w, box_height, text, title_line))
            bottom = top - box_height
            last = index == len(steps) - 1
            if side is None:
                if last:
                    return bottom
                arrows.append((x, bottom, x, bottom - gap))
                top = bottom - gap
                continue
            side = wrap(side, side_w)
            span = max(gap, height(side) + 9.0)
            middle = bottom - span / 2
            left = x + box_w / 2 + side_gap
            shapes.append(
                ("side", left, middle + height(side) / 2, side_w, height(side), side, "")
            )
            arrows.append((x, middle, left, middle))
            if not last:
                arrows.append((x, bottom, x, bottom - span))
            elif continues:
                lines.append((x, bottom, x, bottom - span))
            else:
                lines.append((x, bottom, x, middle))
                return middle - height(side) / 2
            top = bottom - span
        return top

    pitch = box_w + (side_gap + side_w if sided else 0.0) + column_gap
    centres = [box_w / 2 + i * pitch for i in range(n)]
    middle_x = float(np.mean(centres))
    trunk_w = (box_w, side_w)
    if groups and box_width is None and side_width is None:  # the trunk takes the page width
        trunk_box = max(box_w, min(66.0, 2 * middle_x))
        room = page_w - 2 * margin - middle_x - trunk_box / 2 - side_gap
        trunk_w = (trunk_box, max(side_w, min(61.0, room)) if sided else 0.0)
    trunk_end = column(trunk, middle_x, 0.0, continues=bool(groups), widths=trunk_w)
    if groups:
        split = trunk_end
        if isinstance(trunk[-1], str):  # the line from the last trunk box to the split
            split = trunk_end - gap
            lines.append((middle_x, trunk_end, middle_x, split))
        lines.append((min(centres), split, max(centres), split))
        for (heading, steps), x in zip(groups, centres, strict=True):
            arrows.append((x, split, x, split - gap))
            column(steps, x, split - gap, continues=False, heading=heading)

    lowest = min(top - h for _, _, top, _, h, _, _ in shapes)
    width = max(x + w for _, x, _, w, _, _, _ in shapes)
    title_size = fontsize + 1
    if title:  # a title wider than the diagram wraps
        title = "\n".join(_wrap_balanced(title, width, title_size, bold=True))
    title_space = (title.count("\n") + 1) * title_size * 1.3 * 25.4 / 72 + 3.0 if title else 0.0
    content_h = -lowest + title_space
    figure_w = page_w if fixed else min(page_w, width + 2 * margin)
    figure_h = content_h + 2 * margin
    if limit is not None and figure_h > limit + 0.5:
        warnings.warn(
            f"The figure needs {figure_h:.0f} mm, more than the {limit:.0f} mm of the page; use "
            "a larger page or fewer steps.",
            stacklevel=2,
        )
    if fixed and limit is not None:
        figure_h = max(figure_h, limit)
    fig = plt.figure(figsize=(figure_w / 25.4, figure_h / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    left_x = (width - figure_w) / 2  # a page with a fixed size centres the content
    top_y = title_space + (figure_h - content_h) / 2
    ax.set_xlim(left_x, left_x + figure_w)
    ax.set_ylim(top_y - figure_h, top_y)
    ax.axis("off")
    for kind, x, top, w, h, text, heading in shapes:
        ax.add_patch(
            plt.Rectangle((x, top - h), w, h, facecolor="white", edgecolor="black", linewidth=1)
        )
        if heading:
            heading_h = line * (heading.count("\n") + 1)
            ax.text(
                x + w / 2,
                top - pad - heading_h / 2,
                heading,
                ha="center",
                va="center",
                fontsize=size,
                weight="bold",
            )
            top, h = top - heading_h, h - heading_h
        ax.text(
            x + w / 2 if kind == "box" else x + pad,
            top - h / 2,
            text,
            ha="center" if kind == "box" else "left",
            va="center",
            fontsize=size,
            linespacing=1.15,
        )
    for x0, y0, x1, y1 in lines:
        ax.plot([x0, x1], [y0, y1], color="black", linewidth=1, solid_capstyle="butt")
    for x0, y0, x1, y1 in arrows:
        arrow = {"arrowstyle": "-|>", "color": "black", "linewidth": 1, "shrinkA": 0, "shrinkB": 0}
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=arrow)
    if title:
        ax.text(
            width / 2,
            title_space / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            weight="bold",
        )
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig
