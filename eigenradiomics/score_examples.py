"""Example images of the score extremes: what each score looks like in the images.

* :func:`select_examples`: for each score (a module score, a component or a
  factor), the samples nearest a low and a high quantile (or the most extreme),
  and on request the samples nearest the median; optionally on the residual of
  the score after a straight-line fit on covariates, such as the log volume of
  the region.
* :func:`plot_example_gallery`: one row per score and one tile per chosen
  sample, from low to high; each tile shows the region of the sample in
  millimetres, in a grey CT window or in value classes.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eigenradiomics._plotting import minus
from eigenradiomics._utils import _save_figure

#: The CT value classes of coronary plaque: (label, lowest HU of the class).
PLAQUE_CLASSES: tuple[tuple[str, float], ...] = (
    ("Low-attenuation, < 30 HU", -np.inf),
    ("Fibro-fatty, 30 to 130 HU", 30.0),
    ("Fibrous, 131 to 350 HU", 131.0),
    ("Calcified, > 350 HU", 351.0),
)
#: The colours of four ordered classes, dark to light as the CT values: OKLab
#: lightness 0.30, 0.50, 0.67 and 0.84 (apart in grey print), and a smallest
#: distance of 15.0 for normal vision and the three colour-blind types.
CLASS_COLORS = ("#3E1061", "#AA275F", "#D07F33", "#E1CC49")
_GROUPS = ("low", "typical", "high")
_COLUMNS = ["score", "group", "rank", "sample", "value", "residual", "quantile"]


def select_examples(
    scores: pd.DataFrame,
    *,
    n: int = 3,
    n_typical: int = 0,
    quantiles: tuple[float, float] = (0.05, 0.95),
    mode: str = "quantiles",
    covariates: pd.DataFrame | pd.Series | None = None,
    plain: Sequence[Any] = (),
    eligible: pd.Series | None = None,
) -> pd.DataFrame:
    """Choose example samples for each score: low, typical and high.

    For each score (a column of *scores*, one row per sample), the low group
    holds the *n* samples nearest the lower quantile and the high group the *n*
    nearest the upper quantile (``mode="quantiles"``), or the *n* lowest and the
    *n* highest (``mode="extremes"``). With *n_typical*, a typical group holds
    that many samples nearest the median. The quantiles come from all samples
    with a value; the examples come from the *eligible* samples only, and a
    sample serves in one group of a score at most. A group with too few eligible
    samples warns.

    With *covariates*, the selection uses the residual of each score after a
    straight-line least-squares fit on the covariates (with an intercept), so
    that the examples differ in the score and not in, for example, the size of
    the region. The scores in *plain* keep their plain value, for example a
    score that measures size.

    Parameters
    ----------
    scores : pandas.DataFrame
        One row per sample (a unique index) and one column per score.
    n : int, default=3
        The samples of the low and of the high group.
    n_typical : int, default=0
        The samples nearest the median (0: no typical group).
    quantiles : (float, float), default=(0.05, 0.95)
        The low and the high quantile, with ``mode="quantiles"``.
    mode : {"quantiles", "extremes"}
        The samples nearest the quantiles, or the lowest and highest.
    covariates : DataFrame or Series, optional
        Numeric covariates, indexed by sample.
    plain : sequence, optional
        The scores that keep their plain value when *covariates* is given.
    eligible : Series of bool, optional
        The samples that may serve as examples (default: all); a sample that is
        not in it may not.

    Returns
    -------
    pandas.DataFrame
        One row per example, in the order score, group (low, typical, high) and
        selection value: ``score``, ``group``, ``rank`` (1 for the sample
        nearest the quantile or the median, or the most extreme), ``sample``,
        ``value`` (the score), ``residual`` (NaN without covariates and for a
        plain score) and ``quantile`` (the mid-rank quantile of the selection
        value among all samples with a value).
    """
    if mode not in ("quantiles", "extremes"):
        raise ValueError(f"mode must be 'quantiles' or 'extremes', got {mode!r}.")
    low_q, high_q = (float(q) for q in quantiles)
    if not 0.0 <= low_q < high_q <= 1.0:
        raise ValueError(
            f"quantiles must be (low, high) with 0 <= low < high <= 1, got {quantiles}."
        )
    if not scores.index.is_unique:
        raise ValueError("scores needs one row per sample (a unique index).")
    unknown = [score for score in plain if score not in scores.columns]
    if unknown:
        raise KeyError(f"plain names scores that are not in the table: {unknown}.")
    allowed = pd.Series(True, index=scores.index)
    if eligible is not None:  # a sample without a flag may not serve
        flag = pd.Series(eligible).astype("boolean")
        allowed = flag.reindex(scores.index).fillna(False).astype(bool)
    design = None if covariates is None else pd.DataFrame(covariates).reindex(scores.index)
    targets = {"low": low_q, "typical": 0.5, "high": high_q}
    sizes = {"low": n, "typical": n_typical, "high": n}
    rows = []
    for score in scores.columns:
        value = scores[score].astype(float)
        residual = pd.Series(np.nan, index=scores.index)
        basis = value
        if design is not None and score not in plain:
            known = value.notna() & design.notna().all(axis=1)
            x = np.column_stack([np.ones(int(known.sum())), design[known].to_numpy(dtype=float)])
            beta = np.linalg.lstsq(x, value[known].to_numpy(), rcond=None)[0]
            residual[known] = value[known].to_numpy() - x @ beta
            basis = residual
        known_basis = basis.dropna()
        quantile = (known_basis.rank() - 0.5) / len(known_basis)
        pool = known_basis[allowed.reindex(known_basis.index).to_numpy()]
        chosen: set[Any] = set()
        for group in ("low", "high", "typical"):  # the extremes first
            if not sizes[group]:
                continue
            free = pool[~pool.index.isin(list(chosen))]
            if mode == "extremes" and group != "typical":
                order = free.sort_values(ascending=group == "low", kind="stable").index
            else:
                target = known_basis.quantile(targets[group])
                order = (free - target).abs().sort_values(kind="stable").index
            picked = list(order[: sizes[group]])
            if len(picked) < sizes[group]:
                warnings.warn(
                    f"Score {score!r}: only {len(picked)} eligible samples for the {group} "
                    f"group of {sizes[group]}.",
                    UserWarning,
                    stacklevel=2,
                )
            chosen.update(picked)
            rows += [
                [score, group, rank, sample, value[sample], residual[sample], quantile[sample]]
                + [basis[sample]]
                for rank, sample in enumerate(picked, start=1)
            ]
    table = pd.DataFrame(rows, columns=[*_COLUMNS, "_basis"])
    table["_score"] = table["score"].map({s: i for i, s in enumerate(scores.columns)})
    table["_group"] = table["group"].map({g: i for i, g in enumerate(_GROUPS)})
    table = table.sort_values(["_score", "_group", "_basis"], kind="stable")
    return table[_COLUMNS].reset_index(drop=True)


def _read(source: Any) -> tuple[np.ndarray, tuple[float, ...]]:
    """The voxel array and the voxel spacing (mm) of a NIfTI path or an (array, spacing) pair."""
    if isinstance(source, (str, Path)):
        try:
            import nibabel
        except ImportError as error:
            raise ImportError(
                "Reading a NIfTI file needs nibabel; pass (array, spacing) instead."
            ) from error
        image = nibabel.load(str(source))
        array = np.asanyarray(image.dataobj)
        spacing = tuple(float(z) for z in image.header.get_zooms()[:3])
    else:
        array, spacing = np.asarray(source[0]), tuple(float(s) for s in source[1])
    if array.ndim > 3:  # a 4-D file of one volume
        array = array.reshape(array.shape[:3])
    return array, spacing


def _region_of(
    source: Any, mask: Any, padding: float
) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """The values and the region in the box of the region, and the voxel spacing (mm).

    The region is the voxels above *padding*, or the voxels of *mask* above 0
    (an array or a NIfTI path); an image without a region gives empty arrays.
    """
    array, spacing = _read(source)
    if mask is None:
        region = array > padding
    else:
        mask = _read(mask)[0] if isinstance(mask, (str, Path)) else np.asarray(mask)
        region = mask.reshape(array.shape) > 0
    if not region.any():
        return np.zeros((0, 0, 0)), np.zeros((0, 0, 0), dtype=bool), spacing
    box = tuple(
        slice(int(hits.min()), int(hits.max()) + 1)
        for hits in (
            np.nonzero(region.any(axis=tuple(j for j in range(3) if j != axis)))[0]
            for axis in range(3)
        )
    )
    return np.asarray(array[box], dtype=float), region[box], spacing


def _regions(
    sources: Sequence[Any], masks: Sequence[Any] | None, padding: float, k: int
) -> list[tuple[np.ndarray, np.ndarray, tuple[float, ...]]]:
    """The *k* largest connected regions (by volume) of a sample: values, mask and spacing."""
    from scipy import ndimage

    found = []
    for index, source in enumerate(sources):
        mask = None if masks is None else masks[index]
        values, inside, spacing = _region_of(source, mask, padding)
        if not inside.any():
            continue
        labels, count = ndimage.label(inside, structure=np.ones((3, 3, 3)))
        for label in range(1, count + 1):
            part = labels == label
            found.append((float(part.sum() * np.prod(spacing)), values, part, spacing))
    found.sort(key=lambda item: -item[0])
    return [(values, part, spacing) for _, values, part, spacing in found[:k]]


def _view(
    values: np.ndarray, part: np.ndarray, spacing: tuple[float, ...], view: str
) -> tuple[np.ndarray, np.ndarray, list[float], np.ndarray]:
    """A 2-D view of a region across its shortest extent, with the long side across.

    Return the pixel values (NaN outside the region), the region pixels, the
    pixel height and width (mm) and the values of all voxels of the region.
    """
    hits = np.nonzero(part)
    box = tuple(slice(int(h.min()), int(h.max()) + 1) for h in hits)
    values, part = values[box], part[box]
    thin = int(np.argmin(np.array(part.shape) * np.array(spacing)))
    keep = [axis for axis in range(3) if axis != thin]
    if view == "slice":  # through the centre, or the fullest slice when the centre misses
        centre = int(round(float(np.nonzero(part)[thin].mean())))
        if not np.take(part, centre, axis=thin).any():
            centre = int(np.argmax(part.sum(axis=tuple(keep))))
        mask = np.take(part, centre, axis=thin)
        image = np.where(mask, np.take(values, centre, axis=thin), np.nan)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a ray outside the region
            reduce = np.nanmean if view == "mean" else np.nanmax
            image = reduce(np.where(part, values, np.nan), axis=thin)
        mask = part.any(axis=thin)
    sizes = [spacing[axis] for axis in keep]
    if image.shape[0] * sizes[0] > image.shape[1] * sizes[1]:  # the long side across
        image, mask, sizes = image.T, mask.T, sizes[::-1]
    return image, mask, sizes, values[part]


def _bar_length(span: float, fits: Callable[[float], bool] = lambda length: True) -> float:
    """A round scale bar length (mm) of at most 40% of *span*, for which *fits* holds."""
    steps = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
    return max([step for step in steps if step <= 0.4 * span and fits(step)] or [steps[0]])


def plot_example_gallery(
    examples: pd.DataFrame,
    images: Mapping[Any, Any],
    *,
    masks: Mapping[Any, Any] | None = None,
    padding: float = -2048.0,
    regions: int = 1,
    view: str = "slice",
    scale: str = "shared",
    colors: str = "grey",
    window: tuple[float, float] | None = None,
    classes: Sequence[tuple[str, float]] = PLAQUE_CLASSES,
    class_colors: Sequence[Any] | None = None,
    value_label: str = "CT value (HU)",
    histogram: bool = False,
    groups: pd.Series | Mapping[Any, Any] | None = None,
    group_colors: Mapping[Any, Any] | None = None,
    subtitles: Mapping[Any, str] | None = None,
    fontsize: float = 8,
    page: Any = "full",
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> Any:
    """Show example images of each score: one row per score, one tile per sample.

    The rows follow the scores of *examples* (the table of
    :func:`select_examples`), and the tiles of a row go from the low group
    through the typical group to the high group, in the order of the table. The
    number under a tile is the value that chose the sample: the residual when
    the table has one (with covariates), else the score. Each tile shows the
    largest region of the sample (or the *regions* largest, side by side): the
    voxels above *padding*, or the voxels of a mask, split into connected
    regions. The view is the slice through the centre of the region across its
    shortest extent (its broad face), or the mean or maximum projection along
    that axis, with the long side across. The pixels keep their size in mm, and
    a thin line outlines the region. By default all tiles share one mm scale
    (the sizes compare), with one scale bar; ``scale="fit"`` fits each tile to
    its region, with its own scale bar in a band under the region (none in a
    tile too small for the bar and its label, then a warning).

    The colours are a grey window of the values with a colour bar, or value
    classes with a legend (by default the classes of coronary plaque). The rows
    have the names, group swatches and subtitles of
    :func:`~eigenradiomics.plot_forest`; a long name or subtitle wraps onto
    balanced lines, so that the names take a quarter of the page width at most.
    The layout is in millimetres on the page: the tiles fill the page width and
    shrink to fit under the height limit (then a warning).

    Parameters
    ----------
    examples : pandas.DataFrame
        The columns ``score``, ``group``, ``sample`` and ``value`` (and
        ``residual``, if any), as from :func:`select_examples`.
    images : mapping
        For each sample, an image source or a list of them (for example one file
        per region): a NIfTI path (read with nibabel) or an ``(array, spacing)``
        pair, with the voxel spacing in mm for each array axis.
    masks : mapping, optional
        For each sample, a mask (an array or a NIfTI path) or a list of them, in
        the order of its images: the region is the voxels above 0. Default: the
        voxels above *padding*.
    padding : float, default=-2048
        The value of the voxels outside the region.
    regions : int, default=1
        The largest regions of a sample to show, side by side.
    view : {"slice", "mean", "max"}
        The slice through the centre, or the mean or maximum projection.
    scale : {"shared", "fit"}
        One mm scale for all tiles, or each tile fitted to its regions.
    colors : {"grey", "classes"}
        A grey window with a colour bar, or the value classes with a legend.
    window : (float, float), optional
        The value range of the grey scale and of the histograms. Default: the
        1st to 99th percentile, rounded out to tens, of the shown pixels for the
        grey scale, and of all voxels of the shown regions for the histograms.
    classes : sequence of (str, float)
        The label and the lowest value of each class, from low to high; the
        default is ``PLAQUE_CLASSES`` (below 30, 30 to 130, 131 to 350 and above
        350 HU).
    class_colors : sequence, optional
        A colour for each class (default: ``CLASS_COLORS`` for four classes,
        else samples of the same ramp).
    value_label : str, default="CT value (HU)"
        The title of the colour bar and of the histogram axis.
    histogram : bool, default=False
        Draw the value histogram of the shown regions under each tile, on one
        shared axis.
    groups : Series or mapping, optional
        The group of each score (for example its module): the colour of its
        swatch.
    group_colors : mapping, optional
        The colour of each group (default: :func:`~eigenradiomics.module_color_map`).
    subtitles : mapping, optional
        A second line under the name of a score, in normal weight.
    fontsize : float, default=8
        The base of the type scale in points.
    page : str, float or (float, float), default="full"
        A page preset, a width in mm, or a fixed (width, height) in mm.
    title : str, optional
        The figure title.
    path, dpi, save_pdf, save_tiff
        Save the figure, as in :func:`~eigenradiomics.plot_volcano`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import (
        BoundaryNorm,
        LinearSegmentedColormap,
        ListedColormap,
        Normalize,
    )
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import MaxNLocator

    from eigenradiomics import _heatmap_layout as hl
    from eigenradiomics._colors import outline_color
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics.comparison import _clear_tick_labels
    from eigenradiomics.feature_models import _LEGEND_PAD, _block_legend, _move_legend
    from eigenradiomics.plotting import _wrap_balanced, module_color_map

    for name, chosen, allowed in (
        ("view", view, ("slice", "mean", "max")),
        ("scale", scale, ("shared", "fit")),
        ("colors", colors, ("grey", "classes")),
    ):
        if chosen not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {chosen!r}.")
    if isinstance(regions, bool) or not isinstance(regions, int) or regions < 1:
        raise ValueError(f"regions must be a positive integer, got {regions!r}.")
    missing_columns = {"score", "group", "sample", "value"} - set(examples.columns)
    if missing_columns:
        raise KeyError(f"examples lacks the columns {sorted(missing_columns)}.")
    if examples.empty:
        raise ValueError("examples is empty.")
    samples = list(dict.fromkeys(examples["sample"]))
    missing = [sample for sample in samples if sample not in images]
    if missing:
        raise KeyError(f"images has no entry for the samples {missing}.")

    # The views of each sample, read once.
    views: dict[Any, list[tuple[np.ndarray, np.ndarray, list[float], np.ndarray]]] = {}
    for sample in samples:
        sources = images[sample] if isinstance(images[sample], list) else [images[sample]]
        own = None
        if masks is not None:
            own = masks[sample] if isinstance(masks[sample], list) else [masks[sample]]
        views[sample] = [
            _view(values, part, spacing, view)
            for values, part, spacing in _regions(sources, own, padding, regions)
        ]

    def rounded(arrays: list[np.ndarray]) -> tuple[float, float]:
        """The 1st to 99th percentile of the values, rounded out to tens."""
        low, high = np.percentile(np.concatenate(arrays) if arrays else [0.0, 1.0], [1, 99])
        return float(np.floor(low / 10) * 10), float(np.ceil(high / 10) * 10)

    drawn = [v for found in views.values() for v in found]
    grey = window if window is not None else rounded([v[0][np.isfinite(v[0])] for v in drawn])
    spread = window if window is not None else rounded([v[3] for v in drawn])  # all voxels
    lowest, highest = float(grey[0]), float(max(grey[1], grey[0] + 1e-9))
    hist_low, hist_high = float(spread[0]), float(max(spread[1], spread[0] + 1e-9))

    # The colours: a grey window, or the classes.
    edges = np.array([edge for _, edge in classes], dtype=float)
    if colors == "classes":
        ramp = LinearSegmentedColormap.from_list("eigen_classes", CLASS_COLORS)
        palette = (
            list(class_colors)
            if class_colors is not None
            else (
                list(CLASS_COLORS)
                if len(classes) == 4
                else [ramp(t) for t in np.linspace(0, 1, len(classes))]
            )
        )
        cmap: Any = ListedColormap(palette)
        norm: Any = BoundaryNorm(np.arange(-0.5, len(classes)), len(classes))
    else:
        cmap = LinearSegmentedColormap.from_list("eigen_ct", ["#000000", "#EBEBEB"])
        norm = Normalize(lowest, highest)

    def shown(image: np.ndarray) -> np.ndarray:
        """The pixels as drawn: values, or class numbers (NaN outside the region)."""
        if colors == "grey":
            return image
        out = np.full(image.shape, np.nan)
        known = np.isfinite(image)
        out[known] = np.searchsorted(edges, image[known], side="right") - 1
        return np.asarray(np.clip(out, 0, len(classes) - 1), dtype=float)

    # The rows (scores) and the columns (groups, then the tiles of a group).
    scores = list(dict.fromkeys(examples["score"]))
    present = list(dict.fromkeys(examples["group"]))
    order = [g for g in _GROUPS if g in present] + [g for g in present if g not in _GROUPS]
    number = examples["value"].to_numpy(dtype=float)  # under a tile: the value that chose it
    if "residual" in examples:
        residual = examples["residual"].to_numpy(dtype=float)
        number = np.where(np.isnan(residual), number, residual)
    cells = {
        key: list(zip(part["sample"], part["_number"], strict=True))
        for key, part in examples.assign(_number=number).groupby(["score", "group"], sort=False)
    }
    width_of = {g: max(len(cells.get((s, g), [])) for s in scores) for g in order}
    slots = sum(width_of.values())
    swatch_of: dict[Any, Any] = {}
    if groups is not None:
        group_of = pd.Series(groups).reindex(scores)
        colours = {**module_color_map(group_of.dropna()), **(group_colors or {})}
        swatch_of = {s: colours[group_of[s]] for s in scores if pd.notna(group_of[s])}
    subtitle_of = dict(subtitles or {})

    def span_of(found: Sequence[Any], room: float = 1.0) -> float:
        """The mm side of the square that holds each of the regions in its top *room* share."""
        sides = [max(v[0].shape[0] * v[2][0] / room, v[0].shape[1] * v[2][1]) for v in found]
        return 1.1 * max(sides, default=1.0)

    shared_span = max(span_of(found) for found in views.values())

    # The layout in millimetres.
    apply_science_style(base_size=fontsize)
    width, limit, fixed = hl.page_size(page)
    small = fontsize - 1
    pt = 25.4 / 72
    line = small * 1.3 * pt  # one line of small text (mm)
    margin, gap, group_gap, label_gap, inner = 2.0, 1.5, 4.0, 3.0, 1.0
    row_gap = 4.0 if histogram else 2.5  # the tick marks of a histogram need room
    swatch = hl.SWATCH if swatch_of else 0.0
    indent = swatch + 1.0 if swatch else 0.0
    # The name and the subtitle of a row wrap, so that they take a quarter of the page at most.
    names = {s: _wrap_balanced(str(s), width / 4 - indent, small) for s in scores}
    notes = {
        s: _wrap_balanced(subtitle_of[s], width / 4 - indent, small) if subtitle_of.get(s) else []
        for s in scores
    }
    label_w = indent + hl.text_width([t for s in scores for t in names[s] + notes[s]], small)
    text_h = line * max(len(names[s]) + len(notes[s]) for s in scores)
    header_h = fontsize * 1.3 * pt + 1.0
    value_h = line + 0.5
    band = value_h if scale == "fit" else 0.0  # a fitted tile: its scale bar under the regions
    ticks_h = 2 * line + 1.0 if histogram else 0.0
    title_lines = (
        _wrap_balanced(title, width - 2 * margin, fontsize + 1, bold=True) if title else []
    )
    title_h = len(title_lines) * (fontsize + 1) * 1.3 * pt + (1.5 if title else 0.0)

    fixed_w = label_w + label_gap + (slots - len(order)) * gap + (len(order) - 1) * group_gap
    widest = ((width - 2 * margin - fixed_w) / slots - (regions - 1) * inner) / regions
    # The most room that the shared scale bar takes: 40% of a tile, a gap and its text.
    scale_w = 0.4 * widest + 1.5 + hl.text_width(["200 mm"], small) if scale == "shared" else 0.0
    fig: Any = plt.figure(figsize=(width / 25.4, 150 / 25.4))
    if colors == "classes":  # in one row when it fits beside the scale bar, else in two
        handles = [
            Patch(facecolor=c, edgecolor=outline_color(c), linewidth=0.5, label=label)
            for c, (label, _) in zip(palette, classes, strict=True)
        ]
        half = (len(handles) + 1) // 2
        room = (width - 2 * margin - (scale_w + 6.0 if scale_w else 0.0)) / width
        legend: Any = _block_legend(
            fig,
            [handles[:half], handles[half:]],
            fontsize,
            loc="upper left",
            anchor=(0, 1),
            max_width=room,
        )
        fig.canvas.draw()
        box = legend.get_window_extent(fig.canvas.get_renderer())
        legend_w, legend_h = box.width / fig.dpi * 25.4, box.height / fig.dpi * 25.4
    else:
        legend_w, legend_h = 40.0, 3.0 + 2 * line + 1.5  # the colour bar, its ticks and title

    def height(side: float) -> float:
        tile_h = side + value_h + (0.3 * side + 1.0 if histogram else 0.0)
        rows_h = len(scores) * max(tile_h, text_h) + (len(scores) - 1) * row_gap
        return float(
            2 * margin + title_h + header_h + rows_h + ticks_h + _LEGEND_PAD * 25.4 + legend_h
        )

    for _ in range(3):  # the title wraps to the figure width, and its lines take height
        side = widest
        while limit is not None and height(side) > limit and side > 8.0:
            side = max(side - 0.5, 8.0)
        tile_w = regions * side + (regions - 1) * inner
        grid_w = slots * tile_w + fixed_w - label_w - label_gap
        content_w = label_w + label_gap + grid_w
        figure_w = (
            width if fixed else min(width, max(content_w, legend_w + scale_w + 6.0) + 2 * margin)
        )
        wrapped = (
            _wrap_balanced(title, figure_w - 2 * margin, fontsize + 1, bold=True) if title else []
        )
        if wrapped == title_lines:
            break
        title_lines = wrapped
        title_h = len(title_lines) * (fontsize + 1) * 1.3 * pt + 1.5
    total_h = height(side)
    if limit is not None and total_h > limit + 0.5:
        warnings.warn(
            f"The figure needs {total_h:.0f} mm, more than the {limit:.0f} mm of the page; use "
            "a larger page, fewer scores or fewer examples.",
            stacklevel=2,
        )
    figure_h = max(limit, total_h) if fixed and limit is not None else total_h
    fig.set_size_inches(figure_w / 25.4, figure_h / 25.4)

    def axes_at(x: float, y: float, w: float, h: float) -> Any:
        """An axes at x, y (mm from the top left) with width w and height h (mm)."""
        return fig.add_axes((x / figure_w, 1 - (y + h) / figure_h, w / figure_w, h / figure_h))

    def text_at(x: float, y: float, text: str, **style: Any) -> Any:
        return fig.text(x / figure_w, 1 - y / figure_h, text, **style)

    left = (figure_w - content_w) / 2
    grid_x = left + label_w + label_gap
    top = (figure_h - total_h) / 2 + margin + title_h
    tile_h = side + value_h + (0.3 * side + 1.0 if histogram else 0.0)
    row_h = max(tile_h, text_h)
    bins = np.linspace(hist_low, hist_high, 41)
    centres = (bins[:-1] + bins[1:]) / 2
    bin_colours = (
        [cmap(norm(c)) for c in shown(centres)] if colors == "classes" else ["0.45"] * len(centres)
    )
    histograms = []
    fitted: list[bool] = []  # for each fitted tile: its scale bar fits
    for row, score in enumerate(scores):
        y = top + header_h + row * (row_h + row_gap)
        lines = [(t, "0.1") for t in names[score]] + [(t, "0.25") for t in notes[score]]
        name_y = y + side / 2 - (len(lines) - 1) * line / 2  # centred beside the tiles
        if score in swatch_of:
            colour = swatch_of[score]
            fig.patches.append(
                Rectangle(
                    (left / figure_w, 1 - (name_y + swatch / 2) / figure_h),
                    swatch / figure_w,
                    swatch / figure_h,
                    transform=fig.transFigure,
                    facecolor=colour,
                    edgecolor=outline_color(colour),
                    linewidth=0.4,
                )
            )
        for k, (text, colour) in enumerate(lines):
            text_at(
                left + indent,
                name_y + k * line,
                text,
                ha="left",
                va="center",
                fontsize=small,
                color=colour,
            )
        x = grid_x
        for group in order:
            start = x
            for index in range(width_of[group]):
                if index < len(cells.get((score, group), [])):
                    sample, value = cells[score, group][index]
                    found = views[sample]
                    span = shared_span if scale == "shared" else span_of(found, 1 - band / side)
                    lift = band * span / side  # the regions stand over the band
                    step = span + inner * span / side  # one region and the gap, in data mm
                    ax = axes_at(x, y, tile_w, side)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
                    for spine in ax.spines.values():
                        spine.set_color("0.85")
                        spine.set_linewidth(0.4)
                    for k, (image, mask, sizes, _) in enumerate(found):
                        h, w = image.shape[0] * sizes[0], image.shape[1] * sizes[1]
                        cx, cy = k * step + span / 2, (span + lift) / 2
                        extent = (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)
                        ax.imshow(
                            np.ma.masked_invalid(shown(image)),
                            extent=extent,
                            origin="lower",
                            interpolation="nearest",
                            cmap=cmap,
                            norm=norm,
                        )
                        sy, sx = sizes  # the outline: one empty pixel around, finer
                        ax.contour(
                            np.kron(np.pad(mask, 1).astype(float), np.ones((4, 4))),
                            levels=[0.5],
                            extent=(
                                extent[0] - sx,
                                extent[1] + sx,
                                extent[2] - sy,
                                extent[3] + sy,
                            ),
                            origin="lower",
                            colors="0.2",
                            linewidths=0.5,
                        )
                    if not found:
                        ax.text(
                            0.5,
                            0.5,
                            "no region",
                            transform=ax.transAxes,
                            ha="center",
                            va="center",
                            fontsize=small,
                            color="0.3",
                        )
                    ax.set_xlim(0, regions * step - inner * span / side)
                    ax.set_ylim(0, span)
                    ax.set_aspect("auto")
                    if scale == "fit":  # its scale bar in the band, at the right

                        def fits(mm: float, span: float = span) -> bool:
                            """The bar and its label fit inside the tile."""
                            label = hl.text_width([f"{mm:g} mm"], small)
                            return bool(mm * side / span + label + 3.0 <= tile_w)

                        length = _bar_length(span, fits)
                        fitted.append(fits(length))
                        if fitted[-1]:  # else the tile is too small for its bar and label
                            end = ax.get_xlim()[1] - span / side  # 1 mm from the edge
                            ax.plot(
                                [end - length, end], [lift / 2] * 2, color="0.1", linewidth=1.0
                            )
                            ax.text(
                                end - length - 1.5 * span / side,
                                lift / 2,
                                f"{length:g} mm",
                                ha="right",
                                va="center",
                                fontsize=small,
                                color="0.1",
                            )
                    text_at(
                        x + tile_w / 2,
                        y + side + 0.5,
                        minus(f"{value:.2f}"),
                        ha="center",
                        va="top",
                        fontsize=small,
                    )
                    if histogram:
                        hist = axes_at(x, y + side + value_h + 1.0, tile_w, 0.3 * side)
                        values = np.concatenate([v[3] for v in found]) if found else np.array([])
                        counts = np.histogram(np.clip(values, hist_low, hist_high), bins)[0]
                        hist.bar(
                            centres,
                            counts / max(counts.max(), 1),
                            width=bins[1] - bins[0],
                            color=bin_colours,
                            linewidth=0,
                        )
                        hist.set_xlim(hist_low, hist_high)
                        hist.set_ylim(0, 1.08)
                        hist.set_yticks([])
                        hist.grid(False)
                        for edge in ("left", "right", "top"):
                            hist.spines[edge].set_visible(False)
                        hist.tick_params(axis="x", labelbottom=row == len(scores) - 1, length=2)
                        histograms.append(hist)
                x += tile_w + gap
            if row == 0:  # the column header over the tiles of the group
                text_at(
                    (start + x - gap) / 2,
                    top + header_h - 1.0,
                    group.capitalize(),
                    ha="center",
                    va="bottom",
                    fontsize=fontsize,
                    fontweight="bold",
                )
            x += group_gap - gap
    if not all(fitted):
        warnings.warn(
            f"The scale bar does not fit in {fitted.count(False)} of the {len(fitted)} tiles, "
            'which show none; use a larger page, fewer examples or scale="shared".',
            stacklevel=2,
        )
    if histograms:
        for hist in histograms:
            hist.xaxis.set_major_locator(MaxNLocator(nbins=3))
        _clear_tick_labels(fig, histograms)  # no two tick labels run together
        rows_bottom = top + header_h + len(scores) * row_h + (len(scores) - 1) * row_gap
        text_at(
            grid_x + grid_w / 2,
            rows_bottom + ticks_h,
            value_label,
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )

    # The legend row: the colour bar or the classes, then the scale bar.
    legend_top = top + header_h + len(scores) * row_h + (len(scores) - 1) * row_gap
    legend_top += ticks_h + _LEGEND_PAD * 25.4
    length = _bar_length(shared_span)
    paper = length / shared_span * side  # the scale bar on the page (mm)
    if scale == "shared":
        scale_w = paper + 1.5 + hl.text_width([f"{length:g} mm"], small)
    row_w = legend_w + (6.0 + scale_w if scale_w else 0.0)
    first = grid_x + (grid_w - row_w) / 2  # centred under the tiles, inside the page
    first = min(max(first, margin), figure_w - margin - row_w)
    if colors == "classes":
        _move_legend(  # measured at the dpi of the file, in its pixels
            fig,
            legend,
            lambda box, _: (
                first * fig.dpi / 25.4 - box.x0,
                (figure_h - legend_top) * fig.dpi / 25.4 - box.y1,
            ),
            dpi,
        )
    else:
        bar = axes_at(first, legend_top, legend_w, 3.0)
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar, orientation="horizontal"
        )
        bar.xaxis.set_major_locator(MaxNLocator(nbins=4))
        bar.set_xlabel(value_label, fontsize=small, labelpad=1.0)
        bar.tick_params(labelsize=small, length=2)
    if scale_w:
        x0 = first + legend_w + 6.0
        y0 = legend_top + (legend_h / 2 if colors == "classes" else 1.5)  # beside the middle
        fig.lines.append(
            Line2D(
                [x0 / figure_w, (x0 + paper) / figure_w],
                [1 - y0 / figure_h] * 2,
                transform=fig.transFigure,
                color="0.1",
                linewidth=1.0,
            )
        )
        text_at(x0 + paper + 1.5, y0, f"{length:g} mm", ha="left", va="center", fontsize=small)
    if title_lines:
        text_at(
            figure_w / 2,
            margin,
            "\n".join(title_lines),
            ha="center",
            va="top",
            fontsize=fontsize + 1,
            fontweight="bold",
        )
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig
