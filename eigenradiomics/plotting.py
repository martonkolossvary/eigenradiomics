"""Public plotting utilities for eigenradiomics."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from eigenradiomics.catalog import FeatureCatalog

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from scipy.cluster.hierarchy import dendrogram, leaves_list

from eigenradiomics._colors import (  # noqa: F401  (the scales are public here)
    DIVERGING_CMAP,
    DIVERGING_COLORS,
    FAMILY_GROUP_COLORS,
    SEQUENTIAL_CMAP,
    SEQUENTIAL_COLORS,
    module_palette,
)
from eigenradiomics._plotting import OKABE_ITO
from eigenradiomics._r_colors import color_hex
from eigenradiomics._utils import _format_family_name, _save_figure
from eigenradiomics.artifacts import ReductionArtifacts

#: EIGEN_VIBRANT: brand-signature qualitative palette (default for categorical strips).
EIGEN_VIBRANT: list[str] = [
    "#4F46E5",  # indigo
    "#F43F5E",  # rose/coral
    "#0D9488",  # teal
    "#D97706",  # amber
    "#10B981",  # emerald
    "#0EA5E9",  # sky blue
    "#8B5CF6",  # violet
    "#1E293B",  # slate
]

#: Okabe-Ito with black last: the default colours of the module composition panel.
_CVD_SAFE: list[str] = [*OKABE_ITO[1:], OKABE_ITO[0]]

#: Default bar colour when "by_module" is requested but no modules are available.
_DEFAULT_BAR_COLOR = "#4477AA"


@dataclass
class Strip:
    """A categorical annotation strip drawn above the heatmap (a top track).

    Parameters
    ----------
    data : pandas.Series
        Per-feature category, indexed by feature name.
    title : str, optional
        Strip name shown at its left edge and as the legend title (defaults to
        the Series name).
    colors : mapping, optional
        ``{category: colour}``; otherwise the EIGEN_VIBRANT palette is assigned
        (``tab20`` for more than 8 categories). Neither palette is checked for
        colour-vision deficiency, so pass ``colors`` when that matters.
    """

    data: pd.Series
    title: str | None = None
    colors: Mapping[Any, Any] | None = None


@dataclass
class Bar:
    """A numeric annotation bar track drawn below the heatmap (a bottom track).

    Parameters
    ----------
    data : pandas.Series
        Per-feature numeric value, indexed by feature name.
    title : str, optional
        Track name shown at its left edge (defaults to the Series name).
    color : str
        ``"by_module"`` (default) colours each bar by its feature's module;
        otherwise any Matplotlib colour applied to all bars.
    reference : float, optional
        If set, draw a dashed horizontal reference line (e.g. ``-log10(0.05)``).
    symmetric : bool, default=False
        Draw a signed track: the y axis is symmetric about a zero line, and the
        reference line is drawn at ``+reference`` and ``-reference``. Use it for
        a signed Manhattan track, ``sign(effect) * -log10 p``, with the FDR cut
        (for example ``FeatureAssociationResult.bar("signed_neg_log10_p",
        reference="fdr", symmetric=True)``).
    """

    data: pd.Series
    title: str | None = None
    color: str = "by_module"
    reference: float | None = None
    symmetric: bool = False


@dataclass
class CorrPanel:
    """A feature-by-variable correlation panel drawn to the right of the heatmap.

    Parameters
    ----------
    data : pandas.DataFrame
        ``(n_features, n_variables)`` correlations, indexed by feature name (e.g.
        from :func:`~eigenradiomics.compute_clinical_correlations`).
    cmap : str
        Diverging colourmap (``"RdBu_r"`` by default).
    vmin, vmax : float
        Colour limits, symmetric about zero by default (``-1`` / ``1``).
    label : str
        Label for the panel's colourbar.
    groups : mapping, optional
        ``{title: [columns]}``. The panel shows these columns in this order, with
        a gap and the title above each group (for example ``{"Clinical": [...],
        "Volumes": [...], "Change": [...]}``). Without it, all columns in order.
    fdr : pandas.DataFrame, optional
        FDR q-values with the index and columns of *data* (for example
        ``compute_clinical_correlations(..., return_p=True)["p_fdr"]``). A dot
        marks each cell with a q-value below *alpha*.
    alpha : float, default=0.05
        The FDR threshold of the marks.
    """

    data: pd.DataFrame
    cmap: str = "RdBu_r"
    vmin: float = -1.0
    vmax: float = 1.0
    label: str = "Correlation"
    groups: Mapping[str, Sequence[Any]] | None = None
    fdr: pd.DataFrame | None = None
    alpha: float = 0.05

    def layout(self) -> tuple[list[Any], list[tuple[str, float]]]:
        """Return the panel columns (None for a gap) and the title and centre of each group."""
        if self.groups is None:
            return list(self.data.columns), []
        columns: list[Any] = []
        titles: list[tuple[str, float]] = []
        for title, members in self.groups.items():
            members = list(members)
            unknown = [name for name in members if name not in self.data.columns]
            if unknown:
                raise ValueError(f"CorrPanel group {title!r} names unknown columns: {unknown}.")
            if columns:
                columns.append(None)
            titles.append((str(title), len(columns) + (len(members) - 1) / 2))
            columns.extend(members)
        shown = [name for name in columns if name is not None]
        if len(set(shown)) != len(shown):
            raise ValueError("CorrPanel groups name a column more than once.")
        return columns, titles


def _as_similarity_frame(similarity: NDArray | pd.DataFrame) -> pd.DataFrame:
    """Coerce *similarity* to a square feature-by-feature DataFrame."""
    if isinstance(similarity, pd.DataFrame):
        if similarity.shape[0] != similarity.shape[1]:
            raise ValueError(f"similarity must be square, got shape {similarity.shape}.")
        return similarity
    arr = np.asarray(similarity, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"similarity must be a square 2-D matrix, got shape {arr.shape}.")
    names = [f"feature_{i}" for i in range(arr.shape[0])]
    return pd.DataFrame(arr, index=names, columns=names)


def _assign_colors(
    categories: Sequence[Any],
    explicit: Mapping[Any, Any] | None,
    palette: Sequence[Any] = EIGEN_VIBRANT,
) -> dict[Any, Any]:
    """Map each category to a colour (explicit overrides; else a palette).

    More categories than palette colours fall back to ``tab20``, with a warning.
    """
    if explicit is not None:
        return {category: explicit.get(category, "lightgrey") for category in categories}
    colors: list[Any] = list(palette)
    if len(categories) > len(colors):
        warnings.warn(
            f"{len(categories)} categories are more than the {len(colors)} palette colours, so "
            "they get tab20 colours, which are not colour-blind safe. Pass explicit colours, or "
            "join small categories.",
            UserWarning,
            stacklevel=3,
        )
        tab = plt.get_cmap("tab20")
        colors = [tab(i % 20) for i in range(len(categories))]
    return {category: colors[i] for i, category in enumerate(categories)}


def _r_module_colors(categories: Sequence[Any]) -> dict[Any, Any] | None:
    """Return the R colour of each label when every label is an R WGCNA module colour."""
    values = [color_hex(str(category)) for category in categories]
    return dict(zip(categories, values, strict=True)) if all(values) else None


def _module_order(labels: pd.Series, unassigned: Any) -> list[Any]:
    """Return the modules from the largest to the smallest, with *unassigned* last.

    Modules of equal size keep the order in which they first appear.
    """
    present = labels.dropna()
    sizes = present.value_counts()
    first_seen = list(dict.fromkeys(present))
    return sorted(first_seen, key=lambda module: (module == unassigned, -int(sizes[module])))


def _feature_signs(flip: pd.Series | Sequence[float], feature_names: list[Any]) -> pd.Series:
    """Return +1 or -1 for each feature; NaN and 0 keep the sign (+1)."""
    if isinstance(flip, pd.Series):
        signs = flip.reindex(feature_names)
    else:
        values = list(flip)
        if len(values) != len(feature_names):
            raise ValueError(
                f"flip has {len(values)} entries but the similarity matrix has "
                f"{len(feature_names)} features."
            )
        signs = pd.Series(values, index=feature_names)
    signs = pd.to_numeric(signs, errors="raise").astype(float).fillna(1.0).replace(0.0, 1.0)
    if not signs.isin([1.0, -1.0]).all():
        raise ValueError("flip must be +1 or -1 (or NaN or 0, which keep the sign).")
    return signs


def _lower_values(
    lower: NDArray | pd.DataFrame, sim: pd.DataFrame, order_names: list[Any]
) -> NDArray:
    """Return the *lower* matrix in the display order (an array follows the *sim* order)."""
    frame = _as_similarity_frame(lower)
    if not isinstance(lower, pd.DataFrame):
        if frame.shape != sim.shape:
            raise ValueError(
                f"lower has shape {frame.shape}, but the similarity matrix has {sim.shape}."
            )
        frame = pd.DataFrame(frame.to_numpy(), index=sim.index, columns=sim.columns)
    missing = [
        name for name in order_names if name not in frame.index or name not in frame.columns
    ]
    if missing:
        names = ", ".join(map(str, missing[:5]))
        raise ValueError(f"lower lacks {len(missing)} feature(s) of the plot: {names}.")
    values: NDArray = frame.loc[order_names, order_names].to_numpy(dtype=float)
    return values


def _text_width(labels: Sequence[Any], points: float) -> float:
    """Return the width in inches of the widest line of *labels* at *points* (default font)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    lines = [line for label in labels for line in str(label).split("\n") if line]
    if not lines:
        return 0.0
    measure, font = TextToPath(), FontProperties(size=points)
    widths = [measure.get_text_width_height_descent(line, font, ismath=False)[0] for line in lines]
    return max(widths) / 72.0


def _final_figsize(
    width_mm: float,
    width_ratios: list[float],
    height_ratios: list[float],
    spacing: tuple[float, float],
    heat_cell: tuple[int, int],
    margins: dict[str, float],
    label_width: float,
) -> tuple[tuple[float, float], dict[str, float], float]:
    """Return the figure size in inches at which the heatmap is square, the margins and its side.

    The left margin grows when the track titles left of the heatmap are wider
    than the columns there (the dendrogram and the module strip).
    """
    width = width_mm / 25.4
    wspace, hspace = spacing
    heat_row, heat_col = heat_cell
    ncols, nrows = len(width_ratios), len(height_ratios)
    margins = dict(margins)
    for _ in range(3):
        cell_w = (width - margins["left"] - margins["right"]) / (ncols + wspace * (ncols - 1))
        norm_w = cell_w * ncols / sum(width_ratios)
        left_columns = sum(width_ratios[:heat_col]) * norm_w + wspace * cell_w * heat_col
        margins["left"] = 0.04 + max(0.0, label_width - left_columns)
    cell_w = (width - margins["left"] - margins["right"]) / (ncols + wspace * (ncols - 1))
    heat_w = width_ratios[heat_col] * cell_w * ncols / sum(width_ratios)
    cell_h = heat_w * sum(height_ratios) / (height_ratios[heat_row] * nrows)
    grid_h = cell_h * (nrows + hspace * (nrows - 1))
    return (width, grid_h + margins["top"] + margins["bottom"]), margins, heat_w


def _runs(labels: Sequence[Any]) -> list[tuple[Any, int, int]]:
    """Return each run of equal labels as (label, start, stop); NaN makes its own runs."""
    runs: list[tuple[Any, int, int]] = []
    for index, label in enumerate(labels):
        same = runs and (runs[-1][0] == label or (pd.isna(runs[-1][0]) and pd.isna(label)))
        if same:
            runs[-1] = (runs[-1][0], runs[-1][1], index + 1)
        else:
            runs.append((label, index, index + 1))
    return runs


def _draw_edges(
    axes: Sequence[Axes], positions: Sequence[float], *, rows: bool, cols: bool
) -> None:
    """Draw thin lines at the module edges (between rows and/or between columns)."""
    for ax in axes:
        for position in positions:
            if cols:
                ax.axvline(position, color="0.15", linewidth=0.4, zorder=3)
            if rows:
                ax.axhline(position, color="0.15", linewidth=0.4, zorder=3)


def _align_rows(obj: Any, index: pd.Index | None, what: str) -> Any:
    """Put a pandas *obj* in the row order of *index*, by index label.

    An array, or a call with no reference *index*, stays positional.
    """
    if index is None or not isinstance(obj, (pd.Series, pd.DataFrame)):
        return obj
    same_labels = len(obj.index) == len(index) and bool(obj.index.isin(index).all())
    if not (obj.index.is_unique and index.is_unique and same_labels):
        raise ValueError(
            f"{what} must have the same unique index labels as the other pandas input; "
            "pass arrays to pair the samples by position."
        )
    return obj.loc[index]


def _check_lengths(**values: Any) -> None:
    """Raise when the inputs do not have the same number of samples."""
    lengths = {name: len(value) for name, value in values.items()}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise ValueError(f"Inputs must have the same number of samples, got {detail}.")


def _as_strip(item: pd.Series | Strip) -> Strip:
    """Normalize a top-track input to a :class:`Strip`."""
    if isinstance(item, Strip):
        return item
    if isinstance(item, pd.Series):
        return Strip(data=item, title=item.name)
    raise TypeError(f"top tracks must be a pandas Series or Strip, got {type(item).__name__}.")


def _as_bar(item: pd.Series | Bar) -> Bar:
    """Normalize a bottom-track input to a :class:`Bar`."""
    if isinstance(item, Bar):
        return item
    if isinstance(item, pd.Series):
        return Bar(data=item, title=item.name)
    raise TypeError(f"bottom tracks must be a pandas Series or Bar, got {type(item).__name__}.")


def _as_corr_panel(item: pd.DataFrame | CorrPanel) -> CorrPanel:
    """Normalize a right-panel input to a :class:`CorrPanel`."""
    if isinstance(item, CorrPanel):
        return item
    if isinstance(item, pd.DataFrame):
        return CorrPanel(data=item)
    raise TypeError(f"right must be a pandas DataFrame or CorrPanel, got {type(item).__name__}.")


def plot_clustered_heatmap(
    similarity: NDArray | pd.DataFrame | ReductionArtifacts,
    *,
    cluster_labels: pd.Series | Sequence[Any] | None = None,
    linkage: NDArray | None = None,
    order: Sequence[Any] | NDArray | None = None,
    cluster_colors: Mapping[Any, Any] | None = None,
    unassigned_label: Any = "grey",
    top: Sequence[pd.Series | Strip] | None = None,
    bottom: Sequence[pd.Series | Bar] | None = None,
    right: pd.DataFrame | CorrPanel | None = None,
    cmap: str = "magma",
    vmin: float | None = None,
    vmax: float | None = None,
    below_cutoff_color: str | None = None,
    lower: NDArray | pd.DataFrame | None = None,
    upper_label: str | None = None,
    lower_label: str | None = None,
    flip: pd.Series | Sequence[float] | None = None,
    show_dendrogram: bool = True,
    show_cluster_strip: bool = True,
    show_legend: bool = True,
    show_module_edges: bool = False,
    show_module_names: bool = False,
    labels: Any = "auto",
    colorbar_label: str = "Similarity",
    figsize: tuple[float, float] | None = None,
    width_mm: float | None = None,
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot a clustered feature-by-feature similarity heatmap.

    "Bring your own" inputs: pass any symmetric ``similarity`` matrix plus,
    optionally, a per-feature ``cluster_labels`` assignment, a SciPy ``linkage``
    matrix (left dendrogram), an explicit feature ``order``, categorical
    annotation strips via ``top``, and numeric annotation bars via ``bottom``. A
    :class:`~eigenradiomics.ReductionArtifacts` may be passed directly as
    ``similarity``; its fields fill any argument left unset.

    Parameters
    ----------
    similarity : ndarray, DataFrame, or ReductionArtifacts
        Symmetric ``(n_features, n_features)`` similarity, or a reducer's artifacts.
    cluster_labels : Series or sequence, optional
        Per-feature cluster / module label; drives the left colour strip, the
        default ordering, and ``"by_module"`` bar colours.
    linkage : ndarray, optional
        SciPy linkage matrix; drives the left dendrogram and leaf ordering.
    order : sequence, optional
        Explicit feature ordering (overrides the linkage leaves). A subset of
        the features plots only that subset. When the dendrogram is drawn, the
        order must be the linkage leaf order; else pass ``show_dendrogram=False``.
    cluster_colors : mapping, optional
        ``{label: colour}`` for the module strip/legend/bars. Without it, labels
        that are all R WGCNA module colours (as the ``WGCNAReducer`` modules)
        get their R colours, and other labels get a palette.
    unassigned_label : default="grey"
        The label of the features in no module. The legend lists the modules
        from the largest to the smallest, and this label last.
    top : sequence of Series or Strip, optional
        Categorical annotation strips drawn above the heatmap.
    bottom : sequence of Series or Bar, optional
        Numeric annotation bar tracks drawn below the heatmap.
    right : DataFrame or CorrPanel, optional
        Feature-by-variable correlation panel (e.g. features vs clinical
        variables) drawn to the right with its own diverging colourbar.
    cmap, vmin, vmax, below_cutoff_color :
        Similarity colour scaling (``below_cutoff_color`` is ``set_under``).
    lower : ndarray or DataFrame, optional
        A second square matrix of the same features (for example the
        correlations of the change), drawn below the diagonal; ``similarity``
        fills the diagonal and the part above it. A DataFrame aligns by feature
        name; an array follows the ``similarity`` order.
    upper_label, lower_label : str, optional
        Labels of the two matrices, in the top-right and bottom-left corners.
    flip : Series or sequence, optional
        A sign (+1 or -1) for each feature, for example the sign of its kME.
        The matrix values become ``value * sign_i * sign_j``, so each module
        block of a signed correlation matrix shows one sign. NaN and 0 keep the
        sign. A black mark in a thin column left of the heatmap marks each
        flipped feature. The right panel and the bottom bars do not change.
    show_dendrogram, show_cluster_strip, show_legend : bool
        Toggle the left dendrogram, the left cluster strip, and the legend column.
    show_module_edges : bool, default=False
        Draw thin lines at the module edges across the heatmap, the strips, the
        bottom tracks and the right panel.
    show_module_names : bool, default=False
        Write each module name at the centre of its longest run on the module
        strip, when it fits there (not for ``unassigned_label``).
    labels : "auto", sequence, Series, None, or False
        Feature tick labels. ``"auto"`` shows names only for small matrices. A
        sequence gives one label per feature in the similarity index order; a
        Series aligns by feature name. The labels follow the display order.
    colorbar_label : str
        Label for the similarity colourbar.
    figsize : tuple, optional
        Figure size; auto-sized from the feature count otherwise.
    width_mm : float, optional
        Draw the figure at this final width in mm (for example 180 for a
        full-width journal figure); it overrides ``figsize``. The heatmap is
        square, all text is 7 pt or more at this size, and a saved file has
        exactly this width (it is not cropped).
    title : str, optional
        Figure title.
    path : str or Path, optional
        Destination file path to save the generated figure.
    dpi : int, default=300
        The resolution in dots per inch (DPI) for saving the image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy of the plot. Enabled globally by the
        ``SAVE_PDF`` environment variable.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy of the plot. Enabled globally by the
        ``SAVE_TIFF`` environment variable. DPI is set by the ``TIFF_DPI`` environment
        variable (falling back to ``dpi``).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    # 1. Resolve inputs (a ReductionArtifacts fills any unset argument).
    if isinstance(similarity, ReductionArtifacts):
        artifacts = similarity
        if artifacts.similarity is None:
            raise ValueError(
                "ReductionArtifacts has no `similarity` matrix; fit the reducer "
                "with store_tom=True (WGCNA) or pass a similarity matrix directly."
            )
        sim = artifacts.similarity
        if cluster_labels is None:
            cluster_labels = artifacts.cluster_labels
        if linkage is None:
            linkage = artifacts.linkage
        if order is None:
            order = artifacts.feature_order
    else:
        sim = _as_similarity_frame(similarity)

    feature_names = list(sim.index)

    labels_series: pd.Series | None = None
    if cluster_labels is not None:
        if isinstance(cluster_labels, pd.Series):
            labels_series = cluster_labels.reindex(feature_names)
        else:
            labels_series = pd.Series(list(cluster_labels), index=feature_names)

    strips = [_as_strip(item) for item in top] if top is not None else []
    bars = [_as_bar(item) for item in bottom] if bottom is not None else []
    corr_panel = _as_corr_panel(right) if right is not None else None

    # 2. Determine the display order (feature names).
    if order is not None:
        order_names = list(order)
        unknown = [name for name in order_names if name not in set(feature_names)]
        if unknown:
            raise ValueError(
                f"`order` contains {len(unknown)} name(s) absent from the similarity "
                f"index: {', '.join(map(str, unknown[:5]))}."
            )
        if len(set(order_names)) != len(order_names):
            raise ValueError("`order` contains duplicate names.")
        # The dendrogram draws all features in leaf order. Another order, or a
        # subset, puts the rows out of line with the tree.
        if show_dendrogram and linkage is not None:
            leaf_names = [feature_names[i] for i in leaves_list(np.asarray(linkage))]
            if order_names != leaf_names:
                raise ValueError(
                    "`order` is not the linkage leaf order (or it is a subset of the "
                    "features), so the dendrogram cannot align with the rows. Pass "
                    "show_dendrogram=False to plot this order."
                )
    elif linkage is not None:
        order_names = [feature_names[i] for i in leaves_list(np.asarray(linkage))]
    elif labels_series is not None:
        order_names = list(labels_series.sort_values(kind="stable").index)
    else:
        order_names = feature_names

    n = len(order_names)
    ordered = sim.loc[order_names, order_names]
    ordered_values = ordered.to_numpy(dtype=float)
    signs = (
        _feature_signs(flip, feature_names).loc[order_names].to_numpy()
        if flip is not None
        else None
    )
    if signs is not None:
        ordered_values = ordered_values * np.outer(signs, signs)
    if lower is not None:
        lower_values = _lower_values(lower, sim, order_names)
        if signs is not None:
            lower_values = lower_values * np.outer(signs, signs)
        below = np.tril(np.ones((n, n), dtype=bool), k=-1)
        ordered_values = np.where(below, lower_values, ordered_values)
    if not np.isfinite(ordered_values).any():
        raise ValueError("similarity matrix has no finite values to plot.")
    if vmin is None:
        vmin = float(np.nanmin(ordered_values))
    if vmax is None:
        vmax = float(np.nanmax(ordered_values))

    if isinstance(labels, str) and labels == "auto":
        tick_labels = order_names if n <= 60 else None
    elif labels is None or labels is False:
        tick_labels = None
    else:
        # A label sequence follows the similarity index; a Series aligns by
        # feature name. Put the labels in the display order.
        if isinstance(labels, pd.Series):
            label_map = labels.reindex(feature_names)
        else:
            label_values = list(labels)
            if len(label_values) != len(feature_names):
                raise ValueError(
                    f"`labels` has {len(label_values)} entries but the similarity matrix "
                    f"has {len(feature_names)} features."
                )
            label_map = pd.Series(label_values, index=feature_names)
        tick_labels = list(label_map.loc[order_names])

    # 3. Colours for categorical tracks + legend blocks.
    draw_dendro = show_dendrogram and linkage is not None
    draw_strip = show_cluster_strip and labels_series is not None
    n_top = len(strips)
    n_bottom = len(bars)

    module_color_map: dict[Any, Any] | None = None
    legend_blocks: list[tuple[str, dict[Any, Any]]] = []
    if draw_strip:
        assert labels_series is not None
        module_cats = _module_order(labels_series.loc[order_names], unassigned_label)
        explicit = cluster_colors if cluster_colors is not None else _r_module_colors(module_cats)
        module_color_map = _assign_colors(module_cats, explicit)
        legend_blocks.append(("Module", module_color_map))
    strip_color_maps: list[dict[Any, Any]] = []
    for index, strip in enumerate(strips):
        ordered_cats = strip.data.reindex(order_names)
        unique_cats = list(dict.fromkeys(ordered_cats.dropna()))
        color_map = _assign_colors(unique_cats, strip.colors)
        strip_color_maps.append(color_map)
        legend_blocks.append((strip.title or f"strip {index + 1}", color_map))

    has_legend = show_legend and bool(legend_blocks)

    # 4. Lay out the panels (rows: top strips, heatmap, bottom bars, colorbar;
    #    cols: dendro, cluster strip, heatmap, correlation panel, legend).
    panel_columns, panel_titles = corr_panel.layout() if corr_panel is not None else ([], [])
    corr_ratio = (
        float(np.clip(0.5 * len(panel_columns), 1.4, 4.5)) if corr_panel is not None else 0.0
    )
    width_ratios: list[float] = []
    col: dict[str, int] = {}
    if draw_dendro:
        col["dendro"] = len(width_ratios)
        width_ratios.append(1.6)
    if draw_strip:
        col["strip"] = len(width_ratios)
        width_ratios.append(0.30)
    draw_flip = signs is not None and bool((signs < 0).any())
    if draw_flip:
        col["flip"] = len(width_ratios)
        width_ratios.append(0.10)
    col["heat"] = len(width_ratios)
    width_ratios.append(10.0)
    if corr_panel is not None:
        col["corr"] = len(width_ratios)
        width_ratios.append(corr_ratio)
    if has_legend:
        col["legend"] = len(width_ratios)
        width_ratios.append(2.6)

    height_ratios = [0.32] * n_top + [10.0] + [1.1] * n_bottom + [0.45]
    heat_row = n_top
    cbar_row = n_top + 1 + n_bottom
    spacing = (0.02, 0.08)

    # Final size: 7 pt text, exact margins (in inches) and a square heatmap.
    final = width_mm is not None
    label_pt = 7.0 if final else 6.0
    title_pt = 8.0 if final else 12.0
    margins = {"left": 0.04, "right": 0.04, "bottom": 0.4, "top": 0.06}
    if title is not None:
        margins["top"] += title_pt * 1.4 / 72.0
    if panel_titles and n_top == 0:  # the group titles stand above the heatmap row
        margins["top"] += 7.0 * 1.6 / 72.0
    if final:
        assert width_mm is not None
        label_width = max(
            _text_width([bar.title or "" for bar in bars], 7.0) + 0.3 if bars else 0.0,
            _text_width([strip.title or "" for strip in strips], 7.0) + 0.1 if strips else 0.0,
        )
        layout = (width_mm, width_ratios, height_ratios, spacing, (heat_row, col["heat"]))
        figsize, final_margins, heat_in = _final_figsize(*layout, margins, label_width)
        if corr_panel is not None:
            # The rotated column names of the right panel hang below it: keep
            # them above its colourbar with a spacer row.
            names = [name for name in panel_columns if name is not None]
            gap = spacing[1] * heat_in * sum(height_ratios) / (10.0 * len(height_ratios))
            room = 0.11 * n_bottom * heat_in + (n_bottom + 1) * gap
            spare = _text_width(names, 7.0) + 0.12 - room
            if spare > 0:
                height_ratios.insert(cbar_row, 10.0 * spare / heat_in)
                cbar_row += 1
                figsize, final_margins, heat_in = _final_figsize(*layout, margins, label_width)
        margins = final_margins
    elif figsize is None:
        side = float(np.clip(n / 12.0, 6.0, 14.0))
        width = (
            side
            + 2.0
            + (2.6 if has_legend else 0.0)
            + (0.1 * side * corr_ratio + 0.6 if corr_panel is not None else 0.0)
        )
        height = side + 1.0 + 0.4 * n_top + 0.6 * n_bottom
        figsize = (width, height)
    fig = plt.figure(figsize=figsize)
    fig_w, fig_h = fig.get_size_inches()
    # The grid starts right below the title, so no empty band stands above the heatmap.
    edges = {"top": 1.0 - margins["top"] / fig_h}
    if final:
        edges.update(
            left=margins["left"] / fig_w,
            right=1.0 - margins["right"] / fig_w,
            bottom=margins["bottom"] / fig_h,
        )
    grid = fig.add_gridspec(
        len(height_ratios),
        len(width_ratios),
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        wspace=spacing[0],
        hspace=spacing[1],
        **edges,
    )

    # 5. Main heatmap (+ colorbar at the bottom).
    ax_heat = fig.add_subplot(grid[heat_row, col["heat"]])
    cmap_obj = plt.get_cmap(cmap).copy()
    if below_cutoff_color is not None:
        cmap_obj.set_under(below_cutoff_color)
    image = ax_heat.imshow(
        ordered_values,
        aspect="auto",
        cmap=cmap_obj,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    if tick_labels is not None:
        ax_heat.set_yticks(range(n))
        ax_heat.set_yticklabels(tick_labels, fontsize=label_pt)
        if n_bottom == 0:  # x labels move to the bottom-most bar when bars exist
            ax_heat.set_xticks(range(n))
            ax_heat.set_xticklabels(tick_labels, rotation=90, fontsize=label_pt)
        else:
            ax_heat.set_xticks([])
    else:
        ax_heat.set_xticks([])
        ax_heat.set_yticks([])
    if title is not None:
        fig.suptitle(title, weight="bold", fontsize=title_pt, y=1.0 - 0.04 / fig_h, va="top")
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
    for corner_label, x, y, ha, va in (
        (upper_label, 0.99, 0.99, "right", "top"),
        (lower_label, 0.01, 0.01, "left", "bottom"),
    ):
        if corner_label is not None:
            ax_heat.text(
                x, y, corner_label, transform=ax_heat.transAxes, ha=ha, va=va, fontsize=7, bbox=box
            )
    if draw_flip:
        assert signs is not None
        ax_flip = fig.add_subplot(grid[heat_row, col["flip"]])
        ax_flip.imshow(
            np.where(signs < 0, 0.0, 1.0).reshape(n, 1),
            aspect="auto",
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        ax_flip.set_xticks([])
        ax_flip.set_yticks([])
        for spine in ax_flip.spines.values():
            spine.set_visible(False)

    # Compact colourbar tucked into the bottom-left corner under the heatmap.
    cbar_host = grid[cbar_row, col["heat"]].subgridspec(
        1, 2, width_ratios=[0.35, 0.65], wspace=0.0
    )
    ax_cbar = fig.add_subplot(cbar_host[0, 0])
    colorbar = fig.colorbar(image, cax=ax_cbar, orientation="horizontal")
    colorbar.set_label(colorbar_label, fontsize=7.0 if final else None)
    if final:
        ax_cbar.tick_params(labelsize=7.0)

    # 6. Top categorical strips (aligned with the heatmap columns).
    top_axes = _draw_top_strips(fig, grid, strips, strip_color_maps, order_names, col["heat"])

    # 7. Bottom numeric bars (aligned with the heatmap columns).
    bar_axes = _draw_bottom_bars(
        fig,
        grid,
        heat_row + 1,
        bars,
        labels_series,
        module_color_map,
        order_names,
        col["heat"],
        tick_labels,
        label_pt,
    )

    # 7b. Right correlation panel (shares the heatmap row order; own colourbar).
    if corr_panel is not None:
        positions = [i for i, name in enumerate(panel_columns) if name is not None]
        shown = [panel_columns[i] for i in positions]
        panel = np.full((n, len(panel_columns)), np.nan)
        panel[:, positions] = corr_panel.data.reindex(index=order_names, columns=shown).to_numpy(
            dtype=float
        )
        ax_corr = fig.add_subplot(grid[heat_row, col["corr"]])
        corr_image = ax_corr.imshow(
            panel,
            aspect="auto",
            cmap=corr_panel.cmap,
            vmin=corr_panel.vmin,
            vmax=corr_panel.vmax,
            interpolation="nearest",
            origin="upper",
        )
        ax_corr.set_yticks([])
        ax_corr.set_xticks(positions)
        ax_corr.set_xticklabels([str(name) for name in shown], rotation=90, fontsize=7)
        for spine in ax_corr.spines.values():
            spine.set_visible(not panel_titles)  # the gaps show the groups
        for group_title, centre in panel_titles:
            ax_corr.text(
                centre,
                1.005,
                group_title,
                transform=ax_corr.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7,
            )
        if corr_panel.fdr is not None:
            q = corr_panel.fdr.reindex(index=order_names, columns=shown).to_numpy(dtype=float)
            rows, cells = np.nonzero(q < corr_panel.alpha)
            ax_corr.scatter(
                np.asarray(positions)[cells], rows, s=2.0, c="black", marker="o", linewidths=0
            )
            ax_corr.set_xlim(-0.5, len(panel_columns) - 0.5)
            ax_corr.set_ylim(n - 0.5, -0.5)
        # Compact colourbar tucked into the bottom-right corner under the panel.
        corr_cbar_host = grid[cbar_row, col["corr"]].subgridspec(
            1, 2, width_ratios=[0.2, 0.8], wspace=0.0
        )
        ax_corr_cbar = fig.add_subplot(corr_cbar_host[0, 1])
        corr_colorbar = fig.colorbar(corr_image, cax=ax_corr_cbar, orientation="horizontal")
        corr_colorbar.set_label(corr_panel.label, fontsize=7.0 if final else None)
        if final:
            ax_corr_cbar.tick_params(labelsize=7.0)

    # 8. Left dendrogram, aligned row-for-row with the heatmap.
    if draw_dendro:
        ax_dendro = fig.add_subplot(grid[heat_row, col["dendro"]])
        dendrogram(
            np.asarray(linkage),
            orientation="left",
            no_labels=True,
            ax=ax_dendro,
            color_threshold=0,
            above_threshold_color="#555555",
        )
        ax_dendro.set_ylim(10.0 * n, 0.0)
        if final:  # thin lines, so that close leaves stay apart at the final size
            leaf_pt = ax_dendro.get_position().height * fig_h * 72.0 / n
            for collection in ax_dendro.collections:
                collection.set_linewidth(float(np.clip(0.5 * leaf_pt, 0.1, 0.8)))
        ax_dendro.set_xticks([])
        ax_dendro.set_yticks([])
        for spine in ax_dendro.spines.values():
            spine.set_visible(False)

    # 9. Left cluster colour strip.
    if draw_strip:
        assert labels_series is not None and module_color_map is not None
        ordered_labels = labels_series.loc[order_names]
        strip_rgba = np.array(
            [to_rgba(module_color_map.get(label, "lightgrey")) for label in ordered_labels]
        ).reshape(n, 1, 4)
        ax_strip = fig.add_subplot(grid[heat_row, col["strip"]])
        ax_strip.imshow(strip_rgba, aspect="auto", interpolation="nearest")
        ax_strip.set_xticks([])
        ax_strip.set_yticks([])
        if show_module_names:
            longest: dict[Any, tuple[int, int]] = {}
            for label, start, stop in _runs(list(ordered_labels)):
                best_start, best_stop = longest.get(label, (0, 0))
                keep = not pd.isna(label) and label != unassigned_label
                if keep and stop - start > best_stop - best_start:
                    longest[label] = (start, stop)
            row_in = ax_strip.get_position().height * fig_h / n
            for label, (start, stop) in longest.items():
                if _text_width([label], 7.0) + 0.04 > (stop - start) * row_in:
                    continue  # the name does not fit along the run
                red, green, blue, _ = to_rgba(module_color_map.get(label, "lightgrey"))
                dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
                ax_strip.text(
                    0.0,
                    (start + stop - 1) / 2,
                    str(label),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if dark else "black",
                )

    # Thin lines at the module edges, across every panel that shares the order.
    if show_module_edges and labels_series is not None:
        edge_runs = _runs(list(labels_series.loc[order_names]))
        edge_lines = [stop - 0.5 for _, _, stop in edge_runs[:-1]]
        _draw_edges([ax_heat], edge_lines, rows=True, cols=True)
        _draw_edges(top_axes + bar_axes, edge_lines, rows=False, cols=True)
        row_axes = ([ax_strip] if draw_strip else []) + (
            [ax_corr] if corr_panel is not None else []
        )
        _draw_edges(row_axes, edge_lines, rows=True, cols=False)

    # 10. Right-edge stacked legend column (one titled block per categorical track).
    if has_legend:
        legend_gs = grid[:, col["legend"]].subgridspec(
            len(legend_blocks),
            1,
            height_ratios=[len(block_map) + 1.5 for _, block_map in legend_blocks],
        )
        for block_index, (block_title, color_map) in enumerate(legend_blocks):
            ax_legend = fig.add_subplot(legend_gs[block_index])
            handles = [
                Patch(facecolor=color, edgecolor="0.3", label=str(category))
                for category, color in color_map.items()
            ]
            ax_legend.legend(
                handles=handles,
                title=block_title,
                loc="center left",
                frameon=False,
                fontsize=7,
                title_fontsize=8,
                handlelength=1.0,
            )
            ax_legend.axis("off")

    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None if final else "tight")
    return fig


def plot_module_composition(
    cluster_labels: pd.Series,
    categories: pd.Series,
    *,
    colors: Mapping[Any, Any] | None = None,
    unassigned_label: Any = "grey",
    show_unassigned: bool = True,
    shares: bool = True,
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot the share of each category (for example each feature family) in each module.

    Each module gets one stacked horizontal bar, from the largest module at the
    top to the smallest, with the unassigned features last. The number of
    features of the module is printed at the end of its bar. This panel can
    replace a per-feature family strip of :func:`plot_clustered_heatmap`.

    Parameters
    ----------
    cluster_labels : pandas.Series
        The module of each feature, indexed by feature name (for example
        ``reducer.get_reduction_artifacts().cluster_labels``).
    categories : pandas.Series
        The category of each feature, indexed by feature name (for example the
        catalog ``family``). A feature without a category counts as "unknown".
    colors : mapping, optional
        ``{category: colour}``. Otherwise the Okabe-Ito colours, which stay apart
        with the common colour-vision deficiencies; more than 8 categories fall
        back to ``tab20``, with a warning.
    unassigned_label : default="grey"
        The label of the features in no module; its bar comes last.
    show_unassigned : bool, default=True
        Draw the bar of the unassigned features.
    shares : bool, default=True
        Draw the shares (0 to 100%); with False, the numbers of features.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Draw into this axes; otherwise into a new figure.
    figsize : tuple, optional
        Size of a new figure; auto-sized from the number of modules otherwise.
    path, dpi, save_pdf, save_tiff :
        Save the figure, as in :func:`plot_clustered_heatmap`.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    from matplotlib.ticker import PercentFormatter

    labels = pd.Series(cluster_labels).dropna()
    cats = pd.Series(categories).reindex(labels.index).astype(object).fillna("unknown")
    modules = _module_order(labels, unassigned_label)
    if not show_unassigned:
        modules = [module for module in modules if module != unassigned_label]
    if not modules:
        raise ValueError("cluster_labels has no module to draw.")
    sizes = cats.value_counts()
    order = sorted(dict.fromkeys(cats), key=lambda category: -int(sizes[category]))
    counts = pd.crosstab(labels, cats).reindex(index=modules, columns=order, fill_value=0)
    values = counts.div(counts.sum(axis=1), axis=0) if shares else counts
    palette = _assign_colors(order, colors, _CVD_SAFE)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (6.0, 0.8 + 0.3 * len(modules)))
        own_figure = True
    else:
        fig = cast(plt.Figure, ax.get_figure())
        own_figure = False
    y = np.arange(len(modules))
    left = np.zeros(len(modules))
    for category in order:
        width = values[category].to_numpy(dtype=float)
        ax.barh(
            y,
            width,
            left=left,
            color=palette[category],
            edgecolor="white",
            linewidth=0.5,
            label=str(category),
        )
        left += width
    for row, (end, total) in enumerate(zip(left, counts.sum(axis=1), strict=True)):
        ax.text(end, row, f" {int(total)}", va="center", ha="left", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels([str(module) for module in modules])
    ax.set_ylim(len(modules) - 0.5, -0.5)
    ax.set_xlim(0.0, 1.12 if shares else 1.12 * float(left.max()))
    if shares:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.spines["bottom"].set_bounds(0.0, 1.0)
    ax.set_xlabel("Share of features" if shares else "Features", fontsize=7)
    ax.tick_params(labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(
        title=str(categories.name) if categories.name is not None else None,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        fontsize=7,
        title_fontsize=7,
        handlelength=1.0,
    )
    if title is not None:
        ax.set_title(title, fontsize=8)
    if own_figure:
        fig.tight_layout()
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_module_trait_heatmap(
    associations: Mapping[str, pd.DataFrame],
    *,
    alpha: float = 0.05,
    value_format: str = "{:.2f}",
    cmap: str = "RdBu_r",
    vmin: float = -1.0,
    vmax: float = 1.0,
    module_colors: Mapping[Any, Any] | None = None,
    colorbar_label: str = "Correlation",
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot the module-trait relationships: modules x variables, with r in each cell.

    This is the classic WGCNA figure. Each cell is coloured by the correlation
    r of a module score with a variable and shows r as text. A black box marks
    each cell with an FDR below *alpha*, and its text is bold.

    Parameters
    ----------
    associations : mapping of DataFrame
        The output of :func:`~eigenradiomics.compute_module_trait_associations`:
        ``{"r", "p", "p_fdr"}``, each modules x variables. ``"r"`` and
        ``"p_fdr"`` are used; the rows and columns follow ``"r"``.
    alpha : float, default=0.05
        The FDR threshold of the boxes.
    value_format : str, default="{:.2f}"
        The format of r in the cells.
    cmap, vmin, vmax :
        The diverging colour scale of r.
    module_colors : mapping, optional
        ``{module: colour}``: a colour swatch left of each row. Without it,
        modules named by R WGCNA colours get these colours, and other modules
        get no swatch.
    colorbar_label : str, default="Correlation"
        The label of the colourbar; the FDR threshold is added to it.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Draw into this axes; otherwise into a new figure.
    figsize : tuple, optional
        Size of a new figure; auto-sized from the table otherwise.
    path, dpi, save_pdf, save_tiff :
        Save the figure, as in :func:`plot_clustered_heatmap`.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    from matplotlib.patches import Rectangle

    if "r" not in associations or "p_fdr" not in associations:
        raise ValueError(
            "associations needs 'r' and 'p_fdr', as compute_module_trait_associations gives."
        )
    r = associations["r"]
    fdr = associations["p_fdr"].reindex(index=r.index, columns=r.columns).to_numpy(dtype=float)
    values = r.to_numpy(dtype=float)
    n_rows, n_cols = values.shape
    if ax is None:
        size = figsize or (1.6 + 0.5 * n_cols, 1.0 + 0.3 * n_rows)
        fig, ax = plt.subplots(figsize=size)
        own_figure = True
    else:
        fig = cast(plt.Figure, ax.get_figure())
        own_figure = False
    image = ax.imshow(
        values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest"
    )
    significant = fdr < alpha
    for row in range(n_rows):
        for column in range(n_cols):
            value = values[row, column]
            if not np.isfinite(value):
                continue
            red, green, blue, _ = image.cmap(image.norm(value))
            dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
            label = value_format.format(value)
            if label.startswith("-") and float(label) == 0:
                label = label[1:]  # no "-0.00"
            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if dark else "black",
                fontweight="bold" if significant[row, column] else "normal",
            )
            if significant[row, column]:
                ax.add_patch(
                    Rectangle(
                        (column - 0.5, row - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.0,
                    )
                )
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([str(name) for name in r.columns], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([str(name) for name in r.index], fontsize=7)
    colors = module_colors if module_colors is not None else _r_module_colors(list(r.index))
    if colors:
        for row, module in enumerate(r.index):
            swatch = Rectangle(
                (-0.95, row - 0.4),
                0.3,
                0.8,
                facecolor=colors.get(module, "lightgrey"),
                edgecolor="0.3",
                linewidth=0.4,
                clip_on=False,
            )
            ax.add_patch(swatch)
        ax.tick_params(axis="y", pad=12)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.02)
    colorbar.set_label(f"{colorbar_label}\n(box: FDR < {alpha:g})", fontsize=7)
    colorbar.ax.tick_params(labelsize=7)
    if title is not None:
        ax.set_title(title, fontsize=8)
    if own_figure:
        fig.tight_layout()
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_hub_significance(
    k_me_df: pd.DataFrame,
    feature_significance: pd.Series,
    cluster_labels: pd.Series | dict[str, str | int],
    target_cluster: str | int,
    *,
    top_n_labels: int = 5,
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot Module Membership (k_ME) vs. Feature Significance (GS/GS-Trait).

    X-axis represents feature correlation with eigengene (membership strength),
    while Y-axis represents feature significance to a trait or outcome.
    Highly accessible rendering: target cluster uses solid circles, secondary
    features use open triangles.

    Parameters
    ----------
    k_me_df : pandas.DataFrame
        Module membership table (features x components) e.g., from compute_module_membership.
    feature_significance : pandas.Series
        Association metrics indexed by feature name.
    cluster_labels : pd.Series or dict
        Cluster assignment per feature.
    target_cluster : str or int
        Target cluster/color. It must name a column of ``k_me_df`` (or
        ``f"{target_cluster}_0"`` for multi-component WGCNA output).
    top_n_labels : int, default=5
        Number of top hub features to label.
    title : str, optional
        Figure title.
    path : str or Path, optional
        Destination path.
    dpi : int, default=300
        The resolution in dots per inch (DPI) for saving the image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy of the plot. Enabled globally by the
        ``SAVE_PDF`` environment variable.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy of the plot. Enabled globally by the
        ``SAVE_TIFF`` environment variable. DPI is set by the ``TIFF_DPI`` environment
        variable (falling back to ``dpi``).
    """
    from scipy import stats

    from eigenradiomics._plotting import apply_science_style

    apply_science_style()

    # Find the k_ME column of the target cluster. Multi-component WGCNA names
    # the first component "<cluster>_0".
    candidates = [target_cluster, str(target_cluster), f"{target_cluster}_0"]
    column = next((name for name in candidates if name in k_me_df.columns), None)
    if column is None:
        raise ValueError(
            f"target_cluster {target_cluster!r} is not a column of k_me_df. "
            f"Available columns: {', '.join(map(str, list(k_me_df.columns)[:10]))}."
        )
    k_me_series = k_me_df[column]

    common_idx = k_me_series.index.intersection(feature_significance.index)
    k_me_series = k_me_series.loc[common_idx]
    sig_series = feature_significance.loc[common_idx]

    lbl_series = pd.Series(cluster_labels) if isinstance(cluster_labels, dict) else cluster_labels
    lbl_series = lbl_series.reindex(common_idx)

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")

    # Split into target and secondary
    in_target = lbl_series == target_cluster

    # Target cluster: solid circles, brand signature Rose/Coral or specific hex
    ax.scatter(
        k_me_series[in_target],
        sig_series[in_target],
        color="#F43F5E",  # Vibrant Rose/Coral (Brand Signature)
        marker="o",
        s=45,
        alpha=0.85,
        label=f"In Module ({target_cluster})",
        edgecolors="#1E293B",
        linewidths=0.5,
    )

    # Outside target: open triangles, dark slate
    ax.scatter(
        k_me_series[~in_target],
        sig_series[~in_target],
        color="none",
        marker="^",
        s=35,
        alpha=0.6,
        label="Out of Module",
        edgecolors="#94A3B8",
        linewidths=0.8,
    )

    # Label top hubs
    target_kme = k_me_series[in_target]
    sorted_target = target_kme.abs().sort_values(ascending=False)
    top_hubs = sorted_target.index[:top_n_labels]

    for _idx, feat in enumerate(top_hubs):
        x = k_me_series.loc[feat]
        y = sig_series.loc[feat]
        short_name = feat.split("__")[-1] if "__" in feat else feat
        ax.annotate(
            short_name,
            xy=(x, y),
            xytext=(x + 0.02 * np.sign(x), y + 0.02 * np.sign(y)),
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, ec="0.7"),
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.6),
        )

    # Calculate correlation metric for the module
    if len(k_me_series[in_target]) > 1:
        r, p = stats.spearmanr(k_me_series[in_target], sig_series[in_target])
        ax.text(
            0.05,
            0.95,
            f"Module Hub-Significance:\nSpearman $\\rho$ = {r:.2f} (p = {p:.1e})",
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="square", fc="white", alpha=0.9, ec="0.8"),
        )

    ax.set_xlabel(f"Module Membership ($k_{{ME}}$) for {target_cluster}", fontsize=11)
    ax.set_ylabel("Feature-Trait Significance", fontsize=11)

    if title:
        ax.set_title(title, fontsize=12, pad=10)
    else:
        # Avoid long line E501
        ax.set_title(
            f"Hub Features & Significance in Module {target_cluster}",
            fontsize=12,
            pad=10,
        )

    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="0.8")
    ax.grid(True, linestyle=":", alpha=0.5)

    _save_figure(fig, path, dpi, save_pdf, save_tiff)

    return fig


def plot_eigengene_profiles(
    eigengenes: pd.DataFrame | NDArray,
    trait: pd.Series | NDArray,
    *,
    trait_name: str = "Trait",
    component_idx: int = 0,
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot eigengene profiles/trajectories grouped by a clinical variable.

    Automatically handles both categorical grouped boxplots (with distinct hatches
    for high accessibility) and continuous scatter plots with linear regression lines.

    Parameters
    ----------
    eigengenes : array-like of shape (n_samples, n_components)
        Exposed module eigengenes or component scores.
    trait : array-like of shape (n_samples,)
        Clinical trait/outcome to partition or regress across. A Series pairs
        with a DataFrame of eigengenes by index label; arrays pair by position.
    trait_name : str, default="Trait"
        Display label for the trait.
    component_idx : int, default=0
        Index of the component/eigengene to plot.
    title : str, optional
        Figure title.
    path : str or Path, optional
        Destination path.
    dpi : int, default=300
        The resolution in dots per inch (DPI) for saving the image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy of the plot. Enabled globally by the
        ``SAVE_PDF`` environment variable.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy of the plot. Enabled globally by the
        ``SAVE_TIFF`` environment variable. DPI is set by the ``TIFF_DPI`` environment
        variable (falling back to ``dpi``).
    """
    from scipy import stats

    from eigenradiomics._plotting import apply_science_style

    apply_science_style()

    # Pair the samples by index label when both inputs are pandas objects.
    if isinstance(eigengenes, pd.DataFrame):
        trait = _align_rows(trait, eigengenes.index, "trait")
        y_vals = eigengenes.iloc[:, component_idx].to_numpy()
        comp_name = eigengenes.columns[component_idx]
    else:
        y_vals = np.asarray(eigengenes)[:, component_idx]
        comp_name = f"Component {component_idx}"

    x_vals = trait.to_numpy() if isinstance(trait, pd.Series) else np.asarray(trait)
    _check_lengths(eigengenes=y_vals, trait=x_vals)

    # Detect if trait is discrete/categorical vs continuous
    unique_vals = np.unique(x_vals[~pd.isna(x_vals)])
    is_categorical = isinstance(unique_vals[0], (str, bool)) or len(unique_vals) <= 6

    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")

    if is_categorical:
        categories = sorted(list(unique_vals))
        groups_data = [y_vals[x_vals == cat] for cat in categories]

        colors = EIGEN_VIBRANT[: len(categories)]
        hatches = ["", "//", "\\\\", "xx", ".."][: len(categories)]

        box = ax.boxplot(
            groups_data,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=1.5),
            boxprops=dict(linewidth=1.0),
        )

        for b_patch, color, hatch in zip(box["boxes"], colors, hatches, strict=False):
            b_patch.set_facecolor(to_rgba(color, alpha=0.7))
            b_patch.set_edgecolor("black")
            b_patch.set_hatch(hatch)

        for i, grp in enumerate(groups_data):
            jitter = np.random.default_rng(i).uniform(-0.15, 0.15, size=len(grp))
            ax.scatter(
                np.full_like(grp, i + 1) + jitter,
                grp,
                color="#1E293B",
                alpha=0.4,
                s=15,
                edgecolors="none",
            )

        ax.set_xticks(range(1, len(categories) + 1))
        ax.set_xticklabels([str(cat) for cat in categories], fontsize=10)
        ax.set_xlabel(trait_name, fontsize=11)
    else:
        valid_mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
        x_clean = x_vals[valid_mask].astype(float)
        y_clean = y_vals[valid_mask].astype(float)

        ax.scatter(
            x_clean,
            y_clean,
            color="#4F46E5",  # Vibrant Indigo (Brand Signature)
            marker="o",
            s=25,
            edgecolors="#1E293B",
            alpha=0.7,
            label="Patients",
        )

        slope, intercept, r_val, p_val, _ = stats.linregress(x_clean, y_clean)
        x_line = np.linspace(x_clean.min(), x_clean.max(), 100)
        y_line = slope * x_line + intercept

        ax.plot(
            x_line,
            y_line,
            color="#F43F5E",  # Vibrant Rose/Coral (Brand Signature)
            linestyle="--",
            linewidth=1.5,
            label="Linear Fit",
        )

        ax.text(
            0.05,
            0.95,
            f"Fit Summary:\nr = {r_val:.2f}\np = {p_val:.1e}",
            transform=ax.transAxes,
            fontsize=9.5,
            verticalalignment="top",
            bbox=dict(boxstyle="round", fc="white", alpha=0.9, ec="0.8"),
        )
        ax.set_xlabel(trait_name, fontsize=11)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.8")

    ax.set_ylabel(f"{comp_name} Score", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)

    if title:
        ax.set_title(title, fontsize=12, pad=10)
    else:
        ax.set_title(f"Profile: {comp_name} across {trait_name}", fontsize=12, pad=10)

    _save_figure(fig, path, dpi, save_pdf, save_tiff)

    return fig


def plot_batch_distributions(
    X_before: pd.DataFrame | NDArray,
    X_after: pd.DataFrame | NDArray,
    batch: pd.Series | NDArray,
    feature_name: str | int,
    *,
    batch_name: str = "Batch",
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot probability density of a feature before and after harmonization.

    Useful for evaluating ComBat or other normalization effects side-by-side.
    Accessible design relies on distinct linestyles and Okabe-Ito colors.

    Parameters
    ----------
    X_before, X_after : array-like
        Feature matrices before and after correction.
    batch : array-like
        Batch/center identifier per sample. Pandas inputs pair by index label
        (they must have the same unique labels); arrays pair by position.
    feature_name : str or int
        Column name or index of the feature to plot.
    batch_name : str, default="Batch"
        Display name for the batch.
    title : str, optional
        Figure title.
    path : str or Path, optional
        Destination path.
    dpi : int, default=300
        The resolution in dots per inch (DPI) for saving the image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy of the plot. Enabled globally by the
        ``SAVE_PDF`` environment variable.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy of the plot. Enabled globally by the
        ``SAVE_TIFF`` environment variable. DPI is set by the ``TIFF_DPI`` environment
        variable (falling back to ``dpi``).
    """
    from scipy import stats

    from eigenradiomics._plotting import apply_science_style

    apply_science_style()

    # Pair the samples by index label when two or more inputs are pandas objects.
    indexes = [
        obj.index
        for obj in (X_before, X_after, batch)
        if isinstance(obj, (pd.Series, pd.DataFrame))
    ]
    ref_index = indexes[0] if len(indexes) > 1 else None
    X_before = _align_rows(X_before, ref_index, "X_before")
    X_after = _align_rows(X_after, ref_index, "X_after")
    batch = _align_rows(batch, ref_index, "batch")

    if isinstance(X_before, pd.DataFrame):
        vals_before = X_before[feature_name].to_numpy()
        feat_label = str(feature_name)
    else:
        vals_before = np.asarray(X_before)[:, int(feature_name)]
        feat_label = f"Feature {feature_name}"

    if isinstance(X_after, pd.DataFrame):
        vals_after = X_after[feature_name].to_numpy()
    else:
        vals_after = np.asarray(X_after)[:, int(feature_name)]

    batches = batch.to_numpy() if isinstance(batch, pd.Series) else np.asarray(batch)
    _check_lengths(X_before=vals_before, X_after=vals_after, batch=batches)

    unique_batches = np.unique(batches[~pd.isna(batches)])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")

    linestyles = ["-", "--", ":", "-."]
    colors = OKABE_ITO

    for idx, b_id in enumerate(unique_batches):
        mask = batches == b_id

        ls = linestyles[idx % len(linestyles)]
        color = colors[idx % len(colors)]

        b_vals_before = vals_before[mask]
        b_clean_before = b_vals_before[~np.isnan(b_vals_before)]

        b_vals_after = vals_after[mask]
        b_clean_after = b_vals_after[~np.isnan(b_vals_after)]

        # Before
        if len(b_clean_before) > 1 and np.std(b_clean_before) > 1e-12:
            kde_before = stats.gaussian_kde(b_clean_before)
            grid_before = np.linspace(b_clean_before.min(), b_clean_before.max(), 150)
            ax1.plot(
                grid_before,
                kde_before(grid_before),
                linestyle=ls,
                color=color,
                linewidth=2.0,
                label=f"{batch_name} {b_id}",
            )
        else:
            ax1.hist(
                b_clean_before,
                alpha=0.3,
                color=color,
                label=f"{batch_name} {b_id}",
                density=True,
            )

        # After
        if len(b_clean_after) > 1 and np.std(b_clean_after) > 1e-12:
            kde_after = stats.gaussian_kde(b_clean_after)
            grid_after = np.linspace(b_clean_after.min(), b_clean_after.max(), 150)
            ax2.plot(
                grid_after,
                kde_after(grid_after),
                linestyle=ls,
                color=color,
                linewidth=2.0,
                label=f"{batch_name} {b_id}",
            )
        else:
            ax2.hist(
                b_clean_after,
                alpha=0.3,
                color=color,
                label=f"{batch_name} {b_id}",
                density=True,
            )

    ax1.set_title("Before Harmonization", fontsize=11)
    ax1.set_xlabel(f"Value of {feat_label}", fontsize=10)
    ax1.set_ylabel("Probability Density", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2.set_title("After Harmonization", fontsize=11)
    ax2.set_xlabel(f"Value of {feat_label}", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.5)

    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.8", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    else:
        fig.suptitle(
            f"Batch Effect Harmonization Diagnostics for {feat_label}",
            fontsize=12,
            fontweight="bold",
        )

    _save_figure(fig, path, dpi, save_pdf, save_tiff)

    return fig


def _draw_top_strips(
    fig: plt.Figure,
    grid: Any,
    strips: Sequence[Strip],
    strip_color_maps: list[dict[Any, Any]],
    order_names: Sequence[Any],
    col_idx: int,
    row_offset: int = 0,
) -> list[Axes]:
    """Draw top categorical strips aligned with the columns of the main plot."""
    n = len(order_names)
    created: list[Axes] = []
    for index, strip in enumerate(strips):
        ordered_cats = strip.data.reindex(order_names)
        color_map = strip_color_maps[index]
        rgba = np.array(
            [to_rgba(color_map.get(category, "lightgrey")) for category in ordered_cats]
        ).reshape(1, n, 4)
        ax_top = fig.add_subplot(grid[row_offset + index, col_idx])
        ax_top.imshow(rgba, aspect="auto", interpolation="nearest")
        ax_top.set_xticks([])
        ax_top.set_yticks([0])
        ax_top.set_yticklabels([strip.title or f"strip {index + 1}"], fontsize=7)
        created.append(ax_top)
    return created


def _draw_bottom_bars(
    fig: plt.Figure,
    grid: Any,
    row_offset: int,
    bars: Sequence[Bar],
    labels_series: pd.Series | None,
    module_color_map: dict[Any, Any] | None,
    order_names: Sequence[Any],
    col_idx: int,
    tick_labels: Sequence[str] | None = None,
    label_pt: float = 6.0,
) -> list[Axes]:
    """Draw bottom numeric bars aligned with the columns of the main plot."""
    n = len(order_names)
    n_bottom = len(bars)
    created: list[Axes] = []
    for index, bar in enumerate(bars):
        ax_bar = fig.add_subplot(grid[row_offset + index, col_idx])
        values = bar.data.reindex(order_names).to_numpy(dtype=float)
        if bar.color == "by_module" and labels_series is not None and module_color_map is not None:
            bar_color: Any = [
                module_color_map.get(label, "lightgrey")
                for label in labels_series.loc[order_names]
            ]
        else:
            bar_color = bar.color if bar.color != "by_module" else _DEFAULT_BAR_COLOR
        ax_bar.bar(np.arange(n), values, width=1.0, color=bar_color, linewidth=0)
        ax_bar.set_xlim(-0.5, n - 0.5)
        references = [] if bar.reference is None else [bar.reference]
        if bar.symmetric:
            finite = np.abs(values[np.isfinite(values)])
            top = max(float(finite.max()) if finite.size else 0.0, abs(bar.reference or 0.0))
            top = 1.05 * top if top > 0 else 1.0
            ax_bar.set_ylim(-top, top)
            ax_bar.axhline(0.0, lw=0.5, color="0.3")
            references += [-reference for reference in references]
        for reference in references:
            ax_bar.axhline(reference, ls="--", lw=0.8, color="0.4")
        ax_bar.set_ylabel(
            bar.title or f"bar {index + 1}", rotation=0, ha="right", va="center", fontsize=7
        )
        ax_bar.yaxis.set_major_locator(
            MaxNLocator(nbins=4, symmetric=bar.symmetric, min_n_ticks=3)
        )
        ax_bar.tick_params(labelsize=7)
        if index == n_bottom - 1 and tick_labels is not None:
            ax_bar.set_xticks(range(n))
            ax_bar.set_xticklabels(tick_labels, rotation=90, fontsize=label_pt)
        else:
            ax_bar.set_xticks([])
        created.append(ax_bar)
    return created


def plot_reproducibility_synteny(
    reproducibility_results: pd.DataFrame | dict[str, pd.DataFrame],
    catalog: FeatureCatalog | pd.DataFrame | None = None,
    *,
    order: Sequence[str] | NDArray | None = None,
    group_by: str = "family",
    metric: str | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    path: str | Path | None = None,
    show_family_ribbon: bool = True,
    show_discretisation_ribbon: bool = True,
    observer_labels: Sequence[str] = ("Observer A", "Observer B"),
    thresholds: Sequence[float] = (0.5, 0.8),
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
    ax: plt.Axes | None = None,
    legend_axes: Sequence[plt.Axes] | None = None,
    show_legend: bool = True,
) -> plt.Figure:
    """Plot a feature reproducibility synteny-style comparison plot in landscape.

    Features are aligned on parallel left and right axes. Connection lines
    are drawn between corresponding features, with color and thickness
    representing the reproducibility score (e.g. ICC). Ideogram-style family
    bars are rendered on the left and right margins.

    Parameters
    ----------
    reproducibility_results : DataFrame or dict of DataFrame
        Output from `compute_reproducibility` containing reproducibility metrics.
    catalog : FeatureCatalog or DataFrame, optional
        Used to resolve feature groups/families.
    order : sequence of str, optional
        Custom ordering of features. If None, features are ordered by family
        then by name.
    group_by : str, default="family"
        Catalog column to group features by.
    metric : str, optional
        Metric column to plot (e.g. "icc" or "correlation"). If None, is automatically
        inferred from the columns of the results.
    figsize : tuple, optional
        Figure size. Defaults to (11.0, 7.5) (landscape).
    title : str, optional
        Figure title.
    path : str or Path, optional
        If set, save the figure to this file path.
    show_family_ribbon : bool, default=True
        Whether to show the feature family vertical ribbon.
    show_discretisation_ribbon : bool, default=True
        Whether to show the discretization parameter vertical ribbon.
    observer_labels : sequence of str, default=("Observer A", "Observer B")
        Observer names displayed on the x-axis.
    thresholds : sequence of float, default=(0.5, 0.8)
        Custom thresholds (up to 4, defining up to 5 categories) for color coding.
    dpi : int, default=300
        The resolution in dots per inch (DPI) for saving the image.
    save_pdf : bool, default=False
        Whether to also save a PDF copy of the plot. Enabled globally by the
        ``SAVE_PDF`` environment variable.
    save_tiff : bool, default=False
        Whether to also save a TIFF copy of the plot. Enabled globally by the
        ``SAVE_TIFF`` environment variable. DPI is set by the ``TIFF_DPI`` environment
        variable (falling back to ``dpi``).

    Returns
    -------
    matplotlib.figure.Figure
    """

    # Resolve reproducibility DataFrame
    key = None
    if isinstance(reproducibility_results, dict):
        if metric is not None:
            metric_lower = metric.lower()
            if "spearman" in metric_lower:
                key = "Spearman"
            elif "pearson" in metric_lower:
                key = "Pearson"
            elif "icc" in metric_lower:
                key = "ICC"

        if key is None or key not in reproducibility_results:
            if "ICC" in reproducibility_results:
                key = "ICC"
            elif "Spearman" in reproducibility_results:
                key = "Spearman"
            elif "Pearson" in reproducibility_results:
                key = "Pearson"
            else:
                key = list(reproducibility_results.keys())[0]

        df = reproducibility_results[key].copy()

        # Infer column name
        if key == "ICC":
            inferred_metric = "icc_2_1" if "icc_2_1" in df.columns else "icc"
        else:
            if "estimate" in df.columns:
                inferred_metric = "estimate"
            elif "mean" in df.columns:
                inferred_metric = "mean"
            else:
                inferred_metric = "correlation" if "correlation" in df.columns else "icc"
    else:
        df = reproducibility_results.copy()
        if "icc_2_1" in df.columns:
            inferred_metric = "icc_2_1"
        elif "icc" in df.columns:
            inferred_metric = "icc"
        elif "estimate" in df.columns:
            inferred_metric = "estimate"
        elif "mean" in df.columns:
            inferred_metric = "mean"
        elif "correlation" in df.columns:
            inferred_metric = "correlation"
        else:
            inferred_metric = df.columns[1]

    if metric is None:
        metric = inferred_metric

    # Resolve metric column from name or fallbacks
    if metric not in df.columns:
        if metric.lower() in ("spearman", "pearson", "correlation"):
            for col in ("estimate", "mean", "correlation"):
                if col in df.columns:
                    metric = col
                    break
        elif metric.lower() == "icc":
            for col in ("icc_2_1", "icc"):
                if col in df.columns:
                    metric = col
                    break

    if metric not in df.columns:
        raise ValueError(f"Metric column {metric!r} not found in reproducibility results.")
    if "feature" not in df.columns:
        raise ValueError("Reproducibility results must contain a 'feature' column.")

    # Annotate catalog
    if catalog is not None:
        from eigenradiomics.feature_models import _annotate_catalog

        df = _annotate_catalog(df, catalog)
        from eigenradiomics.catalog import FeatureCatalog

        cat_frame = (
            catalog.frame if isinstance(catalog, FeatureCatalog) else FeatureCatalog(catalog).frame
        )
        disc_cols = [
            c for c in ("is_discretised", "discretisation_param") if c in cat_frame.columns
        ]
        if disc_cols:
            df = df.drop(columns=[c for c in disc_cols if c in df.columns], errors="ignore")
            df = df.merge(cat_frame[["feature"] + disc_cols], on="feature", how="left")

    if group_by not in df.columns:
        df[group_by] = "All Features"

    # IBSI ordering definition
    IBSI_FAMILY_ORDER = [
        "morphology",
        "intensity",
        "histogram",
        "ivh",
        "glcm",
        "glrlm",
        "glszm",
        "gldzm",
        "ngtdm",
        "ngldm",
    ]

    # Validate thresholds
    thresholds_list = sorted(list(thresholds))
    if len(thresholds_list) > 4:
        raise ValueError("At most 4 thresholds (defining 5 categories) are supported.")

    # Mutually Exclusive Color Palette & Line Width maps
    # Connection lines (reproducibility metrics): Tailwind-inspired warm-to-cool scale
    COLOR_MAPS = {
        1: ["#15803D"],
        2: ["#DC2626", "#15803D"],
        3: ["#DC2626", "#F59E0B", "#15803D"],
        4: ["#DC2626", "#F97316", "#10B981", "#15803D"],
        5: ["#DC2626", "#F97316", "#F59E0B", "#10B981", "#15803D"],
    }
    LW_MAPS = {
        1: [1.5],
        2: [1.0, 1.5],
        3: [1.0, 1.2, 1.5],
        4: [0.9, 1.1, 1.3, 1.5],
        5: [0.8, 1.0, 1.2, 1.4, 1.6],
    }

    num_categories = len(thresholds_list) + 1
    colors_list = COLOR_MAPS[num_categories]
    lw_list = LW_MAPS[num_categories]

    # Sort features
    if order is not None:
        order_list = list(order)
        df = df.set_index("feature").reindex(order_list).reset_index()
        df = df.dropna(subset=["feature"])
    else:
        sort_cols = [group_by]
        if "discretisation_param" in df.columns:
            sort_cols.append("discretisation_param")
        sort_cols.append("feature")

        if group_by == "family":
            existing_cats = [c for c in IBSI_FAMILY_ORDER if c in df[group_by].dropna().unique()]
            other_cats = sorted(
                c for c in df[group_by].dropna().unique() if c not in existing_cats
            )
            full_order = existing_cats + other_cats
            df[group_by] = pd.Categorical(df[group_by], categories=full_order, ordered=True)
            df = df.sort_values(by=sort_cols, na_position="first").reset_index(drop=True)
        else:
            df = df.sort_values(by=sort_cols, na_position="first").reset_index(drop=True)

    n = len(df)
    if n == 0:
        raise ValueError("No features available to plot.")

    if isinstance(df[group_by].dtype, pd.CategoricalDtype):
        unique_groups = list(df[group_by].dropna().unique().categories)
        present = set(df[group_by].dropna().unique())
        unique_groups = [g for g in unique_groups if g in present]
    else:
        unique_groups = sorted(df[group_by].dropna().unique())

    # Map groups dynamically to a cool colour pool (no reds/greens to avoid
    # overlap with ICC/metric lines)
    FAMILY_COLORS_POOL = [
        "#8B5CF6",  # Violet
        "#EC4899",  # Hot Pink
        "#06B6D4",  # Cyan
        "#3B82F6",  # Royal Blue
        "#7C3AED",  # Deep Violet
        "#0D9488",  # Teal
        "#A855F7",  # Purple
        "#6366F1",  # Indigo
        "#D946EF",  # Fuchsia
        "#0EA5E9",  # Sky Blue
        "#A21CAF",  # Dark Magenta
        "#2563EB",  # Cobalt Blue
        "#C084FC",  # Light Purple
        "#4F46E5",  # Vibrant Indigo
        "#1D4ED8",  # Navy Blue
        "#4338CA",  # Dark Indigo
    ]
    group_colors = {
        grp: FAMILY_COLORS_POOL[idx % len(FAMILY_COLORS_POOL)]
        for idx, grp in enumerate(unique_groups)
    }

    # If only 1 group exists (e.g. All Features), hide the family ribbon dynamically
    if len(unique_groups) <= 1:
        show_family_ribbon = False

    # Resolve discretization data
    has_disc_info = "is_discretised" in df.columns and "discretisation_param" in df.columns
    if show_discretisation_ribbon and not has_disc_info:
        warnings.warn(
            "Discretization columns ('is_discretised', 'discretisation_param') not found. "
            "Skipping discretization ribbon.",
            UserWarning,
            stacklevel=2,
        )
        show_discretisation_ribbon = False

    # Slate colors for discretization parameters to avoid overlaps
    disc_colors = {"None": "#E2E8F0"}  # slate gray
    if show_discretisation_ribbon:
        unique_params = df[df["is_discretised"]]["discretisation_param"].dropna().unique()
        unique_params = sorted(list(unique_params))
        n_vals = len(unique_params)
        if n_vals == 1:
            first = unique_params[0]
            val_str = str(int(first) if float(first).is_integer() else first)
            disc_colors[val_str] = "#94A3B8"  # Medium-Light Slate
        elif n_vals == 2:
            vals = [str(int(v) if float(v).is_integer() else v) for v in unique_params]
            disc_colors[vals[0]] = "#94A3B8"  # Medium-Light Slate
            disc_colors[vals[1]] = "#475569"  # Dark Slate
        elif n_vals == 3:
            vals = [str(int(v) if float(v).is_integer() else v) for v in unique_params]
            disc_colors[vals[0]] = "#94A3B8"  # Medium-Light Slate
            disc_colors[vals[1]] = "#64748B"  # Medium Slate
            disc_colors[vals[2]] = "#475569"  # Dark Slate
        elif n_vals >= 4:
            slate_tones = ["#94A3B8", "#64748B", "#475569", "#1E293B"]
            for idx, val in enumerate(unique_params):
                val_str = str(int(val) if float(val).is_integer() else val)
                disc_colors[val_str] = slate_tones[idx % len(slate_tones)]

        disc_labels = []
        for _, row in df.iterrows():
            if pd.isna(row.get("is_discretised")) or not row["is_discretised"]:
                disc_labels.append("None")
            else:
                param = row.get("discretisation_param")
                if pd.isna(param):
                    disc_labels.append("None")
                else:
                    p_str = str(int(param) if float(param).is_integer() else param)
                    disc_labels.append(p_str)
        df["_disc_label"] = disc_labels

    # Plot Setup. Skip global styling when drawing into a caller-supplied axis
    # (the caller has already applied the style) to avoid redundant rcParam churn.
    from eigenradiomics._plotting import apply_science_style

    if ax is None:
        apply_science_style()

    is_custom_ax = ax is not None
    main_ax: Axes
    ax_leg_cutoffs: Axes | None = None
    ax_leg_families: Axes | None = None
    ax_leg_discs: Axes | None = None

    if not is_custom_ax:
        if figsize is None:
            figsize = (11.0, 4.8)  # Compact landscape by default
        fig = plt.figure(figsize=figsize, layout="constrained")
        if show_legend:
            # GridSpec: top for main plot, bottom for legend area
            gs = fig.add_gridspec(2, 1, height_ratios=[2.0, 0.8], hspace=0.1)
            main_ax = fig.add_subplot(gs[0, 0])
            # Partitioned Sub-Gridspec for separate legends (symmetric equal width ratios)
            gs_leg = gs[1, 0].subgridspec(1, 3)
            ax_leg_cutoffs = fig.add_subplot(gs_leg[0, 0])
            ax_leg_families = fig.add_subplot(gs_leg[0, 1])
            ax_leg_discs = fig.add_subplot(gs_leg[0, 2])
        else:
            gs = fig.add_gridspec(1, 1)
            main_ax = fig.add_subplot(gs[0, 0])
    else:
        assert ax is not None
        main_ax = ax
        fig = cast(plt.Figure, ax.figure)
        if show_legend:
            if legend_axes is None or len(legend_axes) != 3:
                raise ValueError(
                    "Must provide 3 legend_axes when passing custom ax and "
                    "show_legend=True to plot_reproducibility_synteny"
                )
            ax_leg_cutoffs, ax_leg_families, ax_leg_discs = legend_axes

    # Draw lines and ribbons
    df["_y"] = n - 1 - np.arange(n)

    # Draw connection lines between 0 and 1
    for _, row in df.iterrows():
        y = row["_y"]
        val = row[metric]
        if pd.isna(val):
            color = "lightgrey"
            alpha = 0.2
            lw = 0.5
        else:
            cat_idx = sum(val >= t for t in thresholds_list)
            color = colors_list[cat_idx]
            lw = lw_list[cat_idx]
            alpha = 0.4 + 0.4 * (cat_idx / (num_categories - 1)) if num_categories > 1 else 0.8

        main_ax.plot([0, 1], [y, y], color=color, alpha=alpha, lw=lw, linestyle="-", zorder=1)

    # Calculate ribbon coordinates dynamically to avoid gaps
    from matplotlib.patches import Rectangle

    left_edge = 0.0
    right_edge = 1.0

    # Draw ideogram bars
    if show_family_ribbon:
        w_l = left_edge - 0.03
        w_r = right_edge
        left_edge -= 0.03
        right_edge += 0.03
        for grp in unique_groups:
            grp_idx = df[df[group_by] == grp]["_y"]
            if not grp_idx.empty:
                y_min = grp_idx.min() - 0.51
                y_max = grp_idx.max() + 0.51
                main_ax.add_patch(
                    Rectangle(
                        (w_l, y_min),
                        0.03,
                        y_max - y_min,
                        color=group_colors[grp],
                        alpha=0.8,
                        ec="none",
                        zorder=2,
                    )
                )
                main_ax.add_patch(
                    Rectangle(
                        (w_r, y_min),
                        0.03,
                        y_max - y_min,
                        color=group_colors[grp],
                        alpha=0.8,
                        ec="none",
                        zorder=2,
                    )
                )

    # Draw discretization ribbons
    if show_discretisation_ribbon:
        w_l = left_edge - 0.03
        w_r = right_edge
        left_edge -= 0.03
        right_edge += 0.03
        for _, row in df.iterrows():
            y = row["_y"]
            label = row["_disc_label"]
            col = disc_colors.get(label, "#E0E0E0")
            main_ax.add_patch(
                Rectangle((w_l, y - 0.51), 0.03, 1.02, color=col, ec="none", zorder=2)
            )
            main_ax.add_patch(
                Rectangle((w_r, y - 0.51), 0.03, 1.02, color=col, ec="none", zorder=2)
            )

    # Axis decoration based on dynamic bounds
    main_ax.set_xlim(left_edge - 0.02, right_edge + 0.02)
    main_ax.set_ylim(-0.5, n - 0.5)

    if n <= 50:
        ticks = np.arange(n)
        labels = df["feature"].values[::-1]
        main_ax.set_yticks(ticks)
        main_ax.set_yticklabels(labels, fontsize=8)
        ax2 = main_ax.twinx()
        ax2.set_ylim(main_ax.get_ylim())
        ax2.set_yticks(ticks)
        ax2.set_yticklabels(labels, fontsize=8)
    else:
        main_ax.set_yticks([])
        ax2 = main_ax.twinx()
        ax2.set_yticks([])

    main_ax.set_xticks([0, 1])
    main_ax.set_xticklabels(observer_labels, fontsize=10, weight="bold")

    for spine in main_ax.spines.values():
        spine.set_visible(False)
    if "ax2" in locals():
        for spine in ax2.spines.values():
            spine.set_visible(False)

    # Build legend blocks and place them in 3 separate columns side-by-side
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # 1. ICC / Metric thresholds
    cutoff_handles = []
    if "icc" in metric.lower():
        metric_label = "ICC(2,1)"
    elif key == "Pearson":
        metric_label = "Pearson r"
    elif key == "Spearman":
        metric_label = "Spearman ρ"
    elif metric.lower() in ("estimate", "mean", "correlation"):
        metric_label = "Correlation"
    else:
        metric_label = metric.upper()
    if num_categories == 1:
        cutoff_handles.append(
            Line2D(
                [0],
                [0],
                color=colors_list[0],
                lw=lw_list[0],
                linestyle="-",
                label=metric_label,
            )
        )
    else:
        for i in range(num_categories - 1, -1, -1):
            color = colors_list[i]
            lw = lw_list[i]
            if i == num_categories - 1:
                lbl = f"{metric_label} ≥ {thresholds_list[i - 1]:.2g}"
            elif i > 0:
                lbl = f"{thresholds_list[i - 1]:.2g} ≤ {metric_label} < {thresholds_list[i]:.2g}"
            else:
                lbl = f"{metric_label} < {thresholds_list[0]:.2g}"
            cutoff_handles.append(Line2D([0], [0], color=color, lw=lw, linestyle="-", label=lbl))

    # 2. Families
    family_handles = []
    if show_family_ribbon:
        for grp in unique_groups:
            formatted_label = _format_family_name(str(grp))
            family_handles.append(Patch(facecolor=group_colors[grp], label=formatted_label))

    # 3. Discretization
    disc_handles = []
    if show_discretisation_ribbon:
        present_labels = set(df["_disc_label"].unique())
        for val_str, col in disc_colors.items():
            if val_str in present_labels:
                lbl = (
                    f"Bin count: {val_str}"
                    if val_str != "None"
                    else "Bin count: None (non-textural)"
                )
                disc_handles.append(Patch(facecolor=col, edgecolor="0.3", label=lbl))

    if (
        show_legend
        and ax_leg_cutoffs is not None
        and ax_leg_families is not None
        and ax_leg_discs is not None
    ):
        # Column 1: Cut-offs
        ax_leg_cutoffs.axis("off")
        ax_leg_cutoffs.legend(
            handles=cutoff_handles,
            title=metric_label,
            loc="upper center",
            frameon=False,
            ncol=1,
            fontsize=8.5,
            title_fontsize=9.5,
        )

        # Column 2: Families
        ax_leg_families.axis("off")
        if show_family_ribbon:
            family_cols = 2 if len(unique_groups) > 5 else 1
            ax_leg_families.legend(
                handles=family_handles,
                title="Feature Families",
                loc="upper center",
                frameon=False,
                ncol=family_cols,
                fontsize=8.5,
                title_fontsize=9.5,
            )

        # Column 3: Discretization
        ax_leg_discs.axis("off")
        if show_discretisation_ribbon:
            ax_leg_discs.legend(
                handles=disc_handles,
                title="Discretization",
                loc="upper center",
                frameon=False,
                ncol=1,
                fontsize=8.5,
                title_fontsize=9.5,
            )

    if not is_custom_ax:
        if title:
            fig.suptitle(title, weight="bold", fontsize=12)
        _save_figure(fig, path, dpi, save_pdf, save_tiff)

    return fig
