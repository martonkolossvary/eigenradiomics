"""Public plotting utilities for eigenradiomics."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from eigenradiomics.catalog import FeatureCatalog

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from scipy.cluster.hierarchy import dendrogram, leaves_list

from eigenradiomics import _heatmap_layout as hl
from eigenradiomics._colors import (  # noqa: F401  (the scales are public here)
    DIVERGING_CMAP,
    DIVERGING_COLORS,
    FAMILY_GROUP_COLORS,
    MIXED_BRANCH,
    NO_VALUE_COLOR,
    NOT_ASSIGNED_COLOR,
    SEQUENTIAL_CMAP,
    SEQUENTIAL_COLORS,
    UNASSIGNED_BRANCH,
    family_colors,
    line_color,
    line_on,
    luminance,
    module_palette,
    strip_palette,
)
from eigenradiomics._plotting import OKABE_ITO
from eigenradiomics._r_colors import STANDARD_COLORS, color_hex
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
        ``{category: colour}``. Otherwise IBSI family groups get
        :data:`FAMILY_GROUP_COLORS` (an IBSI family, such as glcm, the colour of
        its group), up to 3 other categories get the same three
        light colours, and more categories get further light colours that stay
        apart from the module colours (above 5, a warning says that colour alone
        no longer separates them). A feature without a category is white.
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
    align : DataFrame or Series, optional
        Turn each bar to its module's direction: the value times the sign of the
        feature's kME with its own module. Pass the module membership (the output
        of :func:`~eigenradiomics.compute_module_membership`, one column per
        module) or the own kME of each feature. Features in no module keep their
        own direction. With ``value="coef"`` this gives the aligned effect.
    """

    data: pd.Series
    title: str | None = None
    color: str = "by_module"
    reference: float | None = None
    symmetric: bool = False
    align: pd.DataFrame | pd.Series | None = None


@dataclass
class CorrPanel:
    """A feature-by-variable correlation panel drawn to the right of the heatmap.

    Parameters
    ----------
    data : pandas.DataFrame
        ``(n_features, n_variables)`` correlations, indexed by feature name (e.g.
        from :func:`~eigenradiomics.compute_clinical_correlations`). A missing
        value gets the "No value" colour (white), not the colour of 0.
    cmap : str or Colormap
        Diverging colour map; :data:`DIVERGING_CMAP` (azure to hot pink with a
        black middle) by default.
    vmin, vmax : float
        Colour limits, symmetric about zero by default (``-1`` / ``1``).
    label : str
        The title of the panel scale in the legend band.
    groups : mapping, optional
        ``{title: [columns]}``. The panel shows these columns in this order, with
        an empty column between two groups and the title above each group (for
        example ``{"Clinical": [...], "Volumes": [...], "Change": [...]}``). A
        title of any length wraps or moves, so that titles never overlap. Without
        it, all columns in order and no titles.
    align : DataFrame or Series, optional
        Turn each row to its module's direction: r times the sign of the
        feature's kME with its own module, as the aligned effect does. Pass the
        module membership (the output of
        :func:`~eigenradiomics.compute_module_membership`, one column per module)
        or the own kME of each feature. Features in no module keep their own
        direction. With the default label, the scale is "Aligned correlation";
        name the method in *label*, for example ``"Aligned Spearman r"``.
    """

    data: pd.DataFrame
    cmap: str | Colormap = field(default_factory=lambda: DIVERGING_CMAP)
    vmin: float = -1.0
    vmax: float = 1.0
    label: str = "Correlation"
    groups: Mapping[str, Sequence[Any]] | None = None
    align: pd.DataFrame | pd.Series | None = None

    def layout(self) -> tuple[list[Any], list[tuple[str, int, int]]]:
        """Return the columns (None for a gap) and each group's title, first and last column."""
        if self.groups is None:
            return list(self.data.columns), []
        columns: list[Any] = []
        titles: list[tuple[str, int, int]] = []
        for title, members in self.groups.items():
            members = list(members)
            unknown = [name for name in members if name not in self.data.columns]
            if unknown:
                raise ValueError(f"CorrPanel group {title!r} names unknown columns: {unknown}.")
            if not members:
                continue
            if columns:
                columns.append(None)
            titles.append((str(title), len(columns), len(columns) + len(members) - 1))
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


def _module_order(labels: pd.Series, unassigned: Any) -> list[Any]:
    """Return the modules from the largest to the smallest, with *unassigned* last.

    Modules of equal size keep the order in which they first appear.
    """
    present = labels.dropna()
    sizes = present.value_counts()
    first_seen = list(dict.fromkeys(present))
    return sorted(first_seen, key=lambda module: (module == unassigned, -int(sizes[module])))


def _own_module_kme(
    kme: pd.DataFrame | pd.Series, labels: pd.Series, unassigned: Any
) -> pd.Series:
    """Return the kME of each feature with its own module (NaN in no module).

    *kme* is the module membership (features x modules, one column per module)
    or the own kME of each feature.
    """
    if isinstance(kme, pd.DataFrame):
        own = pd.Series(
            [
                kme.at[name, module] if name in kme.index and module in kme.columns else np.nan
                for name, module in labels.items()
            ],
            index=labels.index,
            dtype=float,
        )
    else:
        own = pd.Series(kme, dtype=float).reindex(labels.index)
    own[labels == unassigned] = np.nan
    return own


def _align_signs(
    align: pd.DataFrame | pd.Series,
    labels: pd.Series | None,
    order_names: list[Any],
    unassigned: Any,
) -> NDArray:
    """Return +1 or -1 for each feature in the display order: the sign of its own kME.

    A feature in no module, or without a kME, keeps its direction (+1).
    """
    if labels is None:
        if isinstance(align, pd.DataFrame):
            raise ValueError("align= with a kME table needs cluster_labels.")
        labels = pd.Series(np.nan, index=order_names, dtype=object)
    own = _own_module_kme(align, labels.reindex(order_names), unassigned)
    signs: NDArray = np.where(own.to_numpy() < 0, -1.0, 1.0)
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
    axes: Sequence[Axes],
    positions: Sequence[float],
    *,
    rows: bool,
    cols: bool,
    color: str = "0.15",
) -> None:
    """Draw thin lines at the module edges (between rows and/or between columns)."""
    for ax in axes:
        for position in positions:
            if cols:
                ax.axvline(position, color=color, linewidth=0.4, zorder=3)
            if rows:
                ax.axhline(position, color=color, linewidth=0.4, zorder=3)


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


def _natural_key(label: Any) -> list[Any]:
    """Sort key that puts M2 before M10."""
    return [
        int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(label))
    ]


def _legend_order(categories: Sequence[Any], unassigned: Any = None) -> list[Any]:
    """Return the legend order: R WGCNA colours in R order, other labels in natural order.

    *unassigned* comes last.
    """
    named = [category for category in categories if category != unassigned]
    if named and all(color_hex(str(category)) for category in named):
        key: Any = _r_color_rank
    else:
        key = _natural_key
    tail = [category for category in categories if category == unassigned]
    return sorted(named, key=key) + tail


def _r_color_rank(label: Any) -> int:
    """Return the rank of an R WGCNA module colour in ``labels2colors`` (turquoise first)."""
    base, _, repeat = str(label).partition(".")
    rank = STANDARD_COLORS.index(base) if base in STANDARD_COLORS else -1
    return rank + len(STANDARD_COLORS) * (int(repeat) if repeat.isdigit() else 0)


def _module_color_map(
    modules: Iterable[Any],
    explicit: Mapping[Any, Any] | str | None,
    unassigned: Any,
    heatmap: Any = None,
) -> dict[Any, Any]:
    """Return the colour of each module: the one rule of every figure that colours modules.

    Explicit colours win. ``"r"`` gives the R WGCNA colour names their R colours
    (R "green" is #00FF00). The other modules get :func:`module_palette` colours
    in name order (R colour names in R order, other names in natural order), and
    the unassigned label a light grey. The colours follow the names only, so a
    module gets the same colour in every figure of one fit.
    """
    present = list(dict.fromkeys(module for module in modules if not pd.isna(module)))
    if isinstance(explicit, Mapping):
        return {
            module: explicit.get(
                module, NOT_ASSIGNED_COLOR if module == unassigned else "lightgrey"
            )
            for module in present
        }
    if explicit is not None and explicit != "r":
        raise ValueError(f"The module colours must be a mapping, 'r' or None, got {explicit!r}.")
    colors: dict[Any, Any] = {}
    if explicit == "r":
        colors = {module: color_hex(str(module)) for module in present if color_hex(str(module))}
    rest = [module for module in present if module not in colors and module != unassigned]
    colors.update(zip(_legend_order(rest), module_palette(len(rest), heatmap), strict=True))
    if unassigned in present and unassigned not in colors:
        colors[unassigned] = NOT_ASSIGNED_COLOR
    return colors


def module_color_map(
    labels: pd.Series | Sequence[Any],
    *,
    unassigned_label: Any = "grey",
    colors: Mapping[Any, Any] | str | None = None,
    heatmap: Sequence[Any] | Colormap | None = None,
) -> dict[Any, Any]:
    """Return the colour of each module, as the figures give it.

    :func:`plot_clustered_heatmap`, :func:`plot_module_trait_heatmap` and
    ``WGCNAReducer.wgcna_plot_dendrogram`` use this rule: explicit colours win;
    ``"r"`` gives the R WGCNA colour names their R colours; the other modules get
    :func:`module_palette` colours in name order (R colour names in R order,
    other names in natural order), and the unassigned label a light grey.

    The module colours keep away from the heatmap colours, so a signed heatmap
    (the azure to pink scale) gives other colours from the third module on. Then
    pass this map to every figure, so that a module keeps one colour.

    Parameters
    ----------
    labels : Series or sequence
        The module of each feature, or the module names.
    unassigned_label : default="grey"
        The label of the features in no module.
    colors : mapping or "r", optional
        Explicit colours, or ``"r"`` for the R colours.
    heatmap : sequence of colours or Colormap, optional
        The heatmap scale, for example ``DIVERGING_CMAP`` for a signed heatmap.

    Returns
    -------
    colors : dict
        ``{module: colour}``.

    Examples
    --------
    >>> module_color_map(["blue", "turquoise", "grey"])
    {'turquoise': '#7B2CBF', 'blue': '#D6339F', 'grey': '#DDDDDD'}
    """
    return _module_color_map(labels, colors, unassigned_label, heatmap)


def _warn_color_names(modules: Iterable[Any], explicit: Any, unassigned: Any, option: str) -> None:
    """Warn when a module name is an R colour name but the module gets another colour."""
    named = [m for m in dict.fromkeys(modules) if not pd.isna(m) and m != unassigned]
    if explicit is None and any(color_hex(str(module)) for module in named):
        warnings.warn(
            "A module name is an R WGCNA colour name, but the modules get the "
            "module_palette colours, so a name such as 'turquoise' does not match its "
            f"colour. Name the modules with rename_modules(), or pass {option}='r' for "
            "the R colours.",
            UserWarning,
            stacklevel=3,
        )


def _module_keys(names: Sequence[Any]) -> list[Any]:
    """Return the module of each score name.

    The module reducers name their scores ``{prefix}_{module}`` (for example
    ``wgcna_turquoise``), or ``{prefix}_{module}_0``, ``_1``, ... with more than
    one component; R WGCNA names them ``ME{module}`` (``MEturquoise``). So the
    rule leaves out a prefix that all names share, a component number when every
    module numbers its rows 0, 1, ..., and "ME" before an R colour name.
    """
    texts = [str(name) for name in names]
    keys = texts
    if keys and all("_" in key for key in keys) and len({k.partition("_")[0] for k in keys}) == 1:
        keys = [key.partition("_")[2] for key in keys]
    parts = [re.fullmatch(r"(.+)_(\d+)", key) for key in keys]
    numbers: dict[str, set[int]] = {}
    for part in parts:
        if part is not None:
            numbers.setdefault(part[1], set()).add(int(part[2]))
    if keys and all(parts) and all(n == set(range(len(n))) for n in numbers.values()):
        keys = [part[1] for part in parts if part is not None]
    keys = [key[2:] if key.startswith("ME") and color_hex(key[2:]) else key for key in keys]
    return list(names) if keys == texts else keys


def rename_modules(
    labels: pd.Series | Sequence[Any],
    *,
    unassigned_label: Any = "grey",
    unassigned_name: Any = None,
    prefix: str = "M",
) -> pd.Series:
    """Name the modules M1, M2, ... from the largest to the smallest.

    R WGCNA names its modules by colour (turquoise, blue, brown, ...). In a figure
    with the :func:`module_palette` colours, such a name reads as the wrong
    colour; M1, M2, ... do not. Modules of equal size keep the order of their
    first feature.

    Parameters
    ----------
    labels : Series or sequence
        The module of each feature, for example ``artifacts.cluster_labels``.
    unassigned_label : default="grey"
        The label of the features in no module. These features keep it.
    unassigned_name : optional
        A new label for the features in no module, for example "not assigned".
        Then pass the same value as ``unassigned_label`` to the figures.
    prefix : str, default="M"
        The start of each new name.

    Returns
    -------
    labels : Series
        The new label of each feature, with the index of *labels*. A missing
        label stays missing. ``dict(zip(labels, result))`` maps the old names to
        the new names, for example to rename the kME columns.

    Examples
    --------
    >>> rename_modules(pd.Series(["blue", "turquoise", "turquoise", "grey"])).tolist()
    ['M2', 'M1', 'M1', 'grey']
    """
    series = labels if isinstance(labels, pd.Series) else pd.Series(list(labels))
    modules = [m for m in _module_order(series, unassigned_label) if m != unassigned_label]
    names: dict[Any, Any] = {module: f"{prefix}{rank}" for rank, module in enumerate(modules, 1)}
    names[unassigned_label] = unassigned_label if unassigned_name is None else unassigned_name
    return series.map(names)


def _strip_colors(categories: Sequence[Any], explicit: Mapping[Any, Any] | None) -> dict[Any, Any]:
    """Return the colour of each category of a top strip.

    Explicit colours come first. IBSI family groups get their family colours; up
    to 3 other categories get the family colours in order, and more get the light
    colours of :func:`~eigenradiomics._colors.strip_palette`.
    """
    if explicit is not None:
        return {category: explicit.get(category, "lightgrey") for category in categories}
    family = family_colors(categories)
    if family is not None:
        return family
    ordered = sorted(categories, key=_natural_key)
    return dict(zip(ordered, strip_palette(len(ordered)), strict=True))


def _strip_legend_order(
    color_map: Mapping[Any, Any], explicit: Mapping[Any, Any] | None
) -> list[Any]:
    """Return the legend order of a strip: the explicit order, the family order, or natural."""
    if explicit is not None:
        return [c for c in explicit if c in color_map] + [
            c for c in color_map if c not in explicit
        ]
    family = family_colors(color_map)
    return list(family) if family is not None else sorted(color_map, key=_natural_key)


def _link_colors(
    linkage_matrix: NDArray, labels: list[Any], color_map: Mapping[Any, Any], unassigned: Any
) -> dict[int, str]:
    """Return the colour of each tree link (scipy link index ``n + k``).

    A link whose leaves all belong to one module gets a darker line version of the
    module colour; a link that joins modules gets ``MIXED_BRANCH``; a link of
    unassigned features gets ``UNASSIGNED_BRANCH``.
    """
    n = len(labels)
    mixed = object()
    node: dict[int, Any] = {
        i: (mixed if pd.isna(label) else label) for i, label in enumerate(labels)
    }
    lines: dict[Any, str] = {}
    colors: dict[int, str] = {}
    for k in range(linkage_matrix.shape[0]):
        left, right = node[int(linkage_matrix[k, 0])], node[int(linkage_matrix[k, 1])]
        label = left if (left is not mixed and left == right) else mixed
        node[n + k] = label
        if label is mixed:
            colors[n + k] = MIXED_BRANCH
        elif label == unassigned:
            colors[n + k] = UNASSIGNED_BRANCH
        else:
            if label not in lines:
                lines[label] = line_color(color_map.get(label, "lightgrey"))
            colors[n + k] = lines[label]
    return colors


def _heatmap_scale(
    values: NDArray, cmap: Any, vmin: float | None, vmax: float | None
) -> tuple[Colormap, float, float]:
    """Return the colour map and the limits of the heatmap.

    A matrix without negative values gets the sequential scale from 0 to 1; a
    matrix with a negative value gets the diverging scale from -1 to 1. Values
    beyond these limits widen them.
    """
    finite = values[np.isfinite(values)]
    signed = vmin < 0 if vmin is not None else bool(finite.min() < -1e-12)
    if signed:
        top = max(1.0, float(np.abs(finite).max()))
        low, high = -top, top
    else:
        low, high = 0.0, max(1.0, float(finite.max()))
    if cmap is None:
        cmap = DIVERGING_CMAP if signed else SEQUENTIAL_CMAP
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(NO_VALUE_COLOR)
    return cmap_obj, low if vmin is None else float(vmin), high if vmax is None else float(vmax)


def plot_clustered_heatmap(
    similarity: NDArray | pd.DataFrame | ReductionArtifacts,
    *,
    cluster_labels: pd.Series | Sequence[Any] | None = None,
    linkage: NDArray | None = None,
    order: Sequence[Any] | NDArray | None = None,
    cluster_colors: Mapping[Any, Any] | str | None = None,
    unassigned_label: Any = "grey",
    top: Sequence[pd.Series | Strip] | None = None,
    bottom: Sequence[pd.Series | Bar] | None = None,
    right: pd.DataFrame | CorrPanel | None = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    below_cutoff_color: str | None = None,
    lower: NDArray | pd.DataFrame | None = None,
    upper_label: str | None = None,
    lower_label: str | None = None,
    show_dendrogram: bool = True,
    show_cluster_strip: bool = True,
    show_legend: bool = True,
    show_module_edges: bool = False,
    show_module_names: bool = False,
    labels: Any = "auto",
    colorbar_label: str = "Similarity",
    page: str | float | tuple[float, float] = "full",
    title: str | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot a clustered feature-by-feature similarity heatmap at its final size.

    "Bring your own" inputs: pass any symmetric ``similarity`` matrix plus,
    optionally, a per-feature ``cluster_labels`` assignment, a SciPy ``linkage``
    matrix (left tree), an explicit feature ``order``, categorical strips via
    ``top``, numeric tracks via ``bottom`` and a correlation panel via ``right``.
    A :class:`~eigenradiomics.ReductionArtifacts` may be passed directly as
    ``similarity``; its fields fill any argument left unset.

    Every part has a fixed place in millimetres on the page: a square heatmap,
    the tree left of it (14% of its side), the module strip, the top strips
    (2.5 mm), the bottom tracks (11% of the heatmap side, 10 to 16 mm), the panel
    (3 mm per variable) and one legend band at the bottom. All text is 7 pt (the
    title 8 pt), on every page.

    Parameters
    ----------
    similarity : ndarray, DataFrame, or ReductionArtifacts
        Symmetric ``(n_features, n_features)`` matrix, or a reducer's artifacts.
        Show the sign only when the method uses it: ``|r|`` for an unsigned
        network (or ``similarity="absolute"``), ``r`` for a signed one.
    cluster_labels : Series or sequence, optional
        Per-feature module label; drives the module strip, the tree colours, the
        default order and the ``"by_module"`` bar colours.
    linkage : ndarray, optional
        SciPy linkage matrix; drives the tree and the leaf order.
    order : sequence, optional
        Explicit feature order (overrides the linkage leaves). A subset of the
        features plots only that subset. When the tree is drawn, the order must
        be the linkage leaf order; else pass ``show_dendrogram=False``.
    cluster_colors : mapping or "r", optional
        ``{label: colour}`` of the modules, or ``"r"`` for the R colours of R
        WGCNA colour names (the ``WGCNAReducer`` modules), as R draws them. By
        default, every module gets a :func:`module_palette` colour in name order
        (R colour names in R order, other names in natural order), and
        ``unassigned_label`` a light grey. A module name that is an R colour
        name then gives a warning: :func:`rename_modules` names the modules M1,
        M2, ... by size.
    unassigned_label : default="grey"
        The label of the features in no module. The legend lists the modules in
        natural order (M1, M2, ..., M10; R colours in R order), and this label last.
    top : sequence of Series or Strip, optional
        Categorical strips above the heatmap.
    bottom : sequence of Series or Bar, optional
        Numeric tracks below the heatmap.
    right : DataFrame or CorrPanel, optional
        Feature-by-variable correlations (for example with clinical variables)
        right of the heatmap.
    cmap : str or Colormap, optional
        The heatmap scale. By default, a matrix without negative values gets
        :data:`SEQUENTIAL_CMAP` from 0 to 1, and a matrix with a negative value
        gets :data:`DIVERGING_CMAP` from -1 to 1.
    vmin, vmax : float, optional
        The limits of the scale (see ``cmap``).
    below_cutoff_color : str, optional
        The colour of values below ``vmin`` (Matplotlib ``set_under``).
    lower : ndarray or DataFrame, optional
        A second square matrix of the same features (for example the
        correlations of the change), drawn below the diagonal; ``similarity``
        fills the diagonal and the part above it. A DataFrame aligns by feature
        name; an array follows the ``similarity`` order.
    upper_label, lower_label : str, optional
        The names of the two halves in the "Heatmap halves" legend block (only
        with ``lower``).
    show_dendrogram, show_cluster_strip, show_legend : bool
        Draw the tree, the module strip and the legend band.
    show_module_edges : bool, default=False
        Draw thin lines at the module edges across the heatmap, the strips, the
        tracks and the panel (up to 12 modules). On dark cells they are white.
    show_module_names : bool, default=False
        Write each module name at the centre of its longest run on the module
        strip, when it fits there (not for ``unassigned_label``).
    labels : "auto", sequence, Series, None, or False
        Feature names, right of the heatmap and under the last track. ``"auto"``
        shows the names of up to 40 features, when the rows are at least 7 pt
        high. A sequence gives one label per feature in the similarity index
        order; a Series aligns by feature name.
    colorbar_label : str
        The title of the heatmap scale in the legend band.
    page : str, float or (float, float), default="full"
        The page: ``"full"`` (180 mm wide, at most 170 mm high), ``"a4-text"``
        (160 mm, at most 240 mm), ``"one-and-half"`` (120 mm, at most 170 mm),
        ``"a5-landscape"`` (a fixed page of 210 x 148 mm), a width in mm (no
        height limit), or a fixed page ``(width, height)`` in mm. Above the
        height limit, the heatmap shrinks and the parts are centred.
    title : str, optional
        Figure title.
    path : str or Path, optional
        Save the figure here, at exactly the page size.
    dpi : int, default=300
        The resolution of a saved image.
    save_pdf, save_tiff : bool, default=False
        Also save a PDF or TIFF copy (also enabled by the ``SAVE_PDF`` and
        ``SAVE_TIFF`` environment variables; ``TIFF_DPI`` sets the TIFF
        resolution).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    # 1. Resolve the inputs (a ReductionArtifacts fills any unset argument).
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

    # 2. The display order (feature names).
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
        # The tree draws all features in leaf order. Another order, or a subset,
        # puts the rows out of line with the tree.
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
    values = sim.loc[order_names, order_names].to_numpy(dtype=float)
    if lower is not None:
        below = np.tril(np.ones((n, n), dtype=bool), k=-1)
        values = np.where(below, _lower_values(lower, sim, order_names), values)
    if not np.isfinite(values).any():
        raise ValueError("similarity matrix has no finite values to plot.")
    cmap_obj, vmin, vmax = _heatmap_scale(values, cmap, vmin, vmax)
    if below_cutoff_color is not None:
        cmap_obj.set_under(below_cutoff_color)

    if isinstance(labels, str) and labels == "auto":
        names: list[str] | None = (
            [str(name) for name in order_names] if n <= hl.LABEL_LIMIT else None
        )
        auto_names = True
    elif labels is None or labels is False:
        names, auto_names = None, False
    else:
        # A label sequence follows the similarity index; a Series aligns by name.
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
        names, auto_names = [str(label) for label in label_map.loc[order_names]], False

    # 3. Colours of the modules and the strips.
    ordered_labels = labels_series.loc[order_names] if labels_series is not None else None
    module_map = None
    if labels_series is not None and ordered_labels is not None:
        _warn_color_names(ordered_labels, cluster_colors, unassigned_label, "cluster_colors")
        drawn = set(ordered_labels.dropna())  # colours from all labels; the legend: the drawn
        module_map = {
            module: color
            for module, color in _module_color_map(
                labels_series, cluster_colors, unassigned_label, cmap_obj
            ).items()
            if module in drawn
        }
    n_modules = len([m for m in (module_map or {}) if m != unassigned_label])
    draw_tree = show_dendrogram and linkage is not None
    draw_strip = show_cluster_strip and module_map is not None
    strip_values = [strip.data.reindex(order_names) for strip in strips]
    strip_maps = [
        _strip_colors(list(dict.fromkeys(data.dropna())), strip.colors)
        for strip, data in zip(strips, strip_values, strict=True)
    ]

    # 4. The panel, the tracks and the legend blocks, measured in mm.
    width = hl.page_size(page)[0]
    columns: list[Any] = []
    group_spans: list[tuple[str, int, int]] = []
    panel_values: NDArray | None = None
    panel_cmap: Colormap | None = None
    cell = hl.PANEL_CELL
    if corr_panel is not None:
        columns, group_spans = corr_panel.layout()
        if len(columns) * cell > hl.PANEL_SHARE * width:
            cell = max(hl.PANEL_CELL_MIN, hl.PANEL_SHARE * width / len(columns))
            if len(columns) * cell > hl.PANEL_SHARE * width + 1e-9:
                warnings.warn(
                    f"The right panel has {len(columns)} columns and takes "
                    f"{len(columns) * cell / width:.0%} of the page width, so the heatmap is "
                    "small. Use a wider page, or fewer variables.",
                    UserWarning,
                    stacklevel=2,
                )
        positions = [i for i, name in enumerate(columns) if name is not None]
        panel_values = np.full((n, len(columns)), np.nan)
        panel_values[:, positions] = corr_panel.data.reindex(
            index=order_names, columns=[columns[i] for i in positions]
        ).to_numpy(dtype=float)
        if corr_panel.align is not None:
            signs = _align_signs(corr_panel.align, labels_series, order_names, unassigned_label)
            panel_values *= signs[:, None]
        panel_cmap = plt.get_cmap(corr_panel.cmap).copy()
        panel_cmap.set_bad(NO_VALUE_COLOR)
    group_titles = hl.place_titles(group_spans, cell, -(hl.PANEL_GAP - 1.0))
    panel_names = [str(name) for name in columns if name is not None]
    heights = []
    for bar in bars:
        track = bar.data.reindex(order_names).to_numpy(dtype=float)
        if bar.align is not None:
            track = track * _align_signs(bar.align, labels_series, order_names, unassigned_label)
        heights.append(track)
    scales = [
        hl.track_scale(track, bar.symmetric, bar.reference)
        for bar, track in zip(bars, heights, strict=True)
    ]
    track_titles = [bar.title or f"bar {index + 1}" for index, bar in enumerate(bars)]
    strip_titles = [strip.title or f"strip {index + 1}" for index, strip in enumerate(strips)]

    blocks: list[hl.Block] = []
    if show_legend:
        band = width - 2 * hl.MARGIN
        no_value = bool(np.isnan(values).any())
        blocks.append(hl.colorbar_block(colorbar_label, cmap_obj, vmin, vmax, no_value=no_value))
        if lower is not None:
            halves = [(upper_label or "Upper", _UPPER), (lower_label or "Lower", _LOWER)]
            blocks.append(hl.swatch_block("Heatmap halves", halves, band))
        if module_map is not None:
            entries = [
                (str(m), module_map[m]) for m in _legend_order(list(module_map), unassigned_label)
            ]
            keep = unassigned_label in module_map
            blocks.append(hl.swatch_block("Module", entries, band, keep_last=keep))
        for strip, title_text, color_map in zip(strips, strip_titles, strip_maps, strict=True):
            entries = [
                (str(c), color_map[c]) for c in _strip_legend_order(color_map, strip.colors)
            ]
            blocks.append(hl.swatch_block(title_text, entries, band))
        if corr_panel is not None and panel_values is not None:
            blank = bool(
                np.isnan(
                    panel_values[:, [i for i, c in enumerate(columns) if c is not None]]
                ).any()
            )
            aligned = corr_panel.align is not None and corr_panel.label == "Correlation"
            blocks.append(
                hl.colorbar_block(
                    "Aligned correlation" if aligned else corr_panel.label,
                    panel_cmap,
                    corr_panel.vmin,
                    corr_panel.vmax,
                    no_value=blank,
                    anchor="panel",
                )
            )

    def measured(with_names: bool) -> hl.Parts:
        return hl.Parts(
            title=title,
            has_tree=draw_tree,
            has_strip=draw_strip,
            strip_titles=strip_titles,
            track_titles=track_titles,
            track_tick_w=max([0.0, *(hl.text_width(scale[2]) for scale in scales)]),
            panel_cols=len(columns),
            panel_cell=cell,
            panel_name_w=hl.text_width(panel_names),
            group_titles=group_titles,
            name_w=hl.text_width(names) if (with_names and names) else 0.0,
            blocks=blocks,
        )

    grid = hl.fit_layout(measured(names is not None), page)
    if names is not None and auto_names and grid.side / n < hl.NAME_ROW:
        names = None  # the rows are lower than the text
        grid = hl.fit_layout(measured(False), page)
    W, H, boxes = grid.width, grid.height, grid.boxes
    row_mm = grid.side / n

    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def axes(key: str) -> Axes:
        x, y, w, h = boxes[key]
        ax = fig.add_axes((x / W, 1 - (y + h) / H, w / W, h / H))
        ax.grid(False)  # a global style may switch grids on
        return ax

    def text(x_mm: float, y_mm: float, content: str, **kwargs: Any) -> Any:
        kwargs.setdefault("fontsize", hl.FONT)
        return fig.text(x_mm / W, 1 - y_mm / H, content, **kwargs)

    if title is not None:
        x, y, _, _ = boxes["title"]
        text(x, y, title, ha="left", va="top", fontsize=hl.TITLE_FONT, weight="bold")

    # 5. The heatmap.
    ax_heat = axes("heat")
    ax_heat.imshow(
        values, aspect="auto", cmap=cmap_obj, vmin=vmin, vmax=vmax, interpolation="nearest"
    )
    ax_heat.set_xticks([])
    ax_heat.set_yticks([])
    if names is not None:
        ax_heat.yaxis.tick_right()
        ax_heat.set_yticks(range(n), names, fontsize=hl.FONT)
        ax_heat.tick_params(axis="y", length=0, pad=1)
        if not bars:
            ax_heat.set_xticks(range(n), names, rotation=90, fontsize=hl.FONT)
            ax_heat.tick_params(axis="x", length=0, pad=1)
    for spine in ax_heat.spines.values():
        spine.set_linewidth(0.5)

    # 6. The tree and the module strip.
    if draw_tree:
        ax_tree = axes("tree")
        link_colors = (
            _link_colors(np.asarray(linkage), list(labels_series), module_map, unassigned_label)
            if labels_series is not None and module_map is not None
            else None
        )
        dendrogram(
            np.asarray(linkage),
            orientation="left",
            no_labels=True,
            ax=ax_tree,
            color_threshold=0,
            above_threshold_color="#555555",
            link_color_func=(lambda k: link_colors.get(k, MIXED_BRANCH)) if link_colors else None,
        )
        ax_tree.set_ylim(10.0 * n, 0.0)
        line_pt = float(np.clip(0.5 * row_mm / hl.MM_PER_PT, 0.1, 0.8))
        for collection in ax_tree.collections:
            collection.set_linewidth(line_pt)
        ax_tree.axis("off")
    ax_strip: Axes | None = None
    if draw_strip:
        assert ordered_labels is not None and module_map is not None
        ax_strip = axes("strip")
        rgba = [to_rgba(module_map.get(label, "lightgrey")) for label in ordered_labels]
        ax_strip.imshow(np.array(rgba).reshape(n, 1, 4), aspect="auto", interpolation="nearest")
        ax_strip.set_xticks([])
        ax_strip.set_yticks([])
        for spine in ax_strip.spines.values():
            spine.set_linewidth(0.5)
        if show_module_names:
            longest: dict[Any, tuple[int, int]] = {}
            for label, start, stop in _runs(list(ordered_labels)):
                best_start, best_stop = longest.get(label, (0, 0))
                keep = not pd.isna(label) and label != unassigned_label
                if keep and stop - start > best_stop - best_start:
                    longest[label] = (start, stop)
            for label, (start, stop) in longest.items():
                if hl.text_width([label]) + 1.0 > (stop - start) * row_mm:
                    continue  # the name does not fit along the run
                dark = luminance(module_map.get(label, "lightgrey")) < 0.18
                ax_strip.text(
                    0.0,
                    (start + stop - 1) / 2,
                    str(label),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=hl.FONT,
                    color="white" if dark else "black",
                )

    # 7. The top strips: their titles end on the title line.
    top_axes: list[Axes] = []
    for index, (data, color_map) in enumerate(zip(strip_values, strip_maps, strict=True)):
        ax = axes(f"top{index}")
        rgba = [
            to_rgba(color_map.get(c, NO_VALUE_COLOR))
            if not pd.isna(c)
            else to_rgba(NO_VALUE_COLOR)
            for c in data
        ]
        ax.imshow(np.array(rgba).reshape(1, n, 4), aspect="auto", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        x, y, w, h = boxes[f"top{index}"]
        text(grid.title_right, y + h / 2, strip_titles[index], ha="right", va="center")
        top_axes.append(ax)

    # 8. The bottom tracks: tick text left of the track, titles on the title line.
    bar_axes: list[Axes] = []
    for index, (bar, track, (limits, ticks, tick_text)) in enumerate(
        zip(bars, heights, scales, strict=True)
    ):
        ax = axes(f"track{index}")
        if bar.color == "by_module" and module_map is not None and ordered_labels is not None:
            bar_color: Any = [module_map.get(label, "lightgrey") for label in ordered_labels]
        else:
            bar_color = bar.color if bar.color != "by_module" else _DEFAULT_BAR_COLOR
        ax.bar(np.arange(n), track, width=1.0, color=bar_color, linewidth=0)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(*limits)
        references = [] if bar.reference is None else [bar.reference]
        if bar.symmetric:
            ax.axhline(0.0, lw=0.5, color="0.3")
            references += [-reference for reference in references]
        for reference in references:
            ax.axhline(reference, ls="--", lw=0.6, color="0.4")
        ax.set_yticks(ticks, tick_text, fontsize=hl.FONT)
        ax.tick_params(axis="y", length=2, width=0.5, pad=1)
        ax.set_xticks([])
        if index == len(bars) - 1 and names is not None:
            ax.set_xticks(range(n), names, rotation=90, fontsize=hl.FONT)
            ax.tick_params(axis="x", length=0, pad=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.5)
        x, y, w, h = boxes[f"track{index}"]
        text(grid.title_right, y + h / 2, track_titles[index], ha="right", va="center")
        bar_axes.append(ax)

    # 9. The correlation panel: the group titles stand on the line of the last top strip.
    ax_corr: Axes | None = None
    if corr_panel is not None and panel_values is not None:
        ax_corr = axes("panel")
        ax_corr.imshow(
            panel_values,
            aspect="auto",
            cmap=panel_cmap,
            vmin=corr_panel.vmin,
            vmax=corr_panel.vmax,
            interpolation="nearest",
        )
        for position, name in enumerate(columns):
            if name is None:  # an empty column between two groups
                ax_corr.axvspan(position - 0.5, position + 0.5, color="white", lw=0, zorder=2)
        ax_corr.set_yticks([])
        shown = [i for i, name in enumerate(columns) if name is not None]
        ax_corr.set_xticks(shown, panel_names, rotation=90, fontsize=hl.FONT)
        ax_corr.tick_params(axis="x", length=0, pad=1.5)
        for spine in ax_corr.spines.values():
            spine.set_visible(False)
        x_panel = boxes["panel"][0]
        for lines, _, centre in group_titles:
            for k, line in enumerate(lines):
                y_line = grid.group_y - (len(lines) - 1 - k) * hl.line_height()
                text(x_panel + centre, y_line, line, ha="center", va="center")

    # 10. Module edges across every part that shares the order (up to 12 modules).
    if show_module_edges and ordered_labels is not None and n_modules <= hl.EDGE_LIMIT:
        edge_runs = _runs(list(ordered_labels))
        edge_lines = [stop - 0.5 for _, _, stop in edge_runs[:-1]]
        _draw_edges([ax_heat], edge_lines, rows=True, cols=True, color=line_on(cmap_obj, 0.3))
        _draw_edges(top_axes + bar_axes, edge_lines, rows=False, cols=True)
        if ax_strip is not None:
            _draw_edges([ax_strip], edge_lines, rows=True, cols=False)
        if ax_corr is not None and panel_cmap is not None:
            _draw_edges(
                [ax_corr], edge_lines, rows=True, cols=False, color=line_on(panel_cmap, 0.5)
            )

    # 11. The legend band.
    for index, block in enumerate(blocks):
        _draw_block(fig, block, boxes[f"legend{index}"], W, H, cmap_obj)

    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


_UPPER = "__upper__"  # the swatch of the part above the diagonal
_LOWER = "__lower__"


def _draw_block(
    fig: plt.Figure,
    block: hl.Block,
    box: tuple[float, float, float, float],
    W: float,
    H: float,
    heat_cmap: Colormap,
) -> None:
    """Draw one legend block: a bold title, then a colour bar or swatches."""
    from matplotlib.patches import Polygon, Rectangle

    x, y, _, _ = box
    fig.text(x / W, 1 - y / H, block.title, ha="left", va="top", fontsize=hl.FONT, weight="bold")
    body = y + hl.line_height() + 0.6
    q = hl.SWATCH

    def square(sx: float, sy: float, color: Any) -> None:
        fig.patches.append(
            Rectangle(
                (sx / W, 1 - (sy + q) / H),
                q / W,
                q / H,
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="0.3",
                linewidth=0.3,
            )
        )

    def label(sx: float, sy: float, content: str, **kwargs: Any) -> None:
        fig.text(sx / W, 1 - sy / H, content, ha="left", va="center", fontsize=hl.FONT, **kwargs)

    if block.kind == "colorbar":
        bar_x = x + block.bar_x
        cax = fig.add_axes(
            (
                bar_x / W,
                1 - (body + hl.CBAR_THICKNESS) / H,
                hl.CBAR_LENGTH / W,
                hl.CBAR_THICKNESS / H,
            )
        )
        gradient = np.linspace(block.vmin, block.vmax, 256)[None, :]
        cax.imshow(
            gradient,
            aspect="auto",
            cmap=block.cmap,
            vmin=block.vmin,
            vmax=block.vmax,
            extent=(block.vmin, block.vmax, 0, 1),
        )
        cax.set_xticks(block.ticks, block.tick_labels, fontsize=hl.FONT)
        cax.set_yticks([])
        cax.grid(False)
        cax.tick_params(axis="x", length=1.5, width=0.4, pad=1)
        for spine in cax.spines.values():
            spine.set_linewidth(0.4)
        if block.no_value:
            sy = body + hl.CBAR_THICKNESS + 0.6 + hl.line_height() + 0.4
            square(x, sy, NO_VALUE_COLOR)
            label(x + q + 1.0, sy + q / 2, "No value")
        return
    for k, (name, color) in enumerate(block.items):
        column, row = divmod(k, block.rows)
        sx, sy = x + column * block.col_w, body + row * hl.ROW_PITCH
        if color in (_UPPER, _LOWER):
            corners = (
                [(sx, sy), (sx + q, sy), (sx + q, sy + q)]
                if color == _UPPER
                else [(sx, sy), (sx, sy + q), (sx + q, sy + q)]
            )
            fig.patches.append(
                Polygon(
                    [(cx / W, 1 - cy / H) for cx, cy in corners],
                    closed=True,
                    transform=fig.transFigure,
                    facecolor=heat_cmap(0.8),
                    edgecolor="none",
                )
            )
            square(sx, sy, "none")
            label(sx + q + 1.0, sy + q / 2, name)
        elif color is not None:
            square(sx, sy, color)
            label(sx + q + 1.0, sy + q / 2, name)
        else:  # "+ k more"
            label(sx, sy + q / 2, name, style="italic")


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
    known = [category for category in order if category != "unknown"]
    family = family_colors(known) if colors is None else None
    if family is not None:  # family groups and families: the group colours, in group order
        colors = {**family, "unknown": NOT_ASSIGNED_COLOR}
        order = [*family, *(["unknown"] if "unknown" in sizes else [])]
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
    module_colors: Mapping[Any, Any] | str | None = None,
    unassigned_label: Any = "grey",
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
    module_colors : mapping or "r", optional
        ``{module: colour}`` of the colour swatch left of each row, or ``"r"``
        for the R colours of R WGCNA colour names. By default, the modules get
        the colours of :func:`plot_clustered_heatmap`: :func:`module_palette`
        colours in name order. To find the module of a row, the rule leaves out
        a prefix that all rows share (``wgcna_`` in ``wgcna_turquoise``), a
        component number (``wgcna_turquoise_0``, ``_1``) and "ME" before an R
        colour name (``MEturquoise``). So all rows of one module get its colour,
        and the mapping can also use the module names; a row name wins.
    unassigned_label : default="grey"
        The module of the features in no module: a light grey swatch.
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
    keys = _module_keys(list(r.index))
    if isinstance(module_colors, Mapping):  # by row name, else by module name
        empty = {unassigned_label: NOT_ASSIGNED_COLOR}
        colors = [
            module_colors.get(row, module_colors.get(key, empty.get(key, "lightgrey")))
            for row, key in zip(r.index, keys, strict=True)
        ]
    else:
        _warn_color_names(keys, module_colors, unassigned_label, "module_colors")
        by_key = _module_color_map(keys, module_colors, unassigned_label)
        colors = [by_key[key] for key in keys]
    if n_rows:
        from matplotlib.transforms import ScaledTranslation, blended_transform_factory

        # A 6 pt square 4 to 10 pt left of the axes, so it never reaches the
        # names, which end 12 pt left of the axes, whatever the cell width.
        left = ScaledTranslation(-7 / 72, 0, fig.dpi_scale_trans)
        place = blended_transform_factory(ax.transAxes, ax.transData) + left
        for row, color in enumerate(colors):
            ax.plot(
                [0.0],
                [row],
                linestyle="none",
                marker="s",
                markersize=6,
                markerfacecolor=color,
                markeredgecolor="0.3",
                markeredgewidth=0.4,
                transform=place,
                clip_on=False,
            )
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
    family = family_colors(unique_groups)  # family groups and families: the group colours
    group_colors = (
        {grp: family[grp] for grp in unique_groups}
        if family
        else {
            grp: FAMILY_COLORS_POOL[idx % len(FAMILY_COLORS_POOL)]
            for idx, grp in enumerate(unique_groups)
        }
    )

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
                        ec="white",  # families of one group stay apart
                        lw=0.5,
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
                        ec="white",  # families of one group stay apart
                        lw=0.5,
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
