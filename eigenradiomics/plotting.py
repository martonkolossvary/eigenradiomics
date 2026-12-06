"""Public plotting utilities for eigenradiomics."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from eigenradiomics.catalog import FeatureCatalog

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, Normalize, to_rgba, to_rgba_array
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation
from numpy.typing import NDArray
from scipy.cluster.hierarchy import dendrogram, leaves_list

from eigenradiomics import _heatmap_layout as hl
from eigenradiomics._colors import (  # noqa: F401  (the scales are public here)
    BAR_FADE,
    DIVERGING_CMAP,
    DIVERGING_COLORS,
    FAMILY_GROUP_COLORS,
    MIXED_BRANCH,
    NO_VALUE_COLOR,
    NOT_ASSIGNED_COLOR,
    ROW_FADE,
    ROWS_CMAP,
    ROWS_COLORS,
    SEQUENTIAL_CMAP,
    SEQUENTIAL_COLORS,
    UNASSIGNED_BRANCH,
    family_code,
    family_colors,
    family_group_name,
    line_color,
    line_on,
    luminance,
    module_palette,
    outline_color,
    pale,
    strip_palette,
)
from eigenradiomics._plotting import OKABE_ITO, minus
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
#: The bars of the pale swatch of a track coloured by module: one neutral colour.
_PALE_NEUTRAL = "0.45"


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
    subtitle : str, optional
        A second heading of its legend block, in normal weight. A title
        "Title (unit)" without a subtitle splits into the title and "unit".
    """

    data: pd.Series
    title: str | None = None
    colors: Mapping[Any, Any] | None = None
    subtitle: str | None = None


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
    significant : Series of bool, optional
        Per-feature flag. A bar where it is False is pale: its own colour (the
        module colour, the grey of no module, or *color*) mixed with 72% white.
        When a bar is pale, the block of the pale marks in the legend band gets
        a line for the track. ``FeatureAssociationResult.bar(fade=True)`` fills
        it with FDR < alpha.
    fade_label : str
        What a pale bar means, for example ``"Not significant (FDR ≥ 0.05)"``:
        the title of the block of the pale marks. A label "Title (detail)"
        splits into the title and the subtitle. When the tracks give one title
        with other details, each line ends with its detail; when they give other
        titles, the title is "Pale marks" and each line ends with its label.
    fade_name : str, optional
        The name of the track in the block of the pale marks (default: its
        title).
    """

    data: pd.Series
    title: str | None = None
    color: str = "by_module"
    reference: float | None = None
    symmetric: bool = False
    align: pd.DataFrame | pd.Series | None = None
    significant: pd.Series | None = None
    fade_label: str = "Not significant"
    fade_name: str | None = None


@dataclass
class ColorRows:
    """Thin colour rows drawn below the heatmap (a bottom track), one row per column.

    Parameters
    ----------
    data : pandas.DataFrame
        Features x rows, indexed by feature name: one column per row, in order
        (for example the signed -log10 p of five comparisons, from
        :func:`~eigenradiomics.association_rows`). Each row is 2.5 mm high, with
        its cells in the heatmap order and its name (the column name) left of it,
        as a track title. A missing value is white ("No value").
    significant : DataFrame of bool, optional
        The shape of *data*. A cell where it is False is pale: its colour mixed
        with 80% white. A pale cell keeps a fifth of its colour, so it is never
        pure white: on the black middle of the scale it is light grey, and a
        missing value stays the only white cell.
    label : str
        The title of the colour bar of the rows in the legend band. A label
        "Title (unit)" without a *subtitle* splits into the title and "unit".
    subtitle : str, optional
        The second heading of the colour bar, in normal weight, for example the
        unit. Consecutive tracks with one title share it over their colour
        bars, and each subtitle then also names the rows of its track (see
        *list_rows*).
    fade_label : str
        What a pale cell means, for example ``"Not significant (FDR ≥ 0.05)"``,
        as for :class:`Bar`.
    fade_name : str, optional
        The name of the track in the block of the pale marks (default: its
        title).
    list_rows : bool, default=True
        Under a shared title, name the rows of the track in its subtitle.
    cmap : str or Colormap
        :data:`ROWS_CMAP` by default: lilac to gold with a black middle, apart
        from the scale of the correlation panel and of the heatmap.
    vmin, vmax : float, optional
        The limits of the scale. By default it is symmetric about zero, up to
        the largest absolute value.
    cap : float, optional
        The largest absolute value of the default scale. A larger value gets the
        end colour, and the end tick of the colour bar reads "≥ cap".
    align : DataFrame or Series, optional
        Turn each cell to its module's direction: the value times the sign of
        the feature's kME with its own module, as :class:`Bar` does. With the
        default label, the scale is "Aligned value".
    join : bool, default=True
        Join the track of colour rows right above this one into one block: no
        gap, one frame, one row pitch and the thin white line between all rows.
        Each track keeps its own scale, colour bar and pale rule. False keeps
        the 2 mm gap, for rows that show another kind of value.
    """

    data: pd.DataFrame
    significant: pd.DataFrame | None = None
    label: str = "Value"
    fade_label: str = "Not significant"
    cmap: str | Colormap = field(default_factory=lambda: ROWS_CMAP)
    vmin: float | None = None
    vmax: float | None = None
    cap: float | None = None
    align: pd.DataFrame | pd.Series | None = None
    join: bool = True
    subtitle: str | None = None
    fade_name: str | None = None
    list_rows: bool = True

    def limits(self, values: NDArray) -> tuple[float, float]:
        """Return the limits of the scale for the drawn *values*."""
        finite = np.abs(values[np.isfinite(values)])
        top = float(finite.max()) if finite.size else 0.0
        if self.cap is not None:
            top = min(top, float(self.cap))
        top = top or 1.0
        low = -top if self.vmin is None else float(self.vmin)
        return low, top if self.vmax is None else float(self.vmax)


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
        The title of the panel scale in the legend band. A label "Title (unit)"
        without a *subtitle* splits into the title and "unit".
    subtitle : str, optional
        The second heading of the panel scale, in normal weight, for example
        "at baseline".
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
    subtitle: str | None = None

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


_EDGE = "#1A1A1A"  # a strong module edge: 0.8 pt, with a white halo for dark cells and bars
_EDGE_WIDTH = 0.8
_HALO_WIDTH = 1.6


def _halo() -> list[Any]:
    """The white halo of a strong edge line: it shows the line on dark cells."""
    from matplotlib import patheffects

    return [patheffects.withStroke(linewidth=_HALO_WIDTH, foreground="white")]


def _draw_edges(
    axes: Sequence[Axes],
    positions: Sequence[float],
    *,
    rows: bool,
    cols: bool,
    color: str = "0.15",
    width: float = 0.4,
    halo: bool = False,
) -> None:
    """Draw lines at the module edges (between rows and/or between columns)."""
    style: dict[str, Any] = {"color": color, "linewidth": width, "zorder": 3}
    if halo:
        style["path_effects"] = _halo()
    for ax in axes:
        for position in positions:
            if cols:
                ax.axvline(position, **style)
            if rows:
                ax.axhline(position, **style)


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


def _as_track(item: pd.Series | pd.DataFrame | Bar | ColorRows) -> Bar | ColorRows:
    """Normalize a bottom-track input to a :class:`Bar` or :class:`ColorRows`."""
    if isinstance(item, (Bar, ColorRows)):
        return item
    if isinstance(item, pd.Series):
        return Bar(data=item, title=item.name)
    if isinstance(item, pd.DataFrame):
        return ColorRows(data=item)
    raise TypeError(
        "bottom tracks must be a pandas Series or Bar, or a DataFrame or ColorRows, "
        f"got {type(item).__name__}."
    )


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
    bottom: Sequence[pd.Series | pd.DataFrame | Bar | ColorRows] | None = None,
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
    show_module_edges: bool | str = False,
    show_module_names: bool = False,
    labels: Any = "auto",
    colorbar_label: str = "Similarity",
    colorbar_subtitle: str | None = None,
    module_label: str = "Module",
    module_subtitle: str | None = None,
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
    bottom : sequence of Series, Bar, DataFrame or ColorRows, optional
        Tracks below the heatmap, in order: a Series or :class:`Bar` gives a bar
        track, a DataFrame or :class:`ColorRows` gives thin colour rows (one row
        per column, 2.5 mm each), each with its colour bar in the legend band.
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
    show_module_edges : bool, "parts" or "through", default=False
        Draw lines at the module edges (up to 12 modules). ``"parts"`` (or
        True) draws them in each part: thin white lines on the dark heatmap
        and the panel, and strong lines (0.8 pt, near black, with a thin white
        halo) on the top strips and the bottom tracks, so that they show on
        white, on pale and dark bars, and on dark and light cells. ``"through"``
        draws each edge as one unbroken strong line from the top strip,
        through the heatmap and the gaps, down to the last bottom track; the
        panel and the module strip keep their own lines.
    show_module_names : bool, default=False
        Write each module name at the centre of its longest run on the module
        strip, when it fits there (not for ``unassigned_label``).
    labels : "auto", sequence, Series, None, or False
        Feature names, right of the heatmap and under the last track. ``"auto"``
        shows the names of up to 40 features, when the rows are at least 7 pt
        high. A sequence gives one label per feature in the similarity index
        order; a Series aligns by feature name.
    colorbar_label, colorbar_subtitle : str
        The title of the heatmap scale in the legend band, and an optional
        second heading in normal weight, for example ``"|Spearman r|"`` and
        ``"at baseline"``. Every legend block takes a bold title and an optional
        subtitle (see :class:`Strip`, :class:`ColorRows`, :class:`CorrPanel`); a
        title "Title (unit)" without a subtitle splits into the title and
        "unit". In a band row, all titles end on one line and all subtitles
        stand under it, so that every bar and swatch starts at one height.
    module_label, module_subtitle : str
        The title and the subtitle of the block of the modules.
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
    from eigenradiomics._plotting import apply_fonts

    apply_fonts()  # the font family of every figure, before any text is measured
    if show_module_edges not in (False, True, "parts", "through"):
        raise ValueError(
            "show_module_edges must be True, False, 'parts' or 'through', "
            f"got {show_module_edges!r}."
        )
    edge_style = "parts" if show_module_edges is True else show_module_edges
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
    tracks = [_as_track(item) for item in bottom] if bottom is not None else []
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
    # Each bottom track: its values in the display order (rows x features for
    # colour rows), its pale cells, and its scale.
    track_values: list[NDArray] = []
    faded: list[NDArray] = []
    scales: dict[int, tuple[tuple[float, float], list[float], list[str]]] = {}
    row_scales: dict[int, tuple[float, float, Colormap]] = {}
    for index, track in enumerate(tracks):
        flags: pd.Series | pd.DataFrame | None
        if isinstance(track, Bar):
            shown = track.data.reindex(order_names).to_numpy(dtype=float)
            flags = None if track.significant is None else track.significant.reindex(order_names)
        else:
            if not len(track.data.columns):
                raise ValueError("ColorRows data has no column; give one column per row.")
            shown = track.data.reindex(index=order_names).to_numpy(dtype=float).T
            flags = (
                None
                if track.significant is None
                else track.significant.reindex(index=order_names, columns=track.data.columns).T
            )
        if track.align is not None:
            shown = shown * _align_signs(track.align, labels_series, order_names, unassigned_label)
        track_values.append(shown)
        off = flags.eq(False).to_numpy() if flags is not None else np.zeros(shown.shape, bool)
        faded.append(np.isfinite(shown) & off)
        if isinstance(track, Bar):
            scales[index] = hl.track_scale(shown, track.symmetric, track.reference)
        else:
            row_cmap = plt.get_cmap(track.cmap).copy()
            row_cmap.set_bad(NO_VALUE_COLOR)
            row_scales[index] = (*track.limits(shown), row_cmap)
    track_titles = [
        (track.title or f"bar {index + 1}") if isinstance(track, Bar) else ""
        for index, track in enumerate(tracks)
    ]
    track_rows = [
        [str(name) for name in track.data.columns] if isinstance(track, ColorRows) else []
        for track in tracks
    ]
    track_joins = [isinstance(track, ColorRows) and track.join for track in tracks]
    block_of = hl.row_blocks(track_rows, track_joins)  # consecutive colour rows join
    strip_titles = [strip.title or f"strip {index + 1}" for index, strip in enumerate(strips)]
    low_tick = 0.0  # where the lowest tick of the last track stands, as a share of its height
    if len(tracks) - 1 in scales:
        (bottom_limit, top_limit), last_ticks, _ = scales[len(tracks) - 1]
        span = top_limit - bottom_limit
        low_tick = (min(last_ticks) - bottom_limit) / span if span and len(last_ticks) else 1.0

    blocks: list[hl.Block] = []
    if show_legend:
        band = width - 2 * hl.MARGIN
        no_value = bool(np.isnan(values).any())
        heading, subheading = hl.split_title(colorbar_label, colorbar_subtitle)
        blocks.append(
            hl.colorbar_block(
                heading, cmap_obj, vmin, vmax, subtitle=subheading, no_value=no_value
            )
        )
        if lower is not None:
            halves = [(upper_label or "Upper", _UPPER), (lower_label or "Lower", _LOWER)]
            blocks.append(hl.swatch_block("Heatmap halves", halves, band))
        if module_map is not None:
            entries = [
                (str(m), module_map[m]) for m in _legend_order(list(module_map), unassigned_label)
            ]
            keep = unassigned_label in module_map
            heading, subheading = hl.split_title(module_label, module_subtitle)
            blocks.append(
                hl.swatch_block(heading, entries, band, keep_last=keep, subtitle=subheading)
            )
        for strip, title_text, color_map in zip(strips, strip_titles, strip_maps, strict=True):
            entries = [
                (str(c), color_map[c]) for c in _strip_legend_order(color_map, strip.colors)
            ]
            heading, subheading = hl.split_title(title_text, strip.subtitle)
            blocks.append(hl.swatch_block(heading, entries, band, subtitle=subheading))
        # The titles of the colour rows; a run of consecutive tracks with one title
        # shares it, and each subtitle then names the rows of its track.
        row_heads: dict[int, tuple[str, str | None]] = {}
        for index in row_scales:
            color_rows = cast(ColorRows, tracks[index])
            aligned = color_rows.align is not None and color_rows.label == "Value"
            label = "Aligned value" if aligned else color_rows.label
            row_heads[index] = hl.split_title(label, color_rows.subtitle)
        # One block of the pale marks: its title says what pale means, and it
        # has one line for each faded part, with its swatch.
        pale_parts: dict[tuple[str, str, str], Any] = {}
        for index, (track, pale_cells) in enumerate(zip(tracks, faded, strict=True)):
            if not pale_cells.any():
                continue
            if isinstance(track, Bar):
                name = track.fade_name or " ".join(track_titles[index].split())
                colour = _PALE_NEUTRAL if track.color == "by_module" else track.color
                swatch: Any = hl.PaleBars(colour, BAR_FADE)
            else:
                name = track.fade_name or row_heads[index][0]
                swatch = hl.PaleCells(row_scales[index][2], ROW_FADE)
            pale_parts.setdefault((type(swatch).__name__, name, track.fade_label), swatch)
        if pale_parts:  # "Not significant (FDR ≥ 0.05)": the title and the subtitle
            meanings = {key: hl.split_title(key[2]) for key in pale_parts}
            pale_heads = {head for head, _ in meanings.values()}
            pale_details = {detail for _, detail in meanings.values()}
            if len(pale_heads) == 1:  # one meaning: the lines name its other details
                pale_title = pale_heads.pop()
                pale_subtitle = pale_details.pop() if len(pale_details) == 1 else None
                detail = {key: meaning[1] for key, meaning in meanings.items()}
            else:  # pale means other things in other tracks: each line says its rule
                pale_title, pale_subtitle = "Pale marks", None
                detail = {key: key[2] for key in pale_parts}
            entries = [
                (
                    f"{key[1]}: {detail[key]}" if detail[key] and not pale_subtitle else key[1],
                    swatch,
                )
                for key, swatch in pale_parts.items()
            ]
            blocks.append(hl.swatch_block(pale_title, entries, band, subtitle=pale_subtitle))
        for index, (low, high, row_cmap) in row_scales.items():
            color_rows = cast(ColorRows, tracks[index])
            heading, unit = row_heads[index]
            shared = any(row_heads.get(i, ("",))[0] == heading for i in (index - 1, index + 1))
            listed = track_rows[index] if shared and color_rows.list_rows else []
            # The unit and the rows of the track; a row name never breaks.
            subparts = [f"{unit}:" if listed else unit] if unit else []
            subparts += [f"{row}," for row in listed[:-1]] + listed[-1:]
            shown = track_values[index]
            finite = shown[np.isfinite(shown)]
            blocks.append(
                hl.colorbar_block(
                    "" if shared else heading,
                    row_cmap,
                    low,
                    high,
                    subtitle=tuple(subparts) or None,
                    no_value=bool(np.isnan(shown).any()),
                    open_ends=(bool((finite < low).any()), bool((finite > high).any())),
                    group="rows",
                    share=heading if shared else None,
                )
            )
        if corr_panel is not None and panel_values is not None:
            blank = bool(
                np.isnan(
                    panel_values[:, [i for i, c in enumerate(columns) if c is not None]]
                ).any()
            )
            aligned = corr_panel.align is not None and corr_panel.label == "Correlation"
            heading, subheading = hl.split_title(
                "Aligned correlation" if aligned else corr_panel.label, corr_panel.subtitle
            )
            blocks.append(
                hl.colorbar_block(
                    heading,
                    panel_cmap,
                    corr_panel.vmin,
                    corr_panel.vmax,
                    subtitle=subheading,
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
            track_tick_w=max([0.0, *(hl.text_width(scale[2]) for scale in scales.values())]),
            panel_cols=len(columns),
            panel_cell=cell,
            panel_name_w=hl.text_width(panel_names),
            group_titles=group_titles,
            name_w=hl.text_width(names) if (with_names and names) else 0.0,
            blocks=blocks,
            low_tick=low_tick,
            track_rows=track_rows,
            track_joins=track_joins,
        )

    grid = hl.fit_layout(measured(names is not None), page)
    if names is not None and auto_names and grid.side / n < hl.NAME_ROW:
        names = None  # the rows are lower than the text
        grid = hl.fit_layout(measured(False), page)
    W, H, boxes = grid.width, grid.height, grid.boxes
    row_mm = grid.side / n

    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def axes(key: str, box: tuple[float, float, float, float] | None = None) -> Axes:
        x, y, w, h = box or boxes[key]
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
        if not tracks:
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

    # 8. The bottom tracks: tick text left of a bar track; the titles and the
    # row names end on the title line. A pale bar or cell: FDR >= alpha.
    bar_axes: list[Axes] = []
    row_axes: list[Axes] = []

    def row_cells(i: int) -> NDArray:  # the cells of track i on its own scale
        low, high, row_cmap = row_scales[i]
        cells: NDArray = row_cmap(Normalize(low, high)(np.ma.masked_invalid(track_values[i])))
        cells[faded[i]] = pale(cells[faded[i]], ROW_FADE)
        return cells

    for index, (track, shown) in enumerate(zip(tracks, track_values, strict=True)):
        if block_of.get(index, index) != index:
            continue  # drawn in the block of the colour rows above it
        x, y, w, h = boxes[f"track{index}"]
        members = [i for i, start in block_of.items() if start == index] or [index]
        if isinstance(track, ColorRows):  # one block: one frame, one row pitch
            h = sum(boxes[f"track{i}"][3] for i in members)
            ax = axes("", (x, y, w, h))
            cells = np.concatenate([row_cells(i) for i in members])
            ax.imshow(cells, aspect="auto", interpolation="nearest")
            for k in range(1, len(cells)):  # thin white lines between all the rows
                ax.axhline(k - 0.5, color="white", linewidth=0.6, zorder=2)
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
            row_names = [name for i in members for name in track_rows[i]]
            for k, name in enumerate(row_names):
                row_y = y + (k + 0.5) * h / len(row_names)
                text(grid.title_right, row_y, name, ha="right", va="center")
            row_axes.append(ax)
        else:
            ax = axes(f"track{index}")
            limits, ticks, tick_text = scales[index]
            by_module = track.color == "by_module"
            if by_module and module_map is not None and ordered_labels is not None:
                bar_color: Any = [module_map.get(label, "lightgrey") for label in ordered_labels]
            else:
                bar_color = [_DEFAULT_BAR_COLOR if by_module else track.color] * n
            bar_rgba = to_rgba_array(bar_color)
            bar_rgba[faded[index]] = pale(bar_rgba[faded[index]], BAR_FADE)
            ax.bar(np.arange(n), shown, width=1.0, color=bar_rgba, linewidth=0)
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_ylim(*limits)
            references = [] if track.reference is None else [track.reference]
            if track.symmetric:
                ax.axhline(0.0, lw=0.5, color="0.3")
                references += [-reference for reference in references]
            for reference in references:
                ax.axhline(reference, ls="--", lw=0.6, color="0.4")
            ax.set_yticks(ticks, tick_text, fontsize=hl.FONT)
            ax.tick_params(axis="y", length=2, width=0.5, pad=1)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(0.5)
            text(grid.title_right, y + h / 2, track_titles[index], ha="right", va="center")
            bar_axes.append(ax)
        ax.set_xticks([])
        if members[-1] == len(tracks) - 1 and names is not None:
            ax.set_xticks(range(n), names, rotation=90, fontsize=hl.FONT)
            ax.tick_params(axis="x", length=0, pad=1)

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
        strong = partial(_draw_edges, color=_EDGE, width=_EDGE_WIDTH)
        if edge_style == "through":  # one line for each edge, from the top strip down
            strong([ax_heat], edge_lines, rows=True, cols=False, halo=True)
            parts = [boxes[key] for key in boxes if key.startswith(("top", "heat", "track"))]
            y_top = min(box[1] for box in parts)
            y_bottom = max(box[1] + box[3] for box in parts)
            x_heat = boxes["heat"][0]
            for edge in edge_lines:
                x_line = (x_heat + (edge + 0.5) * row_mm) / W
                fig.add_artist(
                    Line2D(
                        [x_line, x_line],
                        [1 - y_top / H, 1 - y_bottom / H],
                        transform=fig.transFigure,
                        color=_EDGE,
                        linewidth=_EDGE_WIDTH,
                        path_effects=_halo(),
                        zorder=5,
                    )
                )
        else:
            _draw_edges([ax_heat], edge_lines, rows=True, cols=True, color=line_on(cmap_obj, 0.3))
            strong(top_axes + bar_axes + row_axes, edge_lines, rows=False, cols=True, halo=True)
        if ax_strip is not None:
            _draw_edges([ax_strip], edge_lines, rows=True, cols=False)
        if ax_corr is not None and panel_cmap is not None:
            _draw_edges(
                [ax_corr], edge_lines, rows=True, cols=False, color=line_on(panel_cmap, 0.5)
            )

    # 11. The legend band, with the blocks at the size that the layout chose.
    for index, block in enumerate(grid.blocks):
        box, title_x = boxes[f"legend{index}"], None
        if block.shared > 1:  # one title centred over the bars of its run in this row
            run = [
                j for j in range(index, index + block.shared) if boxes[f"legend{j}"][1] == box[1]
            ]
            last = grid.blocks[run[-1]]
            right = boxes[f"legend{run[-1]}"][0] + last.bar_x + last.length
            title_x = (box[0] + block.bar_x + right) / 2
        head, sub = grid.heads[index]
        _draw_block(fig, block, box, W, H, cmap_obj, head, sub, title_x)

    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


_UPPER = "__upper__"  # the swatch of the part above the diagonal
_LOWER = "__lower__"


def _colorbar_heading(cbar: Any, title: str, subtitles: Sequence[str], fontsize: float) -> None:
    """Label a colour bar along its long side: a bold title, then subtitles in normal weight.

    The rule of every legend title of the package: the title says what the colour
    shows, the subtitle the unit, the time point or a rule of the figure.
    """
    cbar.set_label(title, fontsize=fontsize, fontweight="bold")
    if not subtitles:
        return
    vertical = cbar.orientation == "vertical"
    cbar.ax.annotate(
        "\n".join(subtitles),
        xy=(1.0, 0.5) if vertical else (0.5, 0.0),
        xycoords=cbar.ax.yaxis.label if vertical else cbar.ax.xaxis.label,
        xytext=(1.0, 0.0) if vertical else (0.0, -1.0),
        textcoords="offset points",
        rotation=90 if vertical else 0,
        ha="left" if vertical else "center",
        va="center" if vertical else "top",
        fontsize=fontsize,
    )


def _draw_block(
    fig: plt.Figure,
    block: hl.Block,
    box: tuple[float, float, float, float],
    W: float,
    H: float,
    heat_cmap: Colormap,
    head: int = 1,
    sub: int = 0,
    title_x: float | None = None,
) -> None:
    """Draw one legend block: a bold title, a subtitle, then a colour bar or swatches.

    The titles of one legend row end on one line, *head* lines under the top of
    the row; the subtitles stand on the *sub* lines under it, so that the bars
    and the swatches of the row start at one height. *title_x* places a title
    shared by a run of colour bars.
    """
    from matplotlib.patches import Polygon, Rectangle

    x, y, _, _ = box
    step = hl.line_height()
    head, sub = max(head, block.title_lines), max(sub, block.subtitle_lines)
    centred = block.kind == "colorbar"  # the headings of a colour bar stand over its bar
    centre = x + block.bar_x + block.length / 2 if centred else x
    headings = [(line, head - block.title_lines + k, "bold") for k, line in enumerate(block.lines)]
    headings += [(line, head + k, "normal") for k, line in enumerate(block.sublines)]
    for line, slot, weight in headings:  # each line on the grid of the row: one baseline
        text_x = title_x if title_x is not None and weight == "bold" else centre
        fig.text(
            text_x / W,
            1 - (y + slot * step + hl.ascent(bold=True)) / H,
            line,
            ha="center" if centred else "left",
            va="baseline",
            fontsize=hl.FONT,
            weight=weight,
        )
    body = y + (head + sub) * step + 0.6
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
                block.length / W,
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
        sx, sy = bar_x, body + hl.CBAR_THICKNESS + 0.6 + hl.line_height() + 0.4
        if block.no_value:
            square(sx, sy, NO_VALUE_COLOR)
            label(sx + q + 1.0, sy + q / 2, "No value")
        return
    for k, (name, color) in enumerate(block.items):
        column, row = divmod(k, block.rows)
        sx, sy = x + block.col_x[column], body + row * hl.ROW_PITCH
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
        elif isinstance(color, hl.PaleBars):  # a full bar and a pale bar of one colour
            full = to_rgba(color.color)
            for dx, height, face in ((0.0, 1.0, full), (0.55, 0.65, pale(full, color.white))):
                fig.patches.append(
                    Rectangle(
                        ((sx + dx * q) / W, 1 - (sy + q) / H),
                        0.45 * q / W,
                        height * q / H,
                        transform=fig.transFigure,
                        facecolor=face,
                        edgecolor="0.3",
                        linewidth=0.3,
                    )
                )
            label(sx + q + 1.0, sy + q / 2, name)
        elif isinstance(color, hl.PaleCells):  # the pale scale of a track of colour rows
            sax = fig.add_axes((sx / W, 1 - (sy + q) / H, q / W, q / H))
            scale = pale(color.cmap(np.linspace(0.0, 1.0, 64))[None, :, :], color.white)
            sax.imshow(scale, aspect="auto", interpolation="nearest")
            sax.set_xticks([])
            sax.set_yticks([])
            sax.grid(False)
            for spine in sax.spines.values():
                spine.set_linewidth(0.3)
                spine.set_edgecolor("0.3")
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

    Family groups or IBSI families as categories take the colours of their
    family group, and the legend shows the groups. Each segment has an outline
    in a deeper shade of its colour and a white gap to the next one, and a
    segment of an IBSI family that is wide enough shows the code of the family
    (GLCM, GLRLM, IH, IVH, ...).
    The legend of the groups has the title "Family group".

    Parameters
    ----------
    cluster_labels : pandas.Series
        The module of each feature, indexed by feature name (for example
        ``reducer.get_reduction_artifacts().cluster_labels``).
    categories : pandas.Series
        The category of each feature, indexed by feature name (for example the
        catalog ``family``). A feature without a category counts as "unknown".
    colors : mapping, optional
        ``{category: colour}``; it wins over the family-group colours, and the
        legend then shows the categories. Categories that are no family names
        get the Okabe-Ito colours, which stay apart with the common colour-vision
        deficiencies; more than 8 categories fall back to ``tab20``, with a
        warning.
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
    from eigenradiomics._plotting import apply_fonts

    apply_fonts()  # the font family of every figure, math text included
    from matplotlib.ticker import PercentFormatter

    from eigenradiomics.feature_models import _LEGEND_PAD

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
    gap = 0.006 * float(values.sum(axis=1).max())  # the white gap between two segments
    for category in order:
        width = values[category].to_numpy(dtype=float)
        shown = width > gap
        colour = palette[category]
        ax.barh(
            y[shown],
            width[shown] - gap,
            left=left[shown] + gap / 2,
            color=colour,
            edgecolor=outline_color(colour),
            linewidth=0.5,
        )
        left += width
    count_labels = [
        ax.text(end, row, f" {int(total)}", va="center", ha="left", fontsize=7)
        for row, (end, total) in enumerate(zip(left, counts.sum(axis=1), strict=True))
    ]
    ax.set_yticks(y)
    ax.set_yticklabels([str(module) for module in modules])
    ax.set_ylim(len(modules) - 0.5, -0.5)
    ax.set_xlim(0.0, 1.12 if shares else 1.12 * float(left.max()))
    if shares:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.spines["bottom"].set_bounds(0.0, 1.0)
    ax.set_xlabel("Share of features" if shares else "Features", fontsize=8)
    ax.tick_params(labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    entries = {str(c): palette[c] for c in order}  # the categories, or their family groups
    if family is not None:
        entries = {}
        for category in order:
            entries.setdefault(family_group_name(category) or str(category), palette[category])
    ax.grid(False)  # a global style may switch grids on
    # The legend a fixed gap (_LEGEND_PAD) right of the axes, at any axes width.
    handles = [
        Patch(facecolor=colour, edgecolor=outline_color(colour), linewidth=0.5, label=name)
        for name, colour in entries.items()
    ]

    title_of_legend = (  # the colours show the family group; a code names the family
        "Family group"
        if family is not None
        else (str(categories.name) if categories.name is not None else None)
    )

    def make_legend(columns: int = 1) -> Any:
        return ax.legend(
            handles=handles,
            title=title_of_legend,
            loc="upper left",
            bbox_to_anchor=(1.0, 1.0),
            bbox_transform=ax.transAxes + ScaledTranslation(_LEGEND_PAD, 0.0, fig.dpi_scale_trans),
            borderaxespad=0.0,
            ncol=columns,
            frameon=False,
            fontsize=7,
            title_fontsize=7,
            handlelength=1.0,
        )

    legend = make_legend()
    if title is not None:
        ax.set_title(title, fontsize=8)
    if own_figure:
        fig.tight_layout()
        # A legend taller than the bars makes a new figure taller (with figsize,
        # the legend takes more columns), so that it never squeezes the bars.
        fig.canvas.draw()
        legend_h = legend.get_window_extent().height
        bars_h = ax.get_window_extent().height
        if legend_h > bars_h:
            if figsize is None:
                width, height = fig.get_size_inches()
                fig.set_size_inches(width, height + (legend_h - bars_h) / fig.dpi + 0.05)
            else:
                legend.remove()
                make_legend(int(np.ceil(legend_h / bars_h)))
            fig.tight_layout()
    # The x-axis ends where the longest bar and its count end, so that the legend
    # stands its gap from the counts (no white band inside the axes).
    fig.canvas.draw()
    axes_px = ax.get_window_extent().width
    ends = [
        end * axes_px / max(axes_px - label.get_window_extent().width, 1.0)
        for end, label in zip(left, count_labels, strict=True)
    ]
    ax.set_xlim(0.0, max(ends) if ends else 1.0)
    # The code of an IBSI family in each segment: flat at 6 or 5 pt when the
    # segment is wide enough, else upright when the bar is high enough.
    span = float(np.diff(ax.get_xlim())[0])
    axes_mm = ax.get_position().width * fig.get_figwidth() * 25.4
    bar_mm = 0.8 * ax.get_position().height * fig.get_figheight() * 25.4 / max(len(modules), 1)
    for row, module in enumerate(modules):
        start = 0.0
        for category in order:
            width = float(values.at[module, category])
            code = family_code(category)
            room = (width - gap) / span * axes_mm
            ink = "white" if luminance(palette[category]) < 0.18 else "black"
            place = next(
                (
                    (size, angle)
                    for angle in (0, 90)
                    for size in (7.0,)  # never under 7 pt; a narrow segment shows no code
                    if code
                    and (
                        room >= hl.text_width([code], size) + 1.0
                        if angle == 0
                        else room >= size * 1.2 * 25.4 / 72 + 0.5
                        and bar_mm >= hl.text_width([code], size) + 0.6
                    )
                ),
                None,
            )
            if place is not None and code:
                ax.text(
                    start + width / 2,
                    row,
                    code,
                    ha="center",
                    va="center",
                    fontsize=place[0],
                    rotation=place[1],
                    color=ink,
                )
            start += width
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def plot_module_trait_heatmap(
    associations: Mapping[str, pd.DataFrame],
    *,
    alpha: float = 0.05,
    value_format: str = "{:.2f}",
    cmap: str | Colormap | None = None,
    vmin: float = -1.0,
    vmax: float = 1.0,
    module_colors: Mapping[Any, Any] | str | None = None,
    unassigned_label: Any = "grey",
    colorbar_label: str = "Correlation",
    colorbar_subtitle: str | None = None,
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
    r of a module score with a variable and shows r as text. A box marks each
    cell with an FDR below *alpha*, and its text is bold; the box and the text
    are white on a dark cell and black on a light cell, so they show on every
    cell. The cells are square, and a new figure takes its size from the
    number of modules and variables, up to a full page (180 x 170 mm); above,
    the cells shrink, and the values get a font that fits their cell (from 4.5
    pt; smaller cells show the colour and the box only). For the module-module
    correlations and
    several blocks of variables in one figure, use
    :func:`~eigenradiomics.plot_score_correlations`.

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
        The diverging colour scale of r; the default is :data:`DIVERGING_CMAP`
        (azure to hot pink), as the correlation panels use.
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
    colorbar_label, colorbar_subtitle : str
        The bold title of the colour bar (default "Correlation") and an optional
        subtitle in normal weight; the box rule ("box: FDR < alpha") follows as
        a further subtitle line. A label "Title (unit)" without a subtitle
        splits into the title and "unit".
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Draw into this axes; otherwise into a new figure.
    figsize : tuple, optional
        Size of a new figure; by default 0.42 inch for each cell (less above a
        full page), and room for the names and the colourbar.
    path, dpi, save_pdf, save_tiff :
        Save the figure, as in :func:`plot_clustered_heatmap`.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    from eigenradiomics._plotting import apply_fonts

    apply_fonts()  # the font family of every figure, math text included
    from matplotlib.patches import Rectangle

    from eigenradiomics.feature_models import _LEGEND_PAD

    if "r" not in associations or "p_fdr" not in associations:
        raise ValueError(
            "associations needs 'r' and 'p_fdr', as compute_module_trait_associations gives."
        )
    r = associations["r"]
    fdr = associations["p_fdr"].reindex(index=r.index, columns=r.columns).to_numpy(dtype=float)
    values = r.to_numpy(dtype=float)
    n_rows, n_cols = values.shape
    if ax is None:
        # 0.42 inch for each cell, up to a full page (180 x 170 mm); above, the cells
        # shrink, down to 0.12 inch, and then the figure grows.
        cell = min(0.42, (180 / 25.4 - 2.2) / n_cols, (170 / 25.4 - 1.6) / n_rows)
        cell = max(cell, 0.12)
        size = figsize or (2.2 + cell * n_cols, 1.6 + cell * n_rows)
        fig, ax = plt.subplots(figsize=size)
        own_figure = True
    else:
        fig = cast(plt.Figure, ax.get_figure())
        own_figure = False
    image = ax.imshow(
        values,
        cmap=DIVERGING_CMAP if cmap is None else cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        interpolation="nearest",
    )
    significant = fdr < alpha
    # The values take a font that fits their cell, down to 4.5 pt; smaller cells
    # keep the colour and the box only.
    fig.canvas.draw()
    cell_mm = ax.get_window_extent().width / max(n_cols, 1) * 25.4 / fig.dpi
    widest = max(
        (
            hl.text_width([minus(value_format.format(v))], 7)
            for v in values.ravel()
            if np.isfinite(v)
        ),
        default=1.0,
    )
    value_size = min(7.0, 7.0 * (cell_mm - 0.8) / max(widest, 1e-9))
    for row in range(n_rows):
        for column in range(n_cols):
            value = values[row, column]
            if not np.isfinite(value):
                continue
            red, green, blue, _ = image.cmap(image.norm(value))
            ink = "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5 else "black"
            label = value_format.format(value)
            if label.startswith("-") and float(label) == 0:
                label = label[1:]  # no "-0.00"
            label = minus(label)
            ax.text(
                column,
                row,
                label if value_size >= 4.5 else "",
                ha="center",
                va="center",
                fontsize=max(value_size, 4.5),
                color=ink,
                fontweight="bold" if significant[row, column] else "normal",
            )
            if significant[row, column]:  # inside the cell, so that the neighbours keep it
                ax.add_patch(
                    Rectangle(
                        (column - 0.45, row - 0.45),
                        0.9,
                        0.9,
                        fill=False,
                        edgecolor=ink,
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
    ax.grid(False)  # a global style may switch grids on
    if title is not None:
        ax.set_title(title, fontsize=8)
    bar_w = 0.12  # inches (3 mm)

    def colour_bar(rect: tuple[float, float, float, float]) -> Any:
        bar = fig.colorbar(image, cax=fig.add_axes(rect))
        heading, subtitle = hl.split_title(colorbar_label, colorbar_subtitle)
        rules = [*([subtitle] if subtitle else []), f"box: FDR < {alpha:g}"]
        _colorbar_heading(bar, heading, rules, 7)
        bar.ax.tick_params(labelsize=7)
        return bar

    if own_figure and figsize is None and hl.split_title(colorbar_label, colorbar_subtitle)[1]:
        fig.set_figwidth(fig.get_figwidth() + 1.2 * 7 / 72)  # a subtitle: one line more by the bar
    if own_figure:  # room at the right for the colour bar, its ticks and its label
        trial = colour_bar((0.4, 0.4, bar_w / fig.get_figwidth(), 0.2))
        fig.canvas.draw()
        room = trial.ax.get_tightbbox().width / fig.dpi + _LEGEND_PAD
        trial.remove()
        fig.tight_layout(rect=(0.0, 0.0, 1 - room / fig.get_figwidth(), 1.0))
    # The colour bar a fixed gap (_LEGEND_PAD) right of the cells, as high as the
    # cells: the square cells leave their axes box smaller than its place.
    fig.canvas.draw()
    box = ax.get_position()
    width = fig.get_figwidth()
    colour_bar((box.x1 + _LEGEND_PAD / width, box.y0, bar_w / width, box.height))
    _save_figure(fig, path, dpi, save_pdf, save_tiff)
    return fig


def _place_names(fig: Any, ax: Any, names: Sequence[Any]) -> None:
    """Put each annotation at the first free place around its point, inside the panel.

    The places are the eight directions at 6, 12, 20 and 30 points; a name
    keeps clear of the names before it and of the texts and legend of the
    panel. A name with no free place keeps its first place.
    """
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    taken = [text.get_window_extent(renderer) for text in ax.texts if text not in names]
    if ax.get_legend() is not None:
        taken.append(ax.get_legend().get_window_extent(renderer))
    directions = [(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    for name in names:
        first = None
        for distance in (6, 12, 20, 30):
            for dx, dy in directions:
                name.xyann = (dx * distance, dy * distance)
                name.set_horizontalalignment({1: "left", -1: "right", 0: "center"}[dx])
                name.set_verticalalignment({1: "bottom", -1: "top", 0: "center"}[dy])
                box = Text.get_window_extent(name, renderer).expanded(1.15, 1.3)
                first = first or (name.xyann, name.get_ha(), name.get_va())
                inside = frame.x0 <= box.x0 and box.x1 <= frame.x1
                inside = inside and frame.y0 <= box.y0 and box.y1 <= frame.y1
                if inside and not any(box.overlaps(other) for other in taken):
                    break
            else:
                continue
            break
        else:
            if first is not None:
                name.xyann = first[0]
                name.set_horizontalalignment(first[1])
                name.set_verticalalignment(first[2])
        taken.append(Text.get_window_extent(name, renderer).expanded(1.15, 1.3))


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

    For the hub plots of all modules in one figure, in the design of the other
    figures, use :func:`plot_module_hubs`.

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
    from eigenradiomics.feature_models import _wrap_wide_text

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

    names = []
    for feat in top_hubs:
        short_name = feat.split("__")[-1] if "__" in feat else feat
        names.append(
            ax.annotate(
                short_name,
                xy=(k_me_series.loc[feat], sig_series.loc[feat]),
                xytext=(6, 6),
                textcoords="offset points",  # the same offset at any data scale
                fontsize=7,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, ec="0.7"),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=0.6),
            )
        )

    # Calculate correlation metric for the module
    if len(k_me_series[in_target]) > 1:
        r, p = stats.spearmanr(k_me_series[in_target], sig_series[in_target])
        ax.text(
            0.05,
            0.95,
            minus(f"Module Hub-Significance:\nSpearman $\\rho$ = {r:.2f} (p = {p:.1e})"),
            transform=ax.transAxes,
            fontsize=7,
            verticalalignment="top",
            bbox=dict(boxstyle="square", fc="white", alpha=0.9, ec="0.8"),
        )

    ax.set_xlabel(f"Module Membership ($k_{{ME}}$) for {target_cluster}", fontsize=8)
    ax.set_ylabel("Feature-Trait Significance", fontsize=8)

    if title:
        ax.set_title(title, fontsize=8, pad=10)
    else:
        # Avoid long line E501
        ax.set_title(
            f"Hub Features & Significance in Module {target_cluster}",
            fontsize=8,
            pad=10,
        )

    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="0.8")
    ax.grid(True, linestyle=":", alpha=0.5)
    _wrap_wide_text(fig)  # a long title or axis title
    _place_names(fig, ax, names)

    _save_figure(fig, path, dpi, save_pdf, save_tiff)

    return fig


def _notice_figure(
    message: str,
    page: Any,
    figsize: tuple[float, float] | None,
    fontsize: float,
    path: str | Path | None,
    dpi: int,
    save_pdf: bool,
    save_tiff: bool,
) -> plt.Figure:
    """A low figure of the page width with one message, for an input with nothing to draw."""
    width = figsize[0] * 25.4 if figsize is not None else hl.page_size(page)[0]
    fig = plt.figure(figsize=(width / 25.4, 20 / 25.4))
    fig.text(0.5, 0.5, message, ha="center", va="center", fontsize=fontsize)
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return fig


def _glue_symbols(words: list[str]) -> list[str]:
    """Join a word without a letter or digit (+, -, x, /, &, =) to the word after it.

    So no line of a wrapped text ends with such a sign: "+ clinical" stays together.
    """
    out: list[str] = []
    pending = ""
    for word in words:
        word = f"{pending} {word}" if pending else word
        pending = ""
        if not any(char.isalnum() for char in word.split(" ")[-1]):
            pending = word
            continue
        out.append(word)
    return [*out, pending] if pending else out


def _wrap_mm(text: str, width: float, points: float, bold: bool = False) -> list[str]:
    """Wrap *text* into lines of at most *width* mm at *points*; a word that is too long is cut.

    A sign without a letter or digit (for example "+") stays with the next word.
    """
    lines: list[str] = []
    current = ""
    for word in _glue_symbols(str(text).split()):
        trial = f"{current} {word}" if current else word
        if hl.text_width([trial], points, bold) <= width:
            current = trial
            continue
        if current:
            lines.append(current)
        current = word
        while len(current) > 1 and hl.text_width([current], points, bold) > width:
            cut = len(current) - 1
            while cut > 1 and hl.text_width([current[:cut]], points, bold) > width:
                cut -= 1
            lines.append(current[:cut])
            current = current[cut:]
    if current:
        lines.append(current)
    return lines or [""]


def _balanced_lines(line: str, n: int, high: float, points: float, bold: bool) -> list[str]:
    """Wrap one line into at most *n* lines with the shortest longest line (at most *high* mm)."""
    if len(_wrap_mm(line, high, points, bold)) > n:
        return _wrap_mm(line, high, points, bold)
    words = _glue_symbols(line.split())
    low = max((hl.text_width([word], points, bold) for word in words), default=0.0)
    if low >= high or len(_wrap_mm(line, low, points, bold)) <= n:  # no word is ever cut
        return _wrap_mm(line, max(low, min(high, low)), points, bold)
    for _ in range(18):
        middle = (low + high) / 2
        if len(_wrap_mm(line, middle, points, bold)) <= n:
            high = middle
        else:
            low = middle
    return _wrap_mm(line, high, points, bold)


def _wrap_balanced(text: str, width: float, points: float, bold: bool = False) -> list[str]:
    """Wrap *text* to *width* mm into lines of about equal width; explicit breaks stay.

    A line that fits stays whole. A wider line takes the fewest lines that fit,
    each as short as that number allows, so that no short last word stands alone.
    """
    out: list[str] = []
    for line in str(text).split("\n"):
        if hl.text_width([line], points, bold) <= width:
            out.append(line)
            continue
        n = len(_wrap_mm(line, width, points, bold))
        out += _balanced_lines(line, n, width, points, bold)
    return out or [""]


def _wrap_to_lines(text: str, n: int, points: float, bold: bool = False) -> list[str]:
    """Wrap a text without explicit breaks into *n* balanced lines, or fewer for fewer words."""
    if "\n" in text or n <= 1:
        return str(text).split("\n")
    return _balanced_lines(text, n, hl.text_width([text], points, bold), points, bold)


def _kme_columns(kme: pd.DataFrame, modules: Sequence[Any]) -> dict[Any, Any]:
    """Return the kME column of each module.

    A column matches by the module name, by the name with ``_0`` (the first
    component), or by the name after a prefix that all columns share.
    """
    by_key: dict[str, Any] = {}
    for column, key in zip(kme.columns, _module_keys(list(kme.columns)), strict=True):
        by_key.setdefault(str(key), column)
    found = {}
    for module in modules:
        names = [name for name in (module, str(module), f"{module}_0") if name in kme.columns]
        column = names[0] if names else by_key.get(str(module))
        if column is None:
            raise ValueError(
                f"kme has no column for the module {module!r}; its columns are "
                f"{', '.join(map(str, list(kme.columns)[:10]))}."
            )
        found[module] = column
    return found


def _number_points(
    ax: Axes,
    targets: Sequence[tuple[float, float]],
    others: NDArray,
    avoid: list[Any],
    diameter: float,
    fontsize: float,
) -> int:
    """Number the *targets* (data coordinates) 1, 2, ... in circles next to their points.

    Each number stays inside the axes and keeps clear of the other numbers and
    of the *avoid* boxes (display coordinates). Of the free places on rings
    around a point, the nearest one that covers no point of *others* (display
    coordinates) wins; a crowded panel takes the place that covers the fewest.
    Return how many numbers found no free place.
    """
    fig = cast(plt.Figure, ax.get_figure())
    frame = ax.get_window_extent()
    half = diameter / 2 + 1.5 * fig.dpi / 72  # half a circle, and a gap of 3 pt to the next
    placed: list[tuple[float, float, float, float]] = [
        (box.x0, box.y0, box.x1, box.y1) for box in avoid
    ]
    rings = [
        (
            scale * diameter * np.cos(np.radians(angle)),
            scale * diameter * np.sin(np.radians(angle)),
        )
        for scale in (1.2, 1.8, 2.6, 3.6, 5.0)
        for angle in (150, 210, 120, 180, 240, 90, 270, 60, 300, 30, 330, 0)
    ]
    missing = 0
    Box = tuple[float, float, float, float]

    def free(px: float, py: float, offset: tuple[float, float]) -> Box | None:
        """The box of a number at *offset* from the point, when it is inside and clear."""
        box = (
            px + offset[0] - half,
            py + offset[1] - half,
            px + offset[0] + half,
            py + offset[1] + half,
        )
        inside = (
            frame.x0 <= box[0] and box[2] <= frame.x1 and frame.y0 <= box[1] and box[3] <= frame.y1
        )
        clear = all(
            box[2] <= other[0] or other[2] <= box[0] or box[3] <= other[1] or other[3] <= box[1]
            for other in placed
        )
        return box if inside and clear else None

    def covered(box: Box) -> int:
        """The points of *others* under a box."""
        x, y = others[:, 0], others[:, 1]
        return int(np.sum((x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])))

    for number, (x, y) in enumerate(targets, start=1):
        px, py = ax.transData.transform((x, y))
        options = [(o, box) for o in rings if (box := free(px, py, o)) is not None]
        if not options:
            missing += 1
            continue
        offset, box = min(options, key=lambda option: covered(option[1]))
        placed.append(box)
        ax.annotate(
            str(number),
            (x, y),
            xytext=(offset[0] * 72 / fig.dpi, offset[1] * 72 / fig.dpi),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            zorder=5,
            annotation_clip=False,
            bbox={
                "boxstyle": "circle,pad=0.15",
                "facecolor": "white",
                "edgecolor": "0.2",
                "linewidth": 0.5,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "0.2",
                "linewidth": 0.5,
                "shrinkA": 0,
                "shrinkB": 2,
            },
        )
    return missing


_HUB_SMALLEST = 30.0  # mm: the smallest panel of plot_module_hubs before the figure grows


def plot_module_hubs(
    kme: pd.DataFrame,
    cluster_labels: pd.Series | Mapping[str, Any],
    significance: Any,
    *,
    tier: str | None = None,
    color_by: str | None = "family_group",
    marker_by: str | None = "family_group",
    palette: Mapping[str, Any] | None = None,
    category_labels: Mapping[str, str] | None = None,
    labels: Mapping[str, str] | Callable[[str], str] | None = None,
    one_per: str | Mapping[str, Any] | Callable[[str], Any] | None = None,
    alpha: float = 0.05,
    hub_threshold: float = 0.8,
    top: int = 3,
    max_columns: int | None = None,
    signed: bool = False,
    unassigned_label: Any = "grey",
    module_colors: Mapping[Any, Any] | str | None = None,
    y_label: str | None = None,
    fontsize: float | None = None,
    page: Any = "full",
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> plt.Figure:
    """Plot the hub features of every module in one figure: module membership against significance.

    Each module gets one square panel, in rows of at most *max_columns*, and all
    panels share their axes: the membership of a feature in its own module
    (|kME|, or kME with ``signed=True``) and its -log10 p. A strip in the module
    colour (:func:`module_color_map`) stands above each panel, with the title
    "<module>: <n> features, <k> at FDR < alpha". The points are the members of
    the module, coloured and shaped as in
    :func:`~eigenradiomics.feature_models.plot_volcano`: filled at FDR < *alpha*,
    open grey otherwise. A light grey band marks the hub zone
    (|kME| >= *hub_threshold*), and each panel prints the Spearman rho of |kME|
    and -log10 p of its members.

    The top features of a module are its members in the hub zone at FDR <
    *alpha* with the lowest p, one for each *one_per* group. A number in a
    circle marks each of them inside the panel; the numbers keep clear of each
    other and of the rho label. The numbered names stand under the panel,
    wrapped to its width, and a row of panels gets the height of its longest
    list. One legend at the bottom shows the colours, the markers, filled and
    open, and the hub zone.

    The layout is in millimetres, and the file has the size of the figure: the
    panels fill the page width, and the height follows from the content; a short
    row of panels gives a figure as wide as its content. Above the height limit
    of the page, the panels shrink; below 30 mm, they keep that size, the figure
    grows above the limit. Before that, the font gets smaller (10, then 9 and 8
    pt) and then the rows get more panels (3, then 4 and 5); a warning says so
    only when the figure still passes the page. Of the font sizes that fit, the
    one with the largest panels wins, so that the figure uses the page width
    before its panels shrink; between panels within 2 mm, the larger font wins.
    A page with a fixed size keeps that size and centres the content. Without a
    module, the figure says so.

    Parameters
    ----------
    kme : pandas.DataFrame
        The module membership, features x modules (for example from
        :func:`~eigenradiomics.compute_module_membership`). A column matches a
        module by its name, by the name with ``_0``, or by the name after a
        prefix that all columns share.
    cluster_labels : pandas.Series or mapping
        The module of each feature.
    significance : FeatureAssociationResult or pandas.DataFrame
        The significance of each feature: a result (with *tier*), or a table
        indexed by feature with the columns ``p_value`` and ``p_fdr``. Its
        other columns serve *color_by*, *marker_by* and *one_per*.
    tier : str, optional
        The model tier of a result (default: the first).
    color_by, marker_by, palette, category_labels
        As in :func:`~eigenradiomics.feature_models.plot_volcano`.
    labels : mapping or callable, optional
        The name of each feature in the lists: ``{feature: name}`` or a
        function of the feature. By default, the catalog name with the family
        code ("Joint average (GLCM)") when the table has ``feature_name`` and
        ``family``, else the feature.
    one_per : str, mapping or callable, optional
        The group of each feature (a column of the table, ``{feature: group}``
        or a function), for example the base feature without its bin setting;
        each group gives one top feature. By default, the name in the list.
    alpha : float, default=0.05
        The FDR threshold.
    hub_threshold : float, default=0.8
        The |kME| at which the hub zone starts.
    top : int, default=3
        The most top features of a module.
    max_columns : int, optional
        The most panels in a row. By default 3, and 4 or 5 when the figure
        passes the height of the page even at 8 pt; a given number stays.
    signed : bool, default=False
        Show kME with its sign instead of |kME|; the hub zone then has two
        sides.
    unassigned_label : default="grey"
        The label of the features in no module; they get no panel.
    module_colors : mapping or "r", optional
        The colours of the strips, as in :func:`module_color_map`; pass the map
        of the heatmap so that a module keeps its colour.
    y_label : str, optional
        The label of the y-axis (default: "−log₁₀ p", as math text).
    fontsize : float, optional
        The base of the type scale in points (default 8: axis labels and panel
        titles; tick labels and the legend are 1 pt smaller).
    page : str, float or (float, float), default="full"
        A page preset ("full": 180 mm wide, at most 170 mm high), a width in mm,
        or a fixed (width, height) in mm.
    figsize : tuple, optional
        A fixed figure size in inches, instead of *page*.
    path, dpi, save_pdf, save_tiff
        Save the figure, as in :func:`plot_clustered_heatmap`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    sizes = [float(fontsize) if fontsize is not None else 8.0]
    tries = [(size, 3 if max_columns is None else max_columns) for size in sizes]
    if max_columns is None:
        tries += [(sizes[-1], columns) for columns in (4, 5)]

    base = tries[0][1]
    drawn_all: list[tuple[Any, ...]] = []  # (figure, needed, crowded, panels, side, shrunk)
    for size, columns in tries:
        if columns > base and any(d[1] is None for d in drawn_all):
            break  # more panels in a row only when no font size fits
        if drawn_all and columns > base and columns > max(drawn_all[-1][3], 1):
            break  # more panels in a row than modules change nothing
        drawn = _module_hubs(
            kme,
            cluster_labels,
            significance,
            tier=tier,
            color_by=color_by,
            marker_by=marker_by,
            palette=palette,
            category_labels=category_labels,
            labels=labels,
            one_per=one_per,
            alpha=alpha,
            hub_threshold=hub_threshold,
            top=top,
            max_columns=columns,
            signed=signed,
            unassigned_label=unassigned_label,
            module_colors=module_colors,
            y_label=y_label,
            fontsize=size,
            page=page,
            figsize=figsize,
            dpi=dpi,
        )
        drawn_all.append(drawn)
        if drawn[1] is None and not drawn[5]:
            break  # it fits with the widest panels of its row: a smaller font gains little
    fitting = [d for d in drawn_all if d[1] is None]
    if fitting:  # the largest panels; of panels within 2 mm, the largest font (the first)
        largest = max(d[4] for d in fitting)
        best = next(d for d in fitting if d[4] >= largest - 2.0)
    else:  # panels of 30 mm or more first, then the lowest figure
        best = min(drawn_all, key=lambda d: (d[4] < _HUB_SMALLEST - 0.5, d[1][0]))
    for drawn in drawn_all:
        if drawn is not best:
            plt.close(drawn[0])
    fig, needed, crowded, _, side, _ = best
    too_small = side if side < _HUB_SMALLEST - 0.5 else None
    if needed is not None:
        warnings.warn(
            f"The figure needs {needed[0]:.0f} mm, more than the {needed[1]:.0f} mm of the "
            "page; use a larger page, fewer modules or a smaller fontsize.",
            stacklevel=2,
        )
    elif too_small is not None:
        warnings.warn(
            f"The panels are {too_small:.0f} mm wide, less than 30 mm; use a wider page, a "
            "smaller max_columns or a smaller fontsize.",
            stacklevel=2,
        )
    if crowded:
        warnings.warn(
            f"Not every number fits into the panel of {', '.join(crowded)}; make the panels "
            "larger: a wider page, a smaller max_columns, a smaller fontsize or a smaller top.",
            stacklevel=2,
        )
    _save_figure(fig, path, dpi, save_pdf, save_tiff, bbox_inches=None)
    return cast(plt.Figure, fig)


def _module_hubs(
    kme: pd.DataFrame,
    cluster_labels: pd.Series | Mapping[str, Any],
    significance: Any,
    *,
    tier: str | None = None,
    color_by: str | None = "family_group",
    marker_by: str | None = "family_group",
    palette: Mapping[str, Any] | None = None,
    category_labels: Mapping[str, str] | None = None,
    labels: Mapping[str, str] | Callable[[str], str] | None = None,
    one_per: str | Mapping[str, Any] | Callable[[str], Any] | None = None,
    alpha: float = 0.05,
    hub_threshold: float = 0.8,
    top: int = 3,
    max_columns: int = 3,
    signed: bool = False,
    unassigned_label: Any = "grey",
    module_colors: Mapping[Any, Any] | str | None = None,
    y_label: str | None = None,
    fontsize: float = 8,
    page: Any = "full",
    figsize: tuple[float, float] | None = None,
    path: str | Path | None = None,
    dpi: int = 300,
    save_pdf: bool = False,
    save_tiff: bool = False,
) -> tuple[Any, tuple[float, float] | None, list[str], int, float, bool]:
    """Draw :func:`plot_module_hubs` at one font size and one number of columns.

    Returns the figure, ``(needed, limit)`` in mm when it passes the height of
    the page (else None), the modules whose numbers are crowded, the number of
    panels, the panel side in mm, and True when the page height made the panels
    smaller than the page width allows.
    """
    from eigenradiomics._plotting import apply_science_style
    from eigenradiomics.comparison import _clear_tick_labels
    from eigenradiomics.feature_models import (
        _LEGEND_PAD,
        FeatureAssociationResult,
        _clear_corner_labels,
        _draw_points,
        _hold_by_top,
        _move_legend,
        _volcano_encodings,
        _volcano_legend,
    )

    for name, value in (("top", top), ("max_columns", max_columns)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    if not 0 < hub_threshold < 1:
        raise ValueError(f"hub_threshold must be between 0 and 1, got {hub_threshold!r}.")
    if isinstance(significance, FeatureAssociationResult):
        tier = significance.tiers[0] if tier is None else tier
        if tier not in significance.tiers:
            raise ValueError(f"unknown tier {tier!r}; available: {significance.tiers}.")
        rows = significance.table
        table = rows[rows["model"].eq(tier) & rows["status"].eq("ok")].set_index("feature")
    else:
        table = pd.DataFrame(significance)
    absent = [column for column in ("p_value", "p_fdr") if column not in table.columns]
    if absent:
        raise ValueError(
            f"significance has no column {absent}; give p_value and p_fdr, or a "
            "FeatureAssociationResult."
        )
    module_of = pd.Series(cluster_labels).dropna()
    modules = [m for m in _module_order(module_of, unassigned_label) if m != unassigned_label]
    if not modules:
        notice = _notice_figure(
            "No module to show.", page, figsize, fontsize, None, dpi, save_pdf, save_tiff
        )
        return notice, None, [], 0, float("inf"), False
    column_of = _kme_columns(kme, modules)

    # The members of each module, with their own kME and their significance.
    members = module_of[module_of.isin(modules)]
    members = members[members.index.isin(kme.index) & members.index.isin(table.index)]
    points = table.loc[members.index].copy()
    points["module"] = members.to_numpy()
    own = np.array([kme.at[f, column_of[m]] for f, m in members.items()], dtype=float)
    points["_kme"] = own
    points["_x"] = own if signed else np.abs(own)
    points["_y"] = -np.log10(points["p_value"].astype(float).clip(lower=np.nextafter(0, 1)))
    points["_sig"] = points["p_fdr"].lt(alpha)
    points = points[np.isfinite(points["_kme"]) & np.isfinite(points["_y"])]

    def default_label(feature: Any) -> str:
        name = points.at[feature, "feature_name"] if "feature_name" in points.columns else None
        if not isinstance(name, str) or not name:
            return str(feature)
        code = family_code(points.at[feature, "family"]) if "family" in points.columns else None
        return f"{name} ({code})" if code else name

    if labels is None:
        names = [default_label(feature) for feature in points.index]
    elif callable(labels):
        names = [str(labels(feature)) for feature in points.index]
    else:
        names = [str(labels.get(feature, feature)) for feature in points.index]
    points["_label"] = names
    if one_per is None:
        groups = points["_label"]
    elif isinstance(one_per, str):
        if one_per not in points.columns:
            raise ValueError(f"one_per {one_per!r} is not a column of the significance table.")
        groups = points[one_per]
    elif callable(one_per):
        groups = pd.Series([one_per(feature) for feature in points.index], index=points.index)
    else:
        groups = pd.Series(one_per).reindex(points.index)
    points["_group"] = groups.astype(object).where(groups.notna(), points.index.to_series())

    lists = {}
    for module in modules:
        part = points[points["module"] == module]
        hubs = part[part["_sig"] & (part["_kme"].abs() >= hub_threshold)]
        lists[module] = (
            hubs.sort_values("p_value", kind="stable").drop_duplicates("_group").head(top)
        )
    color_map, marker_map, legend_labels = _volcano_encodings(
        points, color_by, marker_by, palette, category_labels
    )
    colours = _module_color_map(module_of, module_colors, unassigned_label)

    # The shared axes.
    x_values = points["_x"].to_numpy()
    lowest = min(float(x_values.min()) if len(x_values) else 1.0, hub_threshold - 0.1)
    x_low = max(np.floor(lowest * 10) / 10, -1.0 if signed else 0.0)
    span = 1.0 - x_low
    x_low, x_high = x_low - 0.04 * span, 1.0 + 0.04 * span  # the frame cuts no marker
    y_high = (float(points["_y"].max()) if len(points) else 1.0) * 1.12
    hub_band = "#EDEDED"

    # Draw everything once at provisional places, then measure the text.
    limit: float | None
    if figsize is not None:
        width, limit, fixed = figsize[0] * 25.4, figsize[1] * 25.4, True
    else:
        width, limit, fixed = hl.page_size(page)
    apply_science_style(base_size=fontsize)
    small = fontsize - 1
    fig: Any = plt.figure(figsize=(width / 25.4, 150 / 25.4))
    columns = min(max_columns, len(modules))
    n_rows = -(-len(modules) // columns)
    axes: list[Axes] = []
    strips: list[Axes] = []
    rho_labels: list[Any] = []
    for index, module in enumerate(modules):
        strip = fig.add_axes((0.1, 0.9, 0.2, 0.01))
        strip.set_facecolor(colours[module])
        strip.set_xticks([])
        strip.set_yticks([])
        for spine in strip.spines.values():
            spine.set_visible(False)
        strips.append(strip)
        ax = fig.add_axes((0.1 + 0.3 * (index % columns), 0.3, 0.2, 0.2))
        part = points[points["module"] == module]
        ax.set_title(f"{module}: {len(part)} features", fontsize=fontsize)
        ax.axvspan(hub_threshold, x_high, color=hub_band, linewidth=0, zorder=0)
        if signed:
            ax.axvspan(x_low, -hub_threshold, color=hub_band, linewidth=0, zorder=0)
        _draw_points(ax, part, "_x", color_by, marker_by, color_map, marker_map, fontsize)
        rho = part["_kme"].abs().corr(part["_y"], method="spearman") if len(part) > 2 else np.nan
        rho_labels.append(
            ax.text(
                0.03,
                0.97,
                minus(f"ρ = {rho:.2f}") if np.isfinite(rho) else "ρ = n/a",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=small,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
                zorder=4,
            )
        )
        ax.set_xlim(x_low, x_high)
        ax.set_ylim(-0.04 * y_high, y_high)
        ax._eigen_from_zero = True  # the corner rule: the margin under 0 does not count
        for axis in (ax.xaxis, ax.yaxis):  # the same ticks at any panel size
            axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        if index % columns == 0:
            ax.set_ylabel(y_label or r"$-\log_{10}$ p")
        else:
            ax.tick_params(labelleft=False)
        axes.append(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    mm = 25.4 / fig.dpi
    margin, pad, strip_h, row_gap, smallest = (
        2.0,
        1.2,
        2.4,
        3.0,
        _HUB_SMALLEST,
    )  # strip_h: 1.6 + gap
    line_h = 1.25 * small * 25.4 / 72
    number_w = hl.text_width([str(top)], small) + 1.5

    def room(ax: Any) -> tuple[float, float, float, float, float]:
        """The room around an axes in mm: left, below, above, and the overhang on each side."""
        box = ax.get_window_extent(renderer)
        y_axis = ax.yaxis.get_tightbbox(renderer) or box
        x_axis = ax.xaxis.get_tightbbox(renderer) or box
        title = ax.title.get_window_extent(renderer)
        return (
            (box.x0 - y_axis.x0) * mm,
            (box.y0 - x_axis.y0) * mm,
            max(title.y1 - box.y1, 0.0) * mm,
            max(box.x0 - x_axis.x0, 0.0) * mm,
            max(x_axis.x1 - box.x1, 0.0) * mm,
        )

    rooms = [room(ax) for ax in axes]
    y_room = max(r[0] for r in rooms)
    x_room = max(r[1] for r in rooms)
    gap = max(max(r[3] for r in rooms[1:]) if len(axes) > 1 else 0.0, 0.0)
    gap = max(gap + max(r[4] for r in rooms), 2.0) + 2 * pad
    right_room = max(r[4] for r in rooms)
    title_parts = []
    for module in modules:
        part = points[points["module"] == module]
        title_parts.append(
            (f"{module}: {len(part)} features", f"{int(part['_sig'].sum())} at FDR < {alpha:g}")
        )
    empty = f"No feature with |kME| ≥ {hub_threshold:g} at FDR < {alpha:g}"

    def wrapped(side: float) -> dict[Any, list[tuple[str, list[str]]]]:
        """The lines of each list, at a panel width of *side* mm."""
        out = {}
        for module, chosen in lists.items():
            if chosen.empty:
                out[module] = [("", _wrap_mm(empty, side, small))]
            else:
                out[module] = [
                    (str(k), _wrap_mm(name, side - number_w, small))
                    for k, name in enumerate(chosen["_label"], start=1)
                ]
        return out

    def list_heights(text: dict[Any, list[tuple[str, list[str]]]]) -> list[float]:
        counts = [sum(len(lines) for _, lines in text[m]) for m in modules]
        return [max(counts[r * columns : (r + 1) * columns]) * line_h for r in range(n_rows)]

    hub_patch = Patch(
        facecolor=hub_band, edgecolor="none", label=f"Hub zone (|kME| ≥ {hub_threshold:g})"
    )

    def make_legend(**place: Any) -> Any:
        return _volcano_legend(
            fig,
            points,
            color_by,
            marker_by,
            color_map,
            marker_map,
            legend_labels,
            alpha,
            fontsize,
            extra=[hub_patch],
            **place,
        )

    x_label_h = 1.3 * fontsize * 25.4 / 72
    legend_pad = _LEGEND_PAD * 25.4
    legend = make_legend(loc="upper center", anchor=(0.5, 0.5))  # placed at the end
    legend_box = legend.get_window_extent(renderer)
    legend_h, legend_w = legend_box.height * mm, legend_box.width * mm
    free = width - 2 * margin - y_room - right_room
    title_room = max(r[2] for r in rooms)

    def set_titles(side: float) -> float:
        """Fit the titles to the room up to the next panel; return the title room (mm).

        All titles take one line when each fits; else each breaks after its
        comma, and a part that is still too wide wraps.
        """
        room_mm = side + gap - pad
        one_line = all(
            hl.text_width([f"{head}, {tail}"], fontsize, bold=True) <= room_mm
            for head, tail in title_parts
        )
        for ax, (head, tail) in zip(axes, title_parts, strict=True):
            lines = (
                [f"{head}, {tail}"]
                if one_line
                else [
                    *_wrap_balanced(head, room_mm, fontsize, bold=True),
                    *_wrap_balanced(tail, room_mm, fontsize, bold=True),
                ]
            )
            ax.set_title("\n".join(lines), fontsize=fontsize)
        fig.canvas.draw()
        return max(room(ax)[2] for ax in axes)

    def height(side: float) -> tuple[float, list[float]]:
        heights = list_heights(wrapped(side))
        per_row = strip_h + title_room + side + x_room + pad
        total = margin + n_rows * per_row + sum(heights) + (n_rows - 1) * row_gap
        return total + x_label_h + legend_pad + legend_h + margin, heights

    # A panel has the size of one of max_columns, also in a short row. The titles
    # wrap to the panels, and their room sets the height; a page limit shrinks the
    # panels, and the titles wrap again.
    side = full_side = (free - (max_columns - 1) * gap) / max_columns
    for _ in range(4):
        title_room = set_titles(side)
        total, heights = height(side)
        previous = side
        while limit is not None and total > limit and side > smallest:
            side = max(side - 1.0, smallest)
            total, heights = height(side)
        if side == previous:
            break
    else:
        title_room = set_titles(side)
        total, heights = height(side)
    needed = (total, limit) if limit is not None and total > limit + 0.5 else None
    # A page without a fixed size is as wide as the content, at most the page width.
    grid_w = columns * side + (columns - 1) * gap
    content_w = y_room + grid_w + right_room
    figure_w = width if fixed else min(width, max(content_w, legend_w) + 2 * margin)
    figure_h = max(limit, total) if fixed and limit is not None else total
    fig.set_size_inches(figure_w / 25.4, figure_h / 25.4)

    def place(ax: Any, x: float, y: float, w: float, h: float) -> None:
        ax.set_position((x / figure_w, 1 - (y + h) / figure_h, w / figure_w, h / figure_h))

    start = (figure_w - content_w) / 2 + y_room
    text = wrapped(side)
    top_y = margin + (figure_h - total) / 2  # a fixed page centres the content
    for row in range(n_rows):
        for column in range(columns):
            index = row * columns + column
            if index >= len(modules):
                break
            x = start + column * (side + gap)
            place(strips[index], x, top_y, side, strip_h - 0.8)
            place(axes[index], x, top_y + strip_h + title_room, side, side)
            y = top_y + strip_h + title_room + side + x_room + pad
            for number, lines in text[modules[index]]:
                if number:
                    fig.text(
                        x / figure_w, 1 - y / figure_h, number, ha="left", va="top", fontsize=small
                    )
                indent = number_w if number else 0.0
                for k, line in enumerate(lines):
                    fig.text(
                        (x + indent) / figure_w,
                        1 - (y + k * line_h) / figure_h,
                        line,
                        ha="left",
                        va="top",
                        fontsize=small,
                    )
                y += len(lines) * line_h
        top_y += strip_h + title_room + side + x_room + pad + heights[row] + row_gap
    x_label = "Module membership kME" if signed else "Module membership |kME|"
    centre = (start + grid_w / 2) / figure_w
    x_text = fig.text(
        centre,
        1 - (top_y - row_gap + pad) / figure_h,
        x_label,
        ha="center",
        va="top",
        fontsize=fontsize,
    )
    _hold_by_top(legend)

    def legend_shift(box: Any, _: Any) -> tuple[float, float]:
        """The top of the legend a fixed gap under the x label, centred, inside the margins."""
        edge, page_w = margin / 25.4 * fig.dpi, fig.bbox.width
        if box.width > page_w - 2 * edge:
            dx = page_w / 2 - (box.x0 + box.x1) / 2
        else:
            dx = centre * page_w - (box.x0 + box.x1) / 2
            dx = min(max(dx, edge - box.x0), page_w - edge - box.x1)
        return dx, x_text.get_window_extent().y0 - _LEGEND_PAD * fig.dpi - box.y1

    _move_legend(fig, legend, legend_shift, dpi)

    # The numbers, once the panels have their places.
    fig.canvas.draw()
    probe = axes[0].text(
        0.5,
        0.5,
        "8",
        transform=axes[0].transAxes,
        fontsize=small,
        fontweight="bold",
        bbox={"boxstyle": "circle,pad=0.15"},
    )
    fig.canvas.draw()
    patch = probe.get_bbox_patch()
    diameter = patch.get_window_extent(renderer).width if patch is not None else small
    probe.remove()
    crowded = []
    for ax, module, rho_label in zip(axes, modules, rho_labels, strict=True):
        part = points[points["module"] == module]
        chosen = lists[module]
        missing = _number_points(
            ax,
            list(zip(chosen["_x"], chosen["_y"], strict=True)),
            ax.transData.transform(part[["_x", "_y"]].to_numpy(dtype=float))
            if len(part)
            else np.empty((0, 2)),
            [rho_label.get_window_extent(renderer)],
            diameter,
            small,
        )
        if missing:
            crowded.append(str(module))
    _clear_tick_labels(fig, axes)
    _clear_corner_labels(fig)
    return fig, needed, crowded, len(modules), side, side < full_side - 0.01


def _fit_category_labels(fig: Any, ax: Any) -> None:
    """Keep the category labels of an x-axis apart.

    Labels that touch wrap first, into balanced lines no wider than their
    category; labels that still touch stand upright, and labels that touch
    even then lose every second label.
    """
    from eigenradiomics.comparison import _clear_tick_labels, _labelled_ticks
    from eigenradiomics.feature_models import _text_wrapper

    def touching() -> bool:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = sorted(
            (tick.label1.get_window_extent(renderer) for tick in _labelled_ticks(ax.xaxis)),
            key=lambda box: box.x0,
        )
        return any(b.x0 < a.x1 + 1 for a, b in zip(boxes, boxes[1:], strict=False))

    if not touching():
        return
    renderer = fig.canvas.get_renderer()
    ticks = _labelled_ticks(ax.xaxis)
    if not ticks:
        return
    balanced = _text_wrapper(fig, renderer)
    pitch = ax.get_window_extent(renderer).width / max(len(ticks), 1) * 25.4 / fig.dpi - 1.0
    labels = [tick.label1 for tick in ticks]
    texts = [label.get_text() for label in labels]
    wrapped = [
        "\n".join(balanced(text, pitch, label)) for text, label in zip(texts, labels, strict=True)
    ]
    ax.set_xticks([tick.get_loc() for tick in ticks], wrapped)
    if not touching():
        return
    ax.set_xticks([tick.get_loc() for tick in ticks], texts, rotation=90)
    if touching():
        _clear_tick_labels(fig, [ax])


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
    from eigenradiomics.feature_models import _wrap_wide_text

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
        ax.set_xticklabels([str(cat) for cat in categories], fontsize=7)
        ax.set_xlabel(trait_name, fontsize=8)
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
            minus(f"Fit Summary:\nr = {r_val:.2f}\np = {p_val:.1e}"),
            transform=ax.transAxes,
            fontsize=7,
            verticalalignment="top",
            bbox=dict(boxstyle="round", fc="white", alpha=0.9, ec="0.8"),
        )
        ax.set_xlabel(trait_name, fontsize=8)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.8")

    ax.set_ylabel(f"{comp_name} Score", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    if title:
        ax.set_title(title, fontsize=8, pad=10)
    else:
        ax.set_title(f"Profile: {comp_name} across {trait_name}", fontsize=8, pad=10)

    _wrap_wide_text(fig)  # a long title or axis title
    _fit_category_labels(fig, ax)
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

    ax1.set_title("Before Harmonization", fontsize=8)
    ax1.set_xlabel(f"Value of {feat_label}", fontsize=8)
    ax1.set_ylabel("Probability Density", fontsize=8)
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2.set_title("After Harmonization", fontsize=8)
    ax2.set_xlabel(f"Value of {feat_label}", fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.5)

    legend = ax1.legend(
        loc="upper right", frameon=True, facecolor="white", edgecolor="0.8", fontsize=7
    )

    if title:
        fig.suptitle(title, fontsize=9, fontweight="bold")
    else:
        fig.suptitle(
            f"Batch Effect Harmonization Diagnostics for {feat_label}",
            fontsize=9,
            fontweight="bold",
        )
    from eigenradiomics.feature_models import (
        _block_legend,
        _hold_legend_under,
        _text_wrapper,
        _wrap_wide_text,
    )

    _wrap_wide_text(fig)  # long titles and axis titles
    fig.canvas.draw()  # long batch names wrap to half of the panel
    balanced = _text_wrapper(fig, fig.canvas.get_renderer())  # type: ignore[attr-defined]
    room = ax1.get_window_extent().width * 25.4 / fig.dpi * 0.5
    for text in legend.get_texts():
        text.set_text("\n".join(balanced(text.get_text(), room, text)))
    fig.canvas.draw()
    box, frame = legend.get_window_extent(), ax1.get_window_extent()
    if box.height > 0.8 * frame.height:  # too big for the panel: under the panels instead
        handles = list(legend.legend_handles)
        labels = [text.get_text() for text in legend.get_texts()]
        legend.remove()
        for handle, label in zip(handles, labels, strict=True):
            handle.set_label(label)
        below = _block_legend(fig, [[h] for h in handles], 8, loc="outside lower center")
        _hold_legend_under(fig, below, dpi)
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


def _fit_legend_row(
    fig: Any,
    grid: Any,
    row: Any,
    holders: Sequence[Any],
    margin: float = 0.1,
    grow: int | None = None,
) -> None:
    """Fit the last row of *grid* (a constrained layout) to the axes legends it holds.

    The row gets the height of its tallest legend and *margin* (inches), each
    legend axes (in the sub-grid *row*) the width of its legend, and the gap
    between the rows the fixed legend gap. The height that the row frees goes to
    the row *grow* (for example the one row that can stretch), else to every
    row. Legend text shrinks, down to 6 pt, when the legends are wider than the
    figure. The legends leave the layout, so that it does not shrink their axes.
    """
    from eigenradiomics.feature_models import _LEGEND_PAD

    legends = [holder.get_legend() for holder in holders]
    for legend in legends:
        if legend is not None:
            legend.set_in_layout(False)
    for _ in range(6):
        fig.canvas.draw()
        boxes = [legend.get_window_extent() if legend else None for legend in legends]
        widths = [box.width if box is not None else 1.0 for box in boxes]
        too_wide = sum(widths) > 0.96 * fig.bbox.width
        if too_wide:  # smaller legend text, down to 6 pt
            scale = 0.96 * fig.bbox.width / sum(widths)
            for legend in legends:
                for text in [*legend.get_texts(), legend.get_title()] if legend else []:
                    text.set_fontsize(max(float(text.get_fontsize()) * scale, 6.0))
            fig.canvas.draw()
            boxes = [legend.get_window_extent() if legend else None for legend in legends]
            widths = [box.width if box is not None else 1.0 for box in boxes]
        tallest = max((box.height for box in boxes if box is not None), default=0.0)
        if tallest <= 0:
            return
        row.set_width_ratios([max(width, 1.0) for width in widths])
        row_h = holders[0].get_window_extent().height
        wanted = tallest + margin * fig.dpi  # the pad of the legend and a margin
        if abs(row_h - wanted) < 1 and not too_wide:
            return
        ratios = list(grid.get_height_ratios() or [1.0] * grid.nrows)
        per_unit = row_h / ratios[-1]  # pixels for one unit of ratio
        freed = ratios[-1] - wanted / per_unit
        ratios[-1] = wanted / per_unit
        if grow is not None:
            ratios[grow] += freed
        grid.set_height_ratios(ratios)
        mean_row = per_unit * sum(ratios) / len(ratios)
        grid.update(hspace=_LEGEND_PAD * fig.dpi / max(mean_row, 1.0))


def _fit_row_names(fig: Any, axes: Sequence[Any]) -> None:
    """Give the row names of y-axes a font that fits their row pitch, down to 5 pt.

    Names that still touch at 5 pt lose every second name.
    """
    from eigenradiomics.comparison import _clear_tick_labels, _labelled_ticks

    fig.canvas.draw()
    for ax in axes:
        ticks = _labelled_ticks(ax.yaxis)
        if len(ticks) < 2:
            continue
        low, high = sorted(ax.get_ylim())
        pitch_pt = ax.get_window_extent().height / fig.dpi * 72 / max(high - low, 1e-9)
        size = min(float(ticks[0].label1.get_fontsize()), 0.85 * pitch_pt)
        for label in (*ax.get_yticklabels(), *ax.get_yticklabels(minor=True)):
            label.set_fontsize(max(size, 5.0))
    _clear_tick_labels(fig, list(axes))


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
    from eigenradiomics.feature_models import _wrap_wide_text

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
        main_ax.set_yticklabels(labels, fontsize=7)
        ax2 = main_ax.twinx()
        ax2.set_ylim(main_ax.get_ylim())
        ax2.set_yticks(ticks)
        ax2.set_yticklabels(labels, fontsize=7)
    else:
        main_ax.set_yticks([])
        ax2 = main_ax.twinx()
        ax2.set_yticks([])

    main_ax.set_xticks([0, 1])
    names = main_ax.set_xticklabels(observer_labels, fontsize=7, weight="bold")
    if len(names) == 2:  # the two observers align inward, so neither passes the panel edge
        names[0].set_horizontalalignment("left")
        names[1].set_horizontalalignment("right")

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
            fontsize=7,
            title_fontsize=7,
        )

        # Column 2: Families
        ax_leg_families.axis("off")
        if show_family_ribbon:
            family_cols = max(1, -(-len(unique_groups) // 6))  # at most 6 rows
            ax_leg_families.legend(
                handles=family_handles,
                title="Feature Families",
                loc="upper center",
                frameon=False,
                ncol=family_cols,
                fontsize=7,
                title_fontsize=7,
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
                fontsize=7,
                title_fontsize=7,
            )

    if not is_custom_ax:
        if title:
            fig.suptitle(title, weight="bold", fontsize=9)
        if show_legend:  # the legend row as high as its tallest legend, each as wide as its own
            holders = [h for h in (ax_leg_cutoffs, ax_leg_families, ax_leg_discs) if h is not None]
            _fit_legend_row(fig, gs, gs_leg, holders)
        _wrap_wide_text(fig)
        _fit_row_names(fig, [main_ax, ax2])
        _save_figure(fig, path, dpi, save_pdf, save_tiff)

    return fig
