"""The colours of the clustered heatmap: two scales, the family groups and the module palette.

Distances are OKLab distances x 100. A colour-vision deficiency (CVD) is
simulated with the matrices of Machado, Oliveira and Fernandes (2009) at
severity 1.0, in linear RGB.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from matplotlib.colors import Colormap, LinearSegmentedColormap, to_hex, to_rgba
from numpy.typing import NDArray

#: The scale of a similarity without sign (for example ``|r|``), 0 to 1: from the
#: brand black through navy and teal to lime ("lime glow").
SEQUENTIAL_COLORS: tuple[str, ...] = (
    "#0F0516", "#181434", "#132A54", "#034362", "#055D6A", "#087670",
    "#0C9266", "#4DAB26", "#69C316", "#78DE1B", "#87F91F",
)  # fmt: skip

#: The scale of a signed value (for example ``r``), -1 to 1: azure to hot pink with
#: a black middle. Both arms have the same lightness at each step.
DIVERGING_COLORS: tuple[str, ...] = (
    "#42A3FD", "#0B81DA", "#0661A7", "#034376", "#042747", "#0D0D0D",
    "#3E152B", "#682549", "#943869", "#C24D8B", "#E670AC",
)  # fmt: skip

#: The scale of the colour rows below the heatmap (for example a signed -log10 p or
#: an aligned effect), symmetric about 0: lilac to gold with a black middle, so
#: that a row value does not look like a correlation of the panel. Both arms have
#: the same lightness at each step.
ROWS_COLORS: tuple[str, ...] = (
    "#C191F6", "#9972C4", "#735594", "#4F3A67", "#2E203D", "#0D0D0D",
    "#352401", "#5A4003", "#825E06", "#AD7E0B", "#D9A011",
)  # fmt: skip

SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("eigen_sequential", SEQUENTIAL_COLORS)
DIVERGING_CMAP = LinearSegmentedColormap.from_list("eigen_diverging", DIVERGING_COLORS)
ROWS_CMAP = LinearSegmentedColormap.from_list("eigen_rows", ROWS_COLORS)

#: The colours of the IBSI family groups (catalog column ``family_group``) in every
#: figure: orchid, chartreuse and mint, one set for every background. A filled point
#: gets an outline in a deeper shade of its colour (:func:`outline_color`), so that it
#: shows on white. "Shape" is a second name of the morphology group.
FAMILY_GROUP_COLORS: dict[str, str] = {
    "Intensity": "#EE84E6",
    "Morphology": "#C9CA15",
    "Shape": "#C9CA15",
    "Texture": "#5FECD4",
}
_FAMILY_TRIO = ("#EE84E6", "#C9CA15", "#5FECD4")
#: PyRadiomics family names and the IBSI family that they match.
_PYRADIOMICS_FAMILIES = {"firstorder": "intensity", "shape2d": "morphology", "gldm": "ngldm"}

NOT_ASSIGNED_COLOR = "#DDDDDD"  # the features in no module
UNASSIGNED_BRANCH = "#B0B0B0"  # a tree branch of features in no module
MIXED_BRANCH = "#8C8C8C"  # a tree branch that joins modules
NO_VALUE_COLOR = "#FFFFFF"  # a cell without a value
BAR_FADE = 0.72  # the share of white in a pale bar
ROW_FADE = 0.80  # the share of white in a pale cell of a colour row
_BRAND = ("#7B2CBF", "#D6339F")  # brand purple and magenta: the first two modules
_GREYS = (NOT_ASSIGNED_COLOR, UNASSIGNED_BRANCH, MIXED_BRANCH)

_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_CVD = (  # deuteranopia, protanopia, tritanopia
    np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
    np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ]
    ),
)


@lru_cache(maxsize=1)
def _family_lookup() -> dict[str, tuple[tuple[int, int], str]]:
    """Return the order and the colour of each family-group or IBSI family name (lower case).

    An IBSI family (catalog column ``family``, also the PyRadiomics names) takes
    the colour of its family group, so that colour always shows the group.
    """
    from eigenradiomics.catalog import IBSI_FAMILY_GROUPS

    groups = list(FAMILY_GROUP_COLORS)
    lookup = {
        name.lower(): ((rank, -1), color)
        for rank, (name, color) in enumerate(FAMILY_GROUP_COLORS.items())
    }
    for group, families in IBSI_FAMILY_GROUPS.items():
        for position, family in enumerate(families):
            lookup.setdefault(
                family, ((groups.index(group), position), FAMILY_GROUP_COLORS[group])
            )
    for alias, family in _PYRADIOMICS_FAMILIES.items():
        lookup[alias] = lookup[family]
    return lookup


def family_color(name: Any) -> str | None:
    """Return the colour of a family group or an IBSI family name (any case), or None."""
    found = _family_lookup().get(str(name).lower())
    return found[1] if found else None


def family_group_name(name: Any) -> str | None:
    """Return the family group of a family group or an IBSI family name (any case), or None."""
    found = _family_lookup().get(str(name).lower())
    return list(FAMILY_GROUP_COLORS)[found[0][0]] if found else None


def family_code(name: Any) -> str | None:
    """Return the short code of an IBSI family name (any case, also PyRadiomics names), or None."""
    from eigenradiomics.catalog import IBSI_FAMILY_CODES

    key = str(name).lower()
    return IBSI_FAMILY_CODES.get(_PYRADIOMICS_FAMILIES.get(key, key))


def family_colors(categories: Iterable[Any]) -> dict[Any, str] | None:
    """Return the family-group colour of each category, or None when one is no family name.

    The categories are family groups (Intensity, Morphology or Shape, Texture) or
    IBSI families (glcm, histogram, ...); a family takes the colour of its group.
    The result lists the groups in this order, and the families in IBSI order.
    """
    lookup = _family_lookup()
    found = {category: lookup.get(str(category).lower()) for category in categories}
    if not found or not all(found.values()):
        return None
    ordered = sorted(found, key=lambda category: (found[category], str(category)))
    return {category: found[category][1] for category in ordered}  # type: ignore[index]


def outline_color(color: Any) -> str:
    """Return the outline of a filled point: a deeper shade of its own colour.

    The same hue, 0.30 lower in OKLab lightness and with 30% more chroma (within
    the sRGB gamut), so that a pale point shows on white and keeps its colour.
    """
    return _outline(to_hex(color))


@lru_cache(maxsize=256)
def _outline(color: str) -> str:
    lightness, a, b = _oklab(_rgb([color]))[0]
    hue = np.arctan2(b, a)
    deeper = max(lightness - 0.30, 0.10)
    room = float(_max_chroma(np.array([deeper]), np.array([np.degrees(hue)]))[0])
    chroma = min(float(np.hypot(a, b)) * 1.3, 0.98 * room)
    lab = np.array([[deeper, chroma * np.cos(hue), chroma * np.sin(hue)]])
    return _hex(_to_srgb(np.clip(_lab_to_linear(lab), 0, 1)))[0]


def _to_linear(rgb: NDArray) -> NDArray:
    result: NDArray = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return result


def _to_srgb(linear: NDArray) -> NDArray:
    result: NDArray = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * np.abs(linear) ** (1 / 2.4) - 0.055
    )
    return result


def _hex(rgb: NDArray) -> list[str]:
    """Return the 8-bit hex code of each sRGB row (values 0 to 1)."""
    return ["#" + "".join(f"{int(round(c * 255)):02X}" for c in row) for row in np.clip(rgb, 0, 1)]


def _rgb(colors: Sequence[str]) -> NDArray:
    return np.array([to_rgba(color)[:3] for color in colors], dtype=float)


def _oklab(rgb: NDArray) -> NDArray:
    """Return the OKLab rows of sRGB rows."""
    result: NDArray = (_M2 @ np.cbrt(_M1 @ _to_linear(rgb).T)).T
    return result


def _lab_to_linear(lab: NDArray) -> NDArray:
    result: NDArray = np.linalg.solve(_M1, np.linalg.solve(_M2, lab.T) ** 3).T
    return result


def _views(colors: Sequence[str]) -> NDArray:
    """Return the OKLab rows of the colours for normal vision and the three CVD types.

    A simulated colour is rounded to 8 bits before the conversion, as a screen shows it.
    """
    rgb = np.round(_rgb(colors) * 255) / 255
    views = [_oklab(rgb)]
    for matrix in _CVD:
        seen = _to_srgb(np.clip(_to_linear(rgb) @ matrix.T, 0, 1))
        views.append(_oklab(np.round(np.clip(seen, 0, 1) * 255) / 255))
    return np.stack(views)


def _distance(a: NDArray, b: NDArray) -> NDArray:
    """Return the smallest distance over the four views for each pair of rows of *a* and *b*."""
    result: NDArray = (100 * np.linalg.norm(a[:, :, None] - b[:, None], axis=3)).min(axis=0)
    return result


def _max_chroma(lightness: NDArray, hue: NDArray) -> NDArray:
    """Return the largest OKLCH chroma that fits the sRGB gamut, by bisection."""
    low, high = np.zeros_like(lightness), np.full_like(lightness, 0.4)
    angle = np.radians(hue)
    for _ in range(32):
        chroma = (low + high) / 2
        lab = np.column_stack([lightness, chroma * np.cos(angle), chroma * np.sin(angle)])
        linear = _lab_to_linear(lab)
        inside = np.all((linear >= -1e-9) & (linear <= 1 + 1e-9), axis=1)
        low, high = np.where(inside, chroma, low), np.where(inside, high, chroma)
    return low


@lru_cache(maxsize=8)
def _pool(heat: tuple[str, ...], light: bool, hue_gap: bool) -> tuple[tuple[str, ...], NDArray]:
    """Return the candidate colours (8-bit hex, sorted) and their four views.

    Module candidates (``light=False``) have OKLCH lightness 0.42 to 0.74, chroma
    0.08 to 0.24, a distance of at least 14 from every heatmap colour and 10 from
    the greys, a distance of at least 8 from the family-group colours for any
    reader, and 1.6:1 contrast to white. Light candidates (top strips) have
    lightness 0.80 to 0.94, chroma 0.04 to 0.16, a distance of at least 10 from
    the heatmap colours and the greys, and of at least 8 from the first 12 module
    colours for any reader.
    """
    if light:
        levels, chromas, min_heat = np.arange(0.80, 0.941, 0.02), np.arange(0.04, 0.161, 0.02), 10
    else:
        levels, chromas, min_heat = np.arange(0.42, 0.741, 0.02), np.arange(0.08, 0.241, 0.02), 14
    hues = np.arange(0, 360, 4, dtype=float)
    room = _max_chroma(np.repeat(levels, hues.size), np.tile(hues, levels.size))
    grid_l, grid_c, grid_h = np.meshgrid(levels, chromas, hues, indexing="ij")
    room_grid = np.broadcast_to(room.reshape(levels.size, 1, hues.size), grid_l.shape)
    inside = grid_c <= 0.98 * room_grid
    angle = np.radians(grid_h[inside])
    lab = np.column_stack(
        [grid_l[inside], grid_c[inside] * np.cos(angle), grid_c[inside] * np.sin(angle)]
    )
    candidates = sorted(set(_hex(_to_srgb(np.clip(_lab_to_linear(lab), 0, 1)))))
    views = _views(candidates)
    normal = views[0]
    near_heat = _distance(normal[None], _views(heat)[:1]).min(axis=1)
    near_grey = _distance(normal[None], _views(_GREYS)[:1]).min(axis=1)
    keep = (near_heat >= min_heat) & (near_grey >= 10)
    if light:
        modules = _greedy(12, _BRAND, *_pool(heat, light=False, hue_gap=True))
        keep &= _distance(views, _views(modules)).min(axis=1) >= 8
    else:
        luminance = _to_linear(_rgb(candidates)) @ np.array([0.2126, 0.7152, 0.0722])
        keep &= 1.05 / (luminance + 0.05) >= 1.6
        keep &= _distance(views, _views(_FAMILY_TRIO)).min(axis=1) >= 8
    if hue_gap:  # leave out green, teal and cyan: the hues of the default heatmap scale
        hue = np.degrees(np.arctan2(normal[:, 2], normal[:, 1])) % 360
        keep &= ~((hue >= 105) & (hue <= 225)) | (np.hypot(normal[:, 1], normal[:, 2]) < 0.03)
    chosen = np.flatnonzero(keep)
    return tuple(candidates[i] for i in chosen), views[:, chosen]


def _greedy(n: int, seeds: Sequence[str], pool: tuple[str, ...], views: NDArray) -> list[str]:
    """Add the pool colour farthest from the chosen colours, until there are *n*."""
    chosen = list(seeds)[:n]
    nearest = np.full(len(pool), np.inf)
    for color in chosen:
        nearest = np.minimum(nearest, _distance(views, _views([color]))[:, 0])
    while len(chosen) < n:
        pick = int(np.argmax(nearest))
        chosen.append(pool[pick])
        nearest = np.minimum(nearest, _distance(views, views[:, pick : pick + 1])[:, 0])
    return chosen


def _heat_colors(heatmap: Sequence[Any] | Colormap) -> tuple[str, ...]:
    """Return 64 colours along the heatmap scale."""
    cmap = (
        heatmap
        if isinstance(heatmap, Colormap)
        else LinearSegmentedColormap.from_list("heat", list(heatmap))
    )
    return tuple(to_hex(cmap(t)) for t in np.linspace(0, 1, 64))


def module_palette(n: int, heatmap: Sequence[Any] | Colormap | None = None) -> list[str]:
    """Return *n* module colours that stay apart for all readers and from the heatmap colours.

    The brand purple and magenta come first. Each next colour is the candidate
    farthest from the colours before it: the largest smallest OKLab distance over
    normal vision and the three colour-vision deficiencies (Machado et al., 2009).
    The candidates have OKLCH lightness 0.42 to 0.74 (the light family-group
    colours keep the space above), a distance of at least 14 from every heatmap
    colour and 10 from the greys of the figure, a distance of at least 8 from the
    family-group colours for any reader, and 1.6:1 contrast to white.

    With the default heatmap scale, the smallest distance for any reader is 9.5
    for up to 8 modules, 9.0 for 10, 7.7 for 12 and 5.4 for 20. Above 12
    modules, colour alone no longer separates the modules, and a warning says so.

    Parameters
    ----------
    n : int
        The number of colours.
    heatmap : sequence of colours or Colormap, optional
        The heatmap scale. The default is :data:`SEQUENTIAL_COLORS`; the module
        colours then also leave out its hues (OKLCH hue 105 to 225: green, teal
        and cyan). For another scale, only the distance rule applies.

    Returns
    -------
    colors : list of str
        Hex colours.
    """
    n = int(n)
    if n < 0:
        raise ValueError(f"n must be 0 or more, got {n}.")
    if n > 12:
        warnings.warn(
            f"{n} modules: colour alone no longer separates them. The tree, the module "
            "strip and the module edges show which features belong together.",
            UserWarning,
            stacklevel=2,
        )
    heat = _heat_colors(SEQUENTIAL_COLORS if heatmap is None else heatmap)
    default = heat == _heat_colors(SEQUENTIAL_COLORS)
    pool, views = _pool(heat, light=False, hue_gap=default)
    return _greedy(n, _BRAND, pool, views)


def strip_palette(n: int) -> list[str]:
    """Return *n* light colours for the categories of a top strip.

    The three family-group colours come first. More colours follow the greedy
    rule of :func:`module_palette`, with OKLCH lightness 0.80 to 0.94 and a
    distance of at least 8 from the first 12 module colours, so that a strip does
    not look like a module. The smallest distance for any reader is 11.9 for 4
    colours and 8.6 for 5. Above 5 categories a warning says that colour alone no
    longer separates them.
    """
    n = int(n)
    if n > 5:
        warnings.warn(
            f"A top strip with {n} categories: colour alone no longer separates them. "
            "Join small categories, or pass Strip(colors=...).",
            UserWarning,
            stacklevel=2,
        )
    pool, views = _pool(_heat_colors(SEQUENTIAL_COLORS), light=True, hue_gap=False)
    return _greedy(n, _FAMILY_TRIO, pool, views)


def luminance(color: Any) -> float:
    """Return the relative luminance (0 to 1) of a colour."""
    linear = _to_linear(np.asarray(to_rgba(color)[:3], dtype=float))
    return float(linear @ np.array([0.2126, 0.7152, 0.0722]))


def contrast(color: Any, other: Any) -> float:
    """Return the WCAG contrast ratio of two colours, from 1 to 21."""
    high, low = sorted((luminance(color), luminance(other)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def ink_on(color: Any) -> str:
    """Return black or white: the one with the higher WCAG contrast to *color*."""
    return "white" if contrast("white", color) > contrast("black", color) else "black"


def grey_on(color: Any, ratio: float = 4.6) -> str:
    """Return a neutral grey with the contrast *ratio* to *color*, or the ink when none has it.

    The grey is lighter than a colour with white ink and darker than a colour
    with black ink, so that text in it stands back from the ink and stays
    readable (4.5:1 for text, with a margin for 8-bit colours).
    """
    level = luminance(color) + 0.05
    target = ratio * level - 0.05 if ink_on(color) == "white" else level / ratio - 0.05
    value = float(_to_srgb(np.array(np.clip(target, 0.0, 1.0))))
    return to_hex((value, value, value))


def line_color(color: Any, contrast: float = 3.0) -> str:
    """Return the colour, darker in steps of 1% lightness, until it has *contrast* to white.

    A thin line (a tree branch) needs more contrast than a filled area.
    """
    import colorsys

    red, green, blue, _ = to_rgba(color)
    hue, light, saturation = colorsys.rgb_to_hls(red, green, blue)
    while (
        1.05 / (luminance(colorsys.hls_to_rgb(hue, light, saturation)) + 0.05) < contrast
        and light > 0.05
    ):
        light -= 0.01
    return to_hex(colorsys.hls_to_rgb(hue, light, saturation))


def pale(rgba: Any, white: float) -> NDArray:
    """Return RGBA colours (any shape that ends in 4) mixed with a share *white* of white."""
    out = np.array(rgba, dtype=float)
    out[..., :3] = white + (1.0 - white) * out[..., :3]
    return out


def line_on(cmap: Colormap, value: float) -> str:
    """Return a line colour that shows on *cmap* at *value* (0 to 1): white on a dark colour."""
    return "white" if luminance(cmap(value)) < 0.18 else "0.15"
