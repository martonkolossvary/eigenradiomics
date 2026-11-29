"""The heatmap colours: the module palette, the strip palette and the line colours."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from matplotlib.colors import LinearSegmentedColormap

from eigenradiomics._colors import (
    DIVERGING_CMAP,
    DIVERGING_COLORS,
    SEQUENTIAL_CMAP,
    SEQUENTIAL_COLORS,
    _distance,
    _oklab,
    _rgb,
    _views,
    family_color,
    family_colors,
    line_color,
    line_on,
    luminance,
    module_palette,
    strip_palette,
)

# The palette that the figure review chose (lime glow heatmap, 28 November 2026).
# From colour 11 on, it keeps apart from the family-group colours: the old colour
# 11, sky blue #1BBBF0, looked like the Intensity orchid to a reader with protanopia.
REVIEW_PALETTE = [
    "#7B2CBF", "#D6339F", "#C6A848", "#901211", "#2794FB", "#9C7B31", "#F075A8", "#9A4F51",
    "#791582", "#6351FB", "#7D73C3", "#C87A70", "#C21919", "#B31E7D", "#A890D4", "#BC5F6D",
    "#8F4BD1", "#FD2C29", "#882E9B", "#DC5EF8", "#E05B9E", "#8B3655", "#E2947F", "#C452DD",
    "#AC1730", "#592EDC", "#B94377", "#9A42AE", "#86155C", "#CA9159", "#BA76B7", "#5E0EB3",
    "#2D88E2", "#9D6450", "#CD43BF", "#F4741E", "#795089", "#700E99", "#9662AA", "#7E4738",
]  # fmt: skip
FAMILY = ["#FB9EF3", "#DBDD4F", "#8AFDE7"]


def _worst(colors: list[str]) -> float:
    """The smallest distance between two of the colours, for any reader."""
    views = _views(colors)
    distances = _distance(views, views)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


def test_module_palette_gives_the_review_palette() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert module_palette(40) == REVIEW_PALETTE
    assert module_palette(12, SEQUENTIAL_CMAP) == REVIEW_PALETTE[:12]  # a Colormap works too
    assert module_palette(2) == REVIEW_PALETTE[:2] and module_palette(0) == []


def test_module_palette_keeps_its_rules() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        colors = module_palette(30)
    lab = _oklab(_rgb(colors))
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    assert lab[:, 0].min() >= 0.42 - 1e-3 and lab[:, 0].max() <= 0.74 + 1e-3
    assert not ((hue >= 105) & (hue <= 225)).any()  # no green, teal or cyan
    heat = _oklab(_rgb([SEQUENTIAL_CMAP(t) for t in np.linspace(0, 1, 64)]))
    assert 100 * np.linalg.norm(lab[:, None] - heat[None], axis=2).min() >= 14
    greys = _oklab(_rgb(["#DDDDDD", "#B0B0B0", "#8C8C8C"]))
    assert 100 * np.linalg.norm(lab[:, None] - greys[None], axis=2).min() >= 10
    worst = {k: round(_worst(colors[:k]), 1) for k in (8, 10, 12, 20)}
    assert worst == {8: 9.5, 10: 9.3, 12: 7.5, 20: 5.9}
    assert _distance(_views(colors), _views(FAMILY)).min() >= 8  # for any reader


def test_module_palette_warns_above_12_and_follows_another_heatmap() -> None:
    with pytest.warns(UserWarning, match="13 modules"):
        module_palette(13)
    with pytest.raises(ValueError, match="0 or more"):
        module_palette(-1)
    other = module_palette(12, DIVERGING_COLORS)
    assert other[:2] == REVIEW_PALETTE[:2] and other != REVIEW_PALETTE[:12]
    lab = _oklab(_rgb(other))
    heat = _oklab(_rgb([DIVERGING_CMAP(t) for t in np.linspace(0, 1, 64)]))
    assert 100 * np.linalg.norm(lab[2:, None] - heat[None], axis=2).min() >= 14


def test_strip_palette_starts_with_the_family_colours_and_stays_light() -> None:
    assert strip_palette(2) == ["#FB9EF3", "#DBDD4F"]
    colors = strip_palette(5)
    assert colors[:3] == FAMILY
    assert _worst(colors) >= 8.7
    assert _oklab(_rgb(colors[3:]))[:, 0].min() >= 0.80 - 1e-3
    modules = _views(REVIEW_PALETTE[:12])
    assert _distance(_views(colors[3:]), modules).min() >= 8
    with pytest.warns(UserWarning, match="6 categories"):
        strip_palette(6)


def test_family_colours_are_the_three_group_colours() -> None:
    groups = family_colors(["texture", "Shape", "Intensity"])
    assert groups == {"Intensity": "#FB9EF3", "Shape": "#DBDD4F", "texture": "#8AFDE7"}
    assert list(groups) == ["Intensity", "Shape", "texture"]  # the group order, any case
    families = family_colors(["glszm", "morphology", "glcm", "histogram", "firstorder", "gldm"])
    assert families is not None
    assert list(families) == ["firstorder", "histogram", "morphology", "glcm", "glszm", "gldm"]
    assert families["glcm"] == families["gldm"] == "#8AFDE7"  # a family takes its group colour
    assert families["firstorder"] == "#FB9EF3"  # also the PyRadiomics names
    assert family_colors(["glcm", "wavelet"]) is None and family_colors([]) is None
    assert family_color("TEXTURE") == "#8AFDE7" and family_color("wavelet") is None


def test_line_colours_show_on_white_and_on_dark_cells() -> None:
    for color in REVIEW_PALETTE[:12]:
        assert 1.05 / (luminance(line_color(color)) + 0.05) >= 3.0
    assert line_color("#7B2CBF") == "#7b2cbf"  # dark enough already
    assert line_on(SEQUENTIAL_CMAP, 0.3) == "white"  # navy
    assert line_on(DIVERGING_CMAP, 0.5) == "white"  # the black middle
    assert line_on(LinearSegmentedColormap.from_list("w", ["white", "white"]), 0.5) == "0.15"
    assert len(SEQUENTIAL_COLORS) == len(DIVERGING_COLORS) == 11
