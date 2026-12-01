"""The heatmap colours: the module palette, the strip palette and the line colours."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgba

from eigenradiomics._colors import (
    DIVERGING_CMAP,
    DIVERGING_COLORS,
    ROWS_CMAP,
    ROWS_COLORS,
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
    pale,
    strip_palette,
)

# The palette of the figure review (lime glow heatmap, 28 November 2026), kept at
# least 8 apart from the family-group colours for any reader. The "a little deeper"
# family colours (29 November 2026) change colours 3, 5 and 6 and the later ones.
REVIEW_PALETTE = [
    "#7B2CBF", "#D6339F", "#C0A241", "#901211", "#8080FC", "#9C712D", "#F86DA8", "#791582",
    "#7649F5", "#A63F66", "#C67C63", "#8E6AC7", "#7E5D07", "#BC5F6D", "#8E3185", "#5A29A1",
    "#4638E0", "#EA5096", "#7E53BC", "#AA8722", "#A32745", "#86155C", "#DC53E9", "#885E86",
    "#2668D5", "#975D4E", "#A874BD", "#6648A2", "#726AAC", "#CB1982", "#9478D7", "#902D5A",
    "#B6744B", "#B79332", "#7E4A09", "#7A3331", "#B93F35", "#8F4896", "#6C3271", "#7A406D",
]  # fmt: skip
FAMILY = ["#EE84E6", "#C9CA15", "#5FECD4"]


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
    assert worst == {8: 9.5, 10: 9.0, 12: 7.7, 20: 5.4}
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
    assert strip_palette(2) == FAMILY[:2]
    colors = strip_palette(5)
    assert colors[:3] == FAMILY
    assert _worst(colors) >= 8.6
    assert _oklab(_rgb(colors[3:]))[:, 0].min() >= 0.80 - 1e-3
    modules = _views(REVIEW_PALETTE[:12])
    assert _distance(_views(colors[3:]), modules).min() >= 8
    with pytest.warns(UserWarning, match="6 categories"):
        strip_palette(6)


def test_family_colours_are_the_three_group_colours() -> None:
    groups = family_colors(["texture", "Shape", "Intensity"])
    assert groups == {"Intensity": FAMILY[0], "Shape": FAMILY[1], "texture": FAMILY[2]}
    assert list(groups) == ["Intensity", "Shape", "texture"]  # the group order, any case
    families = family_colors(["glszm", "morphology", "glcm", "histogram", "firstorder", "gldm"])
    assert families is not None
    assert list(families) == ["firstorder", "histogram", "morphology", "glcm", "glszm", "gldm"]
    assert families["glcm"] == families["gldm"] == FAMILY[2]  # a family takes its group colour
    assert families["firstorder"] == FAMILY[0]  # also the PyRadiomics names
    assert family_colors(["glcm", "wavelet"]) is None and family_colors([]) is None
    assert family_color("TEXTURE") == FAMILY[2] and family_color("wavelet") is None


def test_line_colours_show_on_white_and_on_dark_cells() -> None:
    for color in REVIEW_PALETTE[:12]:
        assert 1.05 / (luminance(line_color(color)) + 0.05) >= 3.0
    assert line_color("#7B2CBF") == "#7b2cbf"  # dark enough already
    assert line_on(SEQUENTIAL_CMAP, 0.3) == "white"  # navy
    assert line_on(DIVERGING_CMAP, 0.5) == "white"  # the black middle
    assert line_on(LinearSegmentedColormap.from_list("w", ["white", "white"]), 0.5) == "0.15"
    assert len(SEQUENTIAL_COLORS) == len(DIVERGING_COLORS) == 11


def test_the_rows_scale_stays_apart_from_the_panel_and_the_heatmap() -> None:
    lab = _oklab(_rgb(list(ROWS_COLORS)))
    assert len(ROWS_COLORS) == 11 and ROWS_COLORS[5] == "#0D0D0D"  # the black middle
    np.testing.assert_allclose(lab[:5, 0][::-1], lab[6:, 0], atol=0.002)  # one lightness per step
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    assert np.ptp(hue[:5]) < 1 and np.ptp(hue[6:]) < 1.5  # lilac and gold
    views = _views(list(ROWS_COLORS))
    assert _distance(views[:, [0]], views[:, [10]])[0, 0] >= 9.9  # the ends, for any reader
    assert min(_distance(views[:, [k]], views[:, [k + 1]])[0, 0] for k in range(10)) >= 11.2
    strong = views[:1, [0, 1, 2, 8, 9, 10]]
    for scale, far in ((DIVERGING_CMAP, 9.8), (SEQUENTIAL_CMAP, 14.5)):
        other = _views([to_hex(scale(t)) for t in np.linspace(0, 1, 64)])
        assert _distance(strong, other[:1]).min() >= far
    paled = _views([to_hex(pale(to_rgba(c), 0.8)) for c in ROWS_COLORS])
    assert _distance(paled, _views(["#FFFFFF"])).min() >= 5.4  # a pale cell is never white
    assert to_hex(ROWS_CMAP(0.0)) == "#c191f6" and to_hex(ROWS_CMAP(1.0)) == "#d9a011"
