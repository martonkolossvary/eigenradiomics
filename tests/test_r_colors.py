"""The module colours of R WGCNA 1.74: ``standardColors()`` and ``labels2colors()``."""

from __future__ import annotations

from eigenradiomics._r_colors import STANDARD_COLORS, color_hex, labels2colors


def test_labels_get_the_r_colors() -> None:
    """R: labels2colors(c(0, 1, 2, 3, 4, 5, 17, 24, 34, 35, 100, 435, 436, 437, 870, 871))."""
    labels = [0, 1, 2, 3, 4, 5, 17, 24, 34, 35, 100, 435, 436, 437, 870, 871]
    expected = [
        "grey", "turquoise", "blue", "brown", "yellow", "green", "grey60", "darkgrey",
        "darkmagenta", "sienna3", "lightblue4", "gold1", "turquoise.1", "blue.1", "gold1.1",
        "turquoise.2",
    ]  # fmt: skip
    assert labels2colors(labels) == expected


def test_the_palette_has_the_435_r_colors_without_grey() -> None:
    assert len(STANDARD_COLORS) == len(set(STANDARD_COLORS)) == 435
    assert "grey" not in STANDARD_COLORS


def test_colors_get_the_r_rgb_values() -> None:
    """R: rgb(t(col2rgb(names)), maxColorValue = 255). R "green" and "grey" differ from CSS."""
    names = ["grey", "green", "purple", "grey60", "sienna3", "maroon", "turquoise.1"]
    expected = ["#BEBEBE", "#00FF00", "#A020F0", "#999999", "#CD6839", "#B03060", "#40E0D0"]
    assert [color_hex(name) for name in names] == expected
    assert color_hex("dimgrey") is None  # a PyWGCNA colour that R does not use
