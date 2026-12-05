"""Shared matplotlib styling for eigenradiomics figures."""

from __future__ import annotations

import re
from typing import Any

import matplotlib.pyplot as plt

#: The Okabe-Ito colour-vision-deficiency-safe qualitative palette (Okabe & Ito,
#: 2008). Eight colours chosen to remain distinguishable under the common forms
#: of colour blindness; used where colour must carry categorical meaning.
OKABE_ITO: list[str] = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow
]

#: Distinct filled marker shapes for redundant (shape + colour) categorical
#: encoding in scatter plots, so groups stay separable without colour.
CVD_MARKERS: list[str] = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p"]


#: The font families of every figure, in order of choice.
_SANS = ("Arial", "Liberation Sans", "DejaVu Sans")


#: Embed fonts as TrueType (Type 42) in every saved PDF and PostScript file.
TRUETYPE: dict[str, Any] = {"pdf.fonttype": 42, "ps.fonttype": 42}


def _font_settings() -> dict[str, Any]:
    """One sans-serif family for every text, math text included: the first installed of _SANS.

    A saved PDF or PostScript file embeds the font as TrueType (Type 42), which
    journals accept and editors can change, not as Type 3.
    """
    from matplotlib import font_manager

    name = _SANS[-1]
    for family in _SANS:
        try:
            font_manager.findfont(
                font_manager.FontProperties(family=family), fallback_to_default=False
            )
        except ValueError:
            continue
        name = family
        break
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [*_SANS, "sans-serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": name,
        "mathtext.sf": name,
        "mathtext.it": f"{name}:italic",
        "mathtext.bf": f"{name}:bold",
        **TRUETYPE,
    }


def apply_fonts() -> None:
    """Use the font family of every figure, math text included (see apply_science_style)."""
    plt.rcParams.update(_font_settings())


#: The base size (pt) of the type scale of every figure, at its final size.
BASE_SIZE = 8.0

#: The minus of a number: after no letter, digit or point and before a digit or a
#: point, or in an exponent ("1e-05").
_NUMBER_MINUS = re.compile(r"(?<![\w.])-(?=[\d.])|(?<=\de)-(?=\d)")


def minus(text: str) -> str:
    """Write the minus of each number in *text* as the true minus sign (U+2212), as the ticks do.

    A hyphen in a word ("follow-up") stays.
    """
    return _NUMBER_MINUS.sub("\u2212", text)


def apply_science_style(
    figure_titlesize: float | None = None, base_size: float = BASE_SIZE
) -> None:
    """Apply the SciencePlots accessible style with a safe sans-serif fallback.

    Uses the ``["science", "no-latex"]`` style when available and falls back to
    a clean built-in style otherwise, then forces high-readability sans-serif
    typography.

    The type scale of every figure, at its final size: tick labels, legends and
    notes at *base_size* - 1 (7 pt), axis labels and panel titles at
    *base_size* (8 pt, titles bold), and a figure title at *base_size* + 1
    (9 pt, bold). At the default base no text is under 7 pt.

    Parameters
    ----------
    figure_titlesize : float, optional
        The size of a figure title (default: *base_size* + 1).
    base_size : float, default=8
        The size of axis labels and panel titles.
    """
    try:
        plt.style.use(["science", "no-latex"])
    except Exception:
        plt.style.use(
            "seaborn-v0_8-whitegrid"
            if "seaborn-v0_8-whitegrid" in plt.style.available
            else "default"
        )

    plt.rcParams.update(
        {
            **_font_settings(),  # one family, math text included
            "font.size": base_size - 1,
            "axes.labelsize": base_size,
            "axes.titlesize": base_size,
            "xtick.labelsize": base_size - 1,
            "ytick.labelsize": base_size - 1,
            "legend.fontsize": base_size - 1,
            "legend.title_fontsize": base_size - 1,
            "axes.titleweight": "bold",
            "figure.titlesize": figure_titlesize or base_size + 1,
            "figure.titleweight": "bold",
        }
    )
