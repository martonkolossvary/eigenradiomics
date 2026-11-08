"""Shared matplotlib styling for eigenradiomics figures."""

from __future__ import annotations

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


#: Colours of the IBSI feature groups (catalog column ``family_group``). Each passes
#: 3:1 against white, and the intensity and texture colours differ in lightness
#: (4.8:1), so the groups stay apart in grey scale. Points get a dark outline.
IBSI_GROUP_COLORS: dict[str, str] = {
    "Intensity": "#00447C",  # dark blue
    "Texture": "#E69F00",  # orange (Okabe-Ito)
    "Morphology": "#009E73",  # bluish green (Okabe-Ito)
}


def apply_science_style(figure_titlesize: int = 13, base_size: float = 10) -> None:
    """Apply the SciencePlots accessible style with a safe sans-serif fallback.

    Uses the ``["science", "no-latex"]`` style when available and falls back to
    a clean built-in style otherwise, then forces high-readability sans-serif
    typography.

    Parameters
    ----------
    figure_titlesize : int
        Font size for figure suptitles (differs slightly between plot types).
    base_size : float
        Font size of normal text. Axis labels get 1 point more, axis titles 2 points
        more and tick labels 1 point less. The default 10 keeps the earlier sizes;
        use 12 for figures read at their printed size.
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
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
            "font.size": base_size,
            "axes.labelsize": base_size + 1,
            "axes.titlesize": base_size + 2,
            "xtick.labelsize": base_size - 1,
            "ytick.labelsize": base_size - 1,
            "figure.titlesize": max(figure_titlesize, base_size + 2),
        }
    )
