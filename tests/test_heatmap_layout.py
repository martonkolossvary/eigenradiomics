"""The millimetre layout of plot_clustered_heatmap on synthetic data of many shapes.

Each figure must keep these rules: nothing outside the canvas, no overlap
between text boxes, the legend band inside the page, a square heatmap and no
text below 7 pt.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

from eigenradiomics import Bar, ColorRows, CorrPanel, Strip, plot_clustered_heatmap  # noqa: E402
from eigenradiomics._heatmap_layout import page_size, place_titles  # noqa: E402

TOUCH = 0.6  # px at 100 dpi: two boxes may touch
TICK_OVERLAP = 0.25  # mm: neighbouring tick names of one axis (2.4 mm panel cells)


def _problems(fig: plt.Figure) -> list[str]:
    """Return every broken layout rule of a drawn figure."""
    fig.set_dpi(100)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = fig.bbox
    problems = []
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes = []
    for t in texts:
        box = t.get_window_extent(renderer)
        if t.get_fontsize() < 7 - 1e-9:
            problems.append(f"text below 7 pt: {t.get_text()!r}")
        if box.x0 < page.x0 - TOUCH or box.x1 > page.x1 + TOUCH:
            problems.append(f"text outside the page: {t.get_text()!r}")
        if box.y0 < page.y0 - TOUCH or box.y1 > page.y1 + TOUCH:
            problems.append(f"text outside the page: {t.get_text()!r}")
        boxes.append(box)
    owner = {
        id(label): ax for ax in fig.axes for label in ax.get_xticklabels() + ax.get_yticklabels()
    }
    for i, (a, box_a) in enumerate(zip(texts, boxes, strict=True)):
        for b, box_b in zip(texts[i + 1 :], boxes[i + 1 :], strict=True):
            dx = min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0)
            dy = min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0)
            same_axis = owner.get(id(a)) is not None and owner.get(id(a)) is owner.get(id(b))
            allowed = TICK_OVERLAP / 25.4 * 100 if same_axis else TOUCH
            if dx > allowed and dy > allowed:
                problems.append(f"texts overlap: {a.get_text()!r} and {b.get_text()!r}")
    for ax in fig.axes:
        pos = ax.get_position()
        if pos.x0 < -1e-6 or pos.y0 < -1e-6 or pos.x1 > 1 + 1e-6 or pos.y1 > 1 + 1e-6:
            problems.append("an axes outside the page")
    heat = fig.axes[0].get_window_extent(renderer)
    if abs(heat.width - heat.height) > 0.5:
        problems.append(f"the heatmap is not square: {heat.width:.1f} x {heat.height:.1f}")
    return problems


def _network(rng: np.random.Generator, n: int, n_modules: int, unassigned: float, signed: bool):
    """A block-structured correlation matrix, its linkage and the planted modules."""
    n_free = int(round(unassigned * n))
    sizes = (
        np.full(n_modules, (n - n_free) // max(n_modules, 1)) if n_modules else np.array([], int)
    )
    if n_modules:
        sizes[: (n - n_free) - sizes.sum()] += 1
    labels = [f"M{k + 1}" for k, size in enumerate(sizes) for _ in range(size)]
    labels += ["grey"] * (n - len(labels))
    r = rng.uniform(-0.15, 0.15, (n, n))
    start = 0
    for size in sizes:
        block = rng.uniform(0.45, 0.85, (size, size))
        if signed:
            sign = rng.choice([-1.0, 1.0], size)
            block *= np.outer(sign, sign)
        r[start : start + size, start : start + size] = block
        start += size
    r = (r + r.T) / 2
    np.fill_diagonal(r, 1.0)
    names = [f"feature_{i}" for i in range(n)]
    frame = pd.DataFrame(r, index=names, columns=names)
    z = linkage(squareform(1 - np.abs(r), checks=False), method="average")
    return frame, z, pd.Series(labels, index=names)


CLIN = ["Age", "Female sex", "BMI", "Systolic BP", "Diabetes", "Smoking history", "Lab A"]
VOL = ["Lesion volume", "Rim volume", "Core volume", "Number of lesions"]
CHG = ["Volume (log ratio)", "Lab A fall"]


def _figure(
    n: int = 150,
    n_modules: int = 6,
    unassigned: float = 0.1,
    n_vars: int = 6,
    n_groups: int = 2,
    n_tracks: int = 2,
    families: tuple[str, ...] = ("Intensity", "Texture"),
    page: object = "full",
    lower: bool = True,
    signed: bool = False,
    strips: bool = True,
    long_titles: bool = False,
    n_rows: int = 0,
    significant: str = "some",
    missing: bool = False,
    long_rows: bool = False,
    seed: int = 0,
    **kwargs: object,
) -> plt.Figure:
    rng = np.random.default_rng(seed)
    sim, z, labels = _network(rng, n, n_modules, unassigned, signed)
    names = list(sim.index)
    variables = (CLIN + VOL + CHG)[:n_vars]
    right = None
    if n_vars:
        corr = pd.DataFrame(rng.uniform(-0.6, 0.6, (n, n_vars)), index=names, columns=variables)
        cuts = np.array_split(np.arange(n_vars), n_groups) if n_groups else []
        titles = ["Clinical", "Volumes", "Change", "Other"]
        if long_titles:
            titles = [
                "Clinical risk factors at the baseline visit",
                "Lesion volumes",
                "Change over one year of treatment",
                "Other",
            ]
        groups = (
            {titles[k]: [variables[i] for i in cut] for k, cut in enumerate(cuts) if len(cut)}
            if n_groups
            else None
        )
        right = CorrPanel(corr, groups=groups, label="Spearman r with the variable")
    p = pd.Series(np.abs(rng.normal(0, 2.5, n)), index=names)
    effect = pd.Series(rng.normal(0, 0.2, n), index=names)
    tracks: list[Bar | ColorRows] = [
        Bar(
            p,
            title="−log10 p",
            reference=1.3,
            significant=p > 1.3,
            fade_label="Not significant (FDR ≥ 0.05)",
        ),
        Bar(effect, title="Aligned\neffect (SD)", symmetric=True),
    ][:n_tracks]
    if n_rows:  # colour rows of signed -log10 p: some, all or no cells significant
        row_names = [
            f"Comparison {k + 1} of the second group with the first" if long_rows else f"C{k + 1}"
            for k in range(n_rows)
        ]
        values = pd.DataFrame(rng.normal(0, 4, (n, n_rows)), index=names, columns=row_names)
        if missing:
            values.iloc[: max(1, n // 10), 0] = np.nan
        mask = values.abs() > 3
        if significant != "some":
            mask = pd.DataFrame(significant == "all", index=names, columns=row_names)
        tracks.append(
            ColorRows(
                values,
                significant=mask,
                label="Signed −log10 p",
                fade_label="Not significant (FDR ≥ 0.05)",
                cap=10,
            )
        )
    top = [Strip(pd.Series(rng.choice(families, n), index=names), title="Family group")]
    top = top if strips else []
    low = sim * 0.8 if lower else None
    return plot_clustered_heatmap(
        sim if signed else sim.abs(),
        linkage=z,
        cluster_labels=labels if n_modules else None,
        top=top,
        bottom=tracks,
        right=right,
        lower=(low if signed else low.abs()) if lower else None,
        upper_label="Baseline",
        lower_label="Change",
        colorbar_label="|Spearman r| between features",
        title=f"{n} features, {n_modules} modules",
        page=page,
        show_module_edges=True,
        **kwargs,
    )


CASES = {
    "30 features, 4 variables in 2 groups": {"n": 30, "n_modules": 3, "n_vars": 4},
    "150 features, 13 variables in 3 groups": {"n": 150, "n_vars": 13, "n_groups": 3},
    "1,000 features, 40 modules": {"n": 1000, "n_modules": 40, "n_vars": 6, "n_groups": 0},
    "1,800 features, no panel": {"n": 1800, "n_modules": 18, "n_vars": 0, "lower": False},
    "weak structure, many unassigned": {"n": 300, "n_modules": 3, "unassigned": 0.7},
    "heatmap and tree only": {"n": 120, "n_modules": 0, "n_vars": 0, "n_tracks": 0},
    "signed matrix, one track": {"n": 150, "signed": True, "n_tracks": 1},
    "three family groups, no tracks": {
        "n": 150,
        "n_tracks": 0,
        "families": ("Intensity", "Shape", "Texture"),
    },
    "a4-text page": {"page": "a4-text", "n_vars": 13, "n_groups": 3},
    "one-and-half page, 13 variables": {"page": "one-and-half", "n_vars": 13, "n_groups": 3},
    "a5-landscape page": {"page": "a5-landscape", "n_vars": 13, "n_groups": 3},
    "120 mm wide, no height limit": {"page": 120, "n_vars": 6},
    "one module, groups without a top strip": {
        "n": 80,
        "n_modules": 1,
        "n_vars": 6,
        "n_groups": 3,
        "strips": False,
    },
    "long group titles on a narrow page": {
        "page": "one-and-half",
        "n_vars": 5,
        "n_groups": 3,
        "long_titles": True,
    },
    "long group titles, no top strip": {
        "n_vars": 4,
        "n_groups": 3,
        "long_titles": True,
        "strips": False,
    },
    "5 colour rows under two tracks": {"n_rows": 5},
    "1 colour row, no bar track": {"n_tracks": 0, "n_rows": 1},
    "8 colour rows, 1,000 features, 40 modules": {
        "n": 1000,
        "n_modules": 40,
        "n_groups": 0,
        "n_rows": 8,
    },
    "3 colour rows, no modules, no panel": {"n": 120, "n_modules": 0, "n_vars": 0, "n_rows": 3},
    "30 features with names under 2 colour rows": {"n": 30, "n_modules": 3, "n_rows": 2},
    "colour rows, every cell significant": {"n_rows": 5, "significant": "all"},
    "colour rows, no cell significant, missing values": {
        "n_rows": 5,
        "significant": "none",
        "missing": True,
    },
    "long row names": {"n_rows": 5, "long_rows": True},
    "long row names on a narrow page": {"page": "one-and-half", "n_rows": 4, "long_rows": True},
    "8 colour rows on an a4-text page": {"page": "a4-text", "n_rows": 8},
    "6 colour rows on an a5-landscape page": {"page": "a5-landscape", "n_rows": 6},
}


@pytest.mark.parametrize("name", list(CASES))
def test_every_shape_keeps_the_layout_rules(name: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # many modules, a wide panel
        fig = _figure(**CASES[name])
    width, limit, fixed = page_size(CASES[name].get("page", "full"))
    w_mm, h_mm = fig.get_size_inches() * 25.4
    if fixed:
        assert w_mm == pytest.approx(width)
    else:  # at most the page width: as wide as the parts under a height limit
        assert w_mm <= width + 0.01
    if limit is not None:
        assert h_mm <= limit + 0.01
        if fixed:
            assert h_mm == pytest.approx(limit)
    assert _problems(fig) == []
    plt.close(fig)


def test_a_unit_in_brackets_splits_from_the_title_unless_a_subtitle_is_given() -> None:
    from eigenradiomics._heatmap_layout import split_title

    assert split_title("Aligned effect (SD)") == ("Aligned effect", "SD")
    assert split_title("Effect (SD per 1 unit (A))") == ("Effect", "SD per 1 unit (A)")
    assert split_title("f(x)") == ("f(x)", None)  # no space before the brackets
    assert split_title("Effect (a))") == ("Effect (a))", None)  # brackets that do not match
    assert split_title("Aligned effect (SD)", "per 1 unit") == (
        "Aligned effect (SD)",
        "per 1 unit",
    )
    assert split_title("Spearman r") == ("Spearman r", None)
    assert split_title("(SD)") == ("(SD)", None)  # nothing before the brackets
    assert split_title("Effect ( )") == ("Effect ( )", None)  # nothing in them
    assert split_title("Effect (SD) of A") == ("Effect (SD) of A", None)  # not at the end


def test_group_titles_of_any_length_never_overlap() -> None:
    titles = [
        ("A very long title of the first group", 0, 0),
        ("Second group title", 2, 2),
        ("X", 4, 4),
    ]
    placed = place_titles(titles, 3.0, -2.0)
    spans = [(centre - width / 2, centre + width / 2) for _, width, centre in placed]
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))
    assert spans[0][0] >= -2.0  # the first title does not reach the top strip
    lines = placed[0][0]  # the wrap follows the font of the active style
    assert len(lines) >= 2 and " ".join(lines) == "A very long title of the first group"
    rng = np.random.default_rng(4)
    sim, z, labels = _network(rng, 60, 3, 0.1, False)
    corr = pd.DataFrame(rng.uniform(-1, 1, (60, 5)), index=sim.index, columns=list("abcde"))
    groups = {
        "Clinical risk factors at the baseline visit": ["a"],
        "Lesion volumes": ["b", "c"],
        "Change over one year of treatment": ["d", "e"],
    }
    fig = plot_clustered_heatmap(
        sim.abs(), linkage=z, cluster_labels=labels, right=CorrPanel(corr, groups=groups)
    )
    assert _problems(fig) == []
    plt.close(fig)


def test_long_variable_names_push_the_legend_down() -> None:
    rng = np.random.default_rng(5)
    sim, z, labels = _network(rng, 80, 4, 0.1, False)
    long_name = "Change in the volume of the lesion rim over one year"
    corr = pd.DataFrame(
        rng.uniform(-1, 1, (80, 3)), index=sim.index, columns=["Age", "BMI", long_name]
    )
    fig = plot_clustered_heatmap(sim.abs(), linkage=z, cluster_labels=labels, right=corr)
    assert _problems(fig) == []
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel = [
        ax
        for ax in fig.axes
        if ax.get_xticklabels() and ax.get_xticklabels()[0].get_text() == "Age"
    ][0]
    lowest_name = min(t.get_window_extent(renderer).y0 for t in panel.get_xticklabels())
    legend_titles = [t for t in fig.texts if t.get_text() == "Correlation"]
    assert legend_titles[0].get_window_extent(renderer).y1 < lowest_name
    plt.close(fig)


def test_extreme_pages_and_inputs_warn_or_raise() -> None:
    rng = np.random.default_rng(6)
    sim, z, labels = _network(rng, 60, 3, 0.1, False)
    names = list(sim.index)
    zero = Bar(pd.Series(0.0, index=names), title="zero")
    fig = plot_clustered_heatmap(sim.abs(), linkage=z, bottom=[zero])
    assert [ax for ax in fig.axes if ax.containers][0].get_ylim() == (0.0, 1.0)
    plt.close(fig)
    corr = pd.DataFrame(rng.uniform(-1, 1, (60, 3)), index=names, columns=list("abc"))
    turned = CorrPanel(corr, align=pd.Series(-1.0, index=names))  # a Series needs no labels
    fig = plot_clustered_heatmap(sim.abs(), linkage=z, right=turned)
    panel = [ax for ax in fig.axes if ax.images and ax.images[0].get_array().shape == (60, 3)][0]
    order = [names[i] for i in leaves_list(z)]
    np.testing.assert_allclose(panel.images[0].get_array(), -corr.loc[order].to_numpy())
    plt.close(fig)
    wide = pd.DataFrame(0.1, index=names, columns=[f"v{i}" for i in range(40)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="no room for the heatmap"):
            plot_clustered_heatmap(sim.abs(), right=wide, page=60)
    with pytest.warns(UserWarning, match="heatmap is only"):
        fig = plot_clustered_heatmap(sim.abs(), right=wide.iloc[:, :24], page=(90, 200))
    plt.close(fig)
    with pytest.warns(UserWarning, match="needs .* mm of height"):
        fig = plot_clustered_heatmap(
            sim.abs(), linkage=z, cluster_labels=labels, right=corr, page=(180, 45),
            top=[Strip(labels.rename("A")), Strip(labels.rename("B"))],
        )  # fmt: skip
    plt.close(fig)


def test_a_short_colour_bar_keeps_its_ticks_and_its_title_apart() -> None:
    from matplotlib import colormaps

    from eigenradiomics import _heatmap_layout as hl

    cmap = colormaps["viridis"]
    full = hl.colorbar_block("Title", cmap, 0.0, 1.0)
    short = hl.colorbar_block("Title", cmap, 0.0, 1.0, length=hl.CBAR_MIN)
    assert len(full.ticks) == 5 and 2 <= len(short.ticks) < 5  # fewer ticks on a short bar
    one = hl.colorbar_block("Title", cmap, 0.5, 0.5)  # a scale of one value: no division by 0
    assert one.ticks and {round(t, 6) for t in one.ticks} == {0.5}
    title = "Aligned effect (SD per 1 unit A)"
    wrapped = hl.colorbar_block(title, cmap, -1.0, 1.0, length=hl.CBAR_MIN)
    assert wrapped.lines == ["Aligned effect", "(SD per 1 unit A)"]  # the unit on its own line
    both = hl.colorbar_block("|Spearman r| between features", cmap, 0.0, 1.0, length=hl.CBAR_MIN)
    assert both.lines == ["|Spearman r|", "between features"]  # two lines, the term kept whole
    assert hl.balanced_wrap("|Spearman r| between features", 20, bold=True)[0] == "|Spearman r|"
