"""Layout rules of the figures over sizes, pages, fonts and data (synthetic data only).

Each figure is measured at the save dpi (300) with :mod:`tests.layout_checks`:
the gap of a legend or a colour bar to the content, overlapping texts, texts
past the figure edge, white bands and the page size.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eigenradiomics import (
    Bar,
    ColorRows,
    CorrPanel,
    compute_mediation_effects,
    compute_score_correlations,
    plot_clustered_heatmap,
    plot_mediation_geometry,
    plot_miami,
    plot_module_composition,
    plot_module_hubs,
    plot_module_trait_heatmap,
    plot_rwas_manhattan,
    plot_score_correlations,
    plot_volcano,
)
from tests.layout_checks import measure
from tests.test_feature_models import _volcano_result
from tests.test_mediation_figures import _modules, _trial
from tests.test_module_hubs import _case
from tests.test_plotting import _blocks, _legend_entries, _legend_titles

GAP = 0.12 * 25.4  # the gap of every legend to its content, in mm


def _quiet(draw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return draw()


def _clean(fig, page: tuple[float, float | None] | None = None) -> None:
    """No overlap, no text past the figure edge, no white band; inside the page."""
    layout = measure(fig)
    assert layout.overlaps == [], layout.overlaps
    assert layout.cut == [], layout.cut
    assert layout.bands == [], layout.bands
    if page is not None:
        width, height = fig.get_size_inches() * 25.4
        assert width <= page[0] + 0.05
        if page[1] is not None:
            assert height <= page[1] + 0.05


def _gaps(fig) -> list[float]:
    return [gap for side, gap in measure(fig).legends if side in ("below", "right")]


def _mm(fig, pixels: float) -> float:
    return float(pixels) / fig.dpi * 25.4


@pytest.mark.parametrize("height", [3.2, 4.0, 5.5])
@pytest.mark.parametrize("panels", [1, 2, 3])
def test_volcano_legend_keeps_its_gap_at_every_size(height: float, panels: int) -> None:
    result = _volcano_result(n_tiers=panels)
    fig = _quiet(lambda: plot_volcano(result, figsize=(7.0, height)))
    assert _gaps(fig) == pytest.approx([GAP], abs=0.1)
    _clean(fig)
    plt.close(fig)


@pytest.mark.parametrize(
    ("n_modules", "options"),
    [
        (1, {}),
        (3, {"fontsize": 7}),
        (6, {}),
        (6, {"fontsize": 12}),
        (4, {"max_columns": 4}),
        (3, {"page": "a5-landscape"}),
        (6, {"figsize": (7.0, 12.0)}),
    ],
)
def test_module_hubs_fit_the_page_with_the_legend_under_the_x_label(n_modules, options) -> None:
    kme, labels, result = _case(n_modules=n_modules)
    fig = _quiet(lambda: plot_module_hubs(kme, labels, result, **options))
    assert _gaps(fig) == pytest.approx([GAP], abs=0.1)
    _clean(fig)
    width, height = fig.get_size_inches() * 25.4
    if "figsize" in options:  # a fixed page keeps its size
        assert (width, height) == pytest.approx(np.array(options["figsize"]) * 25.4)
    else:
        assert width <= {"a5-landscape": 210.0}.get(options.get("page"), 180.0) + 0.05
    plt.close(fig)


def test_module_hubs_wrap_long_titles_and_name_an_empty_input() -> None:
    kme, labels, result = _case(n_modules=6)
    long = {m: f"Module {m} of a very long descriptive name" for m in kme.columns}
    kme = kme.rename(columns=long)
    labels = labels.map(lambda v: long.get(v, v))
    fig = _quiet(lambda: plot_module_hubs(kme, labels, result, fontsize=12))
    _clean(fig)
    plt.close(fig)
    fig = plot_module_hubs(kme, labels.map(lambda v: "grey"), result)
    assert [t.get_text() for t in fig.texts] == ["No module to show."]
    plt.close(fig)


def _scores(k: int, n_vars: int, groups: int = 1, long: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    scores = pd.DataFrame(rng.normal(size=(80, k)), columns=[f"M{i + 1}" for i in range(k)])
    if not n_vars:
        return compute_score_correlations(scores)
    names = [f"V{j + 1}" for j in range(n_vars)]
    variables = pd.DataFrame(rng.normal(size=(80, n_vars)), columns=names)
    parts = np.array_split(np.arange(n_vars), groups)
    title = "Variables of a block with a long title" if long else "Block"
    blocks = {f"{title} {b + 1}": [names[j] for j in part] for b, part in enumerate(parts)}
    return compute_score_correlations(scores, variables, groups=blocks)


@pytest.mark.parametrize(
    ("k", "n_vars", "groups", "long", "options"),
    [
        (6, 4, 1, False, {}),
        (2, 1, 1, True, {}),
        (6, 6, 6, True, {}),
        (6, 4, 1, False, {"fontsize": 12}),
        (6, 0, 1, False, {"page": "a5-landscape"}),
        (6, 4, 1, False, {"score_block": "baseline"}),
    ],
)
def test_score_correlations_keep_the_band_gap_and_the_page(k, n_vars, groups, long, options):
    fig = _quiet(lambda: plot_score_correlations(_scores(k, n_vars, groups, long), **options))
    _clean(fig, (210.0, 148.0) if options.get("page") else (180.0, 170.0))
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    blocks = [ax for ax in fig.axes if ax.get_ylim()[0] > ax.get_ylim()[1]]
    bar = next(ax for ax in fig.axes if ax not in blocks)
    cells = min(ax.get_window_extent(renderer).y0 for ax in blocks)
    assert _mm(fig, cells - bar.get_tightbbox(renderer).y1) == pytest.approx(GAP, abs=0.1)
    plt.close(fig)


@pytest.fixture(scope="module")
def mediation():
    followup, exposure, mediator, baseline, covariates = _trial()
    many = pd.concat({f"o{k}": followup["up"] + 0.1 * k for k in range(6)}, axis=1)
    result = compute_mediation_effects(
        many,
        exposure,
        mediator,
        baseline=None,
        adjust_for=["age"],
        covariate_data=covariates,
        n_boot=20,
    )
    return many, exposure, mediator, covariates, result


@pytest.mark.parametrize(
    ("n", "options"),
    [
        (1, {}),
        (3, {"fontsize": 12, "page": "one-and-half"}),
        (5, {"panel_titles": {"o1": "A very long outcome title that has to wrap twice"}}),
        (6, {"max_columns": 2}),
        (3, {"figsize": (7.0, 12.0)}),
    ],
)
def test_mediation_geometry_rows_legend_and_texts_fit(mediation, n, options) -> None:
    many, exposure, mediator, covariates, result = mediation
    fig = _quiet(
        lambda: plot_mediation_geometry(
            many,
            exposure,
            mediator,
            adjust_for=["age"],
            covariate_data=covariates,
            result=result,
            outcomes=list(many.columns[:n]),
            **options,
        )
    )
    assert _gaps(fig) == pytest.approx([GAP], abs=0.1)
    _clean(fig)
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:  # the text of a panel stays inside it
        frame = ax.get_window_extent(renderer)
        for text in ax.texts:
            box = text.get_window_extent(renderer)
            assert box.x1 <= frame.x1 + 1 and box.y0 >= frame.y0 - 1
    plt.close(fig)


@pytest.mark.parametrize(
    ("strengths", "options"),
    [
        ((6.0,), {}),
        ((6.0, 0.0), {}),
        ((0.0, 0.0), {}),  # no signal: the threshold sets the scale
        ((6.0, 3.0, 1.0, 0.0), {}),
        ((6.0, 0.0), {"fontsize": 12, "page": "one-and-half"}),
        ((6.0, 0.0), {"figsize": (7.0, 10.0)}),
    ],
)
def test_miami_keeps_lines_names_and_legend_inside(strengths, options) -> None:
    groups, kme, track = _modules()
    tracks = {f"Track {k}": track(s) for k, s in enumerate(strengths)}
    fig = _quiet(lambda: plot_miami(tracks, groups, order=kme, **options))
    assert _gaps(fig) == pytest.approx([GAP], abs=0.1)
    _clean(fig)
    for ax in fig.axes:
        labels = [t for t in ax.texts if t.get_text().startswith("FDR")]
        assert all(t.get_visible() for t in labels)  # each threshold line keeps its label
        line = next(line for line in ax.get_lines() if line.get_linestyle() == "--")
        low, high = sorted(ax.get_ylim())
        assert low <= line.get_ydata()[0] <= high
    plt.close(fig)


def _heatmap_gap(fig) -> float:
    """From the lowest text or axes of the plots to the first row of the legend band."""
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    heat = max(fig.axes, key=lambda ax: ax.get_window_extent(renderer).width)
    titles = [
        t.get_window_extent(renderer).y1
        for t in fig.texts
        if t.get_fontweight() == "bold"
        and t.get_window_extent(renderer).y1 < heat.get_window_extent(renderer).y0
    ]
    top = max(titles)
    above = [box.y0 for ax in fig.axes if (box := ax.get_tightbbox(renderer)).y0 > top]
    return _mm(fig, min(above) - top)


@pytest.mark.parametrize("page", ["full", "one-and-half", (180, 100)])
def test_clustered_heatmap_legend_gap_and_side_margins(page) -> None:
    df, z, labels = _blocks(n_per=20)
    fig = _quiet(lambda: plot_clustered_heatmap(df, linkage=z, cluster_labels=labels, page=page))
    assert _heatmap_gap(fig) == pytest.approx(GAP, abs=0.12)
    width = fig.get_size_inches()[0] * 25.4
    if isinstance(page, tuple):
        assert width == pytest.approx(page[0])
    else:  # as wide as the parts: about 2 mm margins
        renderer = fig.canvas.get_renderer()
        left = min(ax.get_tightbbox(renderer).x0 for ax in fig.axes)
        assert _mm(fig, left) == pytest.approx(2.0, abs=0.6)
    plt.close(fig)


@pytest.mark.parametrize(
    ("n", "n_modules", "n_rows", "significant", "long_rows", "page"),
    [
        (30, 3, 1, "some", False, "full"),
        (150, 6, 5, "some", False, "full"),
        (150, 0, 5, "none", False, "one-and-half"),
        (300, 12, 8, "all", False, "a4-text"),
        (1000, 40, 8, "some", False, "full"),
        (150, 6, 3, "some", True, (180, 120)),
        (150, 6, 6, "none", True, "a5-landscape"),
    ],
)
def test_clustered_heatmap_with_colour_rows_keeps_the_gap_and_the_page(
    n, n_modules, n_rows, significant, long_rows, page
) -> None:
    from eigenradiomics._heatmap_layout import page_size
    from tests.test_heatmap_layout import _figure

    fig = _quiet(
        lambda: _figure(
            n=n,
            n_modules=n_modules,
            n_rows=n_rows,
            significant=significant,
            missing=True,
            long_rows=long_rows,
            page=page,
        )
    )
    width, limit, _ = page_size(page)
    _clean(fig, (width, limit))
    assert _heatmap_gap(fig) == pytest.approx(GAP, abs=0.12)
    titles = _legend_titles(fig)
    assert ("Bars" in titles) and ("Signed −log10 p" in titles)
    assert ("FDR ≥ 0.05" in _legend_entries(fig, "Signed −log10 p")) == (significant != "all")
    plt.close(fig)


def _legend_bars(fig) -> list:
    """The colour bars of the heatmap legend band (a gradient of 1 x 256), in block order."""
    return [ax for ax in fig.axes if ax.images and ax.images[0].get_array().shape[:2] == (1, 256)]


def _title_offsets(fig) -> list[float]:
    """The offset (mm) of each colour bar title from the centre of its bar, along the bar."""
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    offsets = []
    for ax in _legend_bars(fig):  # the heatmap: the bold text right above the bar
        bar = ax.get_window_extent(renderer)
        above = []
        for text in fig.texts:
            box = text.get_window_extent(renderer)
            overlaps = box.x0 < bar.x1 and box.x1 > bar.x0
            if text.get_fontweight() == "bold" and box.y0 >= bar.y1 - 1 and overlaps:
                above.append(box)
        title = min(above, key=lambda box: box.y0 - bar.y1)
        offsets.append(_mm(fig, (title.x0 + title.x1 - bar.x0 - bar.x1) / 2))
    for ax in [ax for ax in fig.axes if hasattr(ax, "_colorbar")]:  # a Matplotlib colour bar
        bar = ax.get_window_extent(renderer)
        if ax.title.get_text():  # its title over the bar
            title = ax.title.get_window_extent(renderer)
            offsets.append(_mm(fig, (title.x0 + title.x1 - bar.x0 - bar.x1) / 2))
        elif bar.height > bar.width:  # its label along a standing bar
            label = ax.yaxis.label.get_window_extent(renderer)
            offsets.append(_mm(fig, (label.y0 + label.y1 - bar.y0 - bar.y1) / 2))
        else:  # its label under a lying bar
            label = ax.xaxis.label.get_window_extent(renderer)
            offsets.append(_mm(fig, (label.x0 + label.x1 - bar.x0 - bar.x1) / 2))
    return offsets


def test_every_colour_bar_title_is_centred_on_its_bar() -> None:
    from tests.test_heatmap_layout import _figure

    rng = np.random.default_rng(4)
    heatmap = _quiet(lambda: _figure(n=150, n_rows=3))  # the |r|, rows and panel scales
    assert len(_legend_bars(heatmap)) == 3
    df, z, labels = _blocks(n_per=20)
    long_title = "A long title of the colour rows that has to wrap into two lines"
    rows = ColorRows(pd.DataFrame(rng.normal(size=(60, 2)), index=df.index), label=long_title)
    wrapped = _quiet(lambda: plot_clustered_heatmap(df, linkage=z, bottom=[rows]))
    titles = [t.get_text() for t in wrapped.texts if t.get_fontweight() == "bold"]
    assert long_title not in titles and any("\n" in t for t in titles)  # balanced lines
    r = pd.DataFrame(rng.uniform(-0.6, 0.6, (4, 3)), index=[f"M{i}" for i in range(4)])
    trait = _quiet(lambda: plot_module_trait_heatmap({"r": r, "p": r.abs(), "p_fdr": r.abs()}))
    result = _volcano_result(n_tiers=1)
    names = result.table["feature"].unique()
    corr = CorrPanel(pd.DataFrame(rng.uniform(-1, 1, (len(names), 2)), index=names))
    rwas = _quiet(lambda: plot_rwas_manhattan(result, corr_panel=corr))
    scores = _quiet(lambda: plot_score_correlations(_scores(6, 4)))
    for fig, count in ((heatmap, 3), (wrapped, 2), (trait, 1), (rwas, 1), (scores, 1)):
        offsets = _title_offsets(fig)
        assert len(offsets) == count and max(map(abs, offsets)) <= 0.05, offsets
        _clean(fig)
        plt.close(fig)


def test_two_row_tracks_keep_their_scales_together_with_one_pale_entry() -> None:
    from tests.test_heatmap_layout import _network

    rng = np.random.default_rng(11)
    n, rule = 540, "FDR ≥ 0.05"
    sim, z, labels = _network(rng, n, 6, 0.1, False)
    names = list(sim.index)
    p = pd.Series(np.abs(rng.normal(0, 2.5, n)), index=names)
    two = pd.DataFrame(rng.normal(0, 0.3, (n, 2)), index=names, columns=["Comparison 1", "Second"])
    one = pd.DataFrame(rng.normal(0, 0.2, (n, 1)), index=names, columns=["Comparison 3 (subset)"])
    columns = [f"Measure {chr(65 + k)}{' at baseline' if k % 3 == 0 else ''}" for k in range(13)]
    corr = pd.DataFrame(rng.uniform(-0.6, 0.6, (n, 13)), index=names, columns=columns)
    groups = {"First group": columns[:5], "Second group": columns[5:9], "Third group": columns[9:]}
    fig = _quiet(
        lambda: plot_clustered_heatmap(
            sim.abs(),
            linkage=z,
            cluster_labels=labels,
            bottom=[
                Bar(p, title="−log10 p", reference=1.3, significant=p > 1.3, fade_label=rule),
                ColorRows(
                    two, significant=two.abs() > 0.3, label="Aligned effect (SD)", fade_label=rule
                ),
                ColorRows(
                    one,
                    significant=one.abs() > 0.2,
                    label="Aligned effect (SD per 1 unit A)",
                    fade_label=rule,
                ),
            ],  # fmt: skip
            right=CorrPanel(corr, groups=groups, label="Aligned Spearman r"),
            colorbar_label="|Spearman r| at baseline",
            show_module_edges=True,
        )
    )
    _clean(fig, (180.0, 170.0))
    assert _heatmap_gap(fig) == pytest.approx(GAP, abs=0.12)
    renderer = fig.canvas.get_renderer()
    heat, first, second, panel = (ax.get_window_extent(renderer) for ax in _legend_bars(fig))
    assert first.y0 == pytest.approx(second.y0)  # the scales of the rows: one band row
    assert _mm(fig, second.x0 - first.x1) <= 12  # side by side, no block between them
    assert panel.y1 < second.y0 or panel.x0 > second.x1  # the panel scale after them
    assert [t.get_text() for t in fig.texts].count(rule) == 2  # one for bars, one for cells
    plt.close(fig)


@pytest.mark.parametrize(
    ("n_categories", "figsize"), [(3, None), (30, None), (30, (6.0, 2.0)), (3, (12.0, 2.0))]
)
def test_module_composition_legend_gap_and_tall_legends(n_categories, figsize) -> None:
    rng = np.random.default_rng(1)
    names = [f"f{i}" for i in range(300)]
    labels = pd.Series(rng.choice(["M1", "M2", "M3", "grey"], 300), index=names)
    families = pd.Series(
        [f"Category {k}" for k in rng.integers(0, n_categories, 300)], index=names, name="Group"
    )
    fig = _quiet(lambda: plot_module_composition(labels, families, figsize=figsize))
    ax = fig.axes[0]
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box, frame = ax.get_legend().get_window_extent(renderer), ax.get_window_extent(renderer)
    assert _mm(fig, box.x0 - frame.x1) == pytest.approx(GAP, abs=0.05)
    assert measure(fig).overlaps == []
    plt.close(fig)


@pytest.mark.parametrize(("n_rows", "n_cols"), [(1, 1), (6, 4), (2, 12)])
def test_trait_heatmap_colour_bar_next_to_the_cells(n_rows, n_cols) -> None:
    rng = np.random.default_rng(2)
    rows = [f"M{i}" for i in range(n_rows)]
    cols = [f"V{j}" for j in range(n_cols)]
    r = pd.DataFrame(rng.uniform(-0.6, 0.6, (n_rows, n_cols)), index=rows, columns=cols)
    p = pd.DataFrame(rng.uniform(0, 0.2, (n_rows, n_cols)), index=rows, columns=cols)
    fig = _quiet(lambda: plot_module_trait_heatmap({"r": r, "p": p, "p_fdr": p}))
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    cells, bar = fig.axes[0].get_window_extent(renderer), fig.axes[-1].get_window_extent(renderer)
    assert _mm(fig, bar.x0 - cells.x1) == pytest.approx(GAP, abs=0.05)
    assert _mm(fig, bar.height) == pytest.approx(_mm(fig, cells.height), abs=0.05)
    assert not any(line.get_visible() for line in fig.axes[0].get_xgridlines())
    plt.close(fig)


@pytest.mark.parametrize(("n_tiers", "figsize"), [(1, None), (4, None), (3, (7.0, 2.0))])
def test_forest_keeps_the_tiers_in_one_block_and_warns_on_short_rows(n_tiers, figsize) -> None:
    from eigenradiomics import plot_forest
    from tests.legend_cases import legend_cells, together

    result = _volcano_result(n_tiers=n_tiers, n_features=30)
    if figsize is None:
        fig = _quiet(lambda: plot_forest(result, top=30))
        _clean(fig)
    else:
        with pytest.warns(UserWarning, match="lower than their names"):
            fig = plot_forest(result, top=30, figsize=figsize)
    assert _gaps(fig) == pytest.approx([GAP], abs=0.1)
    if n_tiers > 1:
        cells = legend_cells(fig)
        assert together(cells, list(cells))  # one row, or one column
    plt.close(fig)


@pytest.mark.parametrize(("n_results", "figsize"), [(3, None), (5, None), (3, (7.0, 3.0))])
def test_upset_legend_fits_the_width_a_fixed_gap_under_the_dots(n_results, figsize) -> None:
    from eigenradiomics import plot_significance_upset
    from tests.test_comparison import _synthetic

    results = _synthetic(n_results=n_results, n_families=2)
    tiers = ["M3"]
    fig = _quiet(lambda: plot_significance_upset(results, tiers, figsize=figsize))
    size = fig.get_size_inches().copy()
    assert _gaps(fig) == pytest.approx([GAP], abs=0.1)
    _clean(fig)
    assert list(fig.get_size_inches()) == pytest.approx(list(size))  # the size stays
    plt.close(fig)


# The faults found in real use of the first fixes, rebuilt with synthetic text
# of the same lengths.
LONG_MEDIATOR = "Tissue volume change, adjusted (log ratio)"  # 42 characters
SHORT_MEDIATOR = "Marker fall, adjusted (mmol/L)"


@pytest.mark.parametrize("n", [3, 6])
@pytest.mark.parametrize("label", [LONG_MEDIATOR, SHORT_MEDIATOR])
def test_geometry_mediator_titles_wrap_inside_the_figure(mediation, n, label) -> None:
    from tests.layout_checks import lone_words

    many, exposure, mediator, covariates, result = mediation
    fig = _quiet(
        lambda: plot_mediation_geometry(
            many,
            exposure,
            mediator,
            adjust_for=["age"],
            covariate_data=covariates,
            result=result,
            outcomes=list(many.columns[:n]),
            mediator_label=label,
        )
    )
    _clean(fig)
    assert lone_words(fig) == []
    plt.close(fig)


def test_geometry_legend_rows_are_balanced_with_one_line_spacing(mediation) -> None:
    from tests.legend_cases import legend_cells, together

    many, exposure, mediator, covariates, result = mediation
    fig = _quiet(
        lambda: plot_mediation_geometry(
            many,
            exposure,
            mediator,
            adjust_for=["age"],
            covariate_data=covariates,
            result=result,
            outcomes=list(many.columns[:6]),
        )
    )
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    cells = legend_cells(fig)  # {entry: (column, row)}
    columns = {column for column, _ in cells.values()}
    assert len(columns) in (2, 4)  # four blocks in one row, or two rows of two blocks
    names = list(cells)
    assert all(together(cells, block) for block in (names[0:2], names[2:4], names[4:6]))
    texts = {t.get_text(): t for t in fig.legends[0].get_texts()}
    for column in columns:  # one line spacing down each column: no blank row
        centres = sorted(
            (
                sum(texts[name].get_window_extent(renderer).intervaly) / 2
                for name, (c, _) in cells.items()
                if c == column
            ),
            reverse=True,
        )
        if len(centres) > 2:
            assert np.ptp(np.diff(centres)) <= 2  # pixels
    plt.close(fig)


def test_score_correlation_block_titles_share_one_line() -> None:
    rng = np.random.default_rng(3)
    scores = pd.DataFrame(rng.normal(size=(80, 6)), columns=[f"S{i}" for i in range(6)])
    lengths = [2, 4, 6, 8, 10, 12, 17, 3, 5, 9, 14, 7, 16]  # rotated names of 2 to 17 letters
    names = [chr(97 + i) + "x" * (length - 1) for i, length in enumerate(lengths)]
    variables = pd.DataFrame(rng.normal(size=(80, len(names))), columns=names)
    groups = {"Clinical": names[:7], "Volumes": names[7:11], "Change": names[11:]}
    table = compute_score_correlations(scores, variables, groups=groups)
    fig = _quiet(lambda: plot_score_correlations(table, score_title="Module scores"))
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bottoms = [t.get_window_extent(renderer).y0 for t in fig.texts if t.get_fontweight() == "bold"]
    assert len(bottoms) == 4 and np.ptp(bottoms) < 1.0  # pixels: one line for all titles
    _clean(fig, (180.0, 170.0))
    plt.close(fig)


def test_composition_legend_gap_counts_from_the_count_labels() -> None:
    from tests.layout_checks import axes_legend_gaps

    rng = np.random.default_rng(1)
    names = [f"f{i}" for i in range(300)]
    labels = pd.Series(rng.choice(["M1", "M2", "M3", "grey"], 300), index=names)
    families = pd.Series([f"Category {k}" for k in rng.integers(0, 3, 300)], index=names)
    fig = _quiet(lambda: plot_module_composition(labels, families))
    ((side, gap),) = axes_legend_gaps(fig)
    assert side == "right" and gap == pytest.approx(GAP, abs=0.1)
    plt.close(fig)


def _named_tiers(names: list[str]):
    from eigenradiomics import FeatureAssociationResult

    result = _volcano_result(n_tiers=len(names))
    table = result.table.assign(
        model=result.table["model"].map(dict(zip(result.tiers, names, strict=True)))
    )
    return FeatureAssociationResult(table=table, outcome_type=result.outcome_type, tiers=names)


def test_volcano_titles_use_the_room_beside_them_and_keep_one_row_alike() -> None:
    from tests.layout_checks import lone_words

    names = ["Model 1: base", "Model 2: + clinical factors", "Model 3: + tissue volume"]
    fig = _quiet(
        lambda: plot_volcano(
            _named_tiers(names),
            square=True,
            figsize=(180 / 25.4, 3.2),
            fontsize=11,
            x_label="Difference at follow-up (SD)",
        )
    )
    from eigenradiomics._plotting import _font_settings

    if _font_settings()["mathtext.rm"] in ("Arial", "Liberation Sans"):  # the widths of Arial
        titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
        assert titles == names  # each fits beside its neighbours on one line
        assert all("\n" not in ax.xaxis.label.get_text() for ax in fig.axes)
    assert lone_words(fig) == []
    _clean(fig)
    plt.close(fig)


def test_volcano_grid_titles_keep_their_breaks_without_lone_words() -> None:
    from eigenradiomics import plot_volcano_grid
    from tests.layout_checks import lone_words
    from tests.test_comparison import _synthetic

    first, second = _synthetic(n_results=2, n_families=2).values()
    results = {
        "Primary\nAgents continued vs none": first,
        "Secondary\nTest arm vs usual care": second,
    }
    fig = _quiet(lambda: plot_volcano_grid(results, ["M3"], fontsize=11))
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == list(results)  # they fit their panels: the explicit break only
    assert lone_words(fig) == []
    _clean(fig)
    plt.close(fig)


@pytest.fixture
def bundled_font(monkeypatch):
    """The font that ships with matplotlib, so that a test runs alike on every machine."""
    import eigenradiomics._plotting as plotting

    monkeypatch.setattr(plotting, "_SANS", ("DejaVu Sans",))


def test_miami_threshold_labels_cover_no_point(bundled_font) -> None:
    from tests.layout_checks import line_label_points

    groups, kme, track = _modules()
    for strengths in ((6.0, 3.0), (2.0,), (6.0, 3.0, 1.0)):
        tracks = {f"Track {k}": track(s) for k, s in enumerate(strengths)}
        fig = _quiet(lambda tracks=tracks: plot_miami(tracks, groups, order=kme))
        assert line_label_points(fig) == []
        plt.close(fig)


def test_the_corner_rule_is_the_same_in_every_figure_of_a_series() -> None:
    from eigenradiomics import FeatureAssociationResult

    base = _volcano_result(n_tiers=1)
    zeros = []
    for scale in (0.3, 1.0, 4.0):  # other effect ranges, other x tick labels
        table = base.table.assign(coef=base.table["coef"] * scale)
        result = FeatureAssociationResult(table=table, outcome_type="continuous", tiers=base.tiers)
        fig = _quiet(lambda result=result: plot_volcano(result, square=True))
        fig.canvas.draw()
        ax = next(ax for ax in fig.axes if ax.get_title())
        ticks = dict(
            zip(ax.get_yticks(), (t.get_text() for t in ax.get_yticklabels()), strict=False)
        )
        zeros.append(ticks.get(0.0))
        plt.close(fig)
    assert zeros == ["", "", ""]  # the y label 0 goes in every figure


def _font_families(path) -> set[str]:
    """The font families in a saved PDF (a subset tag and the style part dropped)."""
    import re

    families = set()
    for name in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_]+)", path.read_bytes()):
        plain = re.sub(r"^[A-Z]{6}\+", "", name.decode())
        families.add(re.sub(r"MT$", "", re.split(r"[-,]", plain)[0]))
    return families


def _figures(data) -> dict:
    from eigenradiomics import (
        plot_forest,
        plot_mediation_qq,
        plot_mediation_summary,
        plot_significance_upset,
        plot_volcano_grid,
    )
    from tests.test_comparison import _synthetic

    many, exposure, mediator, covariates, result = data
    groups, kme, track = _modules()
    hubs = _case(n_modules=3)
    df, z, labels = _blocks()
    names = [f"f{i}" for i in range(60)]
    rng = np.random.default_rng(5)
    members = pd.Series(rng.choice(["M1", "M2", "grey"], 60), index=names)
    families = pd.Series([f"Category {k}" for k in rng.integers(0, 3, 60)], index=names)
    r = pd.DataFrame(rng.uniform(-0.5, 0.5, (3, 3)), index=["A", "B", "C"], columns=list("xyz"))
    return {
        "volcano": lambda: plot_volcano(_volcano_result(n_tiers=2)),
        "volcano grid": lambda: plot_volcano_grid(_synthetic(n_results=2), ["M3"]),
        "forest": lambda: plot_forest(_volcano_result(n_tiers=2)),
        "upset": lambda: plot_significance_upset(_synthetic(), ["M3"]),
        "hubs": lambda: plot_module_hubs(*hubs),
        "score correlations": lambda: plot_score_correlations(_scores(4, 3)),
        "geometry": lambda: plot_mediation_geometry(
            many,
            exposure,
            mediator,
            adjust_for=["age"],
            covariate_data=covariates,
            outcomes=list(many.columns[:2]),
        ),
        "summary": lambda: plot_mediation_summary({"Set 1": result}, summary_group="all"),
        "qq": lambda: plot_mediation_qq({"Set 1": result}),
        "miami": lambda: plot_miami({"Track": track(4.0)}, groups, order=kme),
        "clustered heatmap": lambda: plot_clustered_heatmap(df, linkage=z, cluster_labels=labels),
        "composition": lambda: plot_module_composition(members, families),
        "trait heatmap": lambda: plot_module_trait_heatmap(
            {"r": r, "p": r.abs(), "p_fdr": r.abs()}
        ),
    }


FIGURE_NAMES = [
    "volcano",
    "volcano grid",
    "forest",
    "upset",
    "hubs",
    "score correlations",
    "geometry",
    "summary",
    "qq",
    "miami",
    "clustered heatmap",
    "composition",
    "trait heatmap",
]


@pytest.mark.parametrize("name", FIGURE_NAMES)
def test_every_figure_draws_one_font_family_math_text_included(mediation, name, tmp_path):
    from eigenradiomics._plotting import _font_settings

    build = _figures(mediation)[name]
    matplotlib.rcdefaults()  # each figure sets its own fonts
    fig = _quiet(build)
    path = tmp_path / "figure.pdf"
    fig.savefig(path)
    assert _font_families(path) == {_font_settings()["mathtext.rm"].replace(" ", "")}
    plt.close(fig)


def test_geometry_rows_take_the_room_of_their_own_titles(mediation) -> None:
    from eigenradiomics import module_color_map

    many, exposure, mediator, covariates, result = mediation
    lengths = [22, 30, 36, 36, 70, 44]  # row 1 on one line; row 2 wraps
    words = "Outcome of a long descriptive name for the panel title with many more words here"
    titles = {o: (words * 2)[:n].strip() for o, n in zip(many.columns, lengths, strict=True)}
    fig = _quiet(
        lambda: plot_mediation_geometry(
            many,
            exposure,
            mediator,
            adjust_for=["age"],
            covariate_data=covariates,
            panel_titles=titles,
            panel_colors=module_color_map(list(many.columns)),
        )
    )
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panels = [ax for ax in fig.axes if ax.get_title()]
    for ax in panels:  # the colour strip right above the title, in both rows
        frame = ax.get_window_extent(renderer)
        above = [
            o.get_window_extent(renderer)
            for o in fig.axes
            if abs(o.get_window_extent(renderer).x0 - frame.x0) < 1
            and o.get_window_extent(renderer).y0 > frame.y1
        ]
        strip = min(above, key=lambda box: box.y0)
        assert _mm(fig, strip.y0 - ax.title.get_window_extent(renderer).y1) < 1.5
    plt.close(fig)


def test_no_wrapped_line_ends_with_a_sign() -> None:
    from tests.layout_checks import lone_words

    names = ["Model 1: baseline value", "Model 2: + clinical factors", "Model 3: + tissue volume"]
    fig = _quiet(
        lambda: plot_volcano(
            _named_tiers(names), square=True, figsize=(130 / 25.4, 3.0), fontsize=11
        )
    )
    lines = [line for ax in fig.axes for line in ax.get_title().split("\n") if line]
    assert any("\n" in ax.get_title() for ax in fig.axes)  # narrow panels: the titles wrap
    assert all(any(char.isalnum() for char in line.split()[-1]) for line in lines)
    assert lone_words(fig) == []
    plt.close(fig)


# Phase 2: the other figures over their hard cases (synthetic data).


def test_hub_names_stay_in_the_panel_at_any_data_scale() -> None:
    from eigenradiomics import plot_hub_significance

    rng = np.random.default_rng(6)
    names = [f"f{i}" for i in range(40)]
    kme = pd.DataFrame({"blue": rng.uniform(0.6, 1.0, 40)}, index=names)
    labels = pd.Series("blue", index=names)
    for scale in (1e-4, 1.0, 10.0):
        significance = pd.Series(rng.uniform(0, 1, 40) * scale, index=names)
        fig = _quiet(
            lambda significance=significance: plot_hub_significance(
                kme, significance, labels, target_cluster="blue", top_n_labels=8
            )
        )
        _clean(fig)
        from matplotlib.text import Text

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        frame = fig.axes[0].get_window_extent(renderer)
        for name in fig.axes[0].texts[:8]:
            box = Text.get_window_extent(name, renderer)
            assert frame.x0 - 1 <= box.x0 and box.x1 <= frame.x1 + 1
        plt.close(fig)


@pytest.mark.parametrize("n_categories", [3, 12, 30])
def test_eigengene_profile_categories_never_touch(n_categories) -> None:
    from eigenradiomics import plot_eigengene_profiles

    rng = np.random.default_rng(7)
    eigengenes = pd.DataFrame({"ME_blue": rng.normal(size=120)})
    labels = [f"Category {k} with a long label" for k in range(n_categories)]
    trait = pd.Series([labels[k % n_categories] for k in range(120)])
    fig = _quiet(lambda: plot_eigengene_profiles(eigengenes, trait, trait_name="Group"))
    _clean(fig)
    plt.close(fig)


@pytest.mark.parametrize(
    ("n_features", "n_families", "figsize"),
    [(30, 3, None), (60, 30, None), (50, 3, (4.0, 3.0)), (30, 10, (7.09, 12.0))],
)
def test_synteny_legends_fit_and_names_never_touch(n_features, n_families, figsize) -> None:
    from eigenradiomics.plotting import plot_reproducibility_synteny

    rng = np.random.default_rng(8)
    features = [f"f{i}" for i in range(n_features)]
    table = pd.DataFrame({"feature": features, "icc": rng.uniform(0.2, 1.0, n_features)})
    catalog = pd.DataFrame(
        {"feature": features, "family": [f"family{k % n_families}" for k in range(n_features)]}
    )
    fig = _quiet(lambda: plot_reproducibility_synteny(table, catalog=catalog, figsize=figsize))
    _clean(fig)
    plt.close(fig)


def test_rwas_manhattan_family_names_never_touch() -> None:
    from eigenradiomics import FeatureAssociationResult
    from eigenradiomics.feature_models import plot_rwas_manhattan

    rng = np.random.default_rng(9)
    sizes = {"Morphology": 3, "Intensity": 4, "Texture": 400, "Histogram": 2}
    families = [family for family, size in sizes.items() for _ in range(size)]
    n = len(families)
    p = rng.uniform(0, 1, n) ** 3
    table = pd.DataFrame(
        {
            "model": "M1",
            "feature": [f"f{i}" for i in range(n)],
            "status": "ok",
            "coef": rng.normal(size=n),
            "p_value": p,
            "p_fdr": np.minimum(p * n, 1.0),
            "family_group": families,
        }
    )
    result = FeatureAssociationResult(table=table, outcome_type="continuous", tiers=["M1"])
    fig = _quiet(lambda: plot_rwas_manhattan(result, figsize=(5.0, 3.0)))
    _clean(fig)
    plt.close(fig)


@pytest.mark.parametrize("figsize", [None, (3.0, 2.0)])
def test_mediation_qq_corner_and_small_figures(mediation, figsize) -> None:
    from eigenradiomics import plot_mediation_qq

    result = mediation[-1]
    fig = _quiet(lambda: plot_mediation_qq({"Set 1": result, "Set 2": result}, figsize=figsize))
    _clean(fig)
    plt.close(fig)


def test_mediation_summary_notes_stay_in_their_panel(mediation) -> None:
    from eigenradiomics import plot_mediation_summary

    result = mediation[-1]
    fig = _quiet(lambda: plot_mediation_summary({"Set 1": result}, figsize=(6.0, 4.0)))
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        frame = ax.get_window_extent(renderer)
        for text in ax.texts:
            if text.get_transform() is ax.transAxes and text.get_visible():
                box = text.get_window_extent(renderer)
                assert frame.x0 - 1 <= box.x0 and box.x1 <= frame.x1 + 1
    assert _gaps(fig) == pytest.approx([GAP], abs=0.1)
    plt.close(fig)


def test_batch_legend_moves_under_the_panels_when_too_big() -> None:
    from eigenradiomics.plotting import plot_batch_distributions

    rng = np.random.default_rng(10)
    names = [f"Scanner_Vendor_Model_Site_{k}_with_a_long_name" for k in range(20)]
    batches = pd.Series([names[k % 20] for k in range(400)])
    before = pd.DataFrame({"f0": rng.normal(size=400) + batches.factorize()[0] * 0.1})
    after = before - before.groupby(batches.to_numpy()).transform("mean")
    fig = _quiet(lambda: plot_batch_distributions(before, after, batches, feature_name="f0"))
    assert _gaps(fig) == pytest.approx([GAP], abs=0.1)
    _clean(fig)
    plt.close(fig)


def test_flow_diagram_wraps_by_the_drawn_width() -> None:
    from eigenradiomics import plot_flow_diagram

    wide = "WWW MMM 0000 WWWW MMMM 00000 WWWWW MMMMM 000000"
    fig = _quiet(
        lambda: plot_flow_diagram(
            [(f"1000 PATIENTS {wide}", f"100 LEFT OUT {wide}"), "900 PATIENTS"],
            {"A BRANCH HEADING OF WIDE CAPITALS AND 0000": ["400 PATIENTS"], "B": ["500"]},
            title=f"A LONG TITLE OF WIDE CAPITALS {wide} {wide}",
        )
    )
    _clean(fig)
    plt.close(fig)


def test_composition_codes_fit_narrow_segments() -> None:
    sizes = {"firstorder": 30, "shape": 14, "glcm": 12, "glrlm": 10, "glszm": 10}
    sizes |= {"gldzm": 7, "ngtdm": 6, "ngldm": 6, "gldm": 5}  # four segments of 5% to 7%
    families = [family for family, size in sizes.items() for _ in range(size)]
    names = [f"f{i}" for i in range(len(families))]
    labels = pd.Series("M1", index=names)
    categories = pd.Series(families, index=names, name="Family")
    fig = _quiet(lambda: plot_module_composition(labels, categories))
    assert round(fig.get_size_inches()[0] * 25.4) in range(150, 154)
    codes = [t for t in fig.axes[0].texts if not t.get_text().startswith(" ")]
    assert len(codes) >= 8  # every texture family carries its code, flat or upright
    assert measure(fig).overlaps == []
    plt.close(fig)


@pytest.mark.parametrize("n_cols", [4, 40])
def test_trait_heatmap_fits_a_full_page(n_cols) -> None:
    rng = np.random.default_rng(11)
    rows = [f"M{i}" for i in range(6)]
    cols = [f"V{j}" for j in range(n_cols)]
    r = pd.DataFrame(rng.uniform(-0.6, 0.6, (6, n_cols)), index=rows, columns=cols)
    p = pd.DataFrame(rng.uniform(0, 0.2, (6, n_cols)), index=rows, columns=cols)
    fig = _quiet(lambda: plot_module_trait_heatmap({"r": r, "p": p, "p_fdr": p}))
    width, height = fig.get_size_inches() * 25.4
    assert width <= 180.5 and height <= 170.5
    assert measure(fig).overlaps == []  # values that do not fit their cell shrink or go
    plt.close(fig)


def test_upset_y_title_clear_of_the_set_labels_at_a_small_size() -> None:
    from eigenradiomics import plot_significance_upset
    from tests.test_comparison import _synthetic

    fig = _quiet(lambda: plot_significance_upset(_synthetic(), ["M3"], figsize=(3.5, 2.5)))
    assert measure(fig).overlaps == []
    plt.close(fig)


def test_overview_wraps_never_change_the_pair_grid() -> None:
    from eigenradiomics import FeatureAssociationResult, plot_agreement_overview

    rng = np.random.default_rng(12)
    n = 120
    features = [f"f{i}" for i in range(n)]
    groups = np.array(["Intensity", "Texture", "Morphology"])[np.arange(n) % 3]

    def result(scale: float) -> FeatureAssociationResult:  # x about -0.5 to 0.5, y -0.2 to 0.2
        coef = rng.normal(0, scale, n)
        p = np.clip(rng.uniform(0, 1, n) ** 3, 1e-12, 1)
        table = pd.DataFrame(
            {
                "model": "M3",
                "feature": features,
                "status": "ok",
                "coef": coef,
                "effect": coef,
                "effect_name": "beta",
                "se": 0.05,
                "ci_low": coef - 0.1,
                "ci_high": coef + 0.1,
                "p_value": p,
                "p_fdr": np.minimum(p * n, 1),
                "family_group": groups,
            }
        )
        return FeatureAssociationResult(table=table, outcome_type="continuous", tiers=["M3"])

    results = {"Whole": result(0.25), "Shell": result(0.2), "Core": result(0.08)}
    axis = {name: "Lipid reduction\n(SD per 1 mmol/L)" for name in results}  # 15 and 17
    fig = _quiet(
        lambda: plot_agreement_overview(
            results,
            "M3",
            axis_labels=axis,
            color_by="family_group",
            marker_by="family_group",
            fontsize=11,
            page="full",
        )
    )
    pairs = [ax for ax in fig.axes if " vs " in ax.get_title().replace("\n", " ")]
    assert len(pairs) == 3 and len({round(ax.get_position().y0, 3) for ax in pairs}) == 1
    assert all(ax.get_ylabel() == "Lipid reduction\n(SD per 1 mmol/L)" for ax in pairs)
    layout = measure(fig)
    assert layout.bands == [] and layout.overlaps == []
    plt.close(fig)
