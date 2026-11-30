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
    compute_mediation_effects,
    compute_score_correlations,
    plot_clustered_heatmap,
    plot_mediation_geometry,
    plot_miami,
    plot_module_composition,
    plot_module_hubs,
    plot_module_trait_heatmap,
    plot_score_correlations,
    plot_volcano,
)
from tests.layout_checks import measure
from tests.test_feature_models import _volcano_result
from tests.test_mediation_figures import _modules, _trial
from tests.test_module_hubs import _case
from tests.test_plotting import _blocks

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


def test_miami_threshold_labels_cover_no_point() -> None:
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
