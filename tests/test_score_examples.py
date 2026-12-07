"""Example images of the score extremes (synthetic scores and volumes only)."""

from __future__ import annotations

import sys
import types
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eigenradiomics import plot_example_gallery, select_examples
from eigenradiomics._colors import _distance, _oklab, _rgb, _views
from eigenradiomics.comparison import _labelled_ticks
from eigenradiomics.score_examples import CLASS_COLORS, PLAQUE_CLASSES
from tests.layout_checks import measure

PAD = -2048
SPACING = (0.4, 0.5, 0.8)  # anisotropic voxels (mm)


def ellipsoid(semi, spacing=SPACING, *, calcium=0.0, core=0.0, seed=0, padding=PAD):
    """A padded volume with one ellipsoid region (semi-axes in mm along the array axes).

    The region is fibrous (about 200 HU), with a low-attenuation core (about 0 HU)
    of relative radius *core* and a calcified end (about 700 HU) over the share
    *calcium* of the first axis.
    """
    rng = np.random.default_rng(seed)
    shape = [int(np.ceil(2 * s / d)) + 4 for s, d in zip(semi, spacing, strict=True)]
    grid = [(np.arange(n) - (n - 1) / 2) * d for n, d in zip(shape, spacing, strict=True)]
    x, y, z = np.meshgrid(*grid, indexing="ij")
    r = (x / semi[0]) ** 2 + (y / semi[1]) ** 2 + (z / semi[2]) ** 2
    hu = rng.normal(200, 30, shape)
    hu = np.where(r < core**2, rng.normal(0, 10, shape), hu)
    hu = np.where(x > semi[0] * (1 - 2 * calcium), rng.normal(700, 80, shape), hu)
    volume = np.full(shape, padding, dtype=np.int16)
    volume[r <= 1] = np.round(hu[r <= 1]).astype(np.int16)
    return volume


def _ranked(n=101):
    """One score with the values 0 to 100 (shuffled rows) and a second, reversed."""
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    index = pd.Index([f"s{i:03d}" for i in order])
    return pd.DataFrame({"Up": order.astype(float), "Down": (100 - order).astype(float)}, index)


def test_select_examples_takes_the_eligible_samples_nearest_the_quantiles() -> None:
    scores = _ranked()
    table = select_examples(scores, quantiles=(0.052, 0.948), n_typical=1)  # 5.2, 50 and 94.8
    assert list(table.columns) == [
        "score", "group", "rank", "sample", "value", "residual", "quantile",
    ]  # fmt: skip
    up = table[table["score"] == "Up"]
    assert list(up["group"]) == ["low"] * 3 + ["typical"] + ["high"] * 3
    assert list(up["value"]) == [4.0, 5.0, 6.0, 50.0, 94.0, 95.0, 96.0]  # low to high
    assert list(up["rank"]) == [3, 1, 2, 1, 2, 1, 3]  # 1 = nearest the quantile
    assert up["residual"].isna().all()
    assert np.allclose(up["quantile"], (up["value"] + 0.5) / 101)  # mid-rank quantiles
    eligible = pd.Series(scores.index != "s005", index=scores.index)
    up = select_examples(scores, quantiles=(0.052, 0.948), eligible=eligible)
    assert list(up.loc[up["score"] == "Up", "value"])[:3] == [4.0, 6.0, 7.0]  # 5 may not serve
    names = [f"s{i:03d}" for i in range(50)]
    partial = pd.Series([True, np.nan] * 25, index=names, dtype=object)  # s050 on: no flag
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # and no pandas warning
        part = select_examples(scores, n=2, mode="extremes", eligible=partial)
    assert list(part.loc[part["score"] == "Up", "value"]) == [0.0, 2.0, 46.0, 48.0]
    extremes = select_examples(scores, n=2, mode="extremes")
    assert list(extremes.loc[extremes["score"] == "Down", "value"]) == [0.0, 1.0, 99.0, 100.0]


def test_select_examples_uses_the_residual_after_the_covariates_except_plain_scores() -> None:
    rng = np.random.default_rng(3)
    n = 60
    index = pd.Index([f"p{i}" for i in range(n)])
    size = pd.Series(rng.normal(0, 2, n), index=index)
    own = pd.Series(rng.normal(0, 0.1, n), index=index)
    own["p7"], own["p9"] = -3.0, 3.0  # the clearest examples beyond size
    scores = pd.DataFrame({"Texture": 2 * size + own, "Size": size}, index=index)
    table = select_examples(scores, n=1, mode="extremes", covariates=size, plain=["Size"])
    texture = table[table["score"] == "Texture"].set_index("group")
    assert texture.loc["low", "sample"] == "p7" and texture.loc["high", "sample"] == "p9"
    assert texture.loc["low", "residual"] == pytest.approx(-3.0, abs=0.2)
    plain = table[table["score"] == "Size"].set_index("group")
    assert plain.loc["low", "sample"] == size.idxmin() and plain["residual"].isna().all()


def test_select_examples_warns_and_checks_its_input() -> None:
    scores = _ranked()
    eligible = pd.Series(False, index=scores.index)
    eligible[["s001", "s002"]] = True
    with pytest.warns(UserWarning) as record:
        table = select_examples(scores[["Up"]], eligible=eligible)
    assert [str(w.message).split(": ")[1] for w in record] == [
        "only 2 eligible samples for the low group of 3.",
        "only 0 eligible samples for the high group of 3.",
    ]
    assert list(table["sample"]) == ["s001", "s002"]  # both in the low group
    with pytest.raises(ValueError, match="mode"):
        select_examples(scores, mode="middle")
    with pytest.raises(ValueError, match="quantiles"):
        select_examples(scores, quantiles=(0.9, 0.1))
    with pytest.raises(ValueError, match="unique"):
        select_examples(pd.concat([scores, scores]))
    with pytest.raises(KeyError, match="plain"):
        select_examples(scores, plain=["Other"])


def _gallery_input():
    """Two scores with a low, a typical and a high sample each, and their volumes."""
    volumes = {
        "a": ellipsoid((3.0, 1.5, 1.0), calcium=0.0, core=0.6, seed=1),
        "b": ellipsoid((4.0, 2.0, 1.2), calcium=0.15, seed=2),
        "c": ellipsoid((6.0, 2.5, 1.5), calcium=0.35, seed=3),
        "d": ellipsoid((2.5, 2.0, 1.0), core=0.3, seed=4),
    }
    examples = pd.DataFrame(
        {
            "score": ["Calcium"] * 3 + ["Core"] * 3,
            "group": ["low", "typical", "high"] * 2,
            "sample": ["a", "b", "c", "c", "d", "a"],
            "value": [-1.62, 0.04, 1.91, -1.2, 0.3, 2.2],
        }
    )
    return examples, {sample: (volume, SPACING) for sample, volume in volumes.items()}


def _tiles(fig) -> list:
    return [ax for ax in fig.axes if ax.images]


def _bars_keep_off_the_regions(fig) -> int:
    """The count of fitted tiles with a scale bar; its label stays in the tile, off the regions."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    count = 0
    for ax in _tiles(fig):
        labels = [t for t in ax.texts if t.get_text().endswith(" mm")]
        assert len(labels) <= 1
        tile = ax.get_window_extent(renderer)
        for label in labels:
            box = label.get_window_extent(renderer)
            assert tile.x0 <= box.x0 and box.x1 <= tile.x1 and tile.y0 <= box.y0
            assert not any(box.overlaps(image.get_window_extent(renderer)) for image in ax.images)
        count += len(labels)
    return count


def _clean(fig) -> None:
    layout = measure(fig)
    assert layout.overlaps == [] and layout.cut == [] and layout.bands == []


def test_gallery_shows_the_broad_face_of_each_region_on_one_mm_scale() -> None:
    examples, images = _gallery_input()
    fig = plot_example_gallery(examples, images, groups={"Calcium": "M1", "Core": "M2"})
    width, height = fig.get_size_inches() * 25.4
    assert width <= 180.5 and height <= 170.5
    tiles = _tiles(fig)
    assert len(tiles) == 6
    x0, x1, y0, y1 = tiles[2].images[0].get_extent()  # sample c: semi-axes 6, 2.5 and 1.5 mm
    assert x1 - x0 == pytest.approx(12.0, abs=2 * SPACING[0]) and x1 - x0 > y1 - y0
    assert y1 - y0 == pytest.approx(5.0, abs=2 * SPACING[1])  # the broad face, long side across
    assert len({ax.get_xlim() for ax in tiles}) == 1  # one mm scale for all tiles
    texts = [t.get_text() for t in fig.texts]
    assert {"Low", "Typical", "High", "\N{MINUS SIGN}1.62", "1.91"} <= set(texts)
    assert any(t.endswith(" mm") for t in texts)  # the scale bar
    (bar,) = [ax for ax in fig.axes if ax.get_xlabel() == "CT value (HU)"]
    assert len(fig.patches) == 2  # the group swatches
    _clean(fig)
    plt.close(fig)


def test_gallery_classes_have_the_plaque_defaults_and_pass_the_colour_checks() -> None:
    examples, images = _gallery_input()
    fig = plot_example_gallery(examples, images, colors="classes", histogram=True)
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert legend == [label for label, _ in PLAQUE_CLASSES]
    drawn = np.ma.compressed(_tiles(fig)[2].images[0].get_array())
    assert set(np.unique(drawn)) <= {0.0, 1.0, 2.0, 3.0} and 3.0 in drawn  # c has calcium
    histograms = [ax for ax in fig.axes if ax.patches and not ax.images]
    assert len(histograms) == 6
    labelled = [ax for ax in histograms if any(t.get_text() for t in ax.get_xticklabels())]
    assert len(labelled) == 3  # the shared axis: tick labels under the last row only
    _clean(fig)
    plt.close(fig)
    lightness = _oklab(_rgb(list(CLASS_COLORS)))[:, 0]
    assert np.all(np.diff(lightness) >= 0.15)  # dark to light, apart in grey print
    views = _views(list(CLASS_COLORS))
    distances = _distance(views, views)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() >= 14.9  # for normal vision and the three colour-blind types


def test_gallery_histograms_keep_their_tick_labels_apart_on_small_tiles() -> None:
    examples, images = _gallery_input()
    fig = plot_example_gallery(examples, images, histogram=True, page=60)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    histograms = [ax for ax in fig.axes if ax.patches and not ax.images]
    for ax in histograms[-3:]:  # the last row has the tick labels
        boxes = sorted(
            (tick.label1.get_window_extent(renderer) for tick in _labelled_ticks(ax.xaxis)),
            key=lambda box: box.x0,
        )
        assert len(boxes) >= 2
        assert all(
            (b.x0 - a.x1) / fig.dpi * 25.4 >= 1.0 for a, b in zip(boxes, boxes[1:], strict=False)
        )
    plt.close(fig)


def test_gallery_wraps_subtitles_shows_the_selection_value_and_windows_the_pixels() -> None:
    examples, images = _gallery_input()
    examples["residual"] = [-0.8, 0.1, 0.9, np.nan, np.nan, np.nan]  # the second score is plain
    long = "higher: a long made-up subtitle that wraps onto two lines"  # 71 mm in one line
    fig = plot_example_gallery(
        examples,
        images,
        view="mean",
        histogram=True,
        groups={"Calcium": "M1", "Core": "M2"},
        subtitles={"Calcium": long},
    )
    texts = {t.get_text() for t in fig.texts}
    assert {"\N{MINUS SIGN}0.80", "0.10", "0.90", "\N{MINUS SIGN}1.20", "2.20"} <= texts
    assert "\N{MINUS SIGN}1.62" not in texts  # the residual chose the sample, not the score
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    parts = [t for t in fig.texts if t.get_color() == "0.25"]
    assert len(parts) == 2 and " ".join(t.get_text() for t in parts) == long
    widest = max(t.get_window_extent(renderer).width for t in parts) / fig.dpi * 25.4
    assert widest <= 180 / 4  # the names take a quarter of the page at most
    tiles = _tiles(fig)
    unique = [tiles[k] for k in (0, 1, 2, 4)]  # the samples a, b, c and d
    pixels = np.concatenate(
        [np.ma.compressed(im.get_array()) for ax in unique for im in ax.images]
    )
    low, high = np.percentile(pixels, [1, 99])
    norm = tiles[0].images[0].norm
    assert (norm.vmin, norm.vmax) == (np.floor(low / 10) * 10, np.ceil(high / 10) * 10)
    histograms = [ax for ax in fig.axes if ax.patches and not ax.images]
    assert histograms[0].get_xlim()[1] > norm.vmax  # the histograms keep all voxels
    _clean(fig)
    plt.close(fig)


def test_gallery_regions_masks_projections_and_fitted_tiles() -> None:
    big, small = ellipsoid((5.0, 2.0, 1.0), seed=5), ellipsoid((2.0, 1.5, 1.0), seed=6)
    plain = np.full((30, 20, 8), 50, dtype=np.int16)  # no padding: the mask gives the region
    mask = np.zeros(plain.shape, dtype=bool)
    mask[5:20, 5:12, 2:5] = True
    plain[mask] = 400
    examples = pd.DataFrame(
        {"score": ["S", "S"], "group": ["low", "high"], "sample": ["two", "masked"],
         "value": [-1.0, 1.0]}
    )  # fmt: skip
    images = {"two": [(small, SPACING), (big, SPACING)], "masked": (plain, SPACING)}
    masks = {"two": [small > PAD, big > PAD], "masked": mask}
    fig = plot_example_gallery(examples, images, masks=masks, regions=2, scale="fit", view="max")
    first, second = _tiles(fig)
    assert len(first.images) == 2  # two regions side by side, the larger first
    widths = [im.get_extent()[1] - im.get_extent()[0] for im in first.images]
    assert widths[0] > widths[1]
    assert len(second.images) == 1 and np.ma.compressed(second.images[0].get_array()).min() == 400
    assert first.get_xlim() != second.get_xlim()  # each tile fitted to its regions
    assert _bars_keep_off_the_regions(fig) == 2
    _clean(fig)
    plt.close(fig)
    fig = plot_example_gallery(examples, images, masks=masks)
    assert [len(ax.images) for ax in _tiles(fig)] == [1, 1]  # the largest region only
    plt.close(fig)
    sizes = [3.0, 3.0, 1.0, 3.0, 3.0]  # round regions; the small one needs a long bar label
    discs = {k: (ellipsoid((s, s, 0.8), seed=k), SPACING) for k, s in enumerate(sizes)}
    row = pd.DataFrame(
        {"score": ["S"] * 5, "group": ["low", "low", "typical", "high", "high"],
         "sample": list(range(5)), "value": [-2.0, -1.0, 0.0, 1.0, 2.0]}
    )  # fmt: skip
    with pytest.warns(UserWarning, match="does not fit in 1 of the 5 tiles"):
        fig = plot_example_gallery(row, discs, scale="fit", page=80)  # small tiles
    assert _bars_keep_off_the_regions(fig) == 4  # no room in the tile of the small region
    _clean(fig)
    plt.close(fig)


def test_a_long_title_wraps_to_a_narrow_gallery() -> None:
    _, images = _gallery_input()
    examples = pd.DataFrame(
        {"score": [f"Score {k}" for k in range(4) for _ in range(2)],
         "group": ["low", "high"] * 4, "sample": ["a", "c", "d", "b"] * 2,
         "value": [-1.0, 1.0] * 4}
    )  # fmt: skip
    title = (
        "Example images of the lowest and the highest samples of each score, "
        "from the low group on the left to the high group on the right"
    )
    fig = plot_example_gallery(examples, images, title=title)
    assert fig.get_size_inches()[0] * 25.4 < 100  # two tiles per row: a narrow figure
    (head,) = [t for t in fig.texts if t.get_text().startswith("Example images")]
    assert head.get_text().count("\n") >= 2  # three lines or more
    _clean(fig)  # no text past the edges
    plt.close(fig)


def test_gallery_reads_nifti_paths_with_nibabel(monkeypatch) -> None:
    volume = ellipsoid((3.0, 2.0, 1.0), seed=7)
    fake = types.ModuleType("nibabel")
    header = types.SimpleNamespace(get_zooms=lambda: (*SPACING, 1.0))
    fake.load = lambda path: types.SimpleNamespace(dataobj=volume[..., None], header=header)
    monkeypatch.setitem(sys.modules, "nibabel", fake)
    examples = pd.DataFrame({"score": ["S"], "group": ["low"], "sample": ["x"], "value": [0.5]})
    fig = plot_example_gallery(examples, {"x": "x.nii.gz"})
    assert len(_tiles(fig)) == 1
    plt.close(fig)
    monkeypatch.setitem(sys.modules, "nibabel", None)  # not installed
    with pytest.raises(ImportError, match="nibabel"):
        plot_example_gallery(examples, {"x": "x.nii.gz"})


def test_gallery_checks_its_input_and_warns_on_a_short_page() -> None:
    examples, images = _gallery_input()
    with pytest.raises(KeyError, match="no entry"):
        plot_example_gallery(examples, {"a": images["a"]})
    with pytest.raises(ValueError, match="view"):
        plot_example_gallery(examples, images, view="side")
    with pytest.raises(ValueError, match="regions"):
        plot_example_gallery(examples, images, regions=0)
    with pytest.raises(ValueError, match="empty"):
        plot_example_gallery(examples.iloc[:0], images)
    with pytest.warns(UserWarning, match="more than the 45 mm of the page"):
        fig = plot_example_gallery(examples, images, histogram=True, page=(180, 45))
    plt.close(fig)
