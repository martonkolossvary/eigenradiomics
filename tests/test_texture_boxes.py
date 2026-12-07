"""Synthetic texture boxes (made-up images only)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eigenradiomics import (
    PLAQUE_CLASSES,
    TEXTURE_CLASSES,
    describe_regions,
    make_texture_box,
    make_texture_boxes,
    plot_example_gallery,
    sample_texture_parameters,
    score_examples,
    search_texture_extremes,
    select_examples,
    texture_boxes,
)

MEANS = [mean for mean, _ in TEXTURE_CLASSES]


def toy_score(boxes):
    """Two toy scores: the mean and the SD of the values, in units of 100."""
    return describe_regions(boxes, classes=())[["Mean", "SD"]] / 100


def test_the_class_lists_are_at_the_top_level() -> None:
    assert PLAQUE_CLASSES is score_examples.PLAQUE_CLASSES
    assert TEXTURE_CLASSES is texture_boxes.TEXTURE_CLASSES  # the module, not a function


def test_a_box_has_its_class_shares_its_border_and_its_seed() -> None:
    box, spacing = make_texture_box(
        (6, 7, 8), (0.4, 0.5, 0.6), shares=[0.1, 0.2, 0.3, 0.4], noise=0.0, seed=5
    )
    assert box.shape == (10, 11, 12) and spacing == (0.4, 0.5, 0.6)
    inner = box[2:-2, 2:-2, 2:-2]
    outside = np.ones(box.shape, dtype=bool)
    outside[2:-2, 2:-2, 2:-2] = False
    assert (box[outside] == -2048).all()
    counts = [int((inner == mean).sum()) for mean in MEANS]
    assert counts == [34, 67, 101, 134]  # 336 voxels in the shares 0.1, 0.2, 0.3 and 0.4
    table = describe_regions({"b": (box, spacing)})  # one mean in each class of the gallery
    assert table.loc["b", "Volume (mm³)"] == pytest.approx(336 * 0.4 * 0.5 * 0.6)
    shares = table.loc["b", [label for label, _ in PLAQUE_CLASSES]].tolist()
    assert shares == pytest.approx([c / 336 for c in counts])
    again, _ = make_texture_box(
        (6, 7, 8), (0.4, 0.5, 0.6), shares=[0.1, 0.2, 0.3, 0.4], noise=0.0, seed=5
    )
    other, _ = make_texture_box(
        (6, 7, 8), (0.4, 0.5, 0.6), shares=[0.1, 0.2, 0.3, 0.4], noise=0.0, seed=6
    )
    assert np.array_equal(box, again) and not np.array_equal(box, other)
    flat, _ = make_texture_box((4, 4, 4), noise=0.0, border=1, padding=-1000.0)
    assert flat.shape == (6, 6, 6) and flat[0, 0, 0] == -1000.0
    assert [int((flat == mean).sum()) for mean in MEANS] == [16] * 4  # equal shares


def test_the_noise_is_in_units_of_the_class_sd_and_the_values_are_clipped() -> None:
    box, _ = make_texture_box((20, 20, 20), shares=[0, 0, 0, 1], noise=0.5, seed=1, border=0)
    assert box.std() == pytest.approx(0.5 * 200.0, rel=0.05)  # the class SD is 200
    assert np.array_equal(box, np.round(box))  # whole numbers
    clipped, _ = make_texture_box((20, 20, 20), noise=1.0, value_range=(10, 500), border=0)
    assert clipped.min() == 10 and clipped.max() == 500


def test_larger_patches_keep_neighbours_in_one_class() -> None:
    def same_neighbours(patch: float) -> float:
        box, _ = make_texture_box(
            (16, 16, 16), shares=[0.5, 0.5, 0, 0], patch=patch, noise=0.0, border=0, seed=2
        )
        return float(np.mean(box[1:] == box[:-1]))

    white, smooth, smoother = (same_neighbours(patch) for patch in (0.0, 1.0, 2.5))
    assert white == pytest.approx(0.5, abs=0.05)  # white noise: a coin flip
    assert white < smooth < smoother


def test_box_errors_name_the_problem() -> None:
    with pytest.raises(ValueError, match="3 values for 4 classes"):
        make_texture_box(shares=[0.5, 0.25, 0.25])
    with pytest.raises(ValueError, match="sum to 1"):
        make_texture_box(shares=[0.5, 0.5, 0.5, 0.5])


def test_sample_texture_parameters_draws_free_or_fixed_parameters() -> None:
    free = sample_texture_parameters(50, seed=3)
    shares = [f"share_{j}" for j in range(1, 5)]
    assert list(free.columns) == ["shape", *shares, "patch", "noise", "seed"]
    assert free.index.name == "box" and list(free.index) == list(range(50))
    assert (free[shares] >= 0).all().all()
    assert np.allclose(free[shares].sum(axis=1), 1.0)
    assert free["patch"].between(0.0, 2.5).all() and free["noise"].between(0.3, 1.5).all()
    assert (free["shape"] == (9, 9, 9)).all()
    pd.testing.assert_frame_equal(free, sample_texture_parameters(50, seed=3))
    assert not free[shares].equals(sample_texture_parameters(50, seed=4)[shares])

    fixed = sample_texture_parameters(20, shares=[0.1, 0.2, 0.3, 0.4], noise=0.8, seed=3)
    assert (fixed[shares] == [0.1, 0.2, 0.3, 0.4]).all().all()  # the composition stays
    assert fixed["patch"].nunique() == 20 and (fixed["noise"] == 0.8).all()
    three = sample_texture_parameters(5, n_classes=3, seed=3)
    assert [c for c in three if c.startswith("share_")] == ["share_1", "share_2", "share_3"]

    shapes = [(5, 5, 5), (7, 7, 7), (9, 9, 9)]
    series = sample_texture_parameters(2, shares=[0.25] * 4, shapes=shapes, seed=3)
    assert len(series) == 6 and list(series["shape"]) == shapes * 2
    for _, draw in series.groupby("seed", sort=False):  # one draw: the size only differs
        assert len(draw) == 3 and draw.drop(columns="shape").nunique().max() == 1
    with pytest.raises(ValueError, match="positive integer"):
        sample_texture_parameters(0)


def test_texture_boxes_make_the_box_of_each_row() -> None:
    parameters = sample_texture_parameters(3, seed=5)
    boxes = make_texture_boxes(parameters, border=1, value_range=(-50, 1500))
    assert list(boxes) == [0, 1, 2]
    for box, row in parameters.iterrows():
        expected = make_texture_box(
            row["shape"],
            shares=row[[f"share_{j}" for j in range(1, 5)]].to_numpy(dtype=float),
            patch=row["patch"],
            noise=row["noise"],
            seed=row["seed"],
            border=1,
            value_range=(-50, 1500),
        )
        assert np.array_equal(boxes[box][0], expected[0]) and boxes[box][1] == expected[1]
        assert boxes[box][0].shape == (11, 11, 11)


def test_the_search_scores_the_boxes_and_flags_the_usual_ones() -> None:
    parameters = sample_texture_parameters(40, seed=7)
    found = search_texture_extremes(parameters, toy_score)
    assert list(found.columns) == [*parameters.columns, "Mean", "SD", "within"]
    pd.testing.assert_frame_equal(found[parameters.columns], parameters)
    expected = toy_score(make_texture_boxes(parameters))
    pd.testing.assert_frame_equal(found[["Mean", "SD"]], expected, check_names=False)
    usual = found[["Mean", "SD"]].abs().le(2.0).all(axis=1)
    tight = search_texture_extremes(parameters, toy_score, keep_within=2.0)
    assert tight["within"].tolist() == usual.tolist() and 0 < usual.sum() < 40
    pd.testing.assert_frame_equal(search_texture_extremes(parameters, toy_score, n_jobs=3), found)

    def with_a_gap(boxes):
        scores = toy_score(boxes).clip(-1.0, 1.0)
        scores.loc[scores.index == 0, "SD"] = np.nan
        scores.loc[scores.index == 1, "Mean"] = -4.0  # on the limit
        return scores

    gap = search_texture_extremes(parameters, with_a_gap)
    assert not gap.loc[0, "within"]  # a missing score is not within
    assert gap.loc[1, "within"]  # the limit is within


def test_the_chosen_boxes_go_into_the_gallery() -> None:
    parameters = sample_texture_parameters(60, seed=8)
    found = search_texture_extremes(parameters, toy_score, keep_within=3.0)
    examples = select_examples(
        found[["Mean", "SD"]], mode="extremes", n=1, eligible=found["within"]
    )
    usual = found[found["within"]]
    low, high = examples.loc[examples["score"] == "Mean", "sample"].tolist()
    assert (low, high) == (usual["Mean"].idxmin(), usual["Mean"].idxmax())
    images = make_texture_boxes(parameters.loc[examples["sample"].unique()])
    fig = plot_example_gallery(examples, images, view="slice", colors="grey")
    assert len([ax for ax in fig.axes if ax.images]) == 4  # two scores, low and high
    plt.close(fig)
