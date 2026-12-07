"""Plain measures of the image regions (synthetic images only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eigenradiomics import compute_score_correlations, describe_regions
from eigenradiomics.score_examples import PLAQUE_CLASSES

PAD = -2048.0
LABELS = [label for label, _ in PLAQUE_CLASSES]
# Two values on each side of the lowest value of each class (30, 131 and 351).
VALUES = [-50.0, 29.0, 30.0, 130.0, 130.5, 131.0, 350.0, 350.5, 351.0, 1200.0]


def line(values, spacing=(0.5, 0.5, 0.8)):
    """An (array, spacing) image with the values in one row of voxels, padding around it."""
    array = np.full((3, 3, len(values) + 2), PAD)
    array[1, 1, 1:-1] = values
    return array, spacing


def spots():
    """An image with a soft layer and three dense parts of 8, 1 and 2 voxels of 0.125 mm³.

    The two voxels of the third part touch at a corner only: one part with
    26-connectivity.
    """
    array = np.full((8, 8, 8), PAD)
    array[0] = 100.0  # 64 soft voxels
    array[1, 0] = 0.0  # 8 soft voxels below 30
    array[1, 7] = 200.0  # 8 soft voxels from 131 to 350
    array[2:4, 2:4, 2:4] = 1200.0  # the first part: 8 dense voxels, 6 of them at 800 or more
    array[2, 2, 2:4] = 500.0
    array[6, 6, 6] = 400.0  # the second part
    array[6, 0, 0], array[7, 1, 1] = 800.0, 600.0  # the third part
    return array, (0.5, 0.5, 0.5)


def test_the_measures_of_a_region_are_its_volume_values_and_class_shares() -> None:
    table = describe_regions({"a": line(VALUES)})
    assert list(table.columns) == ["Volume (mm³)", "Mean", "SD", "Median", *LABELS]
    assert table.index.tolist() == ["a"]
    row = table.loc["a"]
    assert row["Volume (mm³)"] == pytest.approx(10 * 0.5 * 0.5 * 0.8)
    assert row["Mean"] == pytest.approx(np.mean(VALUES))
    assert row["SD"] == pytest.approx(np.std(VALUES))  # 1/N, as in IBSI
    assert row["Median"] == pytest.approx(np.median(VALUES))
    assert row[LABELS].tolist() == pytest.approx([0.2, 0.3, 0.3, 0.2])  # 130.5 is below 131
    assert list(describe_regions({"a": line(VALUES)}, classes=())) == [
        "Volume (mm³)", "Mean", "SD", "Median",
    ]  # fmt: skip


def test_the_region_is_the_padding_or_the_mask_and_the_value_range() -> None:
    values = [-500.0, *VALUES]  # -500: above the padding, out of the value range
    plain = describe_regions({"a": line(values)})
    assert plain.loc["a", "Volume (mm³)"] == pytest.approx(11 * 0.2)
    ranged = describe_regions({"a": line(values)}, value_range=(-200.0, 2000.0))
    pd.testing.assert_frame_equal(ranged, describe_regions({"a": line(VALUES)}))
    ends = describe_regions(
        {"a": line(VALUES)}, value_range=(-50.0, 1200.0), components={"low": (-50.0, 30.0)}
    )
    assert ends.loc["a", "Volume (mm³)"] == pytest.approx(10 * 0.2)  # both ends are in
    assert ends.loc["a", "low: Volume (mm³)"] == pytest.approx(3 * 0.2)  # -50, 29 and 30
    mask = np.zeros((3, 3, 13))
    mask[1, 1, 1:4] = 1  # -500, -50 and 29
    masked = describe_regions({"a": line(values)}, masks={"a": mask})
    assert masked.loc["a", "Mean"] == pytest.approx(np.mean([-500.0, -50.0, 29.0]))
    in_range = describe_regions({"a": line(values)}, masks={"a": mask}, value_range=(-200, 2000))
    assert in_range.loc["a", "Volume (mm³)"] == pytest.approx(2 * 0.2)
    # Two images of one sample pool their voxels; each keeps its own voxel volume.
    pooled = describe_regions({"b": [line(VALUES[:4]), line(VALUES[4:], (1.0, 1.0, 1.0))]})
    assert pooled.loc["b", "Volume (mm³)"] == pytest.approx(4 * 0.2 + 6 * 1.0)
    assert pooled.loc["b", "Mean"] == pytest.approx(np.mean(VALUES))


def test_a_sample_without_region_voxels_gets_empty_values_and_a_warning() -> None:
    images = {"a": line(VALUES), "b": (np.full((3, 3, 3), PAD), (1.0, 1.0, 1.0))}
    empty = r"The region of 1 of the 2 samples has no voxels: \['b'\]"
    with pytest.warns(UserWarning, match=empty):
        table, histogram = describe_regions(images, histogram_edges=[-100, 0, 100])
    assert table.loc["b", "Volume (mm³)"] == 0.0
    assert table.loc["b"].drop("Volume (mm³)").isna().all()
    assert histogram.loc["b"].isna().all()


def test_components_and_the_parts_of_one_component() -> None:
    table = describe_regions(
        {"a": spots()},
        components={"soft": (-200.0, 350.0), "dense": (351.0, 2000.0)},
        parts="dense",
        dense_value=800.0,
    )
    soft = [f"soft: {measure}" for measure in ("Volume (mm³)", "Mean", "SD", "Median")]
    dense = [f"dense: {measure}" for measure in ("Volume (mm³)", "Mean", "SD", "Median")]
    parts = ["dense: Parts", "dense: Parts < 1 mm³", "dense: Largest part (share)"]
    assert list(table.columns) == [
        "Volume (mm³)", "Mean", "SD", "Median", *LABELS,
        *soft, *[f"soft: {label}" for label in LABELS[:3]],  # the classes in its range
        *dense, *parts, "dense: ≥ 800 (share)",  # one class only: no shares
    ]  # fmt: skip
    row = table.loc["a"]
    assert row["Volume (mm³)"] == pytest.approx(91 * 0.125)
    assert row[soft].tolist() == pytest.approx([80 * 0.125, 100.0, np.sqrt(2000.0), 100.0])
    soft_classes = [f"soft: {label}" for label in LABELS[:3]]
    assert row[soft_classes].tolist() == pytest.approx([0.1, 0.8, 0.1])
    assert row["dense: Volume (mm³)"] == pytest.approx(11 * 0.125)
    assert row["dense: Parts"] == 3  # the corner pair is one part
    assert row["dense: Parts < 1 mm³"] == 2  # the first part has 1.0 mm³: not smaller
    assert row["dense: Largest part (share)"] == pytest.approx(8 / 11)
    assert row["dense: ≥ 800 (share)"] == pytest.approx(7 / 11)  # 6 in the first part, 800
    small = describe_regions(
        {"a": spots()}, components={"dense": (351.0, 2000.0)}, parts="dense", small_part=0.2
    )
    assert small.loc["a", "dense: Parts < 0.2 mm³"] == 1


def test_the_histogram_gives_the_share_of_the_voxels_in_each_bin() -> None:
    images = {"a": line(VALUES), "b": line(VALUES[:5])}
    edges = [-100.0, 0.0, 100.0, 200.0, 400.0, 1000.0]
    table, histogram = describe_regions(images, histogram_edges=edges)
    pd.testing.assert_frame_equal(table, describe_regions(images))
    assert isinstance(histogram.columns, pd.IntervalIndex)
    assert histogram.columns.left.tolist() == edges[:-1]
    assert histogram.index.tolist() == ["a", "b"]
    assert histogram.loc["a"].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.3, 0.0])  # 1200: no bin
    assert histogram.loc["b"].tolist() == pytest.approx([0.2, 0.4, 0.4, 0.0, 0.0])
    _, upper = describe_regions(images, histogram_edges=[*edges[:-1], 1200.0])
    assert upper.loc["a"].sum() == pytest.approx(1.0)  # the last bin holds its upper edge


def test_parallel_samples_give_the_same_table() -> None:
    images = {name: line(VALUES[: 3 + k]) for k, name in enumerate("abcd")}
    pd.testing.assert_frame_equal(describe_regions(images, n_jobs=2), describe_regions(images))


def test_the_measures_go_next_to_the_scores() -> None:
    rng = np.random.default_rng(0)
    images = {f"s{k:02d}": line(rng.normal(100.0, 20.0, 3 + k)) for k in range(12)}
    measures = describe_regions(images)
    scores = pd.DataFrame({"M1": np.arange(12.0), "M2": rng.normal(size=12)}, index=measures.index)
    table = compute_score_correlations(
        scores, measures, groups={"Region": ["Volume (mm³)", "Mean"]}
    )
    cell = table[(table["score"] == "M1") & (table["with"] == "Volume (mm³)")]
    assert cell["r"].item() == pytest.approx(1.0)  # the volume grows with M1


def test_describe_regions_checks_its_input() -> None:
    images = {"a": line(VALUES)}
    with pytest.raises(ValueError, match="empty"):
        describe_regions({})
    with pytest.raises(KeyError, match="parts must name one of the components"):
        describe_regions(images, components={"soft": (-200.0, 350.0)}, parts="dense")
    with pytest.raises(ValueError, match="dense_value belongs to the parts"):
        describe_regions(images, dense_value=800.0)
    with pytest.raises(ValueError, match="from low to high"):
        describe_regions(images, classes=[("high", 100.0), ("low", 0.0)])
