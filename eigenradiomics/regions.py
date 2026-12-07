"""Plain measures of the image regions: the size and the values of each region.

* :func:`describe_regions`: one row per sample, with the volume of its region,
  the mean, SD and median of its values and the share of each value class; the
  same for value ranges (components), the connected parts of one component,
  and on request the share of the voxels in each bin of a histogram.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from eigenradiomics.score_examples import PLAQUE_CLASSES, _region_of


def describe_regions(
    images: Mapping[Any, Any],
    *,
    masks: Mapping[Any, Any] | None = None,
    padding: float = -2048.0,
    value_range: tuple[float, float] | None = None,
    classes: Sequence[tuple[str, float]] = PLAQUE_CLASSES,
    components: Mapping[str, tuple[float, float]] | None = None,
    parts: str | None = None,
    small_part: float = 1.0,
    dense_value: float | None = None,
    histogram_edges: Sequence[float] | None = None,
    n_jobs: int | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Describe the region of each sample in plain measures: one row per sample.

    The region of a sample is the voxels above *padding* (or the voxels of its
    mask) with a value inside *value_range*, on the grid of the image, with no
    resampling. A sample with a list of images (for example one file per
    region) pools the voxels of all of them; the statistics count each voxel
    once. The measures can go next to the scores in
    :func:`~eigenradiomics.compute_score_correlations`. The columns:

    - ``"Volume (mm³)"``: the number of voxels times the voxel volume;
    - ``"Mean"``, ``"SD"`` and ``"Median"`` of the values (the SD with 1/N, as
      in IBSI);
    - one column per class, with the label of the class: the share of the
      voxels in the class (0 to 1).

    Each value range of *components* adds the same measures for its voxels,
    with the name of the component first (``"<name>: Volume (mm³)"``, ...),
    and a share for each class that overlaps the range, when two classes or
    more do. The component of *parts* also adds its connected parts
    (26-connectivity):

    - ``"<name>: Parts"``: the number of parts;
    - ``"<name>: Parts < 1 mm³"``: the parts smaller than *small_part* (here 1);
    - ``"<name>: Largest part (share)"``: the share of the largest part in the
      volume of the component;
    - with *dense_value* (for example 800), ``"<name>: ≥ 800 (share)"``: the
      share of the voxels of the component at *dense_value* or more.

    A sample without voxels in the region gets a volume of 0 and empty values,
    with a warning.

    Parameters
    ----------
    images : mapping
        For each sample, an image source or a list of them: a NIfTI path (read
        with nibabel) or an ``(array, spacing)`` pair, with the voxel spacing in
        mm for each array axis, as in :func:`~eigenradiomics.plot_example_gallery`.
    masks : mapping, optional
        For each sample, a mask (an array or a NIfTI path) or a list of them, in
        the order of its images: the voxels above 0. Default: the voxels above
        *padding*.
    padding : float, default=-2048
        The value of the voxels outside the region.
    value_range : (float, float), optional
        The lowest and the highest value of a region voxel (both included).
        Default: all values.
    classes : sequence of (str, float)
        The label and the lowest value of each class, from low to high: a voxel
        is in the last class whose lowest value it reaches. The default is
        ``PLAQUE_CLASSES`` (below 30, 30 to 130, 131 to 350 and above 350 HU);
        ``()`` gives no class shares.
    components : mapping of str to (float, float), optional
        The name and the value range (both ends included) of each component,
        for example a soft and a dense part of the region.
    parts : str, optional
        The name of the component whose connected parts the row describes.
    small_part : float, default=1.0
        The volume (mm³) under which a part is small.
    dense_value : float, optional
        The value from which a voxel of the *parts* component is dense.
    histogram_edges : sequence of float, optional
        The bin edges of a value histogram, from low to high. As in
        :func:`numpy.histogram`, a bin holds its lower edge, and the last bin
        also holds its upper edge.
    n_jobs : int, optional
        The samples read at the same time (threads).

    Returns
    -------
    pandas.DataFrame, or (DataFrame, DataFrame) with *histogram_edges*
        The measures, one row per sample (the index holds the keys of
        *images*). With *histogram_edges*, also the share of the region voxels
        in each bin: one row per sample and one column per bin (a
        :class:`pandas.IntervalIndex`); a voxel outside the edges is in no bin,
        so a row can sum to less than 1.
    """
    from joblib import Parallel, delayed
    from scipy import ndimage

    if not images:
        raise ValueError("images is empty.")
    ranges = {name: (float(low), float(high)) for name, (low, high) in (components or {}).items()}
    if parts is not None and parts not in ranges:
        raise KeyError(f"parts must name one of the components, got {parts!r}.")
    if dense_value is not None and parts is None:
        raise ValueError("dense_value belongs to the parts; give parts too.")
    labels = [str(label) for label, _ in classes]
    lowest = np.array([edge for _, edge in classes], dtype=float)
    if np.any(np.diff(lowest) <= 0):
        raise ValueError("classes must go from low to high: each lowest value above the last.")
    highest = np.append(lowest[1:], np.inf)
    shares = {  # the classes that overlap the range of a component, when two or more do
        name: [k for k in range(len(labels)) if lowest[k] <= high and highest[k] > low]
        for name, (low, high) in ranges.items()
    }
    shares = {name: overlap if len(overlap) > 1 else [] for name, overlap in shares.items()}
    bins = None if histogram_edges is None else np.asarray(histogram_edges, dtype=float)

    def describe(sample: Any) -> tuple[dict[str, float], np.ndarray | None]:
        """The measures of one sample, and the shares of its voxels in the bins."""
        listed = images[sample] if isinstance(images[sample], list) else [images[sample]]
        own = None
        if masks is not None:
            own = masks[sample] if isinstance(masks[sample], list) else [masks[sample]]
        values, voxels, pieces = [], [], []
        for index, source in enumerate(listed):
            mask = None if own is None else own[index]
            array, region, spacing = _region_of(source, mask, padding)
            region = region & np.isfinite(array)
            if value_range is not None:
                region &= (array >= value_range[0]) & (array <= value_range[1])
            voxel = float(np.prod(spacing))
            values.append(array[region])
            voxels.append(np.full(int(region.sum()), voxel))
            if parts is not None:
                low, high = ranges[parts]
                inside = region & (array >= low) & (array <= high)
                labelled = ndimage.label(inside, np.ones((3, 3, 3)))[0]
                pieces.append(np.bincount(labelled.ravel())[1:] * voxel)
        value, volumes = np.concatenate(values), np.concatenate(voxels)  # a volume per value
        category = np.searchsorted(lowest, value, side="right") - 1
        row: dict[str, float] = {}

        def add(prefix: str, keep: np.ndarray, classes_in: Sequence[int]) -> None:
            """The volume, the mean, SD and median, and the class shares of the kept voxels."""
            kept, known = value[keep], bool(keep.any())
            row[prefix + "Volume (mm³)"] = float(volumes[keep].sum())
            row[prefix + "Mean"] = float(kept.mean()) if known else np.nan
            row[prefix + "SD"] = float(kept.std()) if known else np.nan
            row[prefix + "Median"] = float(np.median(kept)) if known else np.nan
            for k in classes_in:
                row[prefix + labels[k]] = float(np.mean(category[keep] == k)) if known else np.nan

        add("", np.ones(len(value), dtype=bool), range(len(labels)))
        for name, (low, high) in ranges.items():
            keep = (value >= low) & (value <= high)
            add(f"{name}: ", keep, shares[name])
            if name == parts:
                size = np.concatenate(pieces)
                row[f"{name}: Parts"] = len(size)
                row[f"{name}: Parts < {small_part:g} mm³"] = int((size < small_part).sum())
                largest = float(size.max() / size.sum()) if len(size) else np.nan
                row[f"{name}: Largest part (share)"] = largest
                if dense_value is not None:
                    dense = float(np.mean(value[keep] >= dense_value)) if keep.any() else np.nan
                    row[f"{name}: ≥ {dense_value:g} (share)"] = dense
        counts = None
        if bins is not None:
            counts = (
                np.histogram(value, bins)[0] / len(value)
                if len(value)
                else np.full(len(bins) - 1, np.nan)
            )
        return row, counts

    samples = list(images)
    found = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(describe)(s) for s in samples)
    index = pd.Index(samples, name="sample")
    table = pd.DataFrame([row for row, _ in found], index=index)
    empty = [s for s, volume in zip(samples, table["Volume (mm³)"], strict=True) if volume == 0]
    if empty:
        warnings.warn(
            f"The region of {len(empty)} of the {len(samples)} samples has no voxels: "
            f"{empty[:5]}.",
            UserWarning,
            stacklevel=2,
        )
    if bins is None:
        return table
    columns = pd.IntervalIndex.from_breaks(bins, closed="left", name="bin")
    histogram = pd.DataFrame(
        np.vstack([counts for _, counts in found]), index=index, columns=columns
    )
    return table, histogram
