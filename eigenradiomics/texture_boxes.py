"""Synthetic texture boxes: idealised 3-D images that show what can move a score.

* :func:`make_texture_box`: one box of value classes in patches, with noise,
  in a border of padding voxels.
* :func:`sample_texture_parameters`: a table of box parameters, one row per
  box: random shares of the classes, patch sizes and noise levels.
* :func:`make_texture_boxes`: the boxes of a parameter table.
* :func:`search_texture_extremes`: the scores of the boxes of a table, from a
  score function of the caller, with a flag for the boxes in a usual range.

The boxes contain no patient data, so a figure of them can go in any document.
:func:`~eigenradiomics.select_examples` then picks the boxes with the lowest
and the highest score, and :func:`~eigenradiomics.plot_example_gallery` draws
them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

#: The mean and SD of four CT value classes (HU), one in each class of
#: ``PLAQUE_CLASSES``: below 30, 30 to 130, 131 to 350 and above 350 HU.
TEXTURE_CLASSES: tuple[tuple[float, float], ...] = (
    (0.0, 15.0),
    (80.0, 25.0),
    (230.0, 50.0),
    (750.0, 200.0),
)


def make_texture_box(
    shape: Sequence[int] = (9, 9, 9),
    spacing: Sequence[float] = (0.5, 0.5, 0.5),
    *,
    classes: Sequence[tuple[float, float]] = TEXTURE_CLASSES,
    shares: Sequence[float] | None = None,
    patch: float = 1.0,
    noise: float = 1.0,
    value_range: tuple[float, float] | None = None,
    seed: int = 0,
    padding: float = -2048.0,
    border: int = 2,
) -> tuple[np.ndarray, tuple[float, ...]]:
    """Make an idealised 3-D texture box: patches of value classes, with noise.

    1. A white-noise field, smoothed with a Gaussian of SD *patch* voxels (0:
       no smoothing), gives the patches.
    2. The ranks of the field give each voxel a class, in the given shares:
       the lowest field values get the first class, and so on.
    3. Each voxel gets the mean of its class plus *noise* times the SD of the
       class times a standard normal draw, rounded to a whole number and
       clipped to *value_range*.
    4. A border of *border* padding voxels surrounds the box, so that the
       region is the voxels above *padding*, as in a padded CT image.

    Parameters
    ----------
    shape : sequence of int, default=(9, 9, 9)
        The voxels of the box along each axis, without the border.
    spacing : sequence of float, default=(0.5, 0.5, 0.5)
        The voxel spacing in mm.
    classes : sequence of (float, float)
        The mean and the SD of each value class, from low to high; the default
        is ``TEXTURE_CLASSES``.
    shares : sequence of float, optional
        The share of the voxels in each class (they sum to 1). Default: equal
        shares.
    patch : float, default=1.0
        The SD (voxels) of the Gaussian that smooths the field: larger
        patches of one class.
    noise : float, default=1.0
        The noise within a class, in units of the SD of the class.
    value_range : (float, float), optional
        The lowest and the highest value. Default: no clipping.
    seed : int, default=0
        The seed of the field and of the noise.
    padding : float, default=-2048
        The value of the border voxels.
    border : int, default=2
        The border voxels on each side.

    Returns
    -------
    (numpy.ndarray, tuple of float)
        The image and its spacing: an ``(array, spacing)`` pair, as
        :func:`~eigenradiomics.plot_example_gallery` and
        :func:`~eigenradiomics.describe_regions` take it.
    """
    from scipy import ndimage

    shape = tuple(int(n) for n in shape)
    means, sds = (np.array(values, dtype=float) for values in zip(*classes, strict=True))
    share = np.full(len(means), 1.0 / len(means)) if shares is None else np.asarray(shares, float)
    if len(share) != len(means):
        raise ValueError(f"shares has {len(share)} values for {len(means)} classes.")
    if np.any(share < 0) or not np.isclose(share.sum(), 1.0):
        raise ValueError("shares must be 0 or more and sum to 1.")
    rng = np.random.default_rng(seed)
    field = rng.standard_normal(shape)
    if patch > 0:
        field = ndimage.gaussian_filter(field, sigma=patch)
    n = field.size
    bounds = np.round(np.cumsum(share) * n).astype(int)  # the rank after each class
    labels = np.empty(n, dtype=int)
    labels[np.argsort(field, axis=None, kind="stable")] = np.minimum(
        np.searchsorted(bounds, np.arange(n), side="right"), len(means) - 1
    )
    values = np.round(means[labels] + noise * sds[labels] * rng.standard_normal(n))
    if value_range is not None:
        values = np.clip(values, *value_range)
    box = np.pad(values.reshape(shape), border, constant_values=padding)
    return box, tuple(float(s) for s in spacing)


def sample_texture_parameters(
    n: int,
    *,
    n_classes: int = 4,
    shares: Sequence[float] | None = None,
    concentration: float = 0.7,
    patch: float | tuple[float, float] = (0.0, 2.5),
    noise: float | tuple[float, float] = (0.3, 1.5),
    shapes: Sequence[Sequence[int]] | None = None,
    seed: int = 2026,
) -> pd.DataFrame:
    """Draw the parameters of *n* texture boxes, one row per box.

    Without *shares*, the shares of the classes come from a Dirichlet
    distribution with the same *concentration* for each class (a free search
    over the composition). With *shares*, all boxes have them, and only the
    patch size and the noise vary: the spatial part of a score. A *patch* or a
    *noise* range gives uniform draws, and a number fixes the value.

    With *shapes*, each draw of the other parameters gives one box of each
    shape, so that the boxes of a draw differ in size only, for example for a
    module that follows the size of the region.

    Parameters
    ----------
    n : int
        The draws of the parameters.
    n_classes : int, default=4
        The classes, without *shares*.
    shares : sequence of float, optional
        The fixed share of each class.
    concentration : float, default=0.7
        The Dirichlet parameter of each class: below 1, many boxes have one
        or two main classes.
    patch : float or (float, float), default=(0.0, 2.5)
        The patch size (voxels) of :func:`make_texture_box`, or its range.
    noise : float or (float, float), default=(0.3, 1.5)
        The noise of :func:`make_texture_box`, or its range.
    shapes : sequence of shapes, optional
        The box shapes. Default: one shape, (9, 9, 9).
    seed : int, default=2026
        The seed of the draws.

    Returns
    -------
    pandas.DataFrame
        One row per box (index ``box``: 0, 1, ...) with ``shape``,
        ``share_1`` ... ``share_k``, ``patch``, ``noise`` and ``seed`` (the
        seed of the box).
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}.")
    rng = np.random.default_rng(seed)
    k = n_classes if shares is None else len(shares)

    def draw(value: float | tuple[float, float]) -> np.ndarray:
        """n draws from a (low, high) range, or n times a fixed value."""
        if isinstance(value, (int, float)):
            return np.full(n, float(value))
        return rng.uniform(*value, size=n)

    share = (
        rng.dirichlet(np.full(k, concentration), size=n)
        if shares is None
        else np.tile(np.asarray(shares, dtype=float), (n, 1))
    )
    patches, noises = draw(patch), draw(noise)
    seeds = rng.integers(0, 2**31 - 1, size=n)
    rows = [
        {
            "shape": tuple(int(s) for s in shape),
            **{f"share_{j + 1}": float(share[i, j]) for j in range(k)},
            "patch": float(patches[i]),
            "noise": float(noises[i]),
            "seed": int(seeds[i]),
        }
        for i in range(n)
        for shape in (shapes if shapes is not None else [(9, 9, 9)])
    ]
    return pd.DataFrame(rows).rename_axis("box")


def make_texture_boxes(parameters: pd.DataFrame, **options: Any) -> dict[Any, Any]:
    """Make the boxes of a parameter table: a mapping of box to ``(array, spacing)``.

    Parameters
    ----------
    parameters : pandas.DataFrame
        Rows of :func:`sample_texture_parameters`.
    **options
        The other arguments of :func:`make_texture_box`, the same for all
        boxes: ``spacing``, ``classes``, ``value_range``, ``padding`` and
        ``border``.

    Returns
    -------
    dict
        The images, as :func:`~eigenradiomics.plot_example_gallery` and
        :func:`~eigenradiomics.describe_regions` take them.
    """
    shares = parameters.filter(regex=r"^share_\d+$")
    return {
        box: make_texture_box(
            row["shape"],
            shares=shares.loc[box].to_numpy(dtype=float),
            patch=float(row["patch"]),
            noise=float(row["noise"]),
            seed=int(row["seed"]),
            **options,
        )
        for box, row in parameters.iterrows()
    }


def search_texture_extremes(
    parameters: pd.DataFrame,
    score: Callable[[Mapping[Any, Any]], pd.DataFrame],
    *,
    keep_within: float = 4.0,
    n_jobs: int | None = None,
    **options: Any,
) -> pd.DataFrame:
    """Score the boxes of a parameter table, and flag the boxes in a usual range.

    The function makes the boxes (:func:`make_texture_boxes`) and gives them to
    *score*, which returns their scores: for example the module scores of the
    features of each box, from the feature extraction of the caller and
    :func:`~eigenradiomics.apply_module_weights`. A score in SD units makes
    *keep_within* a number of SDs.

    Parameters
    ----------
    parameters : pandas.DataFrame
        The table of :func:`sample_texture_parameters`.
    score : callable
        Takes a mapping of box to ``(array, spacing)`` and returns a table with
        one row per box (the keys as index) and one column per score. A score
        must not depend on the other boxes of the call, because *n_jobs* splits
        the boxes.
    keep_within : float, default=4.0
        The flag ``within`` is True for the boxes whose scores all lie within
        plus and minus this value.
    n_jobs : int, optional
        The calls of *score* at the same time (threads), each on a part of the
        boxes.
    **options
        The other arguments of :func:`make_texture_box`, as in
        :func:`make_texture_boxes`; give the same ones to :func:`make_texture_boxes` to
        draw the chosen boxes.

    Returns
    -------
    pandas.DataFrame
        The parameters, the scores and ``within``, one row per box. Use
        ``within`` as *eligible* in :func:`~eigenradiomics.select_examples`.
    """
    from joblib import Parallel, delayed, effective_n_jobs

    boxes = make_texture_boxes(parameters, **options)
    keys = list(boxes)
    jobs = max(1, min(effective_n_jobs(n_jobs), len(keys)))
    parts = [keys[i::jobs] for i in range(jobs)]
    found = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(score)({key: boxes[key] for key in part}) for part in parts
    )
    scores = pd.concat([pd.DataFrame(table) for table in found]).reindex(parameters.index)
    within = scores.abs().le(keep_within).all(axis=1)  # a missing score is not within
    return parameters.join(scores).assign(within=within)
