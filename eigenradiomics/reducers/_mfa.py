"""Reduction of feature blocks: multiple factor analysis and one reducer per block."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.utils.validation import check_is_fitted

from eigenradiomics.reducers._base import BaseReducer
from eigenradiomics.reducers._factor import _parallel_analysis
from eigenradiomics.reducers._modules import _is_integer


def _blocks(groups: Mapping[str, Any] | pd.Series) -> dict[str, list[str]]:
    """Return the features of each block, in the order of their first appearance."""
    blocks: dict[str, list[str]] = {}
    for feature, block in dict(groups).items():
        blocks.setdefault(str(block), []).append(str(feature))
    return blocks


def _block_columns(
    groups: Mapping[str, Any] | pd.Series, names: list[str]
) -> dict[str, list[int]]:
    """Return the column positions of each block; names that are not features are ignored.

    Raises a ValueError when a feature has no block.
    """
    position = {name: j for j, name in enumerate(names)}
    blocks = {
        block: [position[f] for f in features if f in position]
        for block, features in _blocks(groups).items()
    }
    blocks = {block: columns for block, columns in blocks.items() if columns}
    listed = {j for columns in blocks.values() for j in columns}
    missing = [name for j, name in enumerate(names) if j not in listed]
    if missing:
        raise ValueError(
            f"groups has no block for {len(missing)} feature(s): {', '.join(missing[:5])}."
        )
    return blocks


def make_groupwise_reducer(
    reducer: Any, groups: Mapping[str, Any] | pd.Series
) -> ColumnTransformer:
    """Return a transformer that fits one clone of *reducer* to each block of features.

    A block can be a feature family, an image filter, a region or a modality.
    The scores of all blocks come side by side, with the block name before each
    score name (for example ``Texture__pca_0``). The result is a scikit-learn
    ``ColumnTransformer``; it needs a DataFrame, and it drops the features that
    are in no block.

    Parameters
    ----------
    reducer : estimator
        The reducer for each block, for example ``PCAReducer(n_components=2)``
        or ``HierarchicalModuleReducer()``.
    groups : mapping or Series
        The block of each feature, by feature name.
    """
    return ColumnTransformer(
        [(block, clone(reducer), features) for block, features in _blocks(groups).items()],
        remainder="drop",
    )


class MFAReducer(BaseReducer):
    """Multiple factor analysis: a PCA in which each block of features has equal weight.

    A block can be a feature family, an image filter, a region or a modality.
    In a plain PCA, a block of 1,000 correlated texture features outweighs 14
    shape features. Multiple factor analysis (Escofier and Pagès 1994) z-scores
    each feature (with the population SD, as FactoMineR does), divides each
    block by the square root of the first eigenvalue of its own PCA, and then
    runs one PCA of all blocks. The first eigenvalue of each weighted block is
    then 1, so no block can control the first component alone.

    Parameters
    ----------
    groups : mapping or Series, optional
        The block of each feature, by feature name. Every feature needs a
        block; names that are not features are ignored. None puts all features
        into one block, which gives a PCA of the z-scored features.
    n_components : int or "parallel", default=5
        The number of components (at most the rank of the data), or "parallel"
        for Horn's parallel analysis of the weighted blocks (the block weights
        stay as fitted).
    n_permutations : int, default=100
        The shuffled data sets of the parallel analysis.
    random_state : int, RandomState instance or None, default=None
        The seed of the parallel analysis.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        The axes in the space of the weighted z-scores.
    correlations_ : DataFrame
        The correlation of each feature with each component score.
    block_weights_ : Series
        The weight of each block: 1 / sqrt(first eigenvalue of its PCA).
    block_contributions_ : DataFrame
        The share (in %) of each block in each component.
    eigenvalues_ : ndarray of shape (n_components_,)
        The eigenvalues of the components. The first is from 1 to the number
        of blocks.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        The share of the total weighted variance of each component.
    mean_, scale_ : ndarray of shape (n_features,)
        The training mean and population SD of each feature.
    n_components_ : int
        The number of components.
    parallel_table_ : DataFrame or None
        For ``n_components="parallel"``: the table of the parallel analysis.
    """

    _reducer_prefix: str = "mfa"

    def __init__(
        self,
        groups: Mapping[str, Any] | pd.Series | None = None,
        *,
        n_components: int | str = 5,
        n_permutations: int = 100,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.groups = groups
        self.n_components = n_components
        self.n_permutations = n_permutations
        self.random_state = random_state

    def fit(self, X: NDArray | pd.DataFrame, y: None = None) -> MFAReducer:
        """Weight the blocks and fit the global PCA.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features without missing values.
        y : ignored
        """
        X_arr = self._validate_input(X, reset=True, allow_nan=False)
        n, p = X_arr.shape
        k = self.n_components
        if k != "parallel" and (
            isinstance(k, (bool, np.bool_)) or not _is_integer(k) or int(k) < 1
        ):
            raise ValueError(f"n_components must be 'parallel' or a positive integer, got {k!r}.")
        names = [str(name) for name in self.feature_names_in_]
        blocks = (
            {"all": list(range(p))} if self.groups is None else _block_columns(self.groups, names)
        )
        self.mean_ = X_arr.mean(axis=0)
        scale = X_arr.std(axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        Z = (X_arr - self.mean_) / self.scale_
        weights = np.ones(p)
        block_weight = {}
        for block, columns in blocks.items():
            first = np.linalg.svd(Z[:, columns], compute_uv=False)[0] / np.sqrt(n)
            block_weight[block] = 1.0 / first if first > 0 else 1.0
            weights[columns] = block_weight[block]
        self.weights_ = weights
        self.parallel_table_: pd.DataFrame | None = None
        if k == "parallel":
            k, self.parallel_table_ = _parallel_analysis(
                X_arr, self.n_permutations, self.random_state, weights=weights
            )
        _, S, Vt = np.linalg.svd(Z * weights / np.sqrt(n), full_matrices=False)
        k = min(int(k), int(np.count_nonzero(S / S[0] > 1e-10)))
        axes = Vt[:k]
        peaks = axes[np.arange(k), np.abs(axes).argmax(axis=1)]
        axes = axes * np.where(peaks < 0, -1.0, 1.0)[:, None]
        eigenvalues = S**2
        self.components_ = axes
        self.eigenvalues_ = eigenvalues[:k]
        self.explained_variance_ratio_ = eigenvalues[:k] / eigenvalues.sum()
        self.n_components_ = k
        self.block_weights_ = pd.Series(block_weight, name="weight")
        columns_out = list(self.get_feature_names_out())
        self.block_contributions_ = pd.DataFrame(
            {
                block: 100 * (axes[:, columns] ** 2).sum(axis=1)
                for block, columns in blocks.items()
            },
            index=columns_out,
        ).T
        scores = (Z * weights) @ axes.T
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.corrcoef(np.column_stack([Z, scores]), rowvar=False)[:p, p:]
        self.correlations_ = pd.DataFrame(r, index=names, columns=columns_out)
        return self

    def transform(self, X: NDArray | pd.DataFrame) -> NDArray:
        """Return the component scores: the weighted z-scores on the axes."""
        check_is_fitted(self, "components_")
        X_arr = self._validate_input(X, reset=False, allow_nan=False)
        scores: NDArray = ((X_arr - self.mean_) / self.scale_ * self.weights_) @ self.components_.T
        return scores

    def inverse_transform(self, Y: NDArray) -> NDArray:
        """Map scores back to the features."""
        check_is_fitted(self, "components_")
        weighted = np.asarray(Y) @ self.components_
        restored: NDArray = weighted / self.weights_ * self.scale_ + self.mean_
        return restored

    def _artifact_feature_importances(self) -> pd.DataFrame | None:
        """The correlation of each feature with each component, and the largest abs value."""
        check_is_fitted(self, "correlations_")
        frame = self.correlations_.copy()
        frame.columns = [f"component_{i}" for i in range(self.n_components_)]
        frame["importance"] = frame.abs().max(axis=1)
        return frame
