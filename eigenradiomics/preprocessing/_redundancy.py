"""Leave out constant features and copies of other features.

Radiomics templates compute the same feature under several settings, and some
settings give exactly the same values (for example two bin settings of a texture
feature on a plaque with few grey levels). Other pairs differ only by a straight
line: IBSI defines the GLCM sum average as twice the joint average, and two
yes/no features with the same pattern differ only in their two codes. A constant
or nearly constant feature carries little or no information. All these kinds
repeat or add nothing to an analysis, so they are left out before modelling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class RedundantFeatureRemover(TransformerMixin, BaseEstimator):
    """Leave out constant features and copies of earlier features.

    ``fit`` learns from the training rows which columns hold one value only
    (``constant``) and which columns hold the same values as an earlier column
    in every row (``copy``). With ``near_constant=True`` it also finds the
    columns with one value in nearly all rows (``near_constant``), and with
    ``affine_copies=True`` the columns that are a straight-line function
    ``a + b * x`` of an earlier column (``affine_copy``). ``transform`` keeps
    the other columns, in their input order. Fit on the rows that define the
    features, for example the baseline visit, so that later rows cannot change
    the selection.

    A missing value matches a missing value, and -0.0 matches 0.0. A column
    with no values counts as constant. The rules apply in the order constant,
    near constant, copy, straight-line copy.

    Parameters
    ----------
    constant : bool, default=True
        Leave out the constant columns.
    copies : bool, default=True
        Leave out each column that copies an earlier, kept column.
    near_constant : bool, default=False
        Leave out each column with near-zero variance, by the rule of
        ``caret::nearZeroVar`` (Kuhn, 2008): the most common value is more than
        *freq_ratio* times as frequent as the second most common one, and the
        distinct values are at most *unique_share* of the rows with a value. Values
        that agree to 12 digits of the largest absolute value count as one value.
    freq_ratio : float, default=95/5
        The frequency ratio of the near-constant rule.
    unique_share : float, default=0.10
        The share of distinct values of the near-constant rule.
    affine_copies : bool, default=False
        Leave out each column whose values equal ``a + b * x`` of an earlier,
        kept column ``x`` (``b`` may be negative): the two columns have their
        missing values in the same rows and a correlation of +1 or -1 within
        *affine_tolerance*, over at least 3 rows. A z-score makes such columns
        equal (or equal with the opposite sign), so they carry the same
        information in any linear model.
    affine_tolerance : float, default=1e-9
        The largest ``1 - |r|`` that counts as a straight line.

    Attributes
    ----------
    decisions_ : pandas.DataFrame
        One row per input column, in input order, with ``feature``, ``kept``,
        ``reason`` (``passed``, ``constant``, ``near_constant``, ``copy`` or
        ``affine_copy``) and ``copy_of`` (the kept column that it copies, else
        missing).
    kept_features_ : ndarray of str
        The names of the kept columns.
    feature_names_in_ : ndarray of str
        The names of the input columns.
    n_features_in_ : int
        The number of input columns.

    Examples
    --------
    >>> import pandas as pd
    >>> X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0], "c": [5.0, 5.0, 5.0]})
    >>> remover = RedundantFeatureRemover().fit(X)
    >>> remover.get_feature_names_out().tolist()
    ['a']
    >>> remover.decisions_["reason"].tolist()
    ['passed', 'copy', 'constant']
    """

    def __init__(
        self,
        *,
        constant: bool = True,
        copies: bool = True,
        near_constant: bool = False,
        freq_ratio: float = 95 / 5,
        unique_share: float = 0.10,
        affine_copies: bool = False,
        affine_tolerance: float = 1e-9,
    ) -> None:
        self.constant = constant
        self.copies = copies
        self.near_constant = near_constant
        self.freq_ratio = freq_ratio
        self.unique_share = unique_share
        self.affine_copies = affine_copies
        self.affine_tolerance = affine_tolerance

    @staticmethod
    def _column_names(X: pd.DataFrame) -> list[str]:
        names = [str(col) for col in X.columns]
        if len(set(names)) != len(names):
            raise ValueError("X has duplicate column names (compared as text).")
        return names

    def fit(self, X: pd.DataFrame, y: None = None) -> RedundantFeatureRemover:
        """Find the constant columns and the exact copies in the rows of *X*."""
        if not isinstance(X, pd.DataFrame):
            raise ValueError(
                "RedundantFeatureRemover requires a pandas DataFrame with feature names "
                "(it selects columns by name)."
            )
        names = self._column_names(X)
        self.feature_names_in_ = np.asarray(names, dtype=str)
        self.n_features_in_ = X.shape[1]

        values = X.to_numpy(dtype=np.float64) + 0.0  # a copy, with -0.0 as 0.0
        values[np.isnan(values)] = np.nan  # one NaN pattern, so equal columns hash equally
        is_constant = X.nunique(dropna=True).to_numpy() <= 1
        column_hashes = pd.util.hash_pandas_object(pd.DataFrame(values.T), index=False).to_numpy()
        present = ~np.isnan(values)
        mask_hashes = pd.util.hash_pandas_object(pd.DataFrame(present.T), index=False).to_numpy()

        records = []
        kept_by_hash: dict[int, list[int]] = {}
        kept_by_mask: dict[int, list[tuple[int, NDArray]]] = {}
        for j, name in enumerate(names):
            reason, copy_of = "passed", None
            if self.constant and is_constant[j]:
                reason = "constant"
            elif self.near_constant and self._is_near_constant(values[present[:, j], j]):
                reason = "near_constant"
            if reason == "passed" and self.copies:
                for k in kept_by_hash.get(column_hashes[j], []):
                    if np.array_equal(values[:, j], values[:, k], equal_nan=True):
                        reason, copy_of = "copy", names[k]
                        break
            z = None
            if reason == "passed" and self.affine_copies:
                z = self._z_score(values[present[:, j], j])
                for k, z_kept in kept_by_mask.get(mask_hashes[j], []):
                    same_rows = np.array_equal(present[:, j], present[:, k])
                    if same_rows and abs(z @ z_kept) / len(z) >= 1 - self.affine_tolerance:
                        reason, copy_of = "affine_copy", names[k]
                        break
            if reason == "passed":
                kept_by_hash.setdefault(column_hashes[j], []).append(j)
                if z is not None and len(z) >= 3:
                    kept_by_mask.setdefault(mask_hashes[j], []).append((j, z))
            records.append(
                {"feature": name, "kept": reason == "passed", "reason": reason, "copy_of": copy_of}
            )
        self.decisions_ = pd.DataFrame(records, columns=["feature", "kept", "reason", "copy_of"])
        self.kept_features_ = np.asarray(
            self.decisions_.loc[self.decisions_["kept"], "feature"], dtype=str
        )
        return self

    def _is_near_constant(self, column: NDArray) -> bool:
        """The near-zero variance rule of caret::nearZeroVar on the values present.

        Values count as equal when they agree to 12 digits of the largest absolute
        value, so rounding noise (for example 1e-32 for a variance of 0) does not make
        a new value.
        """
        largest = np.abs(column).max() if len(column) else 0.0
        if largest > 0:
            column = np.round(column / largest, 12)
        counts = np.sort(np.unique(column, return_counts=True)[1])[::-1]
        if len(counts) < 2:
            return False  # constant or empty: the constant rule decides
        return bool(
            counts[0] / counts[1] > self.freq_ratio
            and len(counts) / len(column) <= self.unique_share
        )

    @staticmethod
    def _z_score(column: NDArray) -> NDArray:
        """The z-score (SD with n in the denominator); zeros for a column without spread."""
        spread = column.std()
        return (column - column.mean()) / spread if spread > 0 else np.zeros_like(column)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return *X* with only the kept columns."""
        check_is_fitted(self, "kept_features_")
        if not isinstance(X, pd.DataFrame):
            raise ValueError("RedundantFeatureRemover.transform requires a pandas DataFrame.")
        by_name = dict(zip(self._column_names(X), X.columns, strict=True))
        missing = [col for col in self.kept_features_ if col not in by_name]
        if missing:
            raise ValueError(
                f"transform input is missing {len(missing)} kept feature(s): "
                f"{', '.join(map(str, missing[:5]))}."
            )
        return X.loc[:, [by_name[col] for col in self.kept_features_]].copy()

    def get_feature_names_out(self, input_features: Any = None) -> NDArray:
        """Return the names of the kept columns."""
        check_is_fitted(self, "kept_features_")
        out: NDArray = np.asarray(self.kept_features_, dtype=str).copy()
        return out

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
