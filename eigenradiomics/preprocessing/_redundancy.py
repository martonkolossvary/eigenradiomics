"""Leave out constant features and exact copies of other features.

Radiomics templates compute the same feature under several settings, and some
settings give exactly the same values (for example two bin settings of a texture
feature on a plaque with few grey levels). A constant feature carries no
information. Both kinds repeat or add nothing to an analysis, so they are left
out before modelling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class RedundantFeatureRemover(TransformerMixin, BaseEstimator):
    """Leave out constant features and exact copies of earlier features.

    ``fit`` learns from the training rows which columns hold one value only
    (``constant``) and which columns hold the same values as an earlier column
    in every row (``copy``). ``transform`` keeps the other columns, in their
    input order. Fit on the rows that define the features, for example the
    baseline visit, so that later rows cannot change the selection.

    A missing value matches a missing value, and -0.0 matches 0.0. A column
    with no values counts as constant.

    Parameters
    ----------
    constant : bool, default=True
        Leave out the constant columns.
    copies : bool, default=True
        Leave out each column that copies an earlier, kept column.

    Attributes
    ----------
    decisions_ : pandas.DataFrame
        One row per input column, in input order, with ``feature``, ``kept``,
        ``reason`` (``passed``, ``constant`` or ``copy``) and ``copy_of`` (the
        kept column that it copies, else missing).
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

    def __init__(self, *, constant: bool = True, copies: bool = True) -> None:
        self.constant = constant
        self.copies = copies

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

        records = []
        kept_by_hash: dict[int, list[int]] = {}
        for j, name in enumerate(names):
            reason, copy_of = "passed", None
            if self.constant and is_constant[j]:
                reason = "constant"
            elif self.copies:
                for k in kept_by_hash.get(column_hashes[j], []):
                    if np.array_equal(values[:, j], values[:, k], equal_nan=True):
                        reason, copy_of = "copy", names[k]
                        break
            if reason == "passed":
                kept_by_hash.setdefault(column_hashes[j], []).append(j)
            records.append(
                {"feature": name, "kept": reason == "passed", "reason": reason, "copy_of": copy_of}
            )
        self.decisions_ = pd.DataFrame(records, columns=["feature", "kept", "reason", "copy_of"])
        self.kept_features_ = np.asarray(
            self.decisions_.loc[self.decisions_["kept"], "feature"], dtype=str
        )
        return self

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
