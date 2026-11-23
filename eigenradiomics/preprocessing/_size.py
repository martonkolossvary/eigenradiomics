"""Remove the part of each feature that a size measure predicts.

Many radiomic features follow the size of the region (for example the volume of a
plaque). To ask whether a feature changes beyond what the size change predicts,
fit each feature on the size in a reference set (for example the baseline images,
before any treatment), then subtract the fitted size part at every visit with the
size of that visit. The coefficients come from the reference set only, so later
visits cannot change them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class SizeAdjuster:
    """Remove the linear dependence of each feature on a size measure.

    ``fit`` regresses each feature on the size by least squares, over the rows
    where both have a value. ``transform`` returns
    ``feature - slope * (size - center)``, where *center* is the mean size of the
    fit rows of that feature. The fit rows then keep their mean, and the result
    has the units of the input, so effects before and after the adjustment can be
    compared directly. Pass the size on the scale on which the relation is
    linear, for example the log volume.

    Attributes
    ----------
    table_ : pandas.DataFrame
        One row per feature: ``feature``, ``n`` (fit rows), ``slope``,
        ``center``, ``r`` (correlation of the feature and the size in the fit
        rows) and ``r_squared``. A feature with fewer than 3 fit rows has a NaN
        slope, and ``transform`` gives NaN for it.
    """

    def fit(self, X: pd.DataFrame, size: pd.Series) -> SizeAdjuster:
        """Fit each column of *X* on *size* (aligned by index)."""
        values, s = self._align(X, size)
        rows = np.isfinite(values) & np.isfinite(s)[:, None]
        n = rows.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            center = np.where(rows, s[:, None], 0.0).sum(axis=0) / n
            mean = np.where(rows, values, 0.0).sum(axis=0) / n
            ds = np.where(rows, s[:, None] - center, 0.0)
            dx = np.where(rows, values - mean, 0.0)
            sxx = (ds**2).sum(axis=0)
            sxy = (ds * dx).sum(axis=0)
            syy = (dx**2).sum(axis=0)
            slope = np.where((n >= 3) & (sxx > 0), sxy / sxx, np.nan)
            r = np.where((n >= 3) & (sxx > 0) & (syy > 0), sxy / np.sqrt(sxx * syy), np.nan)
        columns = {"feature": X.columns, "n": n, "slope": slope, "center": center}
        self.table_ = pd.DataFrame({**columns, "r": r, "r_squared": r**2})
        return self

    def transform(self, X: pd.DataFrame, size: pd.Series) -> pd.DataFrame:
        """Subtract the fitted size part from each fitted column of *X*."""
        if not hasattr(self, "table_"):
            raise ValueError("Call fit before transform.")
        features = self.table_["feature"].tolist()
        missing = [f for f in features if f not in X.columns]
        if missing:
            raise ValueError(f"X lacks {len(missing)} fitted features, e.g. {missing[0]!r}.")
        values, s = self._align(X[features], size)
        part = (s[:, None] - self.table_["center"].to_numpy()) * self.table_["slope"].to_numpy()
        return pd.DataFrame(values - part, index=X.index, columns=features)

    def fit_transform(self, X: pd.DataFrame, size: pd.Series) -> pd.DataFrame:
        """Fit on *X* and *size*, then transform them."""
        return self.fit(X, size).transform(X, size)

    @staticmethod
    def _align(X: pd.DataFrame, size: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(X, pd.DataFrame) or not isinstance(size, pd.Series):
            raise TypeError("X must be a DataFrame and size a Series.")
        if X.index.has_duplicates:
            raise ValueError("The index of X has duplicate labels.")
        s = pd.to_numeric(size.reindex(X.index), errors="coerce").to_numpy(dtype=float)
        return X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float), s
