"""Find the rows that move chosen coefficients of a least-squares fit the most.

The change of the coefficients when row *i* is left out has a closed form
(Belsley, Kuh and Welsch, *Regression Diagnostics*, 1980): with the hat values
``h`` and the residuals ``e``, ``beta - beta_(i) = (X'X)^-1 x_i e_i / (1 - h_i)``.
For one coefficient this is its DFBETA. For several, the size of the change is
measured in the metric of their covariance, as in Cook's distance restricted to
those coefficients.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def most_influential_rows(
    design: NDArray, y: NDArray, columns: Sequence[int], n_rows: int = 1
) -> list[int]:
    """The positions of the *n_rows* rows that change ``beta[columns]`` the most.

    The rows are found one at a time: after a row is left out, the fit and the
    changes are computed again on the rows that remain.
    """
    keep = np.arange(len(y))
    chosen: list[int] = []
    for _ in range(n_rows):
        X, target = design[keep], y[keep]
        inverse = np.linalg.pinv(X.T @ X)
        residuals = target - X @ (inverse @ X.T @ target)
        hat = np.einsum("ij,jk,ik->i", X, inverse, X)
        change = (X @ inverse) * (residuals / np.clip(1 - hat, 1e-12, None))[:, None]
        part = change[:, list(columns)]
        metric = np.linalg.pinv(inverse[np.ix_(columns, columns)])
        size = np.einsum("ij,jk,ik->i", part, metric, part)
        position = int(np.argmax(size))
        chosen.append(int(keep[position]))
        keep = np.delete(keep, position)
    return chosen
