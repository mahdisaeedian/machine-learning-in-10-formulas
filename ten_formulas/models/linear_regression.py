"""Linear regression, solved with the normal equations."""

from __future__ import annotations

import numpy as np

from ten_formulas.models._shared import add_intercept


def fit_linear_regression(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve the normal equations (X'X) theta = X'y.

    ``np.linalg.solve`` gives the same answer as inverting X'X, with less
    rounding error and less work.
    """
    design = add_intercept(X)
    return np.linalg.solve(design.T @ design, design.T @ y)


def mean_squared_error(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Average squared residual."""
    return float(np.mean((y - y_hat) ** 2))
