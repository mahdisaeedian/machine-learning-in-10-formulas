"""Logistic regression, trained by batch gradient descent."""

from __future__ import annotations

import numpy as np

from ten_formulas.models._shared import add_intercept, sigmoid


def fit_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.5,
    n_iterations: int = 5000,
) -> np.ndarray:
    """Minimize cross-entropy by batch gradient descent.

    The gradient is X'(sigmoid(X theta) - y) / n.
    """
    design = add_intercept(X)
    theta = np.zeros(design.shape[1])
    for _ in range(n_iterations):
        error = sigmoid(design @ theta) - y
        theta -= learning_rate * design.T @ error / len(y)
    return theta
