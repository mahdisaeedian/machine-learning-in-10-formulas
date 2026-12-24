"""Plain gradient descent."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def gradient_descent(
    gradient: Callable[[np.ndarray], np.ndarray],
    start: np.ndarray,
    learning_rate: float,
    n_steps: int,
) -> np.ndarray:
    """Iterate theta <- theta - eta * gradient(theta); return every iterate."""
    path = np.empty((n_steps + 1, len(start)))
    path[0] = start
    for step in range(n_steps):
        path[step + 1] = path[step] - learning_rate * gradient(path[step])
    return path
