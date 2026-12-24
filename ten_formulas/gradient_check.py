"""Numerical gradients, used to verify hand-derived ones."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def numerical_gradient(
    loss: Callable[[], float], values: np.ndarray, step: float = 1e-6
) -> np.ndarray:
    """Differentiate ``loss`` with respect to every entry of ``values``.

    Each entry is nudged up and down in place, and the central difference
    (loss(v + step) - loss(v - step)) / (2 * step) approximates its slope.
    ``loss`` must read ``values`` afresh each time it is called.
    """
    gradient = np.empty_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        values[index] = original + step
        above = loss()
        values[index] = original - step
        below = loss()
        values[index] = original
        gradient[index] = (above - below) / (2.0 * step)
    return gradient
