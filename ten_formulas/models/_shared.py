"""Small numerical helpers used by several models."""

from __future__ import annotations

import numpy as np


def add_intercept(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones so the bias is part of the weight vector."""
    return np.column_stack([np.ones(len(X)), X])


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-z)), written so that large ``|z|`` cannot overflow."""
    return np.exp(-np.logaddexp(0.0, -z))


def binary_cross_entropy(y: np.ndarray, z: np.ndarray) -> float:
    """Mean negative log-likelihood of labels ``y`` given logits ``z``."""
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def squared_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, |a|^2 + |b|^2 - 2ab."""
    distances = (
        np.sum(A**2, axis=1)[:, None]
        + np.sum(B**2, axis=1)[None, :]
        - 2.0 * A @ B.T
    )
    return np.maximum(distances, 0.0)  # rounding can give tiny negatives
