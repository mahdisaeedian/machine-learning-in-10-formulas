"""K-nearest neighbors, by majority vote."""

from __future__ import annotations

import numpy as np

from ten_formulas.models._shared import squared_distances


def nearest_neighbors(
    X_train: np.ndarray, X_query: np.ndarray, k: int
) -> np.ndarray:
    """Return indices of the ``k`` training points closest to each query."""
    distances = squared_distances(X_query, X_train)
    return np.argsort(distances, axis=1, kind="stable")[:, :k]


def predict_knn(
    X_train: np.ndarray, y_train: np.ndarray, X_query: np.ndarray, k: int
) -> np.ndarray:
    """Majority vote among the ``k`` nearest training points."""
    votes = y_train[nearest_neighbors(X_train, X_query, k)]
    classes = np.unique(y_train)
    counts = (votes[:, :, None] == classes).sum(axis=1)
    return classes[counts.argmax(axis=1)]
