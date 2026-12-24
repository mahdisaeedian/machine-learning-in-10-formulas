"""Principal component analysis, from the covariance matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PCAResult:
    """Principal components, stored one per column."""

    mean: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        """Share of the total variance captured by each component."""
        return self.eigenvalues / self.eigenvalues.sum()

    def transform(self, X: np.ndarray, n_components: int) -> np.ndarray:
        """Project centered data on the leading components: Z = (X - mu) W."""
        return (X - self.mean) @ self.components[:, :n_components]

    def inverse_transform(self, scores: np.ndarray) -> np.ndarray:
        """Map scores back to the original space."""
        kept = self.components[:, : scores.shape[1]]
        return scores @ kept.T + self.mean


def fit_pca(X: np.ndarray) -> PCAResult:
    """Eigendecomposition of the sample covariance matrix."""
    mean = X.mean(axis=0)
    centered = X - mean
    covariance = centered.T @ centered / (len(X) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    # An eigenvector's sign is arbitrary: make its largest entry positive.
    largest = np.abs(eigenvectors).argmax(axis=0)
    signs = np.sign(eigenvectors[largest, np.arange(len(order))])
    return PCAResult(mean, eigenvectors * signs, eigenvalues)
