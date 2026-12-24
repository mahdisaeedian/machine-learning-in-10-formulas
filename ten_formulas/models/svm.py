"""Support vector machine with an RBF kernel."""

from __future__ import annotations

import numpy as np

from ten_formulas.models._shared import squared_distances


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    """Gaussian similarity exp(-gamma * |a - b|^2)."""
    return np.exp(-gamma * squared_distances(A, B))


class RBFSupportVectorMachine:
    """Soft-margin SVM with an RBF kernel, trained on the dual problem.

    The optimizer is sequential minimal optimization (Platt, 1998). At each
    step it picks the pair of multipliers that most violates the optimality
    conditions and solves that two-variable problem exactly.
    """

    def __init__(
        self,
        C: float = 1.0,
        gamma: float = 1.0,
        tolerance: float = 1e-4,
        max_steps: int = 100_000,
    ) -> None:
        """Store the penalty ``C``, kernel width and stopping rule."""
        self.C = C
        self.gamma = gamma
        self.tolerance = tolerance
        self.max_steps = max_steps

    def fit(self, X: np.ndarray, y: np.ndarray) -> RBFSupportVectorMachine:
        """Fit on labels in {-1, +1}."""
        K = rbf_kernel(X, X, self.gamma)
        alpha = np.zeros(len(y))
        gradient = -np.ones(len(y))  # of 0.5 a'Qa - sum(a), at a = 0
        positive = y > 0
        for _ in range(self.max_steps):
            # "up" can move along +y, "low" can move along -y.
            up = np.where(positive, alpha < self.C, alpha > 0.0)
            low = np.where(positive, alpha > 0.0, alpha < self.C)
            score = -y * gradient
            i = int(np.where(up, score, -np.inf).argmax())
            j = int(np.where(low, score, np.inf).argmin())
            violation = score[i] - score[j]
            if violation < self.tolerance:
                break
            curvature = max(K[i, i] + K[j, j] - 2.0 * K[i, j], 1e-12)
            step = min(
                violation / curvature,
                self.C - alpha[i] if positive[i] else alpha[i],
                alpha[j] if positive[j] else self.C - alpha[j],
            )
            alpha[i] = self._snap(alpha[i] + y[i] * step)
            alpha[j] = self._snap(alpha[j] - y[j] * step)
            gradient += y * (K[:, i] - K[:, j]) * step
        else:
            raise RuntimeError("SMO did not converge; increase max_steps.")

        self.bias = 0.5 * (score[i] + score[j])
        self.support = np.flatnonzero(alpha > 0.0)
        self.support_vectors = X[self.support]
        self.dual_coef = (alpha * y)[self.support]
        return self

    def _snap(self, value: float) -> float:
        """Remove rounding noise at the edges of the box [0, C]."""
        edge = 1e-12 * self.C
        if value < edge:
            return 0.0
        return self.C if value > self.C - edge else value

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """f(x) = sum_i alpha_i y_i K(x_i, x) + b."""
        kernel = rbf_kernel(X, self.support_vectors, self.gamma)
        return kernel @ self.dual_coef + self.bias
