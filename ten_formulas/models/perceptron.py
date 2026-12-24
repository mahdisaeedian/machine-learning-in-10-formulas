"""Rosenblatt's perceptron."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ten_formulas.models._shared import add_intercept


@dataclass(frozen=True)
class PerceptronResult:
    """The full training record. Weight vectors store the bias first.

    ``history`` and ``errors`` have one entry per epoch: the weights at its
    end and the mistakes made during it. ``updates`` and ``mistakes`` have one
    entry per mistake: the corrected weights and the example that caused it.
    """

    history: np.ndarray
    errors: np.ndarray
    updates: np.ndarray
    mistakes: np.ndarray

    @property
    def weights(self) -> np.ndarray:
        """Final weight vector."""
        return self.history[-1]

    @property
    def converged(self) -> bool:
        """Whether the last pass over the data had no mistakes."""
        return bool(self.errors[-1] == 0)


def fit_perceptron(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 1.0,
    max_epochs: int = 50,
) -> PerceptronResult:
    """Rosenblatt's rule: on each mistake, w <- w + eta * y * x.

    Labels are in {-1, +1}. Training stops after the first error-free epoch.
    """
    design = add_intercept(X)
    weights = np.zeros(design.shape[1])
    history, errors, updates, mistakes = [], [], [], []
    for _ in range(max_epochs):
        mistakes_before = len(mistakes)
        for index, (x_i, y_i) in enumerate(zip(design, y)):
            if y_i * (weights @ x_i) <= 0.0:
                weights = weights + learning_rate * y_i * x_i
                updates.append(weights)
                mistakes.append(index)
        history.append(weights)
        errors.append(len(mistakes) - mistakes_before)
        if errors[-1] == 0:
            break
    return PerceptronResult(
        np.array(history),
        np.array(errors),
        np.array(updates),
        np.array(mistakes),
    )
