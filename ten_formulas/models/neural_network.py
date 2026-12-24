"""A fully connected network, trained by backpropagation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ten_formulas.models._shared import binary_cross_entropy, sigmoid


class NeuralNetwork:
    """Fully connected binary classifier trained by backpropagation.

    ``layer_sizes=(2, 1)`` is a single sigmoid neuron. Adding hidden layers,
    for example ``(2, 16, 16, 1)``, gives a multi-layer perceptron with tanh
    hidden units and a sigmoid output.
    """

    def __init__(self, layer_sizes: Sequence[int]) -> None:
        """Draw Glorot-scaled weights and set all biases to zero."""
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(np.random.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros(fan_out))

    def forward(self, X: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Return the input of every layer and the output logits."""
        activations = [X]
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            activations.append(np.tanh(activations[-1] @ W + b))
        logits = activations[-1] @ self.weights[-1] + self.biases[-1]
        return activations, logits.ravel()

    def gradients(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        """Backpropagate the cross-entropy loss through every layer."""
        activations, logits = self.forward(X)
        weight_grads: list[np.ndarray] = []
        bias_grads: list[np.ndarray] = []
        # At the output, dL/dz simplifies to (prediction - target) / n.
        delta = (sigmoid(logits) - y)[:, None] / len(y)
        for layer in range(len(self.weights) - 1, -1, -1):
            weight_grads.insert(0, activations[layer].T @ delta)
            bias_grads.insert(0, delta.sum(axis=0))
            if layer > 0:
                slope = 1.0 - activations[layer] ** 2  # derivative of tanh
                delta = (delta @ self.weights[layer].T) * slope
        return weight_grads, bias_grads, binary_cross_entropy(y, logits)

    def fit(
        self, X: np.ndarray, y: np.ndarray, learning_rate: float, n_epochs: int
    ) -> np.ndarray:
        """Train with full-batch gradient descent; return the loss history."""
        losses = np.empty(n_epochs)
        for epoch in range(n_epochs):
            weight_grads, bias_grads, losses[epoch] = self.gradients(X, y)
            for layer in range(len(self.weights)):
                self.weights[layer] -= learning_rate * weight_grads[layer]
                self.biases[layer] -= learning_rate * bias_grads[layer]
        return losses

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of class 1."""
        return sigmoid(self.forward(X)[1])
