"""Scaled dot-product attention, the core operation of a transformer.

All functions accept leading batch dimensions: the last two axes are always
(position, feature).
"""

from __future__ import annotations

import numpy as np


def softmax(scores: np.ndarray) -> np.ndarray:
    """Turn the last axis into positive weights that sum to one."""
    shifted = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def causal_mask(length: int) -> np.ndarray:
    """Let each position see itself and earlier ones, as GPT models do."""
    return np.tril(np.ones((length, length), dtype=bool))


def scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return softmax(QK' / sqrt(d_k)) V and the attention weights.

    ``mask`` is True where attention is allowed. Every row needs at least one
    allowed position.
    """
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(K.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores)
    return weights @ V, weights


def attention_gradients(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    weights: np.ndarray,
    output_gradient: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backpropagate through attention; return the gradients for Q, K and V.

    ``output_gradient`` is the gradient of the loss with respect to the
    attention output. ``weights`` come from the forward pass.
    """
    grad_weights = output_gradient @ V.swapaxes(-1, -2)
    # Softmax couples each row: raising one score lowers the other weights.
    row_mean = np.sum(weights * grad_weights, axis=-1, keepdims=True)
    grad_scores = weights * (grad_weights - row_mean) / np.sqrt(K.shape[-1])
    grad_Q = grad_scores @ K
    grad_K = grad_scores.swapaxes(-1, -2) @ Q
    grad_V = weights.swapaxes(-1, -2) @ output_gradient
    return grad_Q, grad_K, grad_V


class AttentionHead:
    """One self-attention head that predicts a class at every position.

    The input X is projected to queries, keys and values: Q = X W_q,
    K = X W_k, V = X W_v. The attention output is read directly as the class
    logits, so attention is the only thing that can move information between
    positions.
    """

    def __init__(self, n_inputs: int, n_classes: int, d_k: int = 16) -> None:
        """Draw random projections for queries, keys and values."""
        scale = 1.0 / np.sqrt(d_k)
        self.W_q = np.random.randn(n_inputs, d_k) * scale
        self.W_k = np.random.randn(n_inputs, d_k) * scale
        self.W_v = np.random.randn(n_inputs, n_classes) * 0.01

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the class logits and the attention weights."""
        return scaled_dot_product_attention(
            X @ self.W_q, X @ self.W_k, X @ self.W_v
        )

    def loss(self, X: np.ndarray, labels: np.ndarray) -> float:
        """Mean cross-entropy over every position."""
        probability = softmax(self.forward(X)[0])
        chosen = np.take_along_axis(probability, labels[..., None], axis=-1)
        return float(-np.mean(np.log(chosen)))

    def gradients(
        self, X: np.ndarray, labels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the gradients of the loss for W_q, W_k and W_v."""
        logits, weights = self.forward(X)
        one_hot = np.eye(logits.shape[-1])[labels]
        output_gradient = (softmax(logits) - one_hot) / labels.size
        projected = attention_gradients(
            X @ self.W_q, X @ self.W_k, X @ self.W_v, weights, output_gradient
        )
        # Sum each parameter's gradient over sequences and positions.
        flat = X.reshape(-1, X.shape[-1])
        grad_q, grad_k, grad_v = (
            flat.T @ grad.reshape(-1, grad.shape[-1]) for grad in projected
        )
        return grad_q, grad_k, grad_v

    def step(
        self, X: np.ndarray, labels: np.ndarray, learning_rate: float
    ) -> None:
        """Take one gradient descent step."""
        grad_q, grad_k, grad_v = self.gradients(X, labels)
        self.W_q -= learning_rate * grad_q
        self.W_k -= learning_rate * grad_k
        self.W_v -= learning_rate * grad_v
