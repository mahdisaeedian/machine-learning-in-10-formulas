"""Figure 10: what an attention head learns, and why scores are scaled."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import LinearSegmentedColormap

from ten_formulas.config import Metrics, RunConfig, set_seed
from ten_formulas.gradient_check import numerical_gradient
from ten_formulas.models.attention import AttentionHead, softmax
from ten_formulas.plotting import (
    BLUE,
    INK,
    MUTED,
    ORANGE,
    legend_below,
    new_figure,
    save_figure,
)

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
WORD = "LEARNING"


def encode(letters: np.ndarray) -> np.ndarray:
    """Represent each letter by its identity and its position, one-hot."""
    n_words, length = letters.shape
    identity = np.eye(len(ALPHABET))[letters]
    position = np.broadcast_to(np.eye(length), (n_words, length, length))
    return np.concatenate([identity, position], axis=-1)


def random_words(n_words: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw random letter sequences and their reversals."""
    letters = np.random.randint(len(ALPHABET), size=(n_words, len(WORD)))
    return letters, letters[:, ::-1]


def train_head(n_steps: int = 600) -> tuple[AttentionHead, AttentionHead]:
    """Return one head before and after it learns to reverse words."""
    n_inputs = len(ALPHABET) + len(WORD)
    head = AttentionHead(n_inputs, len(ALPHABET))
    untrained = AttentionHead(n_inputs, len(ALPHABET))
    untrained.W_q, untrained.W_k, untrained.W_v = (
        W.copy() for W in (head.W_q, head.W_k, head.W_v)
    )
    for _ in range(n_steps):
        letters, reversals = random_words(64)
        head.step(encode(letters), reversals, learning_rate=5.0)
    return untrained, head


def largest_gradient_error(head: AttentionHead) -> float:
    """Compare every hand-derived gradient with a numerical one."""
    letters, reversals = random_words(4)
    X = encode(letters)
    errors = [
        np.abs(
            analytic - numerical_gradient(lambda: head.loss(X, reversals), W)
        ).max()
        for W, analytic in zip(
            (head.W_q, head.W_k, head.W_v), head.gradients(X, reversals)
        )
    ]
    return float(max(errors))


def mean_largest_weight(d_k: int, scaled: bool, n_draws: int = 2000) -> float:
    """Average top attention weight for random queries over eight keys."""
    query = np.random.randn(n_draws, 1, d_k)
    keys = np.random.randn(n_draws, len(WORD), d_k)
    scores = (query @ keys.swapaxes(-1, -2))[:, 0]
    if scaled:
        scores = scores / np.sqrt(d_k)
    return float(softmax(scores).max(axis=-1).mean())


def draw_heatmap(ax: Axes, head: AttentionHead, title: str) -> QuadMesh:
    """Show which input letters each output position attends to."""
    letters = np.array([[ALPHABET.index(letter) for letter in WORD]])
    logits, weights = head.forward(encode(letters))
    prediction = [ALPHABET[index] for index in logits[0].argmax(axis=-1)]
    ramp = LinearSegmentedColormap.from_list(
        "white_blue", ["#ffffff", "#8fbdf0", BLUE, "#123f73"]
    )
    mesh = ax.pcolormesh(
        weights[0],
        cmap=ramp,
        vmin=0.0,
        vmax=1.0,
        edgecolor="#e6e6e6",
        linewidth=0.6,
    )
    ticks = np.arange(len(WORD)) + 0.5
    ax.set_xticks(ticks, list(WORD))
    ax.set_yticks(ticks, prediction)
    ax.tick_params(length=0, labelsize=11, labelcolor=INK)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set(
        title=f"{title}\nOutput: {''.join(prediction)}",
        xlabel="Input letter (key)",
        ylabel="Predicted letter (query)",
    )
    return mesh


def demo_attention(config: RunConfig) -> Metrics:
    """Teach one attention head to reverse words, and check its gradient."""
    set_seed()
    untrained, head = train_head()
    letters, reversals = random_words(1000)
    predictions = head.forward(encode(letters))[0].argmax(axis=-1)
    accuracy = float(np.mean(predictions == reversals))
    gradient_error = largest_gradient_error(untrained)

    fig = new_figure(
        "Scaled Dot-Product Attention",
        r"$\mathrm{Attention}(Q, K, V) = "
        r"\mathrm{softmax}(Q K^\top /\, \sqrt{d_k})\, V$",
        width=14.0,
    )
    axes = fig.subplots(1, 3, width_ratios=[1.0, 1.0, 1.1])

    draw_heatmap(axes[0], untrained, "Before training: attention is diffuse")
    mesh = draw_heatmap(axes[1], head, "After training: it reads backward")
    bar = fig.colorbar(
        mesh, ax=axes[:2], location="bottom", shrink=0.45, aspect=32
    )
    bar.set_label("Attention weight (each row sums to 1)", color=MUTED)
    bar.outline.set_visible(False)

    sizes = 2 ** np.arange(0, 11)
    curves = {
        "Without scaling": (False, ORANGE, "^"),
        r"Divided by $\sqrt{d_k}$": (True, BLUE, "o"),
    }
    for name, (scaled, color, marker) in curves.items():
        axes[2].plot(
            sizes,
            [mean_largest_weight(int(size), scaled) for size in sizes],
            color=color,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=name,
        )
    axes[2].set(
        title="Why divide by $\\sqrt{d_k}$: without it, attention\n"
        "collapses onto one key as vectors grow",
        xlabel="Key dimension $d_k$ (log scale)",
        ylabel="Average largest weight (8 random keys)",
        ylim=(0.0, 1.0),
    )
    axes[2].set_xscale("log", base=2)
    legend_below(axes[2], ncols=2, offset=0.17)

    save_figure(fig, "10_attention.png", config)
    return {
        "accuracy on 1000 new words": accuracy,
        "largest gradient error": gradient_error,
    }
