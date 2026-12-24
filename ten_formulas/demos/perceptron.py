"""Figure 9: convergence on separable data, and failure on XOR."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs

from ten_formulas.config import SEED, Metrics, RunConfig, set_seed
from ten_formulas.models._shared import add_intercept
from ten_formulas.models.perceptron import fit_perceptron
from ten_formulas.plotting import (
    GREEN,
    INK,
    MUTED,
    ORANGE,
    legend_below,
    make_grid,
    new_figure,
    save_figure,
    scatter_classes,
    shade_regions,
)

CLASS_NAMES = ("Class -1", "Class +1")


def make_separable_data() -> tuple[np.ndarray, np.ndarray]:
    """Two nearby groups that a straight line can still separate."""
    return make_blobs(
        n_samples=100,
        centers=[(1.0, 1.0), (3.2, 2.6)],
        cluster_std=0.75,
        random_state=SEED,
    )


def boundary(weights: np.ndarray, x1: np.ndarray) -> np.ndarray:
    """Second coordinate of the line w . x + b = 0 at each ``x1``."""
    return -(weights[0] + weights[1] * x1) / weights[2]


def demo_perceptron(config: RunConfig) -> Metrics:
    """Watch the boundary settle, and see the rule fail on XOR."""
    set_seed()
    X, y01 = make_separable_data()
    result = fit_perceptron(X, 2.0 * y01 - 1.0)

    corners = [(-2.0, -2.0), (2.0, 2.0), (-2.0, 2.0), (2.0, -2.0)]
    X_xor, blob = make_blobs(
        n_samples=100, centers=corners, cluster_std=0.6, random_state=SEED
    )
    xor_labels = np.where(blob < 2, 1.0, -1.0)
    xor_result = fit_perceptron(X_xor, xor_labels, max_epochs=30)

    fig = new_figure(
        "Perceptron",
        r"$\hat{y} = \mathrm{sign}(w^\top x + b)$,"
        r"    on a mistake: $w \leftarrow w + \eta\, y_i x_i$",
    )
    left, right = fig.subplots(1, 2, width_ratios=[1.15, 1.0])

    xx, yy, grid = make_grid(X)
    shade_regions(left, xx, yy, add_intercept(grid) @ result.weights > 0.0)
    line_x = np.array([xx.min(), xx.max()])
    # The last epoch makes no change, so it repeats the final boundary.
    earlier = result.history[:-2]
    for index, w in enumerate(earlier):
        left.plot(
            line_x,
            boundary(w, line_x),
            color=MUTED,
            linewidth=1.0,
            alpha=0.15 + 0.6 * (index + 1) / len(earlier),
            label="After an earlier epoch"
            if index == len(earlier) - 1
            else None,
        )
    left.plot(
        line_x,
        boundary(result.weights, line_x),
        color=INK,
        linewidth=2.4,
        label="Final boundary",
    )
    scatter_classes(left, X, y01, CLASS_NAMES)
    n_updates, n_epochs = int(result.errors.sum()), len(result.errors)
    left.set(
        title=f"Each mistake moves the line: {n_updates} updates, "
        f"{n_epochs} epochs",
        xlabel="Feature 1",
        ylabel="Feature 2",
        xlim=(xx.min(), xx.max()),
        ylim=(yy.min(), yy.max()),
    )
    legend_below(left, ncols=4)

    for name, run, color, marker in (
        ("Linearly separable data", result, GREEN, "o"),
        ("XOR pattern (not separable)", xor_result, ORANGE, "^"),
    ):
        right.plot(
            np.arange(1, len(run.errors) + 1),
            run.errors,
            color=color,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=name,
            clip_on=False,
            zorder=3,
        )
    right.annotate(
        f"Converged at epoch {n_epochs}",
        (n_epochs, 0),
        xytext=(8, 7),
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    right.set(
        title="It converges only if a separating line exists",
        xlabel="Epoch",
        ylabel="Mistakes in the epoch (100 points)",
        ylim=(0.0, None),
        xlim=(0.0, 31.0),
    )
    legend_below(right, ncols=2)

    save_figure(fig, "09_perceptron.png", config)
    return {
        "epochs to converge": n_epochs,
        "updates": n_updates,
        "XOR mistakes, last epoch": int(xor_result.errors[-1]),
    }
