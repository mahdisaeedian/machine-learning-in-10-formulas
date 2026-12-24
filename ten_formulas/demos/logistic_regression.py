"""Figure 2: from a linear score to a probability."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.datasets import make_blobs

from ten_formulas.config import SEED, Metrics, RunConfig, set_seed
from ten_formulas.models._shared import (
    add_intercept,
    binary_cross_entropy,
    sigmoid,
)
from ten_formulas.models.logistic_regression import fit_logistic_regression
from ten_formulas.plotting import (
    BLUE,
    INK,
    ORANGE,
    legend_below,
    make_grid,
    new_figure,
    save_figure,
    scatter_classes,
    tint,
)


def demo_logistic_regression(config: RunConfig) -> Metrics:
    """Turn a linear score into a class probability with the sigmoid."""
    set_seed()
    X, y = make_blobs(
        n_samples=160,
        centers=[(-1.3, -0.8), (1.3, 1.0)],
        cluster_std=1.15,
        random_state=SEED,
    )
    theta = fit_logistic_regression(X, y)
    z = add_intercept(X) @ theta
    accuracy = float(np.mean((z > 0.0) == y))
    names = ("Class 0", "Class 1")

    fig = new_figure(
        "Logistic Regression",
        r"$P(y=1 \mid x) = \sigma(w^\top x + b) = "
        r"1 \,/\, (1 + e^{-(w^\top x + b)})$",
    )
    left, right = fig.subplots(1, 2)

    limit = float(np.abs(z).max()) * 1.05
    z_line = np.linspace(-limit, limit, 400)
    left.axvline(0.0, color="#a8a8a8", linewidth=1.0, zorder=1)
    left.axhline(0.5, color="#a8a8a8", linewidth=1.0, zorder=1)
    left.plot(z_line, sigmoid(z_line), color=INK, zorder=2, label="σ(z)")
    jitter = np.random.uniform(-0.03, 0.03, size=len(y))
    scatter_classes(left, np.column_stack([z, y + jitter]), y, names, 30.0)
    left.set(
        title="The sigmoid maps a linear score to a probability",
        xlabel="Linear score z = wᵀx + b",
        ylabel="Probability of class 1 (points: true label)",
    )
    legend_below(left)

    xx, yy, grid = make_grid(X)
    probability = sigmoid(add_intercept(grid) @ theta).reshape(xx.shape)
    blend = LinearSegmentedColormap.from_list(
        "blue_white_orange", [tint(BLUE, 0.55), "white", tint(ORANGE, 0.55)]
    )
    right.pcolormesh(
        xx,
        yy,
        probability,
        cmap=blend,
        vmin=0.0,
        vmax=1.0,
        shading="nearest",
        rasterized=True,
        zorder=0,
    )
    lines = right.contour(
        xx,
        yy,
        probability,
        levels=[0.1, 0.5, 0.9],
        colors=INK,
        linewidths=[1.0, 2.0, 1.0],
        linestyles=["dashed", "solid", "dashed"],
    )
    # Label each contour near the top of the panel, away from the points.
    label_y = float(yy.max()) - 1.0
    logits = np.log(lines.levels / (1.0 - lines.levels))
    label_x = (logits - theta[0] - theta[2] * label_y) / theta[1]
    right.clabel(
        lines,
        fmt=lambda level: f"P = {level:.1f}",
        fontsize=8,
        manual=[(x, label_y) for x in label_x],
    )
    right.grid(False)
    scatter_classes(right, X, y, names)
    right.set(
        title=f"The P = 0.5 contour is a straight line, "
        f"accuracy = {accuracy:.0%}",
        xlabel="Feature 1",
        ylabel="Feature 2",
    )
    legend_below(right, ncols=2)

    save_figure(fig, "02_logistic_regression.png", config)
    return {"cross-entropy": binary_cross_entropy(y, z), "accuracy": accuracy}
