"""Figure 5: a single vote, then the effect of k on the boundary."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from sklearn.datasets import make_moons

from ten_formulas.config import SEED, Metrics, RunConfig, set_seed
from ten_formulas.models.knn import nearest_neighbors, predict_knn
from ten_formulas.plotting import (
    INK,
    MUTED,
    legend_below,
    make_grid,
    new_figure,
    save_figure,
    scatter_classes,
    shade_regions,
)

CLASS_NAMES = ("Class 0", "Class 1")


def draw_regions(ax: Axes, X: np.ndarray, y: np.ndarray, k: int) -> None:
    """Shade the class predicted at every point, with the boundary on top."""
    xx, yy, grid = make_grid(X, padding=0.4, resolution=250)
    regions = predict_knn(X, y, grid, k)
    shade_regions(ax, xx, yy, regions)
    ax.contour(
        xx,
        yy,
        regions.reshape(xx.shape),
        levels=[0.5],
        colors=INK,
        linewidths=1.4,
    )
    scatter_classes(ax, X, y, CLASS_NAMES, 26.0)


def demo_knn(config: RunConfig) -> Metrics:
    """Show one majority vote, then the effect of k on the boundary."""
    set_seed()
    X, y = make_moons(n_samples=200, noise=0.3, random_state=SEED)
    X_test, y_test = make_moons(
        n_samples=1000, noise=0.3, random_state=SEED + 1
    )
    query = np.array([[0.55, 0.12]])
    k_vote = 7
    neighbors = nearest_neighbors(X, query, k_vote)[0]
    votes = np.bincount(y[neighbors], minlength=2)
    winner = int(predict_knn(X, y, query, k_vote)[0])
    radius = float(np.linalg.norm(X[neighbors] - query, axis=1).max())

    fig = new_figure(
        "K-Nearest Neighbors (KNN)",
        r"$\hat{y}(x) = \mathrm{arg\,max}_c \sum_{i \in N_k(x)}\, "
        r"\mathbf{1}[y_i = c]$,    $d(x, x_i) = \Vert x - x_i \Vert_2$",
        width=14.0,
    )
    axes = fig.subplots(1, 3)

    axes[0].add_patch(
        plt.Circle(
            query[0],
            radius,
            facecolor="#f3f3f3",
            edgecolor=MUTED,
            linestyle="--",
            linewidth=1.2,
            zorder=1,
        )
    )
    for index in neighbors:
        axes[0].plot(
            *zip(query[0], X[index]), color=INK, linewidth=1.0, zorder=2
        )
    scatter_classes(axes[0], X, y, CLASS_NAMES, 48.0)
    axes[0].scatter(
        *query[0],
        s=230,
        marker="*",
        color=INK,
        edgecolor="white",
        linewidth=1.0,
        zorder=4,
        label="Query point",
    )
    span = radius * 2.0
    axes[0].set(
        title=f"A query and its {k_vote} nearest neighbors (zoomed)\n"
        f"Vote: {votes[0]} to {votes[1]}, predicted class {winner}",
        xlabel="Feature 1",
        ylabel="Feature 2",
        xlim=(query[0, 0] - span, query[0, 0] + span),
        ylim=(query[0, 1] - span, query[0, 1] + span),
    )
    axes[0].set_aspect("equal")
    legend_below(axes[0])

    metrics: Metrics = {}
    comments = {1: "jagged, fits the noise", 15: "smooth, generalizes better"}
    for ax, (k, comment) in zip(axes[1:], comments.items()):
        train = float(np.mean(predict_knn(X, y, X, k) == y))
        test = float(np.mean(predict_knn(X, y, X_test, k) == y_test))
        draw_regions(ax, X, y, k)
        ax.set(
            title=f"k = {k}: {comment}\nAccuracy: train {train:.1%}, "
            f"test {test:.1%}",
            xlabel="Feature 1",
            ylabel="Feature 2",
        )
        legend_below(ax, ncols=2)
        metrics[f"test accuracy k={k}"] = test

    save_figure(fig, "05_knn.png", config)
    return metrics
