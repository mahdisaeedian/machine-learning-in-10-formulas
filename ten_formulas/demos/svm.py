"""Figure 8: the RBF kernel, margins, support vectors and gamma."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from sklearn.datasets import make_circles

from ten_formulas.config import SEED, Metrics, RunConfig, set_seed
from ten_formulas.models.svm import RBFSupportVectorMachine, rbf_kernel
from ten_formulas.plotting import (
    BLUE,
    INK,
    legend_below,
    make_grid,
    new_figure,
    save_figure,
    scatter_classes,
    shade_regions,
)

CLASS_NAMES = ("Class -1", "Class +1")


def draw_boundary(
    ax: Axes, X: np.ndarray, y01: np.ndarray, model: RBFSupportVectorMachine
) -> None:
    """Shade both sides, and mark the margins and the support vectors."""
    xx, yy, grid = make_grid(X, padding=0.35)
    scores = model.decision_function(grid)
    shade_regions(ax, xx, yy, scores > 0.0)
    ax.contour(
        xx,
        yy,
        scores.reshape(xx.shape),
        levels=[-1.0, 0.0, 1.0],
        colors=INK,
        linewidths=[1.0, 2.0, 1.0],
        linestyles=["dashed", "solid", "dashed"],
    )
    scatter_classes(ax, X, y01, CLASS_NAMES, 26.0)
    ax.plot(
        [],
        [],
        color=INK,
        linestyle="--",
        linewidth=1.0,
        label="Margin, f(x) = ±1",
    )
    ax.scatter(
        *model.support_vectors.T,
        s=72,
        facecolor="none",
        edgecolor=INK,
        linewidth=0.9,
        zorder=4,
        label="Support vector",
    )


def demo_svm_rbf(config: RunConfig) -> Metrics:
    """Separate concentric circles and show how gamma controls flexibility."""
    set_seed()
    X, y01 = make_circles(
        n_samples=160, noise=0.13, factor=0.45, random_state=SEED
    )
    X_test, y01_test = make_circles(
        n_samples=1000, noise=0.13, factor=0.45, random_state=SEED + 1
    )
    y, y_test = 2.0 * y01 - 1.0, 2.0 * y01_test - 1.0

    fig = new_figure(
        "Support Vector Machine (RBF Kernel)",
        r"$f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$,"
        r"    $K(x, x') = \exp(-\gamma \Vert x - x' \Vert^2)$",
        width=14.0,
    )
    axes = fig.subplots(1, 3)

    distance = np.linspace(0.0, 3.0, 300)
    ramp = {0.3: "#8fbdf0", 1.0: BLUE, 60.0: "#123f73"}
    label_at = {0.3: 1.55, 1.0: 0.95, 60.0: 0.13}
    for gamma, color in ramp.items():
        origin = np.zeros((1, 1))
        similarity = rbf_kernel(origin, distance[:, None], gamma)[0]
        axes[0].plot(distance, similarity, color=color, label=f"γ = {gamma:g}")
        spot = label_at[gamma]
        axes[0].annotate(
            f"γ = {gamma:g}",
            (spot, np.exp(-gamma * spot**2)),
            xytext=(7, 4),
            textcoords="offset points",
            color=INK,
            fontsize=9,
        )
    axes[0].set(
        title="The kernel is a similarity score\n"
        "Larger γ: influence is more local",
        xlabel="Distance between x and x'",
        ylabel="K(x, x')",
        ylim=(0.0, 1.05),
        xlim=(0.0, 3.0),
    )
    legend_below(axes[0])

    metrics: Metrics = {}
    comments = {1.0: "smooth boundary", 60.0: "overfits"}
    for ax, (gamma, comment) in zip(axes[1:], comments.items()):
        model = RBFSupportVectorMachine(C=1.0, gamma=gamma).fit(X, y)
        train = float(np.mean(np.sign(model.decision_function(X)) == y))
        test = float(
            np.mean(np.sign(model.decision_function(X_test)) == y_test)
        )
        draw_boundary(ax, X, y01, model)
        ax.set(
            title=f"γ = {gamma:g}: {comment}, "
            f"{len(model.support)} support vectors\n"
            f"Accuracy: train {train:.1%}, test {test:.1%}",
            xlabel="Feature 1",
            ylabel="Feature 2",
        )
        legend_below(ax, ncols=2)
        metrics[f"test accuracy gamma={gamma:g}"] = test
        metrics[f"support vectors gamma={gamma:g}"] = len(model.support)

    save_figure(fig, "08_svm_rbf.png", config)
    return metrics
