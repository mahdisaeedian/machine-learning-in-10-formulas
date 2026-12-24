"""Figure 7: learning rates that crawl, converge and diverge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes

from ten_formulas.config import Metrics, RunConfig, set_seed
from ten_formulas.models.gradient_descent import gradient_descent
from ten_formulas.plotting import (
    BLUE,
    GREEN,
    INK,
    ORANGE,
    legend_below,
    new_figure,
    save_figure,
)

START = np.array([-2.2, 2.6])
X_LIMITS, Y_LIMITS = (-3.6, 6.8), (-3.2, 3.6)


@dataclass(frozen=True)
class QuadraticBowl:
    """A two-parameter least-squares loss, small enough to draw."""

    X: np.ndarray
    y: np.ndarray

    def loss(self, theta: np.ndarray) -> np.ndarray:
        """Half the mean squared error, for one or many theta (last axis)."""
        return 0.5 * np.mean((theta @ self.X.T - self.y) ** 2, axis=-1)

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        """Slope of the loss at one theta."""
        return self.X.T @ (self.X @ theta - self.y) / len(self.y)

    @property
    def hessian(self) -> np.ndarray:
        """Curvature of the loss, the same everywhere on a quadratic."""
        return self.X.T @ self.X / len(self.y)

    @property
    def stability_limit(self) -> float:
        """Learning rates at or above 2 / lambda_max do not converge."""
        return 2.0 / float(np.linalg.eigvalsh(self.hessian)[-1])

    @property
    def optimum(self) -> np.ndarray:
        """The exact minimum, from the normal equations."""
        return np.linalg.solve(self.hessian, self.X.T @ self.y / len(self.y))

    def excess_loss(self, theta: np.ndarray) -> np.ndarray:
        """Loss above the best achievable value."""
        return self.loss(theta) - self.loss(self.optimum)


def make_bowl() -> QuadraticBowl:
    """Noisy linear data whose loss is steeper in one direction."""
    X = np.random.normal(size=(80, 2)) * np.array([1.0, 0.45])
    X[:, 1] += 0.15 * X[:, 0]
    noise = np.random.normal(0.0, 0.3, len(X))
    return QuadraticBowl(X, X @ np.array([1.5, -1.0]) + noise)


def visible_part(path: np.ndarray) -> np.ndarray:
    """Keep a path only until it first leaves the frame."""
    low, high = np.array([X_LIMITS, Y_LIMITS]).T
    outside = ((path < low) | (path > high)).any(axis=1)
    return path[: outside.argmax() + 1] if outside.any() else path


def draw_bowl(ax: Axes, bowl: QuadraticBowl) -> None:
    """Draw the loss contours, the starting point and the minimum."""
    aa, bb = np.meshgrid(
        np.linspace(*X_LIMITS, 300), np.linspace(*Y_LIMITS, 300)
    )
    surface = bowl.excess_loss(np.stack([aa, bb], axis=-1))
    ax.contour(
        aa,
        bb,
        surface,
        levels=np.geomspace(0.02, float(surface.max()), 14),
        colors="#c4c4c4",
        linewidths=0.9,
        zorder=1,
    )
    ax.scatter(
        *bowl.optimum,
        s=240,
        marker="*",
        color=INK,
        edgecolor="white",
        linewidth=1.0,
        zorder=5,
    )
    ax.annotate(
        "Minimum",
        bowl.optimum,
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        color=INK,
        fontsize=9,
        zorder=5,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "pad": 1.0,
            "alpha": 0.85,
        },
    )
    ax.annotate(
        "Start",
        START,
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        color=INK,
        fontsize=9,
        zorder=5,
    )
    ax.set(xlim=X_LIMITS, ylim=Y_LIMITS)
    ax.grid(False)


def demo_gradient_descent(config: RunConfig) -> Metrics:
    """Minimize a regression loss with three different learning rates."""
    set_seed()
    n_steps = 40
    bowl = make_bowl()
    limit = bowl.stability_limit
    runs = {
        "Too small": (0.04 * limit, BLUE, "o"),
        "Well chosen": (0.85 * limit, GREEN, "s"),
        "Too large": (1.1 * limit, ORANGE, "^"),
    }

    fig = new_figure(
        "Gradient Descent",
        r"$\theta_{t+1} = \theta_t - \eta\, \nabla J(\theta_t)$",
    )
    left, right = fig.subplots(1, 2, width_ratios=[1.15, 1.0])

    draw_bowl(left, bowl)

    metrics: Metrics = {"stability limit": limit}
    for name, (eta, color, marker) in runs.items():
        path = gradient_descent(bowl.gradient, START, eta, n_steps)
        excess = bowl.excess_loss(path)
        label = f"{name} (η = {eta:.2f})"
        style = {
            "color": color,
            "marker": marker,
            "markeredgecolor": "white",
            "markeredgewidth": 0.6,
            "label": label,
        }
        shown = visible_part(path)
        left.plot(
            shown[:, 0],
            shown[:, 1],
            linewidth=1.3,
            markersize=5.5,
            zorder=3,
            **style,
        )
        right.plot(
            np.arange(n_steps + 1),
            excess,
            linewidth=1.8,
            markersize=5.5,
            markevery=4,
            **style,
        )
        metrics[f"final excess loss, {name.lower()}"] = float(excess[-1])

    left.set(
        title="Paths over the contours of the loss J(θ)",
        xlabel="Parameter θ₁",
        ylabel="Parameter θ₂",
    )
    legend_below(left, ncols=2)
    right.set(
        title=rf"The loss diverges once η > 2/$\lambda_{{max}}$ = {limit:.2f}",
        xlabel="Iteration t",
        ylabel="J(θ) minus its minimum (log scale)",
        yscale="log",
    )
    legend_below(right, ncols=2)

    save_figure(fig, "07_gradient_descent.png", config)
    return metrics
