"""Figure 1: a fitted line and the loss it minimizes."""

from __future__ import annotations

import numpy as np

from ten_formulas.config import Metrics, RunConfig, set_seed
from ten_formulas.models.linear_regression import (
    fit_linear_regression,
    mean_squared_error,
)
from ten_formulas.plotting import (
    BLUE,
    INK,
    ORANGE,
    legend_below,
    new_figure,
    save_figure,
)


def demo_linear_regression(config: RunConfig) -> Metrics:
    """Fit a line with the normal equations and show the loss it minimizes."""
    set_seed()
    true_intercept, true_slope = 4.0, 2.5
    x = np.random.uniform(0.0, 10.0, size=60)
    y = true_intercept + true_slope * x + np.random.normal(0.0, 3.0, size=60)

    intercept, slope = fit_linear_regression(x[:, None], y)
    fitted = intercept + slope * x
    mse = mean_squared_error(y, fitted)
    r_squared = 1.0 - mse / float(np.var(y))

    fig = new_figure(
        "Linear Regression",
        r"$\hat{\theta} = (X^\top X)^{-1} X^\top y$"
        "    minimizes the sum of squared residuals",
    )
    left, right = fig.subplots(1, 2, width_ratios=[1.35, 1.0])

    line_x = np.array([0.0, 10.0])
    left.vlines(
        x,
        fitted,
        y,
        color="#a8a8a8",
        linewidth=1.0,
        zorder=1,
        label="Residual",
    )
    left.scatter(
        x,
        y,
        s=36,
        color=BLUE,
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
        label="Observation",
    )
    left.plot(
        line_x,
        true_intercept + true_slope * line_x,
        color=INK,
        linestyle=(0, (4, 3)),
        linewidth=1.4,
        zorder=2,
        label="True line",
    )
    left.plot(
        line_x,
        intercept + slope * line_x,
        color=ORANGE,
        zorder=2,
        label="Fitted line",
    )
    left.set(
        title=f"Fitted line: y = {intercept:.2f} + {slope:.2f}x, "
        f"R² = {r_squared:.2f}",
        xlabel="Feature x",
        ylabel="Target y",
    )
    legend_below(left, ncols=4)

    slopes = np.linspace(slope - 2.0, slope + 2.0, 200)
    losses = [mean_squared_error(y, intercept + s * x) for s in slopes]
    right.plot(slopes, losses, color=BLUE, label="Mean squared error")
    right.scatter(
        [slope],
        [mse],
        s=80,
        color=ORANGE,
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
        label="Normal equation solution",
    )
    right.annotate(
        f"slope = {slope:.2f}\nMSE = {mse:.2f}",
        (slope, mse),
        xytext=(0, 26),
        textcoords="offset points",
        ha="center",
        color=INK,
        fontsize=9,
    )
    right.set(
        title="The solution sits at the bottom of the loss",
        xlabel="Slope (intercept held at its fitted value)",
        ylabel="Mean squared error",
        ylim=(0.0, None),
    )
    legend_below(right, ncols=2)

    save_figure(fig, "01_linear_regression.png", config)
    return {"slope": slope, "intercept": intercept, "R2": r_squared}
