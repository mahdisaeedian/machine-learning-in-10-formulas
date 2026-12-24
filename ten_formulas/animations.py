"""Animated GIFs of the two methods that are easiest to grasp in motion."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from ten_formulas.config import RunConfig, set_seed
from ten_formulas.demos import gradient_descent as descent
from ten_formulas.demos import perceptron
from ten_formulas.models._shared import add_intercept
from ten_formulas.models.gradient_descent import gradient_descent
from ten_formulas.models.perceptron import fit_perceptron
from ten_formulas.plotting import (
    BLUE,
    GREEN,
    INK,
    ORANGE,
    legend_below,
    new_figure,
    scatter_classes,
)

GIF_DPI = 80


def grab_frame(fig: Figure) -> Image.Image:
    """Render the figure to an image."""
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def save_gif(
    frames: list[Image.Image], path: Path, frame_ms: int, hold_ms: int = 2500
) -> None:
    """Write a looping GIF that pauses on its last frame.

    All frames share one palette, without dithering, so flat areas do not
    flicker and the file stays small.
    """
    colors = np.array(frames[-1].quantize(colors=128).getpalette())
    colors = colors.reshape(-1, 3)
    colors[colors.min(axis=1) > 245] = 255  # keep the background white
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors.ravel().tolist())
    indexed = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE)
        for frame in frames
    ]
    durations = [frame_ms] * (len(frames) - 1) + [hold_ms]
    indexed[0].save(
        path,
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def animate_gradient_descent(config: RunConfig) -> Path:
    """Race three learning rates down the same loss surface."""
    set_seed()
    n_steps = 40
    bowl = descent.make_bowl()
    fig = new_figure(
        "Gradient Descent",
        r"$\theta_{t+1} = \theta_t - \eta\, \nabla J(\theta_t)$",
        width=11.0,
        height=5.6,
    )
    fig.set_dpi(GIF_DPI)
    left, right = fig.subplots(1, 2, width_ratios=[1.15, 1.0])
    descent.draw_bowl(left, bowl)

    runs = []
    for name, share, color, marker in (
        ("Too small", 0.04, BLUE, "o"),
        ("Well chosen", 0.85, GREEN, "s"),
        ("Too large", 1.1, ORANGE, "^"),
    ):
        eta = share * bowl.stability_limit
        path = gradient_descent(bowl.gradient, descent.START, eta, n_steps)
        style = {
            "color": color,
            "marker": marker,
            "markeredgecolor": "white",
            "markeredgewidth": 0.6,
            "label": f"{name} (η = {eta:.2f})",
        }
        trail = left.plot([], [], linewidth=1.4, markersize=6, **style)[0]
        curve = right.plot([], [], markersize=6, markevery=4, **style)[0]
        shown = descent.visible_part(path)
        runs.append((shown, bowl.excess_loss(path), trail, curve))

    left.set(xlabel="Parameter θ₁", ylabel="Parameter θ₂")
    left.set_title("Paths over the loss J(θ)")
    right.set(
        xlabel="Iteration t",
        ylabel="J(θ) minus its minimum (log scale)",
        yscale="log",
        xlim=(-1, n_steps + 1),
        ylim=(1e-13, 1e8),
    )
    for ax in (left, right):
        legend_below(ax, ncols=2)

    frames = []
    for step in range(n_steps + 1):
        for shown, excess, trail, curve in runs:
            trail.set_data(shown[: step + 1].T)
            curve.set_data(np.arange(step + 1), excess[: step + 1])
        right.set_title(f"Iteration {step}")
        frames.append(grab_frame(fig))
        if step == 0:
            fig.set_layout_engine("none")  # keep the panels still
    plt.close(fig)

    path = config.output_dir / "gradient_descent.gif"
    save_gif(frames, path, frame_ms=180)
    return path


def animate_perceptron(config: RunConfig) -> Path:
    """Show the boundary jump each time the perceptron makes a mistake."""
    set_seed()
    X, y01 = perceptron.make_separable_data()
    y = 2.0 * y01 - 1.0
    result = fit_perceptron(X, y)
    n_updates = len(result.updates)
    scores = add_intercept(X) @ result.updates.T
    accuracy = np.mean(np.sign(scores) == y[:, None], axis=0)

    fig = new_figure(
        "Perceptron",
        r"On a mistake: $w \leftarrow w + \eta\, y_i x_i$",
        width=11.0,
        height=5.6,
    )
    fig.set_dpi(GIF_DPI)
    left, right = fig.subplots(1, 2, width_ratios=[1.15, 1.0])
    scatter_classes(left, X, y01, perceptron.CLASS_NAMES)
    low, high = X.min(axis=0) - 0.6, X.max(axis=0) + 0.6
    x1 = np.array([low[0], high[0]])
    line = left.plot([], [], color=INK, linewidth=2.4, label="Boundary")[0]
    culprit = left.plot(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=15,
        markerfacecolor="none",
        markeredgecolor=INK,
        markeredgewidth=1.6,
        label="Mistake that caused the update",
    )[0]
    left.set(
        xlabel="Feature 1",
        ylabel="Feature 2",
        xlim=(low[0], high[0]),
        ylim=(low[1], high[1]),
    )
    left.set_title("Update 1")
    legend_below(left, ncols=2)

    curve = right.plot([], [], color=GREEN, label="Training accuracy")[0]
    right.set(
        xlabel="Number of updates",
        ylabel="Share of points classified correctly",
        xlim=(0, n_updates + 1),
        ylim=(0.4, 1.02),
    )
    right.set_title("Progress is uneven, but it reaches 100%")
    legend_below(right, ncols=1)

    frames = []
    for update, weights in enumerate(result.updates):
        line.set_data(x1, perceptron.boundary(weights, x1))
        culprit.set_data(X[result.mistakes[update]][:, None])
        curve.set_data(np.arange(1, update + 2), accuracy[: update + 1])
        left.set_title(f"Update {update + 1} of {n_updates}")
        if update == n_updates - 1:
            culprit.set_data([], [])
            left.set_title(f"Converged after {n_updates} updates")
        frames.append(grab_frame(fig))
        if update == 0:
            fig.set_layout_engine("none")
    plt.close(fig)

    path = config.output_dir / "perceptron.gif"
    save_gif(frames, path, frame_ms=220)
    return path


ANIMATIONS: dict[str, Callable[[RunConfig], Path]] = {
    "gradient": animate_gradient_descent,
    "perceptron": animate_perceptron,
}
