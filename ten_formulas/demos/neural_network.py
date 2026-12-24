"""Figure 4: one neuron against a multi-layer network."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_moons

from ten_formulas.config import SEED, Metrics, RunConfig, set_seed
from ten_formulas.models.neural_network import NeuralNetwork
from ten_formulas.plotting import (
    GREEN,
    INK,
    MUTED,
    legend_below,
    make_grid,
    new_figure,
    save_figure,
    scatter_classes,
    shade_regions,
)


def demo_neural_network(config: RunConfig) -> Metrics:
    """Compare one neuron with a two-hidden-layer network on two moons."""
    set_seed()
    X, y = make_moons(n_samples=300, noise=0.2, random_state=SEED)
    settings = {"learning_rate": 0.1, "n_epochs": 4000}
    models = {
        "Single neuron": NeuralNetwork((2, 1)),
        "2-16-16-1 network": NeuralNetwork((2, 16, 16, 1)),
    }
    losses = {name: net.fit(X, y, **settings) for name, net in models.items()}
    accuracy = {
        name: float(np.mean((net.predict_proba(X) > 0.5) == y))
        for name, net in models.items()
    }

    fig = new_figure(
        "Neural Networks",
        r"$a^{(l)} = \phi(W^{(l)} a^{(l-1)} + b^{(l)})$,"
        r"    $W^{(l)} \leftarrow W^{(l)} - \eta\,"
        r"\partial \mathcal{L} / \partial W^{(l)}$",
        width=14.0,
    )
    axes = fig.subplots(1, 3)

    xx, yy, grid = make_grid(X, padding=0.4)
    subtitles = ("one straight boundary", "a curved boundary")
    for ax, (name, net), subtitle in zip(axes, models.items(), subtitles):
        probability = net.predict_proba(grid)
        shade_regions(ax, xx, yy, probability > 0.5)
        ax.contour(
            xx,
            yy,
            probability.reshape(xx.shape),
            levels=[0.5],
            colors=INK,
            linewidths=2.0,
        )
        scatter_classes(ax, X, y, ("Class 0", "Class 1"), 26.0)
        ax.set(
            title=f"{name}: {subtitle}\nTraining accuracy = "
            f"{accuracy[name]:.1%}",
            xlabel="Feature 1",
            ylabel="Feature 2",
        )
        legend_below(ax, ncols=2)

    epochs = np.arange(1, settings["n_epochs"] + 1)
    for (name, history), color, style in zip(
        losses.items(), (MUTED, GREEN), ("--", "-")
    ):
        axes[2].plot(epochs, history, color=color, linestyle=style, label=name)
    axes[2].set(
        title="Hidden layers keep reducing the loss\nafter one neuron stalls",
        xlabel="Epoch (log scale)",
        ylabel="Binary cross-entropy",
        xscale="log",
        ylim=(0.0, None),
    )
    legend_below(axes[2], ncols=2)

    save_figure(fig, "04_neural_network.png", config)
    return {
        "neuron accuracy": accuracy["Single neuron"],
        "network accuracy": accuracy["2-16-16-1 network"],
    }
