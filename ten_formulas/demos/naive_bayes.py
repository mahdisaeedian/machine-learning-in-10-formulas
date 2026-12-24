"""Figure 6: per-feature likelihoods and decision regions."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs

from ten_formulas.config import SEED, Metrics, RunConfig, set_seed
from ten_formulas.models.naive_bayes import GaussianNaiveBayes
from ten_formulas.plotting import (
    CLASS_COLORS,
    INK,
    legend_below,
    make_grid,
    new_figure,
    save_figure,
    scatter_classes,
    shade_regions,
)


def demo_naive_bayes(config: RunConfig) -> Metrics:
    """Combine per-feature Gaussian likelihoods into a class posterior."""
    set_seed()
    X, y = make_blobs(
        n_samples=240,
        centers=[(-3.0, 0.0), (1.0, 3.2), (2.8, -1.8)],
        cluster_std=[1.0, 1.3, 0.9],
        random_state=SEED,
    )
    model = GaussianNaiveBayes().fit(X, y)
    accuracy = float(np.mean(model.predict(X) == y))
    names = ("Class A", "Class B", "Class C")

    fig = new_figure(
        "Naive Bayes (Gaussian)",
        r"$P(c \mid x) \propto P(c) \prod_j "
        r"\mathcal{N}(x_j;\, \mu_{cj}, \sigma_{cj}^2)$",
        height=6.2,
    )
    panels = fig.subplot_mosaic(
        [["plane", "feature_1"], ["plane", "feature_2"]],
        width_ratios=[1.25, 1.0],
    )

    plane = panels["plane"]
    xx, yy, grid = make_grid(X, padding=0.8)
    regions = model.predict(grid)
    shade_regions(plane, xx, yy, regions, n_classes=3)
    for index in range(3):
        # A density contour per class: ellipses aligned with the axes.
        squared = (
            (grid - model.means[index]) ** 2 / model.variances[index]
        ).sum(axis=1)
        plane.contour(
            xx,
            yy,
            squared.reshape(xx.shape),
            levels=[1.0, 4.0],
            colors=[CLASS_COLORS[index]],
            linewidths=1.4,
        )
    plane.contour(
        xx,
        yy,
        regions.reshape(xx.shape),
        levels=[0.5, 1.5],
        colors=INK,
        linewidths=1.8,
    )
    scatter_classes(plane, X, y, names, 28.0)
    plane.set(
        title=f"Decision regions, accuracy = {accuracy:.1%}\n"
        "Ellipses: 1 and 2 std. dev. of each class",
        xlabel="Feature 1",
        ylabel="Feature 2",
    )
    legend_below(plane)

    for feature in range(2):
        ax = panels[f"feature_{feature + 1}"]
        values = np.linspace(
            X[:, feature].min() - 1.0, X[:, feature].max() + 1.0, 400
        )
        probe = np.repeat(values[:, None], 2, axis=1)
        density = np.exp(model.feature_log_likelihood(probe)[:, :, feature])
        for index, name in enumerate(names):
            ax.plot(values, density[:, index], color=CLASS_COLORS[index])
            ax.fill_between(
                values,
                density[:, index],
                color=CLASS_COLORS[index],
                alpha=0.12,
                linewidth=0,
            )
            peak = density[:, index].argmax()
            ax.annotate(
                name,
                (values[peak], density[peak, index]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=INK,
            )
        ax.set(
            title=f"Likelihood of feature {feature + 1} in each class",
            xlabel=f"Feature {feature + 1}",
            ylabel="Density",
            ylim=(0.0, density.max() * 1.2),
        )

    save_figure(fig, "06_naive_bayes.png", config)
    return {"accuracy": accuracy}
