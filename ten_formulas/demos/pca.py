"""Figure 3: new axes along the directions of largest variance."""

from __future__ import annotations

import numpy as np

from ten_formulas.config import Metrics, RunConfig, set_seed
from ten_formulas.models.pca import fit_pca
from ten_formulas.plotting import (
    BLUE,
    INK,
    ORANGE,
    legend_below,
    new_figure,
    save_figure,
)


def demo_pca(config: RunConfig) -> Metrics:
    """Rotate correlated data onto the directions of largest variance."""
    set_seed()
    angle = np.deg2rad(32.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    latent = np.random.normal(size=(140, 2)) * np.array([2.4, 0.7])
    X = latent @ rotation.T + np.array([5.0, 3.0])

    pca = fit_pca(X)
    scores = pca.transform(X, n_components=2)
    reconstruction = pca.inverse_transform(scores[:, :1])
    ratio = pca.explained_variance_ratio

    fig = new_figure(
        "Principal Component Analysis (PCA)",
        r"$\Sigma = \frac{1}{n-1}(X - \mu)^\top (X - \mu)$,"
        r"    $\Sigma w_k = \lambda_k w_k$,    $Z = (X - \mu) W_k$",
    )
    left, right = fig.subplots(1, 2)

    for original, projected in zip(X, reconstruction):
        left.plot(
            *zip(original, projected), color="#c4c4c4", linewidth=0.8, zorder=1
        )
    left.scatter(
        X[:, 0],
        X[:, 1],
        s=30,
        color=BLUE,
        edgecolor="white",
        linewidth=0.7,
        zorder=2,
        label="Data point",
    )
    left.scatter(
        reconstruction[:, 0],
        reconstruction[:, 1],
        s=12,
        color=ORANGE,
        zorder=3,
        label="Projection on PC1",
    )
    for index, offset in enumerate([(16, -14), (4, 9)]):
        length = 2.0 * np.sqrt(pca.eigenvalues[index])
        tip = pca.mean + length * pca.components[:, index]
        left.annotate(
            "",
            xy=tip,
            xytext=pca.mean,
            zorder=4,
            arrowprops={
                "arrowstyle": "-|>",
                "color": INK,
                "lw": 2.0,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        left.annotate(
            f"PC{index + 1}",
            tip,
            xytext=offset,
            textcoords="offset points",
            color=INK,
            fontweight="bold",
            ha="center",
            zorder=5,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "pad": 1.0,
                "alpha": 0.8,
            },
        )
    left.set(
        title="Eigenvectors of the covariance matrix (arrows: 2 std. dev.)",
        xlabel="Feature 1",
        ylabel="Feature 2",
    )
    left.set_aspect("equal", adjustable="datalim")
    legend_below(left, ncols=2)

    right.axhline(0.0, color="#a8a8a8", linewidth=1.0, zorder=1)
    right.axvline(0.0, color="#a8a8a8", linewidth=1.0, zorder=1)
    right.scatter(
        scores[:, 0],
        scores[:, 1],
        s=30,
        color=BLUE,
        edgecolor="white",
        linewidth=0.7,
        zorder=2,
        label="Data point in PC coordinates",
    )
    right.set(
        title="In the new axes the scores are uncorrelated",
        xlabel=f"PC1 score ({ratio[0]:.1%} of variance)",
        ylabel=f"PC2 score ({ratio[1]:.1%} of variance)",
    )
    right.set_aspect("equal", adjustable="datalim")
    legend_below(right, ncols=1)

    save_figure(fig, "03_pca.png", config)
    return {"PC1 variance share": ratio[0], "PC2 variance share": ratio[1]}
