"""Shared colors, plot style and drawing helpers.

Nothing here knows about any particular model.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.figure import Figure

from ten_formulas.config import RunConfig

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
CLASS_COLORS = (BLUE, ORANGE, GREEN)
CLASS_MARKERS = ("o", "^", "s")  # shape repeats color, for color-blind readers
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def apply_plot_style() -> None:
    """Set the shared Matplotlib style, using a non-interactive backend."""
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#bdbdbd",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.labelcolor": MUTED,
            "axes.labelsize": 10,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "legend.labelcolor": INK,
            "lines.linewidth": 2.0,
            "font.family": "DejaVu Sans",
        }
    )


def new_figure(
    title: str, formula: str, width: float = 12.0, height: float = 5.8
) -> Figure:
    """Create a figure with a headline and its formula above the panels."""
    header_inches = 1.1
    fig = plt.figure(figsize=(width, height))
    fig.set_layout_engine(
        "constrained",
        rect=(0.0, 0.0, 1.0, 1.0 - header_inches / height),
        w_pad=0.12,
        h_pad=0.06,
    )
    fig.text(
        0.012,
        1.0 - 0.18 / height,
        title,
        fontsize=16,
        fontweight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.012, 1.0 - 0.56 / height, formula, fontsize=12, color=MUTED, va="top"
    )
    return fig


def save_figure(fig: Figure, filename: str, config: RunConfig) -> None:
    """Write the figure to the output directory and free its memory."""
    fig.savefig(config.output_dir / filename, dpi=config.dpi)
    plt.close(fig)


def legend_below(ax: Axes, ncols: int = 3, offset: float = 0.13) -> None:
    """Place the legend under the axes so it never hides data."""
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -offset),
        ncols=ncols,
        handletextpad=0.5,
        columnspacing=1.4,
        scatteryoffsets=[0.5],
    )


def tint(color: str, strength: float = 0.22) -> tuple[float, ...]:
    """Blend a color with white. ``strength`` is the share of color kept."""
    return tuple(1.0 - strength * (1.0 - c) for c in to_rgb(color))


def scatter_classes(
    ax: Axes,
    X: np.ndarray,
    labels: np.ndarray,
    names: Sequence[str],
    size: float = 34.0,
) -> None:
    """Scatter 2-D points with one color and one marker shape per class."""
    for index, name in enumerate(names):
        points = X[labels == index]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=size,
            color=CLASS_COLORS[index],
            marker=CLASS_MARKERS[index],
            edgecolor="white",
            linewidth=0.7,
            label=name,
            zorder=3,
        )


def make_grid(
    X: np.ndarray, padding: float = 0.6, resolution: int = 300
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mesh coordinates and the flattened grid that covers ``X``."""
    lower, upper = X.min(axis=0) - padding, X.max(axis=0) + padding
    xx, yy = np.meshgrid(
        np.linspace(lower[0], upper[0], resolution),
        np.linspace(lower[1], upper[1], resolution),
    )
    return xx, yy, np.column_stack([xx.ravel(), yy.ravel()])


def shade_regions(
    ax: Axes,
    xx: np.ndarray,
    yy: np.ndarray,
    labels: np.ndarray,
    n_classes: int = 2,
) -> None:
    """Fill the plane with a light tint of the predicted class color."""
    ax.pcolormesh(
        xx,
        yy,
        labels.reshape(xx.shape),
        cmap=ListedColormap([tint(c) for c in CLASS_COLORS[:n_classes]]),
        vmin=-0.5,
        vmax=n_classes - 0.5,
        shading="nearest",
        rasterized=True,
        zorder=0,
    )
    ax.grid(False)
