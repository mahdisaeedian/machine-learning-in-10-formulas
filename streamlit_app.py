"""Interactive demo: move a slider and watch a model change.

Run it with ``streamlit run streamlit_app.py``. The models are the same
from-scratch NumPy code as in the rest of the repository.
"""

from __future__ import annotations

import numpy as np
import streamlit as st
from matplotlib.figure import Figure
from sklearn.datasets import make_circles, make_moons

from ten_formulas.config import SEED, set_seed
from ten_formulas.demos import gradient_descent as descent
from ten_formulas.demos import knn, svm
from ten_formulas.models import (
    RBFSupportVectorMachine,
    gradient_descent,
    predict_knn,
)
from ten_formulas.plotting import BLUE, ORANGE, apply_plot_style, legend_below

REPOSITORY = "https://github.com/mahdisaeedian/machine-learning-in-10-formulas"


def accuracy(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Share of correct predictions."""
    return float(np.mean(predicted == actual))


def show_accuracy(train: float, test: float) -> None:
    """Display accuracy on seen and unseen data side by side."""
    seen, unseen = st.columns(2)
    seen.metric("Accuracy, seen data", f"{train:.1%}")
    unseen.metric("Accuracy, new data", f"{test:.1%}")


def knn_tab() -> None:
    """Let the reader change k."""
    controls, picture = st.columns([1, 2])
    X, y = make_moons(200, noise=0.3, random_state=SEED)
    X_new, y_new = make_moons(1000, noise=0.3, random_state=SEED + 1)
    with controls:
        st.subheader("How many neighbors get a vote?")
        k = st.slider("Neighbors (k)", 1, 99, 1, step=2)
        show_accuracy(
            accuracy(predict_knn(X, y, X, k), y),
            accuracy(predict_knn(X, y, X_new, k), y_new),
        )
        st.write(
            "Each point takes the majority class of its k nearest neighbors. "
            "With k = 1 the model memorizes the noise: it is perfect on data "
            "it has seen and weaker on new data. Raise k to smooth the "
            "boundary, then keep going to see it become too simple."
        )
    figure = Figure(figsize=(7, 5.4), layout="constrained")
    ax = figure.subplots()
    knn.draw_regions(ax, X, y, k)
    ax.set(xlabel="Feature 1", ylabel="Feature 2", title=f"k = {k}")
    legend_below(ax, ncols=2)
    picture.pyplot(figure)


def svm_tab() -> None:
    """Let the reader change gamma and C."""
    controls, picture = st.columns([1, 2])
    X, y01 = make_circles(160, noise=0.13, factor=0.45, random_state=SEED)
    X_new, y01_new = make_circles(
        1000, noise=0.13, factor=0.45, random_state=SEED + 1
    )
    with controls:
        st.subheader("How far does each point reach?")
        gamma = st.select_slider(
            "Gamma", [0.1, 0.3, 1, 3, 10, 30, 60, 100, 300], value=1
        )
        penalty = st.select_slider(
            "Penalty for mistakes (C)", [0.1, 1, 10, 100], value=1
        )
        model = RBFSupportVectorMachine(C=penalty, gamma=gamma)
        model.fit(X, 2.0 * y01 - 1.0)
        show_accuracy(
            accuracy(model.decision_function(X) > 0, y01 == 1),
            accuracy(model.decision_function(X_new) > 0, y01_new == 1),
        )
        st.metric("Support vectors", f"{len(model.support)} of {len(X)}")
        st.write(
            "A small gamma gives every point a wide influence and a smooth "
            "boundary. A large gamma makes influence very local, so the "
            "boundary wraps around single points and new data suffers."
        )
    figure = Figure(figsize=(7, 5.6), layout="constrained")
    ax = figure.subplots()
    svm.draw_boundary(ax, X, y01, model)
    ax.set(
        xlabel="Feature 1",
        ylabel="Feature 2",
        title=f"gamma = {gamma:g}, C = {penalty:g}",
    )
    legend_below(ax, ncols=2)
    picture.pyplot(figure)


def gradient_tab() -> None:
    """Let the reader change the learning rate."""
    controls, picture = st.columns([1, 2])
    set_seed()
    bowl = descent.make_bowl()
    limit = bowl.stability_limit
    with controls:
        st.subheader("How big should each step be?")
        eta = st.slider("Learning rate", 0.05, 3.0, 0.3, step=0.05)
        n_steps = st.slider("Steps", 5, 100, 40, step=5)
        path = gradient_descent(bowl.gradient, descent.START, eta, n_steps)
        excess = bowl.excess_loss(path)
        stable = eta < limit
        st.metric("Distance from the best loss", f"{excess[-1]:.3g}")
        if stable:
            st.success(f"Stable: the limit is {limit:.2f}.")
        else:
            st.error(f"Diverges: the rate is above the limit, {limit:.2f}.")
        st.write(
            "Each step moves downhill. Small steps are safe and slow. Larger "
            "ones are faster until they start to overshoot the valley. Past "
            "the limit, the loss grows instead of shrinking."
        )
    figure = Figure(figsize=(7, 7.6), layout="constrained")
    top, bottom = figure.subplots(2, 1, height_ratios=[1.6, 1.0])
    color = BLUE if stable else ORANGE
    style = {"color": color, "marker": "o", "markeredgecolor": "white"}
    descent.draw_bowl(top, bowl)
    top.plot(*descent.visible_part(path).T, linewidth=1.4, zorder=3, **style)
    top.set(
        xlabel="Parameter 1",
        ylabel="Parameter 2",
        title=f"Path over the loss, learning rate = {eta:.2f}",
    )
    bottom.plot(np.maximum(excess, 1e-16), markersize=4, **style)
    bottom.set(
        xlabel="Step",
        ylabel="Loss above the minimum",
        yscale="log",
        title="Is the loss falling?",
    )
    picture.pyplot(figure)


def main() -> None:
    """Lay out the page."""
    st.set_page_config(page_title="ML in 10 formulas", layout="wide")
    apply_plot_style()
    st.title("Machine Learning in 10 Formulas")
    st.markdown(
        "Move a slider and watch the model change. Everything is computed "
        f"from scratch in NumPy. [Code and formulas on GitHub]({REPOSITORY}), "
        "by [Mahdi Saeedian](https://github.com/mahdisaeedian)."
    )
    neighbors, vectors, steps = st.tabs(
        ["K-nearest neighbors", "Support vector machine", "Gradient descent"]
    )
    with neighbors:
        knn_tab()
    with vectors:
        svm_tab()
    with steps:
        gradient_tab()


main()
