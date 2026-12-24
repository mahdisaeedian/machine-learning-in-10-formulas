"""Check every from-scratch model against an independent answer.

Most tests compare with the matching scikit-learn estimator. The rest use a
numerical gradient, a closed-form solution, or a mathematical property.
"""

import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from ten_formulas import models
from ten_formulas.config import set_seed
from ten_formulas.gradient_check import numerical_gradient
from ten_formulas.models._shared import (
    add_intercept,
    binary_cross_entropy,
    sigmoid,
)


@pytest.fixture(autouse=True)
def _seed():
    set_seed()


def test_linear_regression_matches_sklearn():
    X = np.random.normal(size=(80, 3))
    y = X @ [1.0, -2.0, 0.5] + 3.0 + np.random.normal(size=80)
    theta = models.fit_linear_regression(X, y)
    reference = LinearRegression().fit(X, y)
    np.testing.assert_allclose(theta[0], reference.intercept_, atol=1e-10)
    np.testing.assert_allclose(theta[1:], reference.coef_, atol=1e-10)


def test_logistic_regression_matches_sklearn():
    X, y = make_blobs(
        160, centers=[(-1, -1), (1, 1)], cluster_std=1.3, random_state=0
    )
    theta = models.fit_logistic_regression(X, y, n_iterations=20_000)
    reference = LogisticRegression(C=1e12, tol=1e-10, max_iter=10_000)
    reference.fit(X, y)
    np.testing.assert_allclose(theta[0], reference.intercept_[0], atol=1e-4)
    np.testing.assert_allclose(theta[1:], reference.coef_[0], atol=1e-4)


def test_sigmoid_and_loss_are_stable_for_extreme_scores():
    z = np.array([-1000.0, 0.0, 1000.0])
    np.testing.assert_allclose(sigmoid(z), [0.0, 0.5, 1.0])
    assert np.isfinite(binary_cross_entropy(np.array([1, 0, 0]), z))


def test_pca_matches_sklearn():
    X = np.random.normal(size=(100, 4)) @ np.random.normal(size=(4, 4))
    pca, reference = models.fit_pca(X), PCA().fit(X)
    np.testing.assert_allclose(pca.eigenvalues, reference.explained_variance_)
    # Eigenvectors are unique only up to sign.
    alignment = np.abs(
        np.sum(pca.components.T * reference.components_, axis=1)
    )
    np.testing.assert_allclose(alignment, 1.0)
    full = pca.inverse_transform(pca.transform(X, n_components=4))
    np.testing.assert_allclose(full, X)


@pytest.mark.parametrize("layers", [(2, 1), (2, 5, 1), (2, 6, 4, 1)])
def test_backpropagation_matches_numerical_gradient(layers):
    X, y = make_moons(40, noise=0.2, random_state=0)
    net = models.NeuralNetwork(layers)
    weight_grads, bias_grads, _ = net.gradients(X, y)
    for values, analytic in zip(
        net.weights + net.biases, weight_grads + bias_grads
    ):
        numerical = numerical_gradient(
            lambda: binary_cross_entropy(y, net.forward(X)[1]), values
        )
        np.testing.assert_allclose(analytic, numerical, atol=1e-7)


@pytest.mark.parametrize("k", [1, 5, 15])
def test_knn_matches_sklearn(k):
    X, y = make_moons(200, noise=0.3, random_state=0)
    queries = np.random.uniform(-2, 3, size=(500, 2))
    reference = KNeighborsClassifier(k).fit(X, y).predict(queries)
    np.testing.assert_array_equal(
        models.predict_knn(X, y, queries, k), reference
    )


def test_naive_bayes_matches_sklearn():
    X, y = make_blobs(200, centers=3, cluster_std=2.5, random_state=0)
    probabilities = models.GaussianNaiveBayes().fit(X, y).predict_proba(X)
    reference = GaussianNB().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(probabilities, reference, atol=1e-10)


def test_gradient_descent_respects_the_stability_limit():
    hessian = np.diag([4.0, 1.0])  # J = 0.5 theta' H theta, limit = 2 / 4
    start = np.array([1.0, 1.0])
    below = models.gradient_descent(lambda t: hessian @ t, start, 0.45, 300)
    above = models.gradient_descent(lambda t: hessian @ t, start, 0.55, 300)
    np.testing.assert_allclose(below[-1], 0.0, atol=1e-10)
    assert np.linalg.norm(above[-1]) > 1e6


@pytest.mark.parametrize(("C", "gamma"), [(1.0, 1.0), (10.0, 0.5), (1.0, 60)])
def test_svm_matches_sklearn(C, gamma):
    X, y = make_circles(160, noise=0.13, factor=0.45, random_state=0)
    y = 2.0 * y - 1.0
    model = models.RBFSupportVectorMachine(C, gamma, tolerance=1e-8).fit(X, y)
    reference = SVC(C=C, gamma=gamma, tol=1e-8).fit(X, y)
    queries = np.random.uniform(-1.5, 1.5, size=(500, 2))
    np.testing.assert_allclose(
        model.decision_function(queries),
        reference.decision_function(queries),
        atol=1e-5,
    )
    assert abs(model.dual_coef.sum()) < 1e-9  # constraint: sum(alpha y) = 0
    assert np.abs(model.dual_coef).max() <= C


def test_perceptron_converges_only_on_separable_data():
    X, y = make_blobs(
        100, centers=[(0, 0), (4, 4)], cluster_std=0.7, random_state=0
    )
    result = models.fit_perceptron(X, 2.0 * y - 1.0)
    predictions = np.sign(add_intercept(X) @ result.weights)
    assert result.converged
    np.testing.assert_array_equal(predictions, 2.0 * y - 1.0)

    X_xor = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    y_xor = np.array([-1.0, -1.0, 1.0, 1.0])
    assert not models.fit_perceptron(X_xor, y_xor, max_epochs=500).converged


def test_attention_matches_a_direct_loop():
    Q, K, V = (np.random.normal(size=(2, 5, 3)) for _ in range(3))
    output, weights = models.scaled_dot_product_attention(Q, K, V)
    for batch in range(2):
        for query in range(5):
            scores = [Q[batch, query] @ key / np.sqrt(3) for key in K[batch]]
            expected = np.exp(scores) / np.sum(np.exp(scores))
            np.testing.assert_allclose(weights[batch, query], expected)
            np.testing.assert_allclose(
                output[batch, query], expected @ V[batch]
            )


@pytest.mark.parametrize("masked", [False, True])
def test_attention_gradient_matches_numerical_gradient(masked):
    Q, K = (np.random.normal(size=(2, 5, 3)) for _ in range(2))
    V, direction = (np.random.normal(size=(2, 5, 4)) for _ in range(2))
    mask = models.causal_mask(5) if masked else None

    def loss():
        output, _ = models.scaled_dot_product_attention(Q, K, V, mask)
        return float(np.sum(output * direction))

    _, weights = models.scaled_dot_product_attention(Q, K, V, mask)
    gradients = models.attention_gradients(Q, K, V, weights, direction)
    for values, analytic in zip((Q, K, V), gradients):
        numerical = numerical_gradient(loss, values)
        np.testing.assert_allclose(analytic, numerical, atol=1e-8)


def test_attention_head_gradient_matches_numerical_gradient():
    head = models.AttentionHead(n_inputs=6, n_classes=4, d_k=3)
    X = np.random.normal(size=(3, 5, 6))
    labels = np.random.randint(4, size=(3, 5))
    parameters = (head.W_q, head.W_k, head.W_v)
    for values, analytic in zip(parameters, head.gradients(X, labels)):
        numerical = numerical_gradient(lambda: head.loss(X, labels), values)
        np.testing.assert_allclose(analytic, numerical, atol=1e-8)


def test_causal_mask_hides_the_future():
    Q = K = V = np.random.normal(size=(6, 4))
    output, weights = models.scaled_dot_product_attention(
        Q, K, V, models.causal_mask(6)
    )
    assert np.all(weights[np.triu_indices(6, k=1)] == 0.0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    # Changing the last position must not affect earlier outputs.
    K_new, V_new = K.copy(), V.copy()
    K_new[-1], V_new[-1] = 9.0, 9.0
    changed, _ = models.scaled_dot_product_attention(
        Q, K_new, V_new, models.causal_mask(6)
    )
    np.testing.assert_allclose(changed[:-1], output[:-1])
