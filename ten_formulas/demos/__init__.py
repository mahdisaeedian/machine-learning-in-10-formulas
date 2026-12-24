"""One figure per formula, in the order of the README."""

from collections.abc import Callable

from ten_formulas.config import Metrics, RunConfig
from ten_formulas.demos.attention import demo_attention
from ten_formulas.demos.gradient_descent import demo_gradient_descent
from ten_formulas.demos.knn import demo_knn
from ten_formulas.demos.linear_regression import demo_linear_regression
from ten_formulas.demos.logistic_regression import demo_logistic_regression
from ten_formulas.demos.naive_bayes import demo_naive_bayes
from ten_formulas.demos.neural_network import demo_neural_network
from ten_formulas.demos.pca import demo_pca
from ten_formulas.demos.perceptron import demo_perceptron
from ten_formulas.demos.svm import demo_svm_rbf

DEMOS: dict[str, Callable[[RunConfig], Metrics]] = {
    "linear": demo_linear_regression,
    "logistic": demo_logistic_regression,
    "pca": demo_pca,
    "neural": demo_neural_network,
    "knn": demo_knn,
    "bayes": demo_naive_bayes,
    "gradient": demo_gradient_descent,
    "svm": demo_svm_rbf,
    "perceptron": demo_perceptron,
    "attention": demo_attention,
}
