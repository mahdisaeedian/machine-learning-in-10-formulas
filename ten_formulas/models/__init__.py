"""The core mathematics: pure NumPy, no plotting."""

from ten_formulas.models.attention import (
    AttentionHead,
    attention_gradients,
    causal_mask,
    scaled_dot_product_attention,
)
from ten_formulas.models.gradient_descent import gradient_descent
from ten_formulas.models.knn import nearest_neighbors, predict_knn
from ten_formulas.models.linear_regression import fit_linear_regression
from ten_formulas.models.logistic_regression import fit_logistic_regression
from ten_formulas.models.naive_bayes import GaussianNaiveBayes
from ten_formulas.models.neural_network import NeuralNetwork
from ten_formulas.models.pca import fit_pca
from ten_formulas.models.perceptron import fit_perceptron
from ten_formulas.models.svm import RBFSupportVectorMachine, rbf_kernel

__all__ = [
    "AttentionHead",
    "GaussianNaiveBayes",
    "NeuralNetwork",
    "RBFSupportVectorMachine",
    "attention_gradients",
    "causal_mask",
    "fit_linear_regression",
    "fit_logistic_regression",
    "fit_pca",
    "fit_perceptron",
    "gradient_descent",
    "nearest_neighbors",
    "predict_knn",
    "rbf_kernel",
    "scaled_dot_product_attention",
]
