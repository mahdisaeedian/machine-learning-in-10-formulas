"""Gaussian Naive Bayes, computed in log space."""

from __future__ import annotations

import numpy as np


class GaussianNaiveBayes:
    """Naive Bayes with one independent Gaussian per feature and class."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianNaiveBayes:
        """Estimate class priors, feature means and feature variances."""
        self.classes = np.unique(y)
        groups = [X[y == c] for c in self.classes]
        self.priors = np.array([len(group) / len(X) for group in groups])
        self.means = np.array([group.mean(axis=0) for group in groups])
        self.variances = np.array([group.var(axis=0) for group in groups])
        self.variances += 1e-9 * X.var(axis=0).max()  # avoids zero variance
        return self

    def feature_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """Log p(x_j | c), with shape (n_samples, n_classes, n_features)."""
        squared = (X[:, None, :] - self.means) ** 2 / self.variances
        return -0.5 * (np.log(2.0 * np.pi * self.variances) + squared)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Posterior p(c | x), from Bayes' rule in log space."""
        log_joint = np.log(self.priors) + self.feature_log_likelihood(X).sum(
            axis=2
        )
        log_joint -= log_joint.max(axis=1, keepdims=True)
        joint = np.exp(log_joint)
        return joint / joint.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Class with the largest posterior probability."""
        return self.classes[self.predict_proba(X).argmax(axis=1)]
