"""Three dimensional Gaussian prior and Bradley Terry likelihood."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, roots_hermitenorm


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _features(value):
    value = np.asarray(value, dtype=float)
    if value.ndim == 0 or value.shape[-1] != 3 or not np.all(np.isfinite(value)):
        raise ValueError("Features must be finite with final dimension 3")
    return value


def design(a, b):
    a, b = _features(a), _features(b)
    if a.shape != b.shape:
        raise ValueError("A and B must have matching shapes")
    return a - b, -0.5 * np.sum(a * a - b * b, axis=-1)


def observations(a, b, y):
    difference, offset = design(a, b)
    y = np.asarray(y, dtype=float)
    if difference.ndim != 2 or y.shape != (len(difference),):
        raise ValueError("Expected A and B of shape (n, 3) and labels of shape (n,)")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("Labels must be 0 or 1, with 1 meaning A")
    return difference, offset, y


def utility(x, theta):
    return -0.5 * np.sum((_features(x) - _features(theta)) ** 2, axis=-1)


def choice_probability(a, b, theta, beta=1.0):
    """Return P(A chosen); theta is one ideal point of shape (3,)."""
    _positive(beta, "beta")
    theta = _features(theta)
    if theta.shape != (3,):
        raise ValueError("theta must have shape (3,)")
    difference, offset = design(a, b)
    return expit(beta * (np.einsum("...j,j->...", difference, theta) + offset))


def fit_map(a, b, y, center, tau=1.0, beta=1.0):
    """Optimize the continuous posterior, independently of the quadrature grid."""
    _positive(tau, "tau")
    _positive(beta, "beta")
    center = _features(center)
    if center.shape != (3,):
        raise ValueError("Prior center must have shape (3,)")
    difference, offset, y = observations(a, b, y)

    def objective(theta):
        logits = beta * (np.einsum("ij,j->i", difference, theta) + offset)
        residual = theta - center
        loss = np.sum(np.logaddexp(0, logits) - y * logits)
        loss += 0.5 * np.dot(residual, residual) / tau**2
        gradient = beta * np.einsum("ij,i->j", difference, expit(logits) - y) + residual / tau**2
        return loss, gradient

    result = minimize(objective, center, jac=True, method="BFGS", options={"gtol": 1e-7})
    if not result.success and np.linalg.norm(result.jac) > 1e-5:
        raise RuntimeError(f"MAP optimization failed: {result.message}")
    return result.x


@dataclass(frozen=True)
class Posterior:
    nodes: np.ndarray
    weights: np.ndarray
    beta: float
    log_evidence: float

    @property
    def mean(self):
        return np.einsum("i,ij->j", self.weights, self.nodes)

    def predict(self, a, b):
        difference, offset = design(a, b)
        logits = self.beta * (np.einsum("...j,kj->...k", difference, self.nodes)
                              + np.expand_dims(offset, -1))
        return np.einsum("...k,k->...", expit(logits), self.weights)


def posterior(a, b, y, center, tau=1.0, beta=1.0, order=15, adaptive=True):
    """Tensor Gauss Hermite quadrature with Gaussian importance correction.

    By default use a Gaussian proposal centered at the MAP, with inverse
    posterior Hessian covariance. Set adaptive=False to use the prior grid.
    Increase order to check accuracy. Node count is order**3.
    """
    _positive(tau, "tau")
    _positive(beta, "beta")
    if not isinstance(order, int) or order < 2:
        raise ValueError("Quadrature order must be an integer at least 2")
    center = _features(center)
    if center.shape != (3,):
        raise ValueError("Prior center must have shape (3,)")
    difference, offset, y = observations(a, b, y)
    roots, weights = roots_hermitenorm(order)
    indices = np.array(list(product(range(order), repeat=3)))
    standard_nodes = roots[indices]
    if adaptive and len(y):
        mode = fit_map(a, b, y, center, tau, beta)
        p = choice_probability(a, b, mode, beta)
        hessian = (np.eye(3) / tau**2
                   + beta**2 * np.einsum("ij,i,ik->jk", difference, p * (1 - p), difference))
        covariance = np.linalg.solve(hessian, np.eye(3))
        transform = np.linalg.cholesky(covariance)
        nodes = mode + np.einsum("ij,kj->ik", standard_nodes, transform)
        log_prior = (-1.5 * np.log(2 * np.pi) - 3 * np.log(tau)
                     - 0.5 * np.sum((nodes - center)**2, axis=1) / tau**2)
        log_proposal = (-1.5 * np.log(2 * np.pi) - np.log(np.diag(transform)).sum()
                        - 0.5 * np.sum(standard_nodes**2, axis=1))
        correction = log_prior - log_proposal
    else:
        nodes = center + tau * standard_nodes
        correction = 0
    log_weights = np.log(weights[indices]).sum(axis=1) - 1.5 * np.log(2 * np.pi)
    logits = beta * (np.einsum("ij,kj->ik", difference, nodes) + offset[:, None])
    log_likelihood = (y[:, None] * logits - np.logaddexp(0, logits)).sum(axis=0)
    log_joint = log_weights + log_likelihood + correction
    log_evidence = logsumexp(log_joint)
    return Posterior(nodes, np.exp(log_joint - log_evidence), beta, float(log_evidence))


def log_loss(probability, target):
    """Allow probability targets to compute expected loss in simulations."""
    probability = np.asarray(probability, dtype=float)
    target = np.asarray(target, dtype=float)
    if (not np.all(np.isfinite(probability)) or not np.all(np.isfinite(target))
            or np.any((probability < 0) | (probability > 1))
            or np.any((target < 0) | (target > 1))):
        raise ValueError("Probabilities and targets must be finite in [0, 1]")
    p = np.clip(probability, 1e-12, 1 - 1e-12)
    return float(np.mean(-target * np.log(p) - (1 - target) * np.log1p(-p)))


def accuracy(probability, labels):
    p, labels = np.asarray(probability), np.asarray(labels)
    return float(np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == labels)))
