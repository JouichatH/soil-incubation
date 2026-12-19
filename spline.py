"""Monotone spline member of the Chapter 3 curve ensemble."""

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import softmax

from boosting import JointBoost

KNOTS = [0, 0, 1, 3, 6, 12, 22, 35, 50, 50]
INTEGRAL = BSpline(KNOTS, np.eye(8), 1, extrapolate=False).antiderivative()


def basis(dose):
    """Integrate the linear B-splines, anchoring each channel at 0 and 1."""
    return (INTEGRAL(dose) - INTEGRAL(0)) / (INTEGRAL(50) - INTEGRAL(0))


def decode(z, design, initial_ph, jacobian=False):
    # The extra zero logit leaves room for a final pH below 12.
    weights = softmax(np.c_[np.zeros(len(z)), z], axis=1)[:, 1:]
    fraction = np.einsum("nmk,nk->nm", design, weights)
    cap = 12 - initial_ph
    prediction = cap[:, None] * fraction
    if not jacobian:
        return prediction
    jac = cap[:, None, None] * weights[:, None, :] * (design - fraction[:, :, None])
    return prediction, jac


class SplineBoost(JointBoost):
    bounds = -12.0, 12.0

    def _whiten(self, h):
        h = h + self.damping * np.diag(np.diag(h)) + 1e-7 * np.eye(8)
        values, vectors = np.linalg.eigh(h)
        return (vectors * (1 / np.sqrt(values))) @ vectors.T

    def fit(self, x, dose, observed, initial_ph):
        design = basis(dose)
        weights = np.full_like(observed, 1 / observed.shape[1], dtype=float)

        def loss_fn(z):
            prediction, jac = decode(z, design, initial_ph, jacobian=True)
            r = prediction - observed
            loss = 0.5 * np.mean(np.sum(weights * r * r, axis=1))
            gradient = np.sum((weights * r)[..., None] * jac, axis=1)
            flat = jac.reshape(-1, 8)
            curvature = flat.T @ (flat * weights.ravel()[:, None]) / len(z)
            return loss, gradient, curvature

        def common_curve(v):
            loss, gradient, _ = loss_fn(np.tile(v, (len(x), 1)))
            return loss, gradient.mean(axis=0)

        fits = [
            minimize(
                common_curve,
                start,
                jac=True,
                bounds=[self.bounds] * 8,
                method="L-BFGS-B",
                options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-9},
            )
            for start in (np.full(8, -2.0), np.linspace(0, -4, 8))
        ]
        best = min((fit for fit in fits if np.isfinite(fit.fun)), key=lambda fit: fit.fun)
        return self._fit_updates(x, best.x, loss_fn)
