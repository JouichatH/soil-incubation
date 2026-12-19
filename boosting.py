"""Joint tree updates for curve parameters. Each row is one soil."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor

from curves import parameters

LOW = np.array([-12.0, np.log(1e-6)])
HIGH = np.array([12.0, np.log(100.0)])


def objective(z, dose, observed, initial_ph):
    """Mean loss, per-soil gradients and a shared Gauss–Newton matrix."""
    a, k = parameters(z, initial_ph)
    kd = k[:, None] * dose
    response = -np.expm1(-kd)
    prediction = a[:, None] * response
    residual = prediction - observed
    jac = np.stack(
        [
            a[:, None] * (1 - expit(z[:, :1])) * response,
            a[:, None] * kd * np.exp(-kd),
        ],
        axis=-1,
    )
    weights = np.full_like(observed, 1 / observed.shape[1], dtype=float)
    gradient = np.einsum("nm,nm,nmk->nk", weights, residual, jac)
    curvature = np.einsum("nm,nmi,nmj->ij", weights, jac, jac) / len(z)
    return 0.5 * np.mean(residual**2), gradient, curvature


def starting_curve(dose, observed, initial_ph):
    """Find a common starting curve from six amplitude/rate combinations."""

    def loss(pair):
        z = np.tile(pair, (len(observed), 1))
        value, gradient, _ = objective(z, dose, observed, initial_ph)
        return value, gradient.mean(axis=0)

    fits = [
        minimize(
            loss,
            [np.log(q / (1 - q)), np.log(rate)],
            jac=True,
            bounds=list(zip(LOW, HIGH)),
            method="L-BFGS-B",
            options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-9},
        )
        for q in (0.15, 0.4, 0.8)
        for rate in (0.02, 0.2)
    ]
    finite = [fit for fit in fits if np.isfinite(fit.fun)]
    if not finite:
        raise ValueError("No finite starting curve.")
    return min(finite, key=lambda fit: fit.fun).x


class JointBoost:
    bounds = LOW, HIGH

    def __init__(self, stages=400, depth=1, min_leaf=5, learning_rate=0.3, damping=0.1):
        self.stages = stages
        self.depth = depth
        self.min_leaf = min_leaf
        self.learning_rate = learning_rate
        self.damping = damping

    def fit(self, x, dose, observed, initial_ph):
        """Fit to pH gains at positive doses. The starting pH is supplied separately."""
        x, dose, observed, initial_ph = [
            np.asarray(v, dtype=float) for v in (x, dose, observed, initial_ph)
        ]
        if x.ndim != 2 or initial_ph.shape != (len(x),) or dose.ndim != 2:
            raise ValueError(
                "Use a feature matrix, one starting pH per soil and a dose matrix."
            )
        if dose.shape != observed.shape or len(dose) != len(x) or not dose.size:
            raise ValueError("Dose and gain matrices must align with the feature rows.")
        if not all(np.isfinite(v).all() for v in (x, dose, observed, initial_ph)):
            raise ValueError("Inputs must be finite.")
        if np.any(dose <= 0) or np.any(initial_ph >= 12):
            raise ValueError("Expected positive doses and starting pH below 12.")

        def loss_fn(z):
            return objective(z, dose, observed, initial_ph)

        return self._fit_updates(x, starting_curve(dose, observed, initial_ph), loss_fn)

    def _whiten(self, h):
        h += self.damping * np.diag(np.diag(h)) + 1e-8 * np.eye(2)
        values, vectors = np.linalg.eigh(h)
        return (vectors / np.sqrt(values)) @ vectors.T

    def _fit_updates(self, x, start, loss_fn):
        self.start = start
        z = np.tile(start, (len(x), 1))
        self.updates = []
        for stage in range(self.stages):
            loss, gradient, h = loss_fn(z)
            transform = self._whiten(h)

            # A single tree corrects all coordinates in the same leaves.
            tree = DecisionTreeRegressor(
                max_depth=self.depth, min_samples_leaf=self.min_leaf, random_state=42 + stage
            )
            tree.fit(x, -gradient @ transform)
            direction = tree.predict(x) @ transform
            scale = max(1.0, np.abs(direction).max())
            direction /= scale
            step = self.learning_rate
            for _ in range(24):
                candidate = np.clip(z + step * direction, *self.bounds)
                if loss_fn(candidate)[0] <= loss + 1e-14:
                    z = candidate
                    self.updates.append((tree, transform / scale, step))
                    break
                step *= 0.5
        return self

    def latent(self, x):
        z = np.tile(self.start, (len(x), 1))
        for tree, transform, step in self.updates:
            z = np.clip(z + step * tree.predict(x) @ transform, *self.bounds)
        return z
