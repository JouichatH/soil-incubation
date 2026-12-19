"""Laboratory Mitscherlich reference and delta-method intervals."""

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t


def fit_reference(dose, gain, initial):
    """Fit the six treated doses. Initial pH and the unlimed control stay fixed."""
    dose, gain = np.asarray(dose, float), np.asarray(gain, float)
    if dose.shape != (6,) or gain.shape != (6,) or np.any(dose <= 0):
        raise ValueError("Expected six positive doses and gains measured at those doses.")
    cap = 12 - initial

    def residual(pair):
        a, k = pair
        return a * -np.expm1(-k * dose) - gain

    fits = [
        least_squares(
            residual,
            [np.clip(gain.max(), 0, cap), k],
            bounds=([0, 1e-6], [cap, 100]),
            method="trf",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=5000,
        )
        for k in (0.01, 0.1, 1)
    ]
    if not all(result.success for result in fits):
        raise RuntimeError("Laboratory fit did not converge from all three starts.")
    best = min(fits, key=lambda fit: fit.cost)
    cov = np.full((2, 2), np.nan)
    if not np.isclose(best.x[0], cap) and np.linalg.matrix_rank(best.jac) == 2:
        cov = (2 * best.cost / 4) * np.linalg.inv(best.jac.T @ best.jac)
    return best.x, cov


def interval(value, gradient, covariance):
    variance = np.einsum("...i,ij,...j->...", gradient, covariance, gradient)
    half = t.ppf(0.975, 4) * np.sqrt(np.maximum(variance, 0))
    return value, value - half, value + half


def fitted_ph(fit, initial, dose):
    (a, k), cov = fit
    d = np.asarray(dose)
    response = -np.expm1(-k * d)
    jac = np.stack([response, a * d * np.exp(-k * d)], axis=-1)
    return interval(initial + a * response, jac, cov)


def reference_lr(fit, initial, target):
    """Untruncated reference estimate and interval. Check tested support separately."""
    (a, k), cov = fit
    h = target - initial
    if h <= 0:
        return 0.0, np.nan, np.nan
    if h >= a:
        return np.nan, np.nan, np.nan
    dose = -np.log1p(-h / a) / k
    return interval(dose, np.array([-h / (k * a * (a - h)), -dose / k]), cov)
