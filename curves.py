"""Two-parameter pH gain curves and their inverse."""

import numpy as np
from scipy.special import expit


def parameters(z, initial_ph):
    amplitude = (12 - np.asarray(initial_ph)) * expit(z[:, 0])
    return amplitude, np.exp(z[:, 1])


def gain(z, initial_ph, dose):
    """Dose is a common vector or a matrix with one schedule per soil."""
    a, k = parameters(z, initial_ph)
    d = np.asarray(dose, dtype=float)
    if not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Doses must be finite and nonnegative.")
    return a[:, None] * -np.expm1(-k[:, None] * d)


def target_dose(z, initial_ph, target, limit):
    """Invert the curve within a supplied domain. NaN means no crossing in range."""
    a, k = parameters(z, initial_ph)
    if not np.isfinite(target) or not np.isfinite(limit).all() or np.any(np.asarray(limit) < 0):
        raise ValueError("Use a finite target and a finite, nonnegative dose limit.")
    fraction = np.maximum(target - np.asarray(initial_ph), 0) / a
    dose = np.full_like(a, np.nan)
    possible = fraction < 1
    dose[possible] = -np.log1p(-fraction[possible]) / k[possible]
    return np.where(dose <= limit, dose, np.nan)
