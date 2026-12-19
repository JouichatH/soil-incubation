"""Reconstruct pH and find the first dose that reaches a target."""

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


class ResponseCurve:
    """Point predictions for a fixed group of soils, with doses in t CaCO3/ha."""

    def __init__(self, initial_ph, predict_gain, single=None):
        self.initial_ph = np.asarray(initial_ph, float)
        self.predict_gain = predict_gain
        self.single = single

    def gain(self, dose):
        d = np.asarray(dose, float)
        if d.ndim == 1:
            d = np.broadcast_to(d, (len(self.initial_ph), len(d)))
        if d.ndim != 2 or len(d) != len(self.initial_ph):
            raise ValueError("Supply a common dose vector or one schedule per soil.")
        if not np.isfinite(d).all() or np.any((d < 0) | (d > 50)):
            raise ValueError("The search domain is 0 to 50 t CaCO3/ha.")
        return self.predict_gain(d)

    def ph(self, dose):
        return self.initial_ph[:, None] + self.gain(dose)

    def lime_requirement(self, target):
        """Use the analytic inverse for one exponential and bisection for mixtures."""
        if not np.isfinite(target):
            raise ValueError("Target pH must be finite.")
        if self.single is not None:
            return target_dose(self.single, self.initial_ph, target, limit=50)

        lo = np.zeros_like(self.initial_ph)
        hi = np.full_like(lo, 50)
        reached = self.ph([50])[:, 0] >= target
        for _ in range(50):
            mid = (lo + hi) / 2
            below = self.ph(mid[:, None])[:, 0] < target
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return np.where(self.initial_ph >= target, 0, np.where(reached, hi, np.nan))

    def display_limit(self):
        """Show the new-soil curve up to pH 7 or the end of the search domain."""
        return np.nan_to_num(self.lime_requirement(7.0), nan=50.0)
