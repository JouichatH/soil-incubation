"""Chapter 3 point models for the selected detailed pedological characterization panel."""

import numpy as np

from boosting import JointBoost
from curves import ResponseCurve, gain
from kernels import GRID, functional_kernel, response_kernel
from spline import SplineBoost, basis, decode


def control_adjusted(treated_ph, control_ph):
    """Subtract the incubated, unlimed control for each soil (Eq. 3.4)."""
    treated, control = np.asarray(treated_ph, float), np.asarray(control_ph, float)
    if treated.ndim != 2 or control.shape != (len(treated),):
        raise ValueError("Supply one incubated control per soil.")
    return treated - control[:, None]


def standardize(x, query):
    mean, scale = x.mean(0), x.std(0)
    constant = scale <= 1e-12
    scale[constant] = 1
    train, test = (x - mean) / scale, (query - mean) / scale
    train[:, constant] = test[:, constant] = 0
    return train, test


def fit_dpc(x, dose, observed, query):
    """Fit the three DPC recipes and return curves for the query soils.

    Each input row starts with pre-incubation pH. The response matrix contains
    six control-adjusted gains per training soil, aligned with its own doses.
    """
    x, dose, observed, query = [np.asarray(v, float) for v in (x, dose, observed, query)]
    if x.ndim != 2 or query.ndim != 2 or x.shape[1] != 22 or query.shape[1] != 22:
        raise ValueError("Use the 22 selected DPC columns, with initial pH first.")
    if dose.shape != (len(x), 6) or observed.shape != dose.shape:
        raise ValueError("Expected six doses and gains per training soil.")
    if not all(v.size and np.isfinite(v).all() for v in (x, dose, observed, query)):
        raise ValueError("The example requires complete, finite inputs.")
    initial, p0 = x[:, 0], query[:, 0]
    if np.any((dose <= 0) | (dose > 50)) or max(initial.max(), p0.max()) >= 12:
        raise ValueError("Use positive doses up to 50 t/ha and starting pH below 12.")
    train, test = standardize(x, query)
    data = train, dose, observed, initial

    # Each family has its own tree settings from the development folds.
    single = JointBoost(stages=400, min_leaf=5, learning_rate=0.3).fit(*data).latent(test)

    kernel = response_kernel(*data, test)
    boosted = JointBoost(stages=800, min_leaf=10, learning_rate=0.1).fit(*data).latent(test)

    def kernel_boost(d):
        return 0.5 * gain(kernel, p0, d) + 0.5 * gain(boosted, p0, d)

    trees = JointBoost(stages=800, min_leaf=5, learning_rate=0.1).fit(*data).latent(test)
    spline = SplineBoost(stages=400, depth=2, min_leaf=16, learning_rate=0.15)
    logits = spline.fit(*data).latent(test)
    grid_curves = functional_kernel(train, dose, observed, test, p0)

    def ensemble(d):
        smooth = np.array([np.interp(row, GRID, curve) for row, curve in zip(d, grid_curves)])
        return 0.4 * gain(trees, p0, d) + 0.2 * decode(logits, basis(d), p0) + 0.4 * smooth

    return {
        "Boosted Mitscherlich": ResponseCurve(p0, lambda d: gain(single, p0, d), single),
        "Kernel + boosting": ResponseCurve(p0, kernel_boost),
        "Curve ensemble": ResponseCurve(p0, ensemble),
    }
