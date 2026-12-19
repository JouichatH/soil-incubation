"""Pointwise response bands fitted on out-of-fold development curves."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
from scipy.special import expit, logit

from reference import fit_reference, fitted_ph


def draw(curve, doses, noise):
    """One shared height and rate perturbation per draw, across all doses."""
    n, s, _ = noise.shape
    a, b = noise[:, :, 0, None], noise[:, :, 1, None]
    d = np.broadcast_to(doses, (n, np.shape(doses)[-1]))[:, None, :]
    if not np.isfinite(d).all() or np.any((d < 0) | (d > 50)):
        raise ValueError("Queries must lie within 0 to 50.")
    cap = (12 - curve.initial_ph)[:, None, None]
    if len(curve.members) == 3:
        warped = 50 * expit(logit(d / 50) + b)
        base = curve.gain(warped.reshape(n, -1)).reshape(n, s, -1) / cap
        return cap * expit(logit(np.clip(base, 0, 1)) + a)
    y = 0
    for i, (w, member) in enumerate(zip(curve.weights, curve.members)):
        z = member.single
        kernel = len(curve.members) == 2 and i == 0
        height = z[:, None, 0, None] + a
        if not kernel:
            height = height.clip(-12, 12)
        bounds = (-9, 1.6) if kernel else (np.log(1e-6), np.log(100))
        rate = np.exp((z[:, None, 1, None] + b).clip(*bounds))
        y += w * cap * expit(height) * -np.expm1(-rate * d)
    return y


def energy(samples, truth):
    first = np.sqrt(np.mean((samples - truth[:, None, :]) ** 2, axis=2)).mean(1)
    pairs = np.array([pdist(x).mean() for x in samples]) / np.sqrt(samples.shape[2])
    return first - 0.5 * pairs


def fit_spread(study, chosen, draws=128, seed=2026110407):
    """Estimate a shared 2 by 2 Cholesky factor using only development soils."""
    if draws < 2:
        raise ValueError("Use at least two draws.")
    rng = np.random.default_rng(seed)
    groups = []
    for train, val in study.inner:
        curve = study.curve(train, val, chosen)
        reference = []
        for i in val:
            fit = fit_reference(study.d[i], study.y[i], study.p0[i])
            reference.append(fitted_ph(fit, study.p0[i], study.d[i])[0] - study.p0[i])
        groups.append(
            (curve, study.d[val], np.stack(reference), rng.normal(size=(len(val), draws, 2)))
        )

    def factor(theta):
        a, b, c = theta
        return np.array([[np.exp(a), 0], [b, np.exp(c)]])

    def objective(theta):
        L = factor(theta)
        scores = [energy(draw(curve, d, eps @ L.T), truth) for curve, d, truth, eps in groups]
        return np.concatenate(scores).mean()

    fits = [
        minimize(
            objective,
            [np.log(scale), 0, np.log(scale)],
            method="L-BFGS-B",
            bounds=[(-7, 2), (-4, 4), (-7, 2)],
            options=dict(maxiter=200, ftol=1e-9, maxls=30),
        )
        for scale in (0.1, 0.5)
    ]
    finite = [fit for fit in fits if np.isfinite(fit.fun)]
    if not finite:
        raise RuntimeError("No finite spread estimate.")
    best = min(finite, key=lambda fit: (not fit.success, fit.fun))
    if not best.success:
        raise RuntimeError(best.message)
    return factor(best.x)


def bands(curve, doses, factor, draws=4096, seed=42):
    """5th and 95th percentiles of reconstructed pH. Batch wide grids by dose."""
    eps = np.random.default_rng(seed).normal(size=(len(curve.initial_ph), draws, 2))
    samples = draw(curve, doses, eps @ factor.T)
    return curve.initial_ph[:, None] + np.quantile(samples, [0.05, 0.95], axis=1)


def inclusion(study, curve, factor, draws=4096):
    """Holdout inclusion for fitted laboratory responses, separate from raw observations."""
    idx = study.test
    low, high = bands(curve, study.d[idx], factor, draws)
    reference = []
    for i in idx:
        fit = fit_reference(study.d[i], study.y[i], study.p0[i])
        reference.append(fitted_ph(fit, study.p0[i], study.d[i])[0])
    actual = study.p0[idx, None] + study.y[idx]
    return dict(
        points=actual.size,
        fitted=np.mean((low <= reference) & (reference <= high)),
        measured=np.mean((low <= actual) & (actual <= high)),
    )
