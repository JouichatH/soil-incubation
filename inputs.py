"""Training-only chemical panels and spectral representations for Chapter 3."""

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA

from boosting import JointBoost
from curves import gain
from dpc import standardize


def spectrum(kind, axis, scans):
    """MIR absorbance or positive VisNIR reflectance, one spectrum per soil."""
    axis = np.asarray(axis, float)
    x = np.asarray(scans, float)
    if (
        kind not in ("MIR", "VisNIR")
        or not np.isfinite(x).all()
        or not np.all(np.diff(np.sort(axis)) > 0)
    ):
        raise ValueError("Check spectral type, values and grid.")
    if kind == "VisNIR":
        if np.any(x <= 0):
            raise ValueError("Reflectance must be positive.")
        x = -np.log10(x)
    grid = np.arange(650, 3951, 10) if kind == "MIR" else np.arange(450, 2451, 10)
    aligned = interp1d(axis, x, bounds_error=True)(grid)
    out = savgol_filter(aligned, 11, 2, deriv=1, mode="mirror")
    if kind == "VisNIR":
        return out
    if np.any(out.std(1) < 1e-12):
        raise ValueError("Cannot normalize a flat derivative.")
    return (out - out.mean(1, keepdims=True)) / out.std(1, keepdims=True)


def ranking_scale(x):
    z = x.astype(float).copy()
    z[:, 1:] = np.sign(z[:, 1:]) * np.log1p(abs(z[:, 1:]))
    return z


def elimination(x, d, y, p0, minimum):
    """Eliminate one variable at a time. Column zero always holds initial pH."""
    cols = list(range(x.shape[1]))
    z = ranking_scale(x)
    z, _ = standardize(z, z)
    while len(cols) >= minimum:
        model = JointBoost(stages=100, depth=2, min_leaf=10, learning_rate=0.1, damping=1)
        model.fit(z[:, cols], d, y, p0)
        yield cols.copy(), model
        if len(cols) == minimum:
            break
        weights = [tree.feature_importances_ for tree, _, _ in model.updates]
        importance = np.mean(weights, axis=0) if weights else np.zeros(len(cols))
        cols.pop(1 + np.argmin(importance[1:]))


def select_panel(x, d, y, p0, dev, folds, minimum):
    errors = {i: [] for i in range(minimum, x.shape[1] + 1)}
    transformed = ranking_scale(x)
    for train, test in folds:
        _, query = standardize(transformed[train], transformed[test])
        for cols, model in elimination(x[train], d[train], y[train], p0[train], minimum):
            pred = gain(model.latent(query[:, cols]), p0[test], d[test])
            errors[len(cols)].append(np.mean((pred - y[test]) ** 2))
    width = min(errors, key=lambda k: np.mean(errors[k]))
    return next(
        cols
        for cols, _ in elimination(x[dev], d[dev], y[dev], p0[dev], minimum)
        if len(cols) == width
    )


def prepare(blocks, train, test, representations, reference_at_two):
    """Return ordinary and block-balanced views of exactly the same soil split."""
    parts = []
    for key, block in blocks.items():
        a, b = block[train], block[test]
        method, size = representations.get(key, ("all", 0))
        if method != "all":
            size = min(size, a.shape[1], len(a) - 1)
            if method == "PCA":
                reducer = PCA(size, svd_solver="full").fit(a)
            elif method == "PLS":
                reducer = PLSRegression(size, max_iter=500).fit(a, reference_at_two[train])
            else:
                raise ValueError(method)
            a, b = reducer.transform(a), reducer.transform(b)
        parts.append(standardize(a, b))
    active = [np.count_nonzero(a.std(0) > 0) for a, _ in parts]
    width = sum(a.shape[1] for a, _ in parts)
    m = np.count_nonzero(active)
    factors = [np.sqrt(width / (m * n)) if n and len(parts) > 1 else 1 for n in active]
    raw = tuple(np.column_stack(side) for side in zip(*parts))
    balanced = tuple(
        np.column_stack([x * f for x, f in zip(side, factors)]) for side in zip(*parts)
    )
    return raw, balanced
