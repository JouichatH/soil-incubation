"""DPC kernel members for Mitscherlich parameters and flexible response curves."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.isotonic import isotonic_regression

GRID = np.arange(501) / 10


def response_kernel(x, dose, observed, initial_ph, query, gamma=1.0, penalty=0.1):
    """Fit a common parameter pair, then a regularized offset for each soil."""
    import torch

    def kernel(a, b):
        return np.exp(-gamma / a.shape[1] * cdist(a, b, "sqeuclidean"))

    cap, d, y, gram = (
        torch.as_tensor(v, dtype=torch.float64)
        for v in (12 - initial_ph, dose, observed, kernel(x, x))
    )

    def error(z):
        amplitude = cap[:, None] * torch.sigmoid(z[:, :1])
        rate = torch.exp(z[:, 1:].clamp(-9, 1.6))
        prediction = amplitude * (1 - torch.exp(-rate * d))
        return ((prediction - y) ** 2).mean(1).mean()

    def optimize(rows, iterations, loss):
        params = torch.zeros(rows, 2, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [params], max_iter=iterations, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            value = loss(params)
            value.backward()
            return value

        optimizer.step(closure)
        if not torch.isfinite(params).all():
            raise ValueError("Nonfinite kernel parameters.")
        return params.detach()

    start = optimize(1, 200, error)[0]

    def penalized(alpha):
        return error(start + gram @ alpha) + penalty * (alpha * (gram @ alpha)).sum() / len(x)

    offsets = optimize(len(x), 300, penalized)
    z = start.numpy() + kernel(query, x) @ offsets.numpy()
    z[:, 1] = np.clip(z[:, 1], -9, 1.6)
    return z


def dose_basis(dose, size=8):
    d = dose[..., None]
    rates = np.array([0.03, 0.12, 0.6]) if size == 4 else np.geomspace(0.015, 1.5, 7)
    return np.concatenate([d / 50, -np.expm1(-d * rates)], axis=-1) / np.sqrt(size)


def functional_kernel(x, dose, observed, query, query_ph, size=8, length_scale=3.0, alpha=0.03):
    """Fit the soil × dose kernel and project each predicted curve onto a monotone grid."""
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    train = (x - mean) / scale
    length = length_scale * np.sqrt(x.shape[1] / 7)

    def similarity(a):
        return 1 + np.exp(-cdist(a, train, "sqeuclidean") / (2 * length**2))

    soil = np.repeat(np.arange(len(x)), dose.shape[1])
    design = dose_basis(dose.ravel(), size)
    gram = similarity(train)[soil[:, None], soil[None, :]] * (design @ design.T)
    gram.flat[:: len(gram) + 1] += alpha
    dual = cho_solve(cho_factor(gram, lower=True), observed.ravel())
    weights = np.zeros((len(x), size))
    np.add.at(weights, soil, dual[:, None] * design)
    raw = similarity((query - mean) / scale) @ weights @ dose_basis(GRID, size).T
    curves = np.array(
        [isotonic_regression(row, y_min=0, y_max=12 - ph) for row, ph in zip(raw, query_ph)]
    )
    curves[:, 0] = 0
    return curves
