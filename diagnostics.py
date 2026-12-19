"""Study-level diagnostics calculated from fixed predictions, one row per soil."""

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import t
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from reference import fit_reference, reference_lr


def metrics(observed, predictions):
    y, p = np.ravel(observed), np.ravel(predictions)
    slope, intercept = np.polyfit(y, p, 1)
    rmse = np.sqrt(np.mean((p - y) ** 2))
    return dict(
        rmse=rmse,
        r2=r2_score(y, p),
        bias=np.mean(p - y),
        slope=slope,
        intercept=intercept,
        rpiq=np.ptp(np.percentile(y, [25, 75])) / rmse if rmse else np.nan,
    )


def bootstrap(y, p, other=None, draws=5000, seed=42):
    """Paired soil bootstrap of RMSE or the difference in two RMSEs."""
    ix = np.random.default_rng(seed).integers(len(y), size=(draws, len(y)))

    def resample(pred):
        return np.sqrt(np.mean(np.mean((pred - y) ** 2, axis=1)[ix], axis=1))

    samples = resample(p)
    if other is not None:
        samples -= resample(other)
    return np.percentile(samples, [2.5, 97.5])


def corrected_test(differences, ratios):
    """Matched fold RMSE differences and test-to-training size ratios."""
    n = len(differences)
    mean = np.mean(differences)
    se = np.sqrt(np.var(differences, ddof=1) * (1 / n + np.mean(ratios)))
    if se == 0:
        return mean, (mean, mean), np.nan
    return mean, t.interval(0.95, n - 1, loc=mean, scale=se), 2 * t.sf(abs(mean / se), n - 1)


def holm(p):
    p = np.asarray(p, float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Use a complete family of valid p-values.")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def outside(train, query, splits=None):
    """Unweighted applicability warning in an already fitted predictor space."""
    if splits is None:
        splits = KFold(5, shuffle=True, random_state=42).split(train)
    mean = pdist(train).mean()
    if mean <= 0:
        raise ValueError("No variation in training descriptors.")
    scores = np.full(len(train), np.nan)
    for i, j in splits:
        scores[j] = cdist(train[j], train[i]).min(1) / mean
    if not np.isfinite(scores).all():
        raise ValueError("Each training soil must have a cross-fold distance.")
    q1, q3 = np.percentile(scores, [25, 75])
    threshold = min(scores.max(), q3 + 1.5 * (q3 - q1))
    return cdist(query, train).min(1) / mean > threshold


def supported_lr(dose, y, p0, target):
    """Include the measured zero-dose control in the observed gain range."""
    ref = np.full(len(p0), np.nan)
    ref[p0 >= target] = 0
    for i in np.flatnonzero(p0 < target):
        fit = fit_reference(dose[i], y[i], p0[i])
        rate = reference_lr(fit, p0[i], target)[0]
        if target - p0[i] <= y[i].max() and 0 < rate <= dose[i].max():
            ref[i] = rate
    return ref


def guide(smp, table, region, target):
    """Supply the published {target: {SMP class: rate}} table for one province."""
    if target not in table:
        return np.full(len(smp), np.nan)
    factor = {"Quebec": 20 / 17, "Ontario": 0.75 * 20 / 15}[region]
    levels = np.sort(list(table[target]))
    return np.array(
        [
            (
                factor * table[target][levels[np.argmin(abs(levels - x))]]
                if np.isfinite(x)
                else np.nan
            )
            for x in smp
        ]
    )


def dose_scores(ref, predictions):
    """Use a common set of positive references and all available rate estimates."""
    eligible = np.isfinite(ref) & (ref > 0)
    common = eligible.copy()
    for pred in predictions.values():
        common &= np.isfinite(pred) & (pred >= 0) & (pred <= 50)
    errors = {
        name: np.sqrt(np.mean((pred[common] - ref[common]) ** 2)) if common.any() else np.nan
        for name, pred in predictions.items()
    }
    return dict(
        already_met=int((ref == 0).sum()),
        unsupported=int((~np.isfinite(ref)).sum()),
        eligible=int(eligible.sum()),
        common=int(common.sum()),
        rmse=errors,
    )


def permutation(study, chosen, key, columns, repeats=30, seed=42):
    """Shuffle one feature or band across query soils, holding the pH anchor fixed."""
    from study import combine

    train, q = study.dev, study.test

    def score(blocks):
        members = study.fit(train, q, chosen["config"], blocks)
        pred = combine(members, chosen["weights"]).gain(study.d[q])
        return np.sqrt(np.mean((pred - study.y[q]) ** 2))

    start = score(study.blocks)
    rng = np.random.default_rng(seed)
    changes = []
    for _ in range(repeats):
        x = study.blocks[key].copy()
        x[np.ix_(q, columns)] = x[np.ix_(rng.permutation(q), columns)]
        changes.append(score({**study.blocks, key: x}) - start)
    return np.mean(changes)
