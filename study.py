"""Select a curve family configuration on development soils, then run A and B."""

from itertools import product

import numpy as np
import optuna
from sklearn.model_selection import KFold, train_test_split

from boosting import JointBoost
from curves import ResponseCurve, gain
from inputs import prepare, select_panel
from kernels import GRID, functional_kernel, response_kernel
from reference import fit_reference
from spline import SplineBoost, basis, decode

WEIGHTS = {
    "boost": [(1.0,)],
    "kernel": [(i / 4, 1 - i / 4) for i in range(5)],
    "ensemble": [
        (i / 10, j / 10, (10 - i - j) / 10)
        for i, j in product(range(11), repeat=2)
        if i + j <= 10
    ],
}


def configuration(trial, family, blocks, quick=False):
    def pick(key, values):
        return trial.suggest_categorical(key, values)

    def tree(prefix, leaf, rates, damping):
        return dict(
            depth=pick(prefix + "depth", [1, 2, 3]),
            min_leaf=pick(prefix + "leaf", leaf),
            learning_rate=pick(prefix + "rate", rates),
            damping=pick(prefix + "damping", damping),
            stages=pick(prefix + "stages", [3] if quick else [50, 100, 200, 400, 800]),
        )

    representations = {}
    for key in blocks:
        if key in ("MIR", "VisNIR"):
            mode = pick(key, ["all", "PCA", "PLS"])
            k = trial.suggest_int(key + mode, 2, 50) if mode != "all" else 0
            representations[key] = (mode, k)
    cfg = dict(
        representations=representations,
        trees=tree("tree_", [5, 10, 20], [0.05, 0.1, 0.3], [0.03, 0.1, 1.0]),
    )
    if family == "kernel":
        cfg["kernel"] = dict(
            gamma=pick("gamma", [0.01, 0.03, 0.1, 0.3, 1.0]),
            penalty=pick("penalty", [0.003, 0.01, 0.03, 0.1, 0.3]),
        )
    if family == "ensemble":
        cfg["spline"] = dict(
            size=pick("basis", [4, 6, 8]),
            **tree("spline_", [8, 16, 24], [0.05, 0.1, 0.15], [0.1, 0.3, 1.0])
        )
        cfg["functional"] = dict(
            size=pick("size", [4, 8]),
            length_scale=pick("length", [3.0, 10.0]),
            alpha=pick("alpha", [0.03, 0.1, 0.3]),
        )
    return cfg


def combine(members, weights):
    """Average gains at the queried dose, preserving member parameters for uncertainty."""
    w = np.asarray(weights)
    if len(w) != len(members) or np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError("A convex weight is required for each member.")

    def mixture(d):
        return sum(a * m.gain(d) for a, m in zip(w, members))

    single = members[0].single if len(w) == 1 else None
    result = ResponseCurve(members[0].initial_ph, mixture, single)
    result.members = members
    result.weights = w
    return result


def fit_members(views, d, y, p0, query_ph, cfg):
    (x, q), (balanced, query) = views
    data = x, d, y, p0
    z = JointBoost(**cfg["trees"]).fit(*data).latent(q)
    boosted = ResponseCurve(query_ph, lambda dose: gain(z, query_ph, dose), single=z)
    if "kernel" in cfg:
        k = response_kernel(balanced, d, y, p0, query, **cfg["kernel"])
        return [
            ResponseCurve(query_ph, lambda dose: gain(k, query_ph, dose), single=k),
            boosted,
        ]
    if "spline" not in cfg:
        return [boosted]
    spline = SplineBoost(**cfg["spline"])
    logits = spline.fit(*data).latent(q)
    grid = functional_kernel(x, d, y, q, query_ph, **cfg["functional"])

    def spline_gain(dose):
        return decode(logits, basis(dose, spline.size), query_ph)

    def smooth_gain(dose):
        return np.array([np.interp(row, GRID, c) for row, c in zip(dose, grid)])

    return [boosted, ResponseCurve(query_ph, spline_gain), ResponseCurve(query_ph, smooth_gain)]


def folds(indices, n):
    for i, j in KFold(n, shuffle=True, random_state=42).split(indices):
        yield indices[i], indices[j]


class Study:
    """Each row is a unique soil. Use the same row order for every block and response."""

    def __init__(self, blocks, dose, observed, initial, *, development=None):
        self.d, self.y, self.p0 = [np.asarray(v, float) for v in (dose, observed, initial)]
        self.rows = np.arange(len(initial))
        self.blocks = {key: np.asarray(x, float) for key, x in blocks.items()}
        if (
            self.p0.shape != (len(initial),)
            or self.d.shape != (len(initial), 6)
            or self.d.shape != self.y.shape
            or np.any((self.d <= 0) | (self.d > 50))
            or np.any(self.p0 >= 12)
            or len(initial) < 10
            or not blocks
        ):
            raise ValueError(
                "Expected six positive doses up to 50 per soil and initial pH below 12."
            )
        for x in self.blocks.values():
            if x.ndim != 2 or len(x) != len(self.rows) or x.shape[1] == 0:
                raise ValueError("Use one row per soil in each predictor block.")
        if not all(
            np.isfinite(v).all() for v in [self.d, self.y, self.p0, *self.blocks.values()]
        ):
            raise ValueError("Complete, finite measurements required.")
        if development is None:
            self.dev, self.test = train_test_split(self.rows, test_size=0.2, random_state=42)
        else:
            self.dev = np.asarray(development)
            if (
                self.dev.ndim != 1
                or self.dev.dtype.kind not in "iu"
                or len(np.unique(self.dev)) != len(self.dev)
                or not np.isin(self.dev, self.rows).all()
                or not 5 <= len(self.dev) < len(self.rows)
            ):
                raise ValueError("Supply unique development row indices and leave a holdout.")
            self.test = np.setdiff1d(self.rows, self.dev)
        self.inner = list(folds(self.dev, 5))
        self.ref2 = np.full(len(initial), np.nan)

    def select_chemistry(self, key):
        """Run once per chemical pool before tuning any families."""
        minimum = 8 if key.startswith("DPC") else 5
        x = self.blocks[key]
        if x.shape[1] < minimum or not np.allclose(x[:, 0], self.p0):
            raise ValueError("Include initial pH first in the full chemical panel.")
        cols = select_panel(x, self.d, self.y, self.p0, self.dev, self.inner, minimum)
        self.blocks[key] = x[:, cols]
        return cols

    def fit(self, train, test, cfg, blocks=None):
        if np.intersect1d(train, test).size:
            raise ValueError("Training and query soils overlap.")
        if any(mode == "PLS" for mode, _ in cfg["representations"].values()):
            for i in train[np.isnan(self.ref2[train])]:
                (a, k), _ = fit_reference(self.d[i], self.y[i], self.p0[i])
                self.ref2[i] = a * -np.expm1(-2 * k)
        views = prepare(
            self.blocks if blocks is None else blocks,
            train,
            test,
            cfg["representations"],
            self.ref2,
        )
        return fit_members(
            views, self.d[train], self.y[train], self.p0[train], self.p0[test], cfg
        )

    def select(self, family, trials=200, *, quick=False):
        grid = np.asarray(WEIGHTS[family])
        seen = set()

        def objective(trial):
            cfg = configuration(trial, family, self.blocks, quick)
            key = tuple(sorted(trial.params.items()))
            if key in seen:
                raise optuna.TrialPruned()
            errors = []
            for train, val in self.inner:
                members = self.fit(train, val, cfg)
                errors.append(
                    np.stack([(m.gain(self.d[val]) - self.y[val]).ravel() for m in members])
                )
            residual = np.hstack(errors)
            if not np.isfinite(residual).all():
                raise optuna.TrialPruned()
            seen.add(key)
            scores = np.mean((grid @ residual) ** 2, axis=1)
            idx = min(
                range(len(grid)),
                key=lambda i: (scores[i], np.count_nonzero(grid[i]), tuple(grid[i])),
            )
            trial.set_user_attr("weights", grid[idx].tolist())
            trial.set_user_attr("config", cfg)
            return float(scores[idx])

        search = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
        history = []

        def stop(study, trial):
            if trial.state == optuna.trial.TrialState.COMPLETE:
                history.append(np.sqrt(study.best_value))
                if len(history) >= trials or (
                    len(history) > 20 and history[-21] - history[-1] < 0.001
                ):
                    study.stop()

        search.optimize(objective, n_trials=trials * 5, callbacks=[stop])
        return dict(search.best_trial.user_attrs, development_mse=search.best_value)

    def curve(self, train, test, chosen):
        return combine(self.fit(train, test, chosen["config"]), chosen["weights"])

    def assess(self, chosen):
        holdout = self.curve(self.dev, self.test, chosen)
        a = holdout.gain(self.d[self.test])
        b = np.full_like(self.y, np.nan)
        for train, val in folds(self.rows, 10):
            b[val] = self.curve(train, val, chosen).gain(self.d[val])
        return a, b


if __name__ == "__main__":
    from demo import simulate
    from diagnostics import metrics

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    x, d, y, p0 = simulate()
    study = Study({"DPC": x}, d, y, p0)
    selected = {family: study.select(family, trials=1, quick=True) for family in WEIGHTS}
    for family, chosen in selected.items():
        a, b = study.assess(chosen)
        print("Simulation", family, "A", metrics(y[study.test], a), "B", metrics(y, b))
