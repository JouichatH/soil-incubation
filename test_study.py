import unittest

import numpy as np

from demo import simulate
from diagnostics import bootstrap, dose_scores, guide, holm, outside, supported_lr
from inputs import prepare, spectrum
from reference import fit_reference, fitted_ph, reference_lr
from study import Study, combine, fit_members
from uncertainty import bands, draw, energy


class StudyTests(unittest.TestCase):
    def test_reference_and_support(self):
        d = np.array([1, 2, 4, 6, 9, 12])
        y = 2 * -np.expm1(-0.2 * d)
        fit = fit_reference(d, y, 5)
        np.testing.assert_allclose(fit[0], [2, 0.2])
        np.testing.assert_allclose(fitted_ph(fit, 5, d)[0], 5 + y)
        self.assertAlmostEqual(reference_lr(fit, 5, 6)[0], np.log(2) / 0.2)
        self.assertTrue(np.isnan(supported_lr(d[None], y[None], np.array([5.0]), 6.99)[0]))

    def test_preprocessing_and_train_only_pls(self):
        x, d, y, p = simulate()
        grid = np.arange(650, 3951, 10)
        waves = np.sin(grid / 40)[None, :]
        self.assertEqual(spectrum("MIR", grid, waves).shape, (1, 331))
        vis = np.arange(450, 2451, 10)
        self.assertEqual(spectrum("VisNIR", vis, np.full((1, 201), 0.2)).shape, (1, 201))
        i, j = np.arange(65), np.arange(65, 90)
        first = prepare({"MIR": x}, i, j, {"MIR": ("PLS", 3)}, p)
        p[j] += 50
        other = prepare({"MIR": x}, i, j, {"MIR": ("PLS", 3)}, p)
        np.testing.assert_allclose(first[0][1], other[0][1])

    def test_folds(self):
        x, d, y, p = simulate()
        study = Study({"DPC": x}, d, y, p)
        for train, val in study.inner:
            self.assertFalse(set(train) & set(val))
            self.assertFalse(set(study.test) & set(np.r_[train, val]))
        with self.assertRaises(ValueError):
            study.fit(study.dev, study.dev, {})
        with self.assertRaises(ValueError):
            Study({"DPC": x}, d, y, p, development=[0, 1, 2, 3, 4, 4])

    def test_draws_preserve_point_curve(self):
        x, d, y, p = simulate()
        i, j = np.arange(48), np.arange(48, 52)
        views = prepare({"DPC": x}, i, j, {}, None)
        doses = np.array([0, 2, 8, 50])
        for settings, w in [
            ({}, [1]),
            ({"kernel": {}}, [0.5, 0.5]),
            ({"spline": dict(size=4, stages=2), "functional": dict(size=4)}, [0.4, 0.2, 0.4]),
        ]:
            cfg = dict(trees={"stages": 2}, **settings)
            curve = combine(fit_members(views, d[i], y[i], p[i], p[j], cfg), w)
            draws = draw(curve, doses, np.zeros((len(j), 2, 2)))
            np.testing.assert_allclose(draws[:, 0], curve.gain(doses), atol=1e-10)
            np.testing.assert_allclose(energy(draws, curve.gain(doses)), 0, atol=1e-10)
            lo, hi = bands(curve, doses, np.eye(2) * 0.1, draws=16)
            self.assertTrue(np.all(lo <= hi))
            np.testing.assert_allclose(lo[:, 0], p[j])

    def test_holdout_cannot_change_selection(self):
        x, d, y, p = simulate()
        s = Study({"DPC": x}, d, y, p.copy())
        key = s.select("boost", trials=1, quick=True)
        y[s.test] += 5
        self.assertEqual(s.select("boost", trials=1, quick=True), key)

    def test_group_diagnostics(self):
        x, _, y, _ = simulate()
        np.testing.assert_allclose(bootstrap(y, y, y, draws=20), 0)
        np.testing.assert_allclose(holm([0.03, 0.01, 0.4]), [0.06, 0.03, 0.4])
        self.assertTrue(outside(x[:80], np.full((1, 22), 100))[0])
        g = guide([5.9], {6.5: {5.9: 2}}, "Ontario", 6.5)
        self.assertAlmostEqual(g[0], 2)
        scores = dose_scores(
            np.array([0, 2, np.nan, 3]), {"model": np.array([0, 1, 2, np.nan])}
        )
        self.assertEqual(scores["common"], 1)
        self.assertEqual(scores["eligible"], 2)
