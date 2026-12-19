import unittest

import numpy as np

from boosting import JointBoost, objective
from curves import ResponseCurve, gain, target_dose
from dpc import control_adjusted, fit_dpc, standardize
from demo import simulate


class CurveTests(unittest.TestCase):
    def test_boundaries(self):
        z = np.zeros((3, 2))
        dose = target_dose(z, [6.6, 5, 5], 6.5, limit=[10, 10, 0.1])
        self.assertEqual(dose[0], 0)
        self.assertAlmostEqual(5 + gain(z[1:2], [5], [dose[1]])[0, 0], 6.5)
        self.assertTrue(np.isnan(dose[2]))
        self.assertTrue(np.isnan(target_dose(z[:1], [5], 8.5, 10)[0]))

    def test_gradient(self):
        _, d, y, ph = simulate()
        z = np.zeros((len(d), 2))
        _, g, _ = objective(z, d, y, ph)
        for direction in np.eye(2):
            delta = direction * 1e-5
            up = objective(z + delta, d, y, ph)[0]
            down = objective(z - delta, d, y, ph)[0]
            self.assertAlmostEqual((up - down) / 2e-5, g.mean(0) @ direction, places=7)

    def test_zero_and_monotonicity(self):
        x, d, y, ph = simulate()
        model = JointBoost(stages=5).fit(x, d, y, ph)
        z = model.latent(x)
        curve = gain(z, ph, np.arange(13))
        self.assertTrue(np.all(curve[:, 0] == 0))
        self.assertTrue(np.all(np.diff(curve) >= 0))
        self.assertLess(
            np.mean((gain(z, ph, d) - y) ** 2),
            np.mean((gain(np.tile(model.start, (len(x), 1)), ph, d) - y) ** 2),
        )

    def test_control_and_initial_ph_have_different_roles(self):
        observed = control_adjusted([[5.4, 5.6]], [5.2])
        np.testing.assert_allclose(observed, [[0.2, 0.4]])
        curve = ResponseCurve([5.0], lambda d: 0.2 * d)
        np.testing.assert_allclose(curve.ph([0, 1, 2]), [[5.0, 5.2, 5.4]])

    def test_first_crossing(self):
        curve = ResponseCurve([6.6, 5.5, 4, 5], lambda d: np.minimum(d / 2, 1))
        np.testing.assert_allclose(curve.lime_requirement(6.5), [0, 2, np.nan, np.nan])
        np.testing.assert_allclose(curve.display_limit(), [0.8, 50, 50, 50])
        boundary = ResponseCurve([5], lambda d: d / 50)
        np.testing.assert_allclose(boundary.lime_requirement(6), [50])
        with self.assertRaises(ValueError):
            curve.gain([51])

    def test_scaling_uses_training_rows(self):
        train, test = standardize(np.array([[1, 1], [3, 1]]), np.array([[12, 7]]))
        np.testing.assert_allclose(train, [[-1, 0], [1, 0]])
        np.testing.assert_allclose(test, [[10, 0]])

    def test_three_dpc_curves(self):
        x, d, y, initial = simulate()
        models = fit_dpc(x[:72], d[:72], y[:72], x[72:])
        self.assertEqual(len(models), 3)
        for name, model in models.items():
            with self.subTest(model=name):
                ph = model.ph(np.linspace(0, 50, 501))
                np.testing.assert_allclose(ph[:, 0], initial[72:])
                self.assertTrue(np.all(np.diff(ph) >= -1e-12))
                self.assertTrue(np.all(ph <= 12 + 1e-12))
                self.assertEqual(model.gain(d[72:]).shape, (18, 6))
                doses = model.lime_requirement(6.5)
                hit = np.isfinite(doses)
                self.assertTrue(hit.any())
                reached = model.ph(np.where(hit, doses, 50)[:, None])[:, 0]
                np.testing.assert_allclose(reached[hit], 6.5)
                self.assertTrue(np.all(reached[~hit] < 6.5))
