import unittest

import numpy as np

from boosting import JointBoost, objective
from curves import gain, target_dose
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
            np.mean((curve[:, d[0]] - y) ** 2),
            np.mean((gain(np.tile(model.start, (len(x), 1)), ph, d) - y) ** 2),
        )
