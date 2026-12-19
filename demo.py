"""Illustrate the forward and inverse questions on synthetic soils."""

import numpy as np

from boosting import JointBoost
from curves import gain, target_dose


def simulate():
    rng = np.random.default_rng(13)
    initial = rng.uniform(4.4, 5.8, 90)
    organic = rng.uniform(1, 9, 90)
    x = np.column_stack((initial, organic))
    doses = np.tile([1, 2, 4, 6, 9, 12], (len(x), 1))
    rate = 0.26 / (1 + 0.22 * organic)
    observed = (7.8 - initial[:, None]) * -np.expm1(-rate[:, None] * doses)
    observed += rng.normal(0, 0.04, observed.shape)
    return x, doses, observed, initial


if __name__ == "__main__":
    x, doses, observed, initial = simulate()
    model = JointBoost().fit(x[:72], doses[:72], observed[:72], initial[:72])
    z = model.latent(x[72:])
    start = initial[72:]
    predicted = gain(z, start, doses[72:])
    error = np.sqrt(np.mean((predicted - observed[72:]) ** 2))
    print(f"Simulation | 18 held-out soils | RMSE {error:.3f} pH units")
    print("Starting pH   pH at 6 t/ha   Dose to reach pH 6.5")
    at_six = start + gain(z, start, [6])[:, 0]
    needed = target_dose(z, start, target=6.5, limit=12)
    for ph, final, dose in zip(start, at_six, needed):
        label = f"{dose:.2f} t/ha" if np.isfinite(dose) else "Outside 0–12 t/ha"
        print(f"{ph:11.2f}   {final:12.2f}   {label}")
