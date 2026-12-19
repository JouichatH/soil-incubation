"""Run the Chapter 3 DPC models on simulated measurements only."""

import numpy as np

from dpc import control_adjusted, fit_dpc


def simulate():
    rng = np.random.default_rng(13)
    initial = rng.uniform(4.4, 5.8, 90)
    organic = rng.uniform(1, 9, 90)
    # Twenty noise variables stand in for the remaining selected predictors.
    x = np.column_stack((initial, organic, rng.normal(size=(90, 20))))
    # Sample three of the dose schedules in Table 3.2, independently of soil traits.
    schedules = np.array(
        [
            [0.25, 0.5, 1, 2, 3, 6],
            [0.5, 1, 2, 4, 6, 10],
            [1, 3, 6, 9, 12, 16],
        ]
    )
    doses = schedules[rng.integers(len(schedules), size=len(x))]
    control = initial + rng.normal(0, 0.12, len(x))
    rate = 0.26 / (1 + 0.22 * organic)
    response = (7.8 - initial[:, None]) * -np.expm1(-rate[:, None] * doses)
    treated = control[:, None] + response + rng.normal(0, 0.04, response.shape)
    return x, doses, control_adjusted(treated, control), initial


if __name__ == "__main__":
    x, doses, observed, initial = simulate()
    curves = fit_dpc(x[:72], doses[:72], observed[:72], x[72:])
    print("Simulated soils | 72 training, 18 held out | rates in t CaCO3/ha")
    print(f"First held-out soil starts at pH {initial[72]:.2f}. RMSE uses all 18 soils.")
    print(f"{'Model':22} {'Gain RMSE':>10} {'pH at 6':>10} {'LR to pH 6.5':>14}")
    for name, curve in curves.items():
        residual = curve.gain(doses[72:]) - observed[72:]
        rmse = np.sqrt(np.mean(np.mean(residual**2, axis=1)))
        ph = curve.ph([6])[0, 0]
        dose = curve.lime_requirement(6.5)[0]
        label = f"{dose:.2f}" if np.isfinite(dose) else "unattained"
        print(f"{name:22} {rmse:10.3f} {ph:10.2f} {label:>14}")
