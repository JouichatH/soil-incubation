# Soil neutralization curves and lime requirement

One soil in the holdout set started at **pH 5.94**. The kernel + boosting model predicted that it would reach **pH 6.5 at 2.81 t CaCO₃/ha**. The same curve gives the predicted pH at any dose in the search range.

**Chapter 3** · Hamza Jouichat and Lotfi Khiari, *From buffer-based tables to the machine learning reconstruction of soil neutralization curves*. The code and figures follow the revised *Pedosphere* manuscript incorporated into my thesis on 3 December 2026.

[Chapter 3 methods](METHODS.md) · [Model selection](study.py) · [DPC training](dpc.py) · [Dose calculation](curves.py) · [Run the example](#run-the-example)

![Kernel + boosting curves for four predictor sets, from lowest to highest error](assets/curves.png)

**Figure 3.7.** Kernel + boosting on 77 held-out soils in Evaluation A. Within each row, the five soils represent the minimum, first quartile, median, third quartile and maximum root mean squared error (RMSE, pH units) across six positive doses per soil. Rows use mid-infrared spectra (MIR), visible–near infrared spectra (VisNIR), detailed pedological characterization (DPC) and routine chemistry (RC). Each panel ends at that soil’s highest tested dose in t CaCO₃/ha.

<details>
<summary>Reading the curves and uncertainty bands</summary>

The open circle marks initial pH. Orange points add the observed gain over the incubated control to initial pH. The orange line is the fitted laboratory curve. Its approximate 95% pointwise confidence band uses the covariance of the two Mitscherlich coefficients with four residual degrees of freedom. The band is omitted when the amplitude reached its upper bound.

The green line is the model prediction. Green shading spans the 5th to 95th percentiles of 4,096 predicted curves at each dose. This 90% pointwise band describes uncertainty in the fitted response and excludes residual laboratory measurement variation. Both bands hold initial pH fixed.

</details>

## How I trained the models

The incubation experiment included 382 mineral soils, each with six positive CaCO₃ doses and an unlimed control. I trained the models to predict **pH gain** at each dose. The control and the initial measurement play different roles.

- **Training** uses the treated equilibrium pH minus the incubated control pH.
- **Reconstruction** adds the predicted gain to the soil’s pre-incubation pH.

The soil measurements determine the shape of each curve. Dose determines where to read it. The [DPC example](dpc.py) uses the settings selected for the 22 retained predictors. Each mixture averages predicted gains at the requested dose.

| Model | How it predicts a curve |
| --- | --- |
| Boosted Mitscherlich | [One tree at each step](boosting.py) updates the amplitude and rate together, using errors at all six doses. |
| Kernel + boosting | A [kernel model](kernels.py) uses similarities between soils to predict a second Mitscherlich curve. The two curves contribute equally. |
| Curve ensemble | Combines boosted Mitscherlich (40%), a [monotone spline](spline.py) (20%) and a [functional kernel](kernels.py) with isotonic regression (40%). |

For **Evaluation A**, I used fivefold cross-validation on 305 development soils to select settings, refitted on those soils and predicted the 77 held-out soils. **Evaluation B** reused those settings in tenfold cross-validation across all 382 soils. All measurements from a soil stayed together. Because the development soils also enter Evaluation B, it is a secondary assessment.

![Measured versus predicted pH gain for three model families and four predictor sets](assets/regressions.png)

**Figure 3.4.** Each Evaluation A panel compares 462 measured and predicted gains from 77 soils at six positive doses. The dashed line marks agreement and the red line is the fitted regression. R² is the coefficient of determination. RMSE is in pH units. RPIQ is the measured interquartile range divided by RMSE.

## From a curve to a dose

![Chapter 3 workflow from soil measurements to the first crossing of pH 6.5](assets/inversion.png)

**Figure 3.8.** For the DPC kernel + boosting example above, the first crossing of pH 6.5 gives a lime requirement (LR) of 2.81 t CaCO₃/ha. The display for a new soil ends at pH 7.0 or 50 t CaCO₃/ha, whichever comes first.

[The inverse calculation](curves.py) uses the analytical solution for a single Mitscherlich curve and bisection for mixtures. LR is zero if initial pH already meets the target. If the curve never reaches the target within 0–50 t CaCO₃/ha, the calculation returns `NaN`. The search can extend beyond the doses tested for an individual soil. These laboratory predictions do not establish safe field rates.

## Run the example

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest
```

[The demo](demo.py) fits all three models to 72 simulated soils and holds out 18. It uses three dose schedules from Table 3.2 and simulates the control separately from initial pH. It reports gain RMSE across the holdout, then predicts pH at 6 t CaCO₃/ha and LR for pH 6.5 for the first held-out soil.

For a short run through both evaluation designs, use `python study.py`. The [methods guide](METHODS.md) covers the 22 DPC predictors, feature selection, MIR and VisNIR inputs, training, [reference fits](reference.py), [uncertainty bands](uncertainty.py) and [statistical comparisons](diagnostics.py).

**The study data and trained models are confidential.** The figures show the original results. The examples use simulated soils and smaller computation budgets. Neither command recreates the study scores.

The [earlier EarthArXiv preprint](https://doi.org/10.31223/X51R56) documents a previous version of the study. Figures 3.4, 3.7 and 3.8 here use the revised chapter artwork, with the panels grouped on one page per figure.
