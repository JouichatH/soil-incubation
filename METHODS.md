# Chapter 3 methods

The revised Pedosphere study reconstructed neutralization curves for 382 mineral soils. The [earlier preprint](https://doi.org/10.31223/X51R56) describes a previous version. The results and settings on this page follow the revised chapter.

[Fixed DPC model](dpc.py) · [Predictor selection](inputs.py) · [Model search](study.py) · [Laboratory fit](reference.py) · [Response uncertainty](uncertainty.py) · [Diagnostics](diagnostics.py)

## Response and laboratory reference

Each soil has one initial water pH, an unlimed incubation control and six positive CaCO₃ doses in t/ha. Measurements at a given dose are kept with the soil. The response matrix has one row per soil and six columns in dose order. Gain equals treated equilibrium pH minus the incubated control pH. Reconstruction adds gain to the original water pH. At zero dose the gain is fixed at zero.

Fit the laboratory curve `g(d) = A (1 − exp(−kd))` by bounded trust-region least squares. Set A between zero and 12 minus initial pH, and k between 10⁻⁶ and 100. Start from the maximum observed gain clipped to these bounds and k in {0.01, 0.1, 1}. Require convergence from all three starts and retain the smallest residual sum of squares. For a required positive gain h below A, lime requirement (LR) is `−log(1 − h/A) / k`.

The [reference fit](reference.py) estimates covariance from the inverse Jacobian cross-product times residual sum of squares divided by four. Propagate the full covariance through the response or inverse using the gradient and the 97.5th percentile of t with four degrees of freedom. Keep symmetric 95% limits untruncated. Omit intervals when A reaches its ceiling or the covariance is singular. The reference describes a laboratory fit with fixed initial and control pH.

## What the predictors contain

The [fixed DPC example](dpc.py) expects the following 22 selected columns in order. No private measurements or fitted scalers are included.

| Positions | Variables in order | Units |
| --- | --- | --- |
| 1–2 | Initial water pH, soil organic matter | pH, g/kg |
| 3–14 | Mehlich-3 P, K, Ca, Mg, Al, B, Cu, Fe, Zn, Cd, Cr, Co | mg/kg |
| 15–20 | Cation exchange capacity, NH₄OAc Ca, Mg, Na, Al, exchangeable acidity | cmol of charge/kg |
| 21–22 | Clay, base saturation | g/kg, % |

For **new selection**, start from the full pool. Routine chemistry (RC) has initial pH, organic matter and 17 Mehlich-3 elements (the 12 above plus Mn, Mo, Na, Ni and Pb). DPC adds cation exchange capacity, exchangeable Ca, Mg, K, Na and Al, exchangeable acidity, clay, sand, silt and base saturation. DPC+ and RC+ add SMP buffer pH as a candidate. Dual pH uses water and SMP pH.

The 23 predictor sets consist of five chemical sets, three spectral choices (MIR, VisNIR or both) and the three spectral choices crossed with each of DPC, DPC+, RC, RC+ or water pH alone. Supply one array per block with identical soil order. The initial measurement always sets the pH anchor, including for spectral-only fits.

- **Chemical selection.** Keep initial pH in column zero. On each development training fold, signed-log transform other columns, standardize and use 100 two-output tree updates with depth 2, ten soils per leaf, learning rate 0.1 and damping 1. Remove the least important eligible variable by mean impurity reduction at each step. Compare widths down to eight for DPC and five for RC. Refit the ranking on development soils at the chosen width. The signed log applies to ranking. The final predictors use the selected original columns standardized in each training fit. The study retained 22, 28, 11 and 14 predictors for DPC, DPC+, RC and RC+.
- **Spectra.** Convert positive VisNIR reflectance to −log₁₀(R). Interpolate MIR absorbance at 650–3,950 cm⁻¹ and VisNIR absorbance at 450–2,450 nm, both in steps of ten. Apply the first Savitzky–Golay derivative per channel with a quadratic, 11-point window and mirror edges. Use standard normal variate correction on MIR only. These treatments were fixed after development comparisons.
- **Representations.** Compare all channels with PCA or PLS scores using 2–50 components per spectral block. The PLS label is the training soil's fitted laboratory gain at 2 t/ha. Estimate loadings and column scaling on the current training subset. Only the kernel-based Mitscherlich member balances blocks by the number of varying columns.

## Three curve families

Each member minimizes response error at the measured doses. A soil's descriptors determine its curve. Dose is evaluated by the curve and does not enter the soil descriptor matrix.

1. **Boosted Mitscherlich.** [JointBoost](boosting.py) maps an amplitude logit and a log rate to a bounded amplitude and positive k. Initialize with one common fitted parameter pair. Compute the gradient across all doses and whiten it with the inverse square root of a damped Gauss–Newton matrix. A single regression tree updates both coordinates. Rescale large steps and halve steps that increase loss.
2. **Kernel + boosting.** The [radial kernel](kernels.py) uses `exp(−γ ||x − z||² / p)` for p predictors. Fit a common pair, then learn two regularized offsets per training soil with L-BFGS. Bound log rate to [−9, 1.6]. Mix the two predicted gains in increments of 0.25.
3. **Curve ensemble.** Combine boosted Mitscherlich, an [integrated linear B-spline](spline.py) and a [functional kernel](kernels.py). The spline uses 4, 6 or 8 normalized basis integrals with nonnegative softmax weights and an extra unused mass. The functional model multiplies soil similarity by a dose kernel built from a linear and several saturating functions. Solve the regularized linear system, then impose increasing order and pH bounds by isotonic regression at 0.1 t/ha spacing. Anchor zero and interpolate. Search all three-member convex weights in increments of 0.1.

The [configuration function](study.py) contains the candidate bounds. At each trial, choose one weight vector using pooled out-of-fold squared errors, then score the mixture. Preserve that vector across query soils. The chapter allowed up to 200 distinct finite trials per family and predictor set, stopping when best RMSE improved by less than 0.001 over 20 trials. The public Optuna TPE example proposes fresh configurations and caps repeated attempts. It cannot reproduce the original trial order, warm starts or saved partitions.

## From selection to evaluation

```python
from dpc import control_adjusted
from inputs import spectrum
from study import Study
from diagnostics import metrics
from uncertainty import fit_spread, bands

# Supply aligned arrays, one row per unique soil. dev_rows contains row indices.
blocks = {"DPC": full_panel, "MIR": spectrum("MIR", axis, absorbance)}
y = control_adjusted(treated_ph, control_ph)
s = Study(blocks, doses, y, initial_ph, development=dev_rows)
selected_columns = s.select_chemistry("DPC")
chosen = s.select("kernel")
a, b = s.assess(chosen)
print(metrics(y[s.test], a), metrics(y, b))
factor = fit_spread(s, chosen)
curve = s.curve(s.dev, s.test, chosen)
low, high = bands(curve, [0, 2, 4, 6], factor)
lr = curve.lime_requirement(6.5)
```

Use one `Study` per predictor set. Share the development split and the chosen chemical panel across the three calls to `select` with `"boost"`, `"kernel"` or `"ensemble"`. For fixed panels and spectral-only fits, skip `select_chemistry`. Supply complete finite arrays in consistent units. The caller is responsible for unique soil IDs.

- **Evaluation A** used 305 development soils, five development folds and 77 independent holdout soils. Model selection and refitting excluded those 77 soils. The three families were specified in advance. Choosing a winner after inspecting A would turn it into another selection set. Assess the locked model once. Development scores were used for selection.
- **Evaluation B** used ten soil folds across all 382 soils with the previously selected panel, representation, hyperparameters and weights. Refit the scaling, loadings and model on nine folds, then predict the tenth. Pool all predictions. B is a secondary assessment because 305 soils contributed to selection.
- **Public runs.** `python demo.py` uses fixed DPC settings. `python study.py` uses one trial, three boosting steps and a synthetic split to check the workflow. Neither runs the full search. The example assigns fresh folds. No study measurements, original fold assignments or trained models are distributed.

## What an interval describes

The [response model](uncertainty.py) uses development out-of-fold curves at fixed selected settings. Fit two correlated Gaussian shifts, one for height and one for rate, by minimizing the mean energy score against laboratory fits at the six treated doses. For an exponential mixture, shift each member’s transformed coefficients together and retain its weight. For the flexible ensemble, shift normalized dose and normalized gain on the logit scale, preserving both boundaries. The score subtracts half the mean distance between distinct simulated curves from their mean distance to the fitted reference. Use fixed random draws during optimization.

The 5th and 95th percentiles across 4,096 curves form pointwise response bands. They exclude residual laboratory noise and reference-fit uncertainty. Initial pH stays fixed. Settings were chosen on the same development soils, so this is not independent calibration. Compare them with fitted reference values for held-out soils using `inclusion`. Report inclusion of measured responses separately. These bands give neither simultaneous coverage nor an interval for LR. Process wide dose grids in small column batches with the same seed.

## Diagnostic comparisons

- Calculate RMSE, R², RPIQ, slope, intercept and bias at the six treated doses. Resample whole soils 5,000 times for descriptive 95% intervals, pairing resamples across models. The intervals condition on the predictions and quantify aggregate error variability.
- For matched Evaluation B fold differences, multiply the sample variance by 1/10 plus the mean test-to-training ratio and use nine degrees of freedom. Adjust two-sided p-values with Holm’s procedure separately for the 39 primary and 84 guide comparisons.
- Shuffle one predictor or a group of bands across holdout soils 30 times. Preserve the original pH anchor and dose schedule. When shuffling initial pH as a predictor, only shuffle its descriptor column. The separate initial measurement still anchors the curve. The paper grouped soil texture and used 100 cm⁻¹ or 100 nm bands. The public helper accepts explicit column indices.
- The optional distance warning uses nearest training neighbors outside each soil’s fold. Divide by mean pairwise training distance and flag a new soil above the smaller of the cross-fold maximum and Q3 + 1.5 IQR. The warning describes input familiarity only.
- Record zero LR separately for soils already at target. For a positive gain, require a supported laboratory reference within measured gains and the soil's tested dose range. Use the first model crossing in 0–50 t/ha. Preserve an unattained target as missing. The new-soil display stops at pH 7 or 50 t/ha. A crossing can exceed the highest dose actually tested.
- For regional comparisons supply the relevant guide tables to [guide](diagnostics.py). Match nearest SMP buffer classes, adjust Québec rates by 20/17 and Ontario rates by 0.75 × 20/15 for the study depth convention. Do not fill an unlisted target. Compare on the same eligible soils and report denominators. The original regional tables and private results are not bundled. These analyses do not prescribe a field application rate.
