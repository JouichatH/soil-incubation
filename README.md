# Soil incubation and lime requirement

Given a lime dose, how much will the soil pH rise? Given a target pH, how much lime would the fitted curve require? I use a single response curve to answer both questions.

[From buffer-based tables to dynamic response curves for soil-specific lime requirement estimation using machine learning](https://eartharxiv.org/repository/view/15129/) · EarthArXiv preprint

[Joint boosting](boosting.py) · [Curve and inverse](curves.py) · [Demo](demo.py)

## How I trained the models

I trained models on chemical or spectral measurements to predict the pH change at each lime dose. I fitted a Mitscherlich curve to each soil’s incubation measurements to estimate the reference dose needed to reach a target pH.

The [training code](boosting.py) illustrates a later version of the model. It fits trees that update the two curve parameters together, using prediction errors at all measured doses.

**Data and models.** The original training data and trained models are confidential. The example trains a new model on simulated soils.

![Observed and predicted pH gains by soil descriptor set, ordered by error](assets/curves.png)

*Examples from the incubation study. Each row uses a different source of soil information. From left to right, the curves show minimum, first-quartile, median, third-quartile and maximum error. The rightmost examples show why a single average error can hide large differences between soils.*

## Try both questions

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest
```

The demo simulates 90 soils with six calcium carbonate doses per soil. It fits 72 soils and holds out 18 whole curves. Two examples from the simulation illustrate how the same initial pH can lead to different answers.

| Starting pH | Predicted pH at 6 t/ha | Predicted dose for pH 6.5 |
| ---: | ---: | ---: |
| 5.11 | 6.76 | 4.59 t/ha |
| 5.11 | 6.37 | 6.94 t/ha |

## How the trees learn a curve

A Mitscherlich curve represents pH gain at dose *d* as **A × (1 − exp(−k × d))**. The amplitude *A* sets the limiting gain. The rate *k* controls how quickly the curve approaches that limit.

[Each regression tree](boosting.py) uses soil descriptors to assign two corrections together. The corrections change the amplitude and rate on transformed scales. A shared curvature matrix scales the two updates, and the step size is reduced if the error across the measured doses would increase.

[The inverse](curves.py) returns zero if the soil already meets the target. It returns `NaN` if the target is at or above the asymptote or requires a dose beyond the supplied limit. Here the limit is the largest simulated dose, 12 t/ha. This example describes laboratory responses and does not establish a safe field application rate.

<details>
<summary>How the laboratory workflow converts a curve to a dose</summary>

![Soil inputs, pH reconstruction and target crossing](assets/inversion.png)

*The study workflow shows several ways to recover a dose from a predicted curve. This example uses the analytical inverse of the Mitscherlich function.*

</details>

Figures from the original incubation manuscript by Hamza Jouichat and Lotfi Khiari. [EarthArXiv preprint](https://doi.org/10.31223/X51R56) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
