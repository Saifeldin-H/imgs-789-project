# Hendrycks and Dietterich (2019): ImageNet-C evidence note

**Dan Hendrycks and Thomas Dietterich.** "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations." ICLR 2019. arXiv:1903.12261v1. Key: `hendrycks2019corruptions`.

**Evidence scope.** Read on 2026-12-01 from the arXiv HTML rendering of v1 (PDF not downloadable from the cloud), plus the authors' reference code `ImageNet-C/imagenet_c/imagenet_c/corruptions.py` in github.com/hendrycks/robustness (master, read 2026-12-01). Locators are section numbers or code functions.

## What the paper shows

- **Design.** ImageNet-C has 15 algorithmic corruptions in four groups (noise, blur, weather, digital), each at **five severity levels**, giving 75 corruptions (Section 4).
- **Rationale for severities.** "Corruptions can manifest themselves at varying intensities" (Section 4). Brightness models daylight intensity; contrast depends on lighting and object colour (Section 4).
- **Metric.** Corruption Error sums error over the five severities, normalised by AlexNet's; mCE averages over the 15 types (Section 4.2). Experiment 01 does not use mCE because there is no reference model.

## Parameters from the reference code (pixel values in [0, 1])

| Function | Severity 1–5 parameter |
|---|---|
| `gaussian_noise` | σ = 0.08, 0.12, 0.18, 0.26, 0.38; clip to [0, 1] |
| `gaussian_blur` | σ = 1, 2, 3, 4, 6 pixels (on 224-pixel ImageNet images) |
| `contrast` | c = 0.4, 0.3, 0.2, 0.1, 0.05; x ← (x − mean) · c + mean |
| `brightness` | +0.1 … +0.5 on the HSV value channel (global, not spatial) |

## Limits for this project

- Natural-image classification; severities were not calibrated for dermoscopy.
- Brightness is a uniform shift. Uneven dermoscopic illumination is spatial, so experiment 01 defines its own illumination-gradient corruption (project decision).
- Blur σ is in pixels at 224; experiment 01 applies it at 256 without rescaling (project decision, stated in its README).

## Project use

Five severities and the noise, blur and contrast parameters for experiment 01.
