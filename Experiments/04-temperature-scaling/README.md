# 04. Does temperature scaling change calibration, ranking, or both?

**Phase:** 1. Plan (draft, awaiting saif's sign-off) · **Config:** [`configs/04-temperature-scaling.yaml`](../../configs/04-temperature-scaling.yaml) · **Results:** `results/04-temperature-scaling/` · **Log:** [log.md](log.md)

All data, training, score and metric settings come from the [shared design](../_shared/design.md) unless stated below.

## Overview

This needs no new training. For each of the three methods from 01–03, it fits one temperature on clean validation data and asks whether that improves probability calibration, image ranking, or both.

**Output:** before-and-after reliability diagrams for each method, and a table of NLL, Brier, ECE and AURC before and after scaling.

## Details

| Item | Value | Why |
|---|---|---|
| Method | Shared setting S3: one τ per method and seed, fit by pixel NLL on clean validation, applied to logit(p̄)/τ | Source: [`guo2017calibration`, §4.2]; research question. |
| Models | Baseline (seeds 1–5 one at a time), MC dropout (seeds 1–3), ensemble | Reason: frozen models from 01–03. |
| Metrics | Pixel NLL, Brier and ECE (15 bins), over the whole image and the dilated box (S6); AURC with the image score re-chosen on calibrated validation scores | Source: [`guo2017calibration`, §2, §5]; [`mehrtash2020calibration`, p. 6]. |
| Unchanged by design | Masks and Dice, because τ does not move the 0.5 threshold | Source: [`guo2017calibration`, §4.2]. |

## Expectation

| Hypothesis | Basis | Refuted if |
|---|---|---|
| **H04:** For every method, temperature scaling lowers NLL and ECE, but AURC changes by less than its bootstrap interval. | Source: temperature scaling is the most effective calibration method in vision tasks [`guo2017calibration`, §5]. Calibration and mask-quality ranking are separate outcomes [lit review §3.2]. Inference: a single τ is monotone per pixel, so it changes entropy values more than it changes the order of images. | NLL or ECE gets worse for any method, **or** the 95% interval of the AURC change excludes 0 for any method. |

## Outcome

Not started.
