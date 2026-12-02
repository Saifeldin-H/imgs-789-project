# 04. Does temperature scaling change calibration, ranking, or both?

**Phase:** 3. Implement and run (outcome recorded 2026-12-02) · **Config:** [`configs/04-temperature-scaling.yaml`](../../configs/04-temperature-scaling.yaml) · **Results:** `results/04-temperature-scaling/` · **Log:** [log.md](log.md)

All data, training, score and metric settings come from the [shared design](../_shared/design.md) unless stated below.


## Brief for whoever runs this experiment

- **Read first:** this README, the [shared design](../_shared/design.md) (S1–S7: data, training, scores, metrics, statistics), [Research question.md](<../../Research question.md>), and the repository rules in [AGENTS.md](../../AGENTS.md).
- **Needs:** frozen models from 01–03. Nothing is trained.
- **Hands on:** one temperature τ per method and seed (06 reuses these).
- **Gates:** Plan → Design → Implement and run. Get saif's sign-off at each gate and record it in [log.md](log.md).
- **Rules:**
  - Every claim and number needs a paper, with a page or section, or a stated reason.
  - Change shared settings only through a log entry in [`_shared/log.md`](../_shared/log.md).
  - Training runs on an Apple M5 Pro (PyTorch MPS backend).
  - Data, weights and outputs stay out of Git (`data/`, `results/04-temperature-scaling/`).
  - Commits and PRs carry no AI attribution.
- **Done when:** the Outcome section answers the hypothesis below, every figure and table listed under Output is in `analysis/figures/`, and the log is complete.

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

**Decision: H04 refuted.** Temperature scaling improves NLL and ECE for all 9 models, but the AURC change is not inside its interval: baseline seed 1 ΔAURC = +0.00065, 95 % CI [+0.00002, +0.00128]. MC dropout seed 1: +0.00075 [+0.00017, +0.00129]. Ranking gets slightly worse.

Clean test set, whole image. Small result file: [`analysis/data/headlines/04-temperature-scaling.json`](../../analysis/data/headlines/04-temperature-scaling.json).

| Model | τ | NLL before → after | ECE before → after | ΔAURC [95 % CI] |
|---|---|---|---|---|
| Baseline seed 1 | 1.372 | 0.1114 → 0.1024 | 0.0194 → 0.0113 | +0.00065 [+0.00002, +0.00128] |
| MC dropout seed 1 | 1.326 | 0.1053 → 0.0992 | 0.0173 → 0.0115 | +0.00075 [+0.00017, +0.00129] |
| Ensemble M = 5 | 1.321 | 0.0911 → 0.0870 | 0.0129 → 0.0071 | 0 by construction |

- **Ensemble ranking arm not tested.** The chosen ensemble score is variance, which uses unscaled probabilities, so ΔAURC = 0 by construction. The decision rests on the baseline and MC dropout.
- **Calibration:** every τ is above 1 (all models over-confident). ECE falls by 33–56 %, and masks are unchanged.
- **Literature:** agrees with `guo2017calibration` (§4.2, §5: temperature scaling is effective and keeps the predicted class). The README inference that scaling leaves the image order nearly unchanged was too strong: the order changes a little, always for the worse. Box-region ECE is larger than whole-image ECE, as `mehrtash2020calibration` (p. 6) suggests.
- **Limits:** the effect on AURC is small (+0.5 % to +2.1 %). The decision uses seed-1 models only. "Refuted" means a detectable change, not a large one.
