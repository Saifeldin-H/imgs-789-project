# 06. Which method stays reliable when images degrade?

**Phase:** 1. Plan (draft, awaiting saif's sign-off) · **Config:** [`configs/06-corruption-robustness.yaml`](../../configs/06-corruption-robustness.yaml) · **Results:** `results/06-corruption-robustness/` · **Log:** [log.md](log.md)

All data, training, score and metric settings come from the [shared design](../_shared/design.md) unless stated below.


## Brief for whoever runs this experiment

- **Read first:** this README, the [shared design](../_shared/design.md) (S1–S7: data, training, scores, metrics, statistics), [Research question.md](<../../Research question.md>), and the repository rules in [AGENTS.md](../../AGENTS.md).
- **Needs:** frozen models from 01–03 and the temperatures from 04. Nothing is trained.
- **Hands on:** the corruption results.
- **Gates:** Plan → Design → Implement and run. Get saif's sign-off at each gate and record it in [log.md](log.md).
- **Rules:**
  - Every claim and number needs a paper, with a page or section, or a stated reason.
  - Change shared settings only through a log entry in [`_shared/log.md`](../_shared/log.md).
  - Training runs on saif's M5 Pro (MPS); the cloud has no GPU.
  - Data, weights and outputs stay out of Git (`data/`, `results/06-corruption-robustness/`).
  - Commits and PRs carry no Claude attribution.
- **Done when:** the Outcome section answers the hypothesis below, every figure and table listed under Output is in `analysis/figures/`, and the log is complete.

## Overview

This needs no new training. It runs the frozen models from 01–03 on corrupted copies of the test set (four corruption types, five severities each) and asks whether the ensemble's advantage grows as images get worse.

**Output:** for each corruption type, one plot of AURC against severity with a line for each method, plus a table showing whether the coverage set on clean data holds under each corruption.

## Details

| Item | Value | Why |
|---|---|---|
| Corruptions | Shared setting S5: Gaussian noise, Gaussian blur, contrast reduction, illumination gradient; 5 severities each; test set only; masks unchanged | Source: [`hendrycks2019corruptions`, §4 and reference code]. Kutlu tested only one mild noise level [`kutlu2026uncerkan`, pp. 16–17]. |
| Conditions | Clean + 4 × 5 = 21, on the same 547 test images | Reason: paired comparison across conditions. |
| Fixed-threshold transfer | The score threshold giving 80% coverage on clean validation is applied unchanged to each condition; coverage and risk achieved are reported | Source: research question (fixed thresholds can change coverage under shift). |
| Calibration | Each method's clean-validation τ from experiment 04, not refitted | Source: research question (do not adapt to corrupted data). |
| Statistics | Paired bootstrap over images, all 21 conditions of an image kept together (S7) | Source: research question. |
| Disclosure | Training augmentation excluded these corruptions; the report must say so | saif, 2026-12-01. |

## Expectation

| Hypothesis | Basis | Refuted if |
|---|---|---|
| **H06:** Retained risk rises with severity for all methods, and the ensemble's AURC advantage over the baseline grows with severity. | Source: ensembles express more uncertainty on unfamiliar inputs [`lakshminarayanan2017ensembles`, pp. 8–9]; foreground entropy tracked failures under acquisition shift in MRI [`mehrtash2020calibration`, p. 8]. Inference: no source tests dermoscopic corruption severities. | For at least 3 of the 4 corruption types, the gap at severity 5 is not larger than the clean gap (judged by the bootstrap interval of the difference). |

## Outcome

Not started.
