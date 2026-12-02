# 01. Does a plain U-Net's own confidence pick out bad masks?

**Phase:** 3. Implement and run (outcome recorded 2026-12-02) · **Config:** [`configs/01-baseline-confidence.yaml`](../../configs/01-baseline-confidence.yaml) · **Results:** `results/01-baseline-confidence/` · **Log:** [log.md](log.md)

All data, training, score and metric settings come from the [shared design](../_shared/design.md) unless stated below.


## Brief for whoever runs this experiment

- **Read first:** this README, the [shared design](../_shared/design.md) (S1–S7: data, training, scores, metrics, statistics), [Research question.md](<../../Research question.md>), and the repository rules in [AGENTS.md](../../AGENTS.md).
- **Needs:** none. This is the first experiment, and it also writes the data download script and the split.
- **Hands on:** the trained seed-1 U-Net checkpoint, the chosen image-score rule, and the measured time per training run (02–06 reuse all three).
- **Gates:** Plan → Design → Implement and run. Get saif's sign-off at each gate and record it in [log.md](log.md).
- **Rules:**
  - Every claim and number needs a paper, with a page or section, or a stated reason.
  - Change shared settings only through a log entry in [`_shared/log.md`](../_shared/log.md).
  - Training runs on an Apple M5 Pro (PyTorch MPS backend).
  - Data, weights and outputs stay out of Git (`data/`, `results/01-baseline-confidence/`).
  - Commits and PRs carry no AI attribution.
- **Done when:** the Outcome section answers the hypothesis below, every figure and table listed under Output is in `analysis/figures/`, and the log is complete.

## Overview

This trains one ordinary U-Net and asks a single question: if images are accepted in order of the network's own pixel entropy, are the accepted masks better than a random selection of the same size? It is the baseline that every later method has to beat. It is also the cheapest check that the whole pipeline (data, training, scores, risk–coverage) works before nine more models are trained.

**Output:** one risk–coverage figure on the clean test set, showing the baseline against random and oracle orderings, and one table of Dice, IoU, HD95, failure rate, AURC, and pixel NLL, Brier and ECE.

## Details

| Item | Value | Why |
|---|---|---|
| Model | One U-Net, seed 1, no dropout (shared settings S1–S2) | Source: a plain U-Net's entropy already associates with pixel error on ISIC 2018 [`czolbe2021useful`, pp. 7–8, Fig. 4]. Reason: this model is reused as ensemble member 1 in experiment 03. |
| Score | Pixel entropy H(p̄); image score chosen from candidates (a)–(d) on clean validation (S4) | Source: Mehrtash found foreground entropy tracks mask quality [`mehrtash2020calibration`, p. 8]. Reason: the rule is fixed here and reused for this model in later experiments. |
| Comparison | Baseline order vs random order (expected value) vs oracle order (true loss) | Source: research question; risk–coverage framing [`geifman2017selective`, §2]. |
| Calibration | No temperature scaling here (experiment 04). Pixel NLL, Brier and ECE (15 bins) before scaling are reported as context, with no hypothesis. | Source: ECE definition, 15 bins and the confidence = max(p, 1 − p) convention [`guo2017calibration`, §2, §5]. Reason: experiment 04 needs the same functions and the "before" values; one hypothesis per experiment stays. |
| Also recorded | Wall time and peak memory for the training run | Reason: replaces the 1-hour-per-run guess before the other 9 runs are scheduled. |

**Steps:**
1. Download and verify the data, and write the split.
2. Train seed 1.
3. Choose the image score on validation and log it.
4. Run the test set once.

## Expectation

| Hypothesis | Basis | Refuted if |
|---|---|---|
| **H01:** The baseline's entropy ordering has a lower AURC than random ordering on the clean test set. | Source: deterministic entropy associates with pixel error on ISIC 2018 [`czolbe2021useful`, pp. 7–8]; maximum softmax confidence gives effective selective classification [`geifman2017selective`, §1, §5]. Inference: pixel-level association should carry over to image-level ranking, but no source has tested this for whole lesion masks. | The 95% bootstrap interval of AURC(random) − AURC(baseline) includes 0. |

Also reported for context, with no hypothesis attached: how much of the gap between random and oracle the baseline closes.

## Outcome

**Decision: H01 supported.** The baseline's foreground-entropy order has a lower AURC than random order: ΔAURC (random − entropy) = 0.0461, 95 % CI [0.0389, 0.0536]. The lower bound is above 0.

Clean test set, 547 images, seed 1, 95 % paired bootstrap (10,000 resamples). Small result files: [`analysis/data/headlines/01-baseline-confidence.json`](../../analysis/data/headlines/01-baseline-confidence.json) and [`analysis/data/01-per-image-test.csv`](../../analysis/data/01-per-image-test.csv).

| Quantity | Value | 95 % CI |
|---|---|---|
| Dice | 0.9001 | [0.8905, 0.9089] |
| IoU | 0.8325 | [0.8202, 0.8441] |
| HD95 (px) | 12.33 | [10.98, 13.81] |
| Failure rate (IoU < 0.65) | 0.0859 (47 images) | [0.0640, 0.1097] |
| AURC entropy / random / oracle | 0.0538 / 0.0999 / 0.0423 | none |
| Gap closed (random → oracle) | 0.801 | none |
| Risk at 80 % coverage: entropy / random / oracle | 0.0691 / 0.0999 / 0.0595 | none |
| Spearman ρ (score, 1 − Dice) | 0.717 | none |
| Bad masks accepted at 80 % / 90 % coverage | 11 / 21 (of 47) | none |

- **Score chosen on validation:** foreground entropy (val AURC 0.0654) beat the boundary band (0.0806), the mean (0.0830) and the 95th percentile (0.0838).
- **Figures:** risk–coverage and boundary entropy maps are in `presentation/figures/` (`01-risk-coverage-clean-test.png`, `01-boundary-maps.png`).
- **Literature:** the pixel-level link between deterministic entropy and error on ISIC 2018 (`czolbe2021useful`, pp. 7–8, Fig. 4) carries over to whole masks. Foreground entropy also won on validation, as in `mehrtash2020calibration` (p. 8, Fig. 3). Simple confidence works for selection (`geifman2017selective`, §1, §5). Our 8.6 % failure rate is in the range of the ISIC 2018 leaders, 7.9–9.3 % (`codella2019isic`, p. 10, Table 1), but the splits differ, so this is not a leaderboard comparison.
- **Limits:** one training seed. Baseline AURC over seeds 1–5 has SD 0.00039. Random and oracle AURC have no interval.
