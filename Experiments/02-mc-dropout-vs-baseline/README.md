# 02. Does MC dropout pick out bad masks better than the baseline?

**Phase:** 3. Implement and run (outcome recorded 2026-12-02) · **Config:** [`configs/02-mc-dropout-vs-baseline.yaml`](../../configs/02-mc-dropout-vs-baseline.yaml) · **Results:** `results/02-mc-dropout-vs-baseline/` · **Log:** [log.md](log.md)

All data, training, score and metric settings come from the [shared design](../_shared/design.md) unless stated below.


## Brief for whoever runs this experiment

- **Read first:** this README, the [shared design](../_shared/design.md) (S1–S7: data, training, scores, metrics, statistics), [Research question.md](<../../Research question.md>), and the repository rules in [AGENTS.md](../../AGENTS.md).
- **Needs:** 01's seed-1 baseline model, its frozen image score, and the shared data split.
- **Hands on:** the chosen dropout rate p and number of passes T, plus 3 MC dropout checkpoints (03–06 reuse these).
- **Gates:** Plan → Design → Implement and run. Get saif's sign-off at each gate and record it in [log.md](log.md).
- **Rules:**
  - Every claim and number needs a paper, with a page or section, or a stated reason.
  - Change shared settings only through a log entry in [`_shared/log.md`](../_shared/log.md).
  - Training runs on an Apple M5 Pro (PyTorch MPS backend).
  - Data, weights and outputs stay out of Git (`data/`, `results/02-mc-dropout-vs-baseline/`).
  - Commits and PRs carry no AI attribution.
- **Done when:** the Outcome section answers the hypothesis below, every figure and table listed under Output is in `analysis/figures/`, and the log is complete.

## Overview

This trains U-Nets with dropout kept on at test time (MC dropout) and asks: at matched coverage, does MC dropout leave less error in the accepted masks than the experiment 01 baseline?

**Output:** one risk–coverage figure (MC dropout vs baseline vs random vs oracle) and a table of AURC and of risk at 80% and 90% coverage, with paired bootstrap intervals. The chosen dropout rate p and number of passes T are reused in 03–06.

## Details

| Setting | Value | Why |
|---|---|---|
| Dropout type | Element-wise Bernoulli | Source: the Bayesian interpretation uses per-unit Bernoulli masks [`gal2016dropout`, pp. 3–4]. |
| Placement | Bottleneck (encoder output) and after each of the 5 decoder blocks | Source: Mehrtash put dropout in the innermost encoder and decoder layers [`mehrtash2020calibration`, p. 6]; Kutlu put it in decoder stages [`kutlu2026uncerkan`, p. 18]. Reason: the encoder stays pretrained and untouched, so the stochastic part is the part we train. |
| Inference mode | `eval()`, then only the dropout modules switched back to train mode; batch norm uses running statistics | Source: project rule [lit review §2.3]. Reason: batch statistics would make predictions depend on the other images in the batch. |
| Rate grid | p ∈ {0.1, 0.3, 0.5} | Source: these span every published choice here: 0.5 [`czolbe2021useful`, p. 7; `mehrtash2020calibration`, p. 6] and 0.3 [`kutlu2026uncerkan`, p. 14]; 0.1 is Gal's lower range [`gal2016dropout`, p. 5]. |
| Rate selection | Lowest validation NLL of the T = 20 mean prediction, seed 1, before temperature scaling | Source: Czolbe also searched the dropout rate and selected it on validation data [`czolbe2021useful`, p. 7]. NLL is a proper scoring rule for predictive probabilities [`lakshminarayanan2017ensembles`, pp. 1, 3]. T = 20 matches Kutlu [`kutlu2026uncerkan`, p. 14]. |
| Seeds | 1 (from the sweep), plus 2 and 3 | Reason: three seeds give a seed spread at a cost of two extra runs (research question: "Repeat independent training seeds"). |
| Passes T | Smallest T in {1, 2, 5, 10, 20, 30, 50} whose validation NLL is within 1% of the T = 50 value | Source: published T values are 16, 20 and 50 [`czolbe2021useful`, p. 7; `kutlu2026uncerkan`, p. 14; `mehrtash2020calibration`, p. 6], and Gal gives no rule for choosing T [`gal2016dropout`, p. 5]. Reason: 50 is the largest published value, so it is the reference. A 1% NLL gap is smaller than the differences between methods that Mehrtash reports [`mehrtash2020calibration`, p. 7], so a smaller T loses nothing that matters. |

| Item | Value | Why |
|---|---|---|
| Scores compared | MC dropout entropy H(p̄) and MC dropout variance, each tested separately against baseline entropy | Source: entropy and variance are different quantities [lit review §3.3]. |
| Also reported | Clean Dice and NLL for MC dropout vs baseline | Reason: shows whether any selection gain comes from better masks or from better ranking. |

**Steps:**
1. Train the rate sweep (3 runs, seed 1).
2. Pick p and then T on validation.
3. Train seeds 2 and 3.
4. Choose the image score on validation.
5. Run the test set once.

## Expectation

| Hypothesis | Basis | Refuted if |
|---|---|---|
| **H02:** MC dropout's AURC is **not** lower than the baseline's: any gain is small or absent. | Source: MC dropout stays uncertain on many correct skin pixels, while the deterministic model's entropy already tracks error [`czolbe2021useful`, pp. 7–8, Fig. 4]. In classification, plain softmax confidence matched MC dropout for selection on CIFAR and beat it on ImageNet [`geifman2017selective`, §1, §5]. | MC dropout's AURC is lower, with the 95% interval of the difference excluding 0, **and** its risk is lower at both 80% and 90% coverage. |

A refutation would be good news for the proposal's method; support would mean the cheaper baseline is enough. Either outcome is reported.

## Outcome

**Decision: H02 not refuted, so the hypothesis holds.** MC dropout (p = 0.1, T = 5) gives no selection gain over the baseline. ΔAURC with entropy (MC − baseline) = +0.00085, 95 % CI [−0.00089, +0.00262]. The interval includes 0.

Clean test set, 547 images, MC seed 1. Small result file: [`analysis/data/headlines/02-mc-dropout-vs-baseline.json`](../../analysis/data/headlines/02-mc-dropout-vs-baseline.json).

| Score | Quantity | MC dropout | Baseline | Delta [95 % CI] |
|---|---|---|---|---|
| Entropy | AURC | 0.05464 | 0.05379 | +0.00085 [−0.00089, +0.00262] |
| Variance | AURC | 0.06309 | 0.05379 | +0.00930 [+0.00633, +0.01258] |
| Both | Dice | 0.90077 | 0.90008 | +0.00070 [−0.00457, +0.00560] |
| Both | Pixel NLL | 0.10533 | 0.11140 | −0.00607 [−0.01506, +0.00247] |

- **Selection on validation:** rate p = 0.1 (val NLL 0.1149, against 0.1164 and 0.1232 for 0.3 and 0.5). T = 5 (NLL within 1 % of T = 50). The lr 1e-5 fallback was not needed (val Dice gap 0.00054).
- **Variance is worse:** MC variance has a higher AURC than baseline entropy, and the interval excludes 0. Bad masks accepted at 80 % coverage: MC entropy 7, baseline 11, MC variance 21. Counts have no interval.
- **Seed spread** over MC seeds 1–3: AURC entropy 0.05464–0.05609 (SD 0.00074), close to the size of the delta.
- **Literature:** agrees with `czolbe2021useful` (pp. 7–8, Fig. 4: MC dropout has a weaker entropy–error relation on skin images) and with `geifman2017selective` (§1, §5: softmax response close to MC dropout). Czolbe and Mehrtash used p = 0.5 and 16–50 passes (`czolbe2021useful`, p. 7; `mehrtash2020calibration`, p. 6); our p and T were chosen on validation.
- **Limits:** T = 5 is below every published pass count. With p = 0.1 and dropout only in the decoder, the passes differ little (inference). One seed for the headline.
