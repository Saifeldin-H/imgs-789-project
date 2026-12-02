# 03. Does a deep ensemble beat MC dropout?

**Phase:** 3. Implement and run (outcome recorded 2026-12-02) · **Config:** [`configs/03-ensemble-vs-mc-dropout.yaml`](../../configs/03-ensemble-vs-mc-dropout.yaml) · **Results:** `results/03-ensemble-vs-mc-dropout/` · **Log:** [log.md](log.md)

All data, training, score and metric settings come from the [shared design](../_shared/design.md) unless stated below.


## Brief for whoever runs this experiment

- **Read first:** this README, the [shared design](../_shared/design.md) (S1–S7: data, training, scores, metrics, statistics), [Research question.md](<../../Research question.md>), and the repository rules in [AGENTS.md](../../AGENTS.md).
- **Needs:** 01's seed-1 model (ensemble member 1) and 02's MC dropout models, p and T.
- **Hands on:** 4 more U-Net checkpoints (seeds 2–5), which together with 01's model form the ensemble that 04–06 use.
- **Gates:** Plan → Design → Implement and run. Get saif's sign-off at each gate and record it in [log.md](log.md).
- **Rules:**
  - Every claim and number needs a paper, with a page or section, or a stated reason.
  - Change shared settings only through a log entry in [`_shared/log.md`](../_shared/log.md).
  - Training runs on an Apple M5 Pro (PyTorch MPS backend).
  - Data, weights and outputs stay out of Git (`data/`, `results/03-ensemble-vs-mc-dropout/`).
  - Commits and PRs carry no AI attribution.
- **Done when:** the Outcome section answers the hypothesis below, every figure and table listed under Output is in `analysis/figures/`, and the log is complete.

## Overview

This trains four more ordinary U-Nets, combines them with the experiment 01 model into a 5-member ensemble, and asks: is the ensemble better than MC dropout, and by how much?

**Output:** a three-way risk–coverage figure (baseline, MC dropout, ensemble) and a table of Dice, NLL and AURC for all three, with M = 3 shown alongside M = 5.

## Details

| Setting | Value | Why |
|---|---|---|
| Members | M = 5, seeds 1–5, no dropout, averaged sigmoid probabilities | Source: independent random initialisation plus probability averaging; five members is the paper's ImageNet setting [`lakshminarayanan2017ensembles`, pp. 3–4, 8]. Approved by saif. |
| Smaller ensemble | M = 3 from members 1–3 | Source: Kutlu used 3 [`kutlu2026uncerkan`, p. 14]. Reason: it shows the cost–benefit trade-off at no extra training. |
| Deterministic baseline | Member 1 alone; members 1–5 one at a time give its seed spread | Reason: identical settings to the ensemble by construction, and one fewer training run. |

| Item | Value | Why |
|---|---|---|
| Compared against | The experiment 02 MC dropout model (chosen p and T, seeds 1–3) and the experiment 01 baseline | Reason: reuses frozen models, so only the ensemble is new. |
| Scores | Ensemble entropy and ensemble variance, each with its image score chosen on validation (S4) | Source: [lit review §3.3]. |
| Caveat | Members share a pretrained encoder, so they differ only in decoder initialisation, data order and augmentation | Inference: the original paper's members were randomly initialised [`lakshminarayanan2017ensembles`, pp. 3–4], so ours may be less diverse and the ensemble's gain smaller. |

**Steps:**
1. Train seeds 2–5.
2. Choose the image score on validation.
3. Run the test set once.

## Expectation

| Hypothesis | Basis | Refuted if |
|---|---|---|
| **H03:** The 5-member ensemble beats MC dropout on clean-test Dice, NLL **and** AURC. | Source: ensembles improved Dice and NLL over single models and MC dropout in prostate MRI [`mehrtash2020calibration`, p. 7, Table II]; ensembles improved NLL on ImageNet [`lakshminarayanan2017ensembles`, p. 8]. Kutlu found ensembles had a higher Spearman error correlation than MC dropout on ISIC 2018 [`kutlu2026uncerkan`, p. 14, Table 8]. | On any of the three metrics, the 95% interval of the difference (ensemble − MC dropout) favours MC dropout or includes 0. |

## Outcome

**Decision: H03 refuted on AURC (pre-registered comparison).** The ensemble (M = 5) beats MC dropout on Dice and NLL with intervals that exclude 0. On AURC, with the score chosen on validation for each method (ensemble `var_fg`, MC `score_fg`): ΔAURC (ensemble − MC) = −0.00047, 95 % CI [−0.00309, +0.00216]. The interval includes 0.

Clean test set, 547 images. Small result file: [`analysis/data/headlines/03-ensemble-vs-mc-dropout.json`](../../analysis/data/headlines/03-ensemble-vs-mc-dropout.json).

| Quantity | Delta (ensemble − MC) | 95 % CI | Favours |
|---|---|---|---|
| Dice | +0.00614 | [+0.00225, +0.01039] | Ensemble |
| Pixel NLL | −0.01422 | [−0.02594, −0.00527] | Ensemble |
| **AURC (pre-registered: val-chosen scores)** | **−0.00047** | **[−0.00309, +0.00216]** | Neither |

**Post-hoc sensitivity analysis (not the decision).** The pre-registered comparison puts ensemble variance against MC entropy. With entropy on both sides, ΔAURC = −0.00325, 95 % CI [−0.00490, −0.00168], and the ensemble wins. This comparison was added after the results. It does not change the decision, and it shows that the AURC result depends on the score family.

- **Methods table:** baseline Dice 0.9001, NLL 0.1114; MC dropout 0.9008, 0.1053; ensemble M = 3 0.9060, 0.0977; ensemble M = 5 0.9069, 0.0911. M = 3 with entropy has the lowest AURC (0.0519).
- **Literature:** Dice and NLL gains point the same way as `mehrtash2020calibration` (p. 7, Table II) and `lakshminarayanan2017ensembles` (p. 8, Fig. 4), but are smaller. Members share a pretrained encoder, so diversity is lower than in `lakshminarayanan2017ensembles` (pp. 3–4). The entropy-vs-entropy result agrees with the ensemble advantage in `kutlu2026uncerkan` (p. 14, Table 8, a pixel-level measure).
- **Limits:** one ensemble, no seed spread. Validation score selection is noisy (single-member val AURC 0.0523–0.0793 against test 0.0538–0.0548).
