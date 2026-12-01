# 03. Does a deep ensemble beat MC dropout?

**Phase:** 1. Plan (draft, awaiting saif's sign-off) · **Config:** [`configs/03-ensemble-vs-mc-dropout.yaml`](../../configs/03-ensemble-vs-mc-dropout.yaml) · **Results:** `results/03-ensemble-vs-mc-dropout/` · **Log:** [log.md](log.md)

All data, training, score and metric settings come from the [shared design](../_shared/design.md) unless stated below.


## Brief for whoever runs this experiment

- **Read first:** this README, the [shared design](../_shared/design.md) (S1–S7: data, training, scores, metrics, statistics), [Research question.md](<../../Research question.md>), and the repository rules in [AGENTS.md](../../AGENTS.md).
- **Needs:** 01's seed-1 model (ensemble member 1) and 02's MC dropout models, p and T.
- **Hands on:** 4 more U-Net checkpoints (seeds 2–5), which together with 01's model form the ensemble that 04–06 use.
- **Gates:** Plan → Design → Implement and run. Get saif's sign-off at each gate and record it in [log.md](log.md).
- **Rules:**
  - Every claim and number needs a paper, with a page or section, or a stated reason.
  - Change shared settings only through a log entry in [`_shared/log.md`](../_shared/log.md).
  - Training runs on saif's M5 Pro (MPS); the cloud has no GPU.
  - Data, weights and outputs stay out of Git (`data/`, `results/03-ensemble-vs-mc-dropout/`).
  - Commits and PRs carry no Claude attribution.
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

Not started.
