# 05. What does each method cost?

**Phase:** 3. Implement and run (outcome recorded 2026-12-02) · **Config:** [`configs/05-inference-cost.yaml`](../../configs/05-inference-cost.yaml) · **Results:** `results/05-inference-cost/` · **Log:** [log.md](log.md)

All data, training, score and metric settings come from the [shared design](../_shared/design.md) unless stated below.


## Brief for whoever runs this experiment

- **Read first:** this README, the [shared design](../_shared/design.md) (S1–S7: data, training, scores, metrics, statistics), [Research question.md](<../../Research question.md>), and the repository rules in [AGENTS.md](../../AGENTS.md).
- **Needs:** frozen models from 01–03, plus the training times logged in their logs. Nothing is trained.
- **Hands on:** the cost table.
- **Gates:** Plan → Design → Implement and run. Get saif's sign-off at each gate and record it in [log.md](log.md).
- **Rules:**
  - Every claim and number needs a paper, with a page or section, or a stated reason.
  - Change shared settings only through a log entry in [`_shared/log.md`](../_shared/log.md).
  - Training runs on an Apple M5 Pro (PyTorch MPS backend).
  - Data, weights and outputs stay out of Git (`data/`, `results/05-inference-cost/`).
  - Commits and PRs carry no AI attribution.
- **Done when:** the Outcome section answers the hypothesis below, every figure and table listed under Output is in `analysis/figures/`, and the log is complete.

## Overview

This needs no new training. Using the frozen models from 01–03, it measures training time, inference time, memory and storage on saif's M5 Pro, so that any reliability gain can be weighed against its price.

**Output:** one cost table (training hours, ms per image at batch 1 and batch 16, peak memory, checkpoint size) and one plot of AURC against inference time.

## Details

| Item | Value | Why |
|---|---|---|
| Hardware | M5 Pro, 24 GB, PyTorch MPS, fp32 | Shared setting S2. |
| Inference timing | Median ms per image at batch 1 and batch 16, after 10 warm-up batches, bracketed by `torch.mps.synchronize()`; model forward plus averaging only | Source: Kutlu timed with warm-up, device synchronisation and batch 1 [`kutlu2026uncerkan`, p. 18]. |
| Training time | Wall time logged by each run in 01–03 | Reason: already measured, so no new runs are needed. |
| Methods | Baseline (1 pass), MC dropout (T passes, batched), ensemble M = 3 and M = 5 | From 01–03. |

## Expectation

| Hypothesis | Basis | Refuted if |
|---|---|---|
| **H05:** MC dropout inference costs about T times the baseline's, and the ensemble costs about M times the baseline's in both training and inference. | Inference: each pass or member is one full forward pass. Kutlu measured large latency differences between methods, but under a different protocol [`kutlu2026uncerkan`, p. 18, Table 12]. | A measured ratio differs from T or M by more than a factor of 2 (for example, because batching the passes hides most of the MC dropout cost). |

## Outcome

**Decision: H05 supported.** Cost scales with passes and members. MC dropout (T = 5) costs 4.43× the baseline per image at batch 1. The 5-member ensemble costs 5.22× at batch 1 and 5.55× in training time. Every ratio is within a factor of 2 of T or M.

Apple M5 Pro, PyTorch MPS, fp32; median ms per image, 10 warm-up and 30 timed batches. Small result file: [`analysis/data/headlines/05-inference-cost.json`](../../analysis/data/headlines/05-inference-cost.json).

| Method | Passes | Train h | Checkpoint MB | ms/img b1 | ms/img b16 | Ratio b1 | Ratio b16 |
|---|---|---|---|---|---|---|---|
| Baseline | 1 | 0.306 | 93.4 | 7.96 | 3.05 | 1 | 1 |
| MC dropout | 5 | 0.265 | 93.4 | 35.26 | 15.62 | 4.43 | 5.12 |
| Ensemble M = 3 | 3 | 1.085 | 280.1 | 24.73 | 9.93 | 3.11 | 3.25 |
| Ensemble M = 5 | 5 | 1.697 | 466.9 | 41.54 | 16.37 | 5.22 | 5.36 |

- **Memory:** peak memory is reported only for the baseline at batch 1 (165 MB). The other values are cumulative MPS memory, not per model.
- **Training time:** MC dropout trained slightly faster than the baseline because its run stopped earlier (42 against 46 epochs).
- **Literature:** batching the passes did not hide the cost, unlike the constant-runtime argument of `gal2016dropout` (p. 4). Ensemble storage is M times the parameters (`lakshminarayanan2017ensembles`, p. 9): 466.9 MB = 5.0 × 93.4 MB. Latencies in `kutlu2026uncerkan` (p. 18, Table 12) use another protocol and GPU, so they are not comparable.
- **Limits:** one timing run per method, no interval. Timings are on MPS, not a CUDA GPU.
