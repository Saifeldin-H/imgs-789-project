# Guo et al. (2017): temperature scaling evidence note

**Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger.** "On Calibration of Modern Neural Networks." ICML 2017. arXiv:1706.04599v2. Key: `guo2017calibration`.

**Evidence scope.** Read on 2026-12-01 from the arXiv HTML rendering of v2 (the cloud could not download the PDF, so no PDF is in `literature/papers/`). Locators are **section numbers**, not pages. Only the passages below were checked; tables were not.

## What the paper shows

- **Modern networks are miscalibrated.** Depth, width, weight decay and Batch Normalization affect calibration (Abstract; Section 3, Figure 2).
- **ECE definition.** Expected Calibration Error partitions predictions into M equal-width confidence bins and takes the bin-size-weighted average of |accuracy − confidence| (Section 2, Eq. 2 onward; credited to Naeini et al. 2015). All reported ECE values use **M = 15 bins** (Section 5, Table 1 caption).
- **Temperature scaling.** A single scalar T > 0 divides the logits; T is fit by minimising NLL on the **validation** set. Because T does not change the argmax, accuracy is unchanged (Section 4.2).
- **Effectiveness.** Temperature scaling outperforms the other calibration methods on the vision tasks and is comparable on NLP; vector scaling learns nearly constant entries, i.e. collapses to temperature scaling (Section 5).
- Binary Platt scaling, of which temperature scaling is a one-parameter variant, is in Section 4.1.

## Limits for this project

- Classification only (image and document datasets, Section 5). No segmentation, no dependent pixels, no distribution shift.
- For binary segmentation with a 0.5 threshold, dividing the logit by T leaves every pixel's predicted label unchanged, so Dice is unchanged (inference from Section 4.2). Entropy values, and possibly the ordering of image-level entropy scores, can change.

## Project use

Fit one T per method on clean validation pixels (experiment 01). Report NLL/ECE before and after. Do not claim temperature scaling improves Dice.
