# Research question

## Aim

The expected outcome of this work is to improve identification of unreliable segmentation predictions and stronger correspondence between estimated uncertainty and actual segmentation errors. The project will quantify the computation cost of uncertainty estimation and identify if selective review can reduce the frequency of accepted inaccurate segmentations. The final outcome will be a reproducible experiment and evaluation of the practical advantages and limitations of Bayesian uncertainty estimation in medical image segmentation.

Source: [proposal abstract](proposal/abstract.md), last paragraph.

## Question

At matched whole-image coverage, how does retained mean Dice loss compare among deterministic U-Net confidence, MC dropout, and deep ensembles?

Evaluate clean ISIC 2018 images and controlled noise, blur, contrast reduction, and illumination changes across specified severities.

## Definitions and interpretation

- Coverage: the fraction of images accepted without review.
- Retained risk: mean per-image loss among accepted images, with loss defined as one minus Dice.
- Review: deferral of a complete image and its predicted mask. Review does not correct the mask in this experiment.
- Primary outcome: combined segmentation-and-review performance at matched coverage. Lower risk alone does not establish superior uncertainty ranking.
- Selection reference: random retention of each method’s own fixed predictions, together with its full-coverage risk. An evaluation-only oracle can show remaining selection headroom.

## Supporting questions

- Does calibration improve probability reliability, image ranking, or both?
- What inference time, training time, and storage accompany any retained-risk improvement?

## Proposed evaluation controls

Use a common pretrained U-Net backbone, supervision, and training loss where technically applicable. Train the MC dropout model with its intended dropout configuration. Repeat independent training seeds.

Split original images before generating corruption variants. Keep every variant in the original image’s partition. Group related images where identifiers permit.

Fit one positive scalar temperature per method by minimizing pixelwise negative log-likelihood on clean validation data. Apply scaling to final binary probabilities through their logits. For MC dropout and ensembles, average probabilities before scaling. Compare outputs before and after calibration. This procedure is proposed; no calibration results exist yet.

Use deterministic predictive entropy as the confidence baseline. Compare entropy of averaged probabilities and between-prediction variance for stochastic methods as distinct scores. Temperature scaling changes the final probabilities; it does not redefine raw between-prediction variance.

Select image aggregation rules using validation data. Specify empty-mask handling and mask thresholds before test evaluation. Operational scores must not use reference masks.

Report clean and corruption-specific risk–coverage curves, including within-model random-retention references. Report paired uncertainty intervals across original images, retaining all corruption variants together during resampling. Assess training-seed variability separately.

Distinguish retrospective matched-coverage evaluation from thresholds fixed on validation data. Fixed thresholds can produce different coverage under degradation.

Measure probability calibration separately from overlap and image ranking. Define the boundary metric, calibration bins and evaluation regions before experiments. Record hardware, batch size, timing scope, stochastic passes, and ensemble size.

## Scope

The contribution is a controlled evaluation of established methods. The reviewed sources justify the comparison but do not establish a positive result or literature-wide novelty. Synthetic corruption does not establish clinical benefit. Single reference masks do not fully characterize observer disagreement.
