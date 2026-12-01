# 01. MC dropout vs deep ensemble for selective review of lesion masks

**Phase:** 1. Plan (draft, awaiting saif's sign-off)
**Config:** `configs/01-mc-dropout-vs-ensemble.yaml` (Design phase) · **Results:** `results/01-mc-dropout-vs-ensemble/` · **Log:** [log.md](log.md)

## Overview

At matched whole-image coverage, does a pretrained U-Net with MC dropout keep less mask error than the same U-Net's own softmax confidence, and how close does it get to a deep ensemble, on clean and corrupted ISIC 2018 images? The full question and its controls are in [Research question.md](<../../Research question.md>).

Why it matters: strong mean overlap can hide poor individual masks. The ISIC 2018 winner scored mean Jaccard 0.838, yet 9.3% of its masks fell below Jaccard 0.65 [`codella2019isic`, p. 10, Table 1]. A useful uncertainty score should flag those masks for review before anyone sees the reference mask.

The contribution is a controlled comparison of established methods, not a new method [literature review §4.1](../../literature/literature-review.md).

```mermaid
flowchart LR
    A[ISIC 2018 Task 1<br/>2,594 images] --> B[Split once:<br/>train / val / test]
    B --> C1[Deterministic U-Net]
    B --> C2[MC dropout U-Net<br/>T passes]
    B --> C3[Deep ensemble<br/>M members]
    C1 & C2 & C3 --> D[Temperature fit<br/>on clean val]
    D --> E[Pixel uncertainty:<br/>entropy, variance]
    E --> F[Image score<br/>rule chosen on val]
    F --> G[Accept or defer<br/>each test image]
    G --> H[Risk–coverage curves<br/>clean + 4 corruptions × 5 severities]
```

## Details

Every row below is a **proposal** for the Plan phase. "Source finding" means a paper reports it; "inference" is my reasoning from sources; "project decision" is a choice the sources do not settle. Paper notes are linked once in the [source key](#source-key).

### Data

| Choice | Proposal | Why |
|---|---|---|
| Dataset | ISIC 2018 Task 1, the 2,594 training images with masks. | Source finding: this is the challenge set with released masks; validation and test masks were withheld at challenge time [`codella2019isic`, pp. 2–4]. |
| Split | Split the 2,594 once, with a fixed seed, before any training: 1,500 / 547 / 547 train / val / test. Commit it as `data/splits/isic2018_seed42.csv` and reuse it in every later experiment. | Source finding: Czolbe et al. used exactly this split size on ISIC 2018 [`czolbe2021useful`, p. 5], so our numbers sit next to the closest prior comparison. Project decision: a validation set is required to fit temperatures and choose the image score without touching the test set. Our scores will not be comparable with the official leaderboard [lit review §2.1]. |
| Grouping | Keep every corrupted copy of an image in that image's split. Group by lesion only if ISIC metadata gives lesion IDs (unchecked). | Source finding: neither Czolbe nor Kutlu reports patient or lesion grouping [`czolbe2021useful`, p. 5; `kutlu2026uncerkan`, p. 8]. Inference: duplicates of one lesion across splits would inflate test scores. |
| Shared data | Download once to `data/raw/` with a verify script (counts and checksums); corruptions regenerated from a seed, not stored. | Project decision: one dataset copy and one split for every experiment makes results comparable across experiments and avoids repeated downloads. See [data/README.md](../../data/README.md). |
| Resolution | Resize to 256 × 256. | Source finding: both ISIC comparators use 256 × 256 [`czolbe2021useful`, p. 5; `kutlu2026uncerkan`, p. 8]. Project decision: it fits Mac memory. |

### Model and training

| Choice | Proposal | Why |
|---|---|---|
| Backbone | U-Net decoder with an ImageNet-pretrained ResNet34 encoder, padded convolutions. Same for all methods. | Source finding: U-Net's skip connections suit precise biomedical masks from few images [`ronneberger2015unet`, pp. 2–7]. A pretrained, padded encoder is an adaptation, not the original U-Net, so it must be stated [lit review §2.2]. Kutlu et al. hold one encoder fixed across all baselines [`kutlu2026uncerkan`, pp. 8, 12], which is the control we copy. |
| Loss | Dice + BCE, equal weights, identical for every method. | Source finding: Kutlu et al. use equal BCE + Dice [`kutlu2026uncerkan`, pp. 6–8]. Mehrtash et al. show the loss changes calibration, and neither loss wins on every metric [`mehrtash2020calibration`, pp. 6–7, 12]. Inference: so hold the loss fixed and fix calibration afterwards with temperature scaling, rather than let the loss differ between methods. |
| Training augmentation | Flips, rotations, scale, mild colour jitter. **Exclude** noise, blur, contrast and brightness changes. | Inference: Kutlu et al. trained with noise and blur augmentation [`kutlu2026uncerkan`, p. 8], which blurs the line between "seen" and "shifted" data. Excluding our four test corruptions keeps them a true shift. See open question 5. |
| Optimiser | Adam, early stopping on validation Dice. Exact values in Design. | Source finding: Czolbe et al. use Adam with early stopping on validation [`czolbe2021useful`, pp. 6–7]. |

### Methods compared

| Method | Proposal | Why |
|---|---|---|
| Deterministic | One U-Net, no dropout. Its pixel entropy is the confidence baseline. | Source finding: a plain U-Net's entropy already associates with pixel error on ISIC 2018 [`czolbe2021useful`, pp. 7–8, Fig. 4], so it is the bar the others must beat. |
| MC dropout | Dropout in the decoder blocks and bottleneck, **trained with dropout on**. At test time only dropout layers stay stochastic; batch norm stays in eval mode. Average sigmoid probabilities over T passes. | Source finding: MC dropout averages stochastic passes to approximate the predictive mean [`gal2016dropout`, p. 4, Eq. 6]. Dropout must be present in training, not injected afterwards [lit review §4.2]. Freezing batch norm is a project rule [lit review §2.3]. |
| Dropout rate | Pick p from {0.1, 0.3, 0.5} on validation NLL, one seed each. | Source finding: prior choices disagree: 0.5 [`czolbe2021useful`, pp. 5, 7], 0.5 in the three innermost layers [`mehrtash2020calibration`, p. 6], 0.3 [`kutlu2026uncerkan`, p. 14]. Inference: no rate is established for this backbone, so choose on validation. |
| Passes T | Run 50 passes on validation, plot Dice and NLL against T, then fix T (expected about 20). | Source finding: 16 [`czolbe2021useful`, p. 7], 20 [`kutlu2026uncerkan`, p. 14], 50 [`mehrtash2020calibration`, p. 6]. Gal and Ghahramani give no guarantee that a small T suffices [`gal2016dropout`, p. 5, Fig. 3 is illustrative]. |
| Deep ensemble | M = 5 independently seeded U-Nets (no dropout), average probabilities. Also report M = 1…5 from the same members. | Source finding: ensembles average independently initialised members; five members is the paper's starting configuration, not a proven optimum [`lakshminarayanan2017ensembles`, pp. 4–5, 8]. Czolbe used 4 and Kutlu 3 [`czolbe2021useful`, p. 4; `kutlu2026uncerkan`, p. 14]. **Caveat (inference):** with a shared pretrained encoder, members differ only in decoder initialisation and data order, so they may be less diverse than the randomly initialised members in the original paper. |
| Shared training | Ensemble member 1 **is** the deterministic baseline, and members 1–5 give its seed spread for free. | Project decision: saves one training run and guarantees the baseline and ensemble use identical settings. |

### Calibration and uncertainty scores

| Choice | Proposal | Why |
|---|---|---|
| Temperature | One scalar T per method, fit by pixel NLL on clean validation data, applied to the logit of the final averaged probability. | Project decision recorded in the research question. Source for the method: Guo et al. 2017 (not yet in the bibliography, see open question 6). Motivation: Mehrtash et al. find calibration varies by method, task and metric [`mehrtash2020calibration`, pp. 6–7, 12]. |
| Pixel scores | Entropy of the mean probability (all methods). Variance across passes or members (stochastic methods only). Keep them separate. | Source finding: entropy and variance measure different things; p = 0.5 on every pass gives maximal entropy and zero variance [lit review §3.3; `czolbe2021useful`, p. 7]. |
| Image score | Candidates: mean entropy over the image, mean over the predicted foreground, mean over a predicted-boundary band, and the 95th-percentile pixel. Choose one per method on validation by area under the risk–coverage curve. | Source finding: foreground entropy correlates with Dice at −0.92 to −0.77 in MRI [`mehrtash2020calibration`, p. 8, Fig. 3]. Inference: whole-image means are dominated by background, and foreground means miss confidently missed lesions [lit review §3.4], so test several. |
| Empty prediction | If the predicted mask is empty, use the whole-image score. | Project decision: Mehrtash et al. leave this case undefined [lit review §2.6]; it must be fixed before testing. |

### Corruptions

| Choice | Proposal | Why |
|---|---|---|
| Types | Gaussian noise, Gaussian blur, contrast reduction, illumination change (brightness gradient). Applied to test images only; masks unchanged. | From the proposal and research question. Source finding: the only prior noise test used one mild level [`kutlu2026uncerkan`, pp. 16–17], which motivates several severities. |
| Severities | 5 levels per type, with fixed seeds and stated units. | Project decision following the ImageNet-C convention, Hendrycks & Dietterich 2019 (not yet in the bibliography, see open question 6). |

### Metrics and analysis

| Group | Proposal | Why |
|---|---|---|
| Mask accuracy | Dice, IoU, HD95 in pixels, and the share of masks with IoU < 0.65. | Source finding: the 0.65 failure rule is the ISIC 2018 challenge convention [`codella2019isic`, p. 10]. It is not a clinical safety threshold [lit review §2.1]. |
| Calibration | NLL, Brier, ECE (15 equal-width bins) and reliability diagrams, over the whole image and over a dilated predicted-foreground region. | Source finding: Mehrtash et al. evaluate a foreground region to stop background pixels dominating [`mehrtash2020calibration`, p. 7]. |
| Selective review | Risk–coverage curves with risk = mean (1 − Dice) of accepted images; area under the curve; risk at 80% and 90% coverage; random and oracle references. | Research question definitions. Source for the risk–coverage framing: Geifman & El-Yaniv 2017 (not yet in the bibliography). |
| Statistics | Paired bootstrap over test images, keeping all corrupted copies of an image together. Training-seed spread reported separately. | Research question controls [lit review §4.4]. |
| Cost | Training time, inference ms per image, peak memory, storage. Same hardware and batch size. | Source finding: reported latency differs sharply by method, e.g. 136.82 ms MC dropout vs 23.05 ms for a 3-model ensemble, under that paper's own protocol [`kutlu2026uncerkan`, p. 18, Table 12]. |

### Training budget (estimate)

| Runs | Count |
|---|---|
| Deterministic / ensemble members, seeds 1–5 | 5 |
| MC dropout rate sweep (p = 0.1, 0.3, 0.5) | 3 |
| MC dropout extra seeds at the chosen p | 2 |
| **Total** | **10** |

Hardware: saif's M5 Pro, 24 GB unified memory, PyTorch MPS backend. At 256 × 256 with 1,500 training images, my unverified guess is about 1 hour per run, so roughly 10 hours in total. 24 GB comfortably fits a ResNet34 U-Net at batch size 16; MC dropout inference can batch the T passes. The first baseline run will replace this guess with a measurement.

### Open questions for saif

1. ~~**Compute.**~~ **Answered 2026-12-01:** M5 Pro, 24 GB, MPS backend. Revisit only if the first baseline run takes over 2 hours.
2. **Split.** Czolbe's 1,500 / 547 / 547 (comparable to the closest paper) or a 70 / 15 / 15 split like Kutlu's 1,815 / 389 / 390? *Recommendation: Czolbe's sizes.*
3. **Dropout rate.** Sweep {0.1, 0.3, 0.5} (3 runs) or fix 0.5 as Czolbe and Mehrtash did (1 run)? *Recommendation: sweep, because no source sets a rate for a pretrained-encoder U-Net.*
4. **Ensemble size.** M = 5, or M = 3 to save two runs? *Recommendation: 5, and report M = 3 from the same members.*
5. **Training augmentation.** Exclude the four test corruptions from training augmentation? *Recommendation: exclude, so the corrupted test sets measure behaviour under shift. It will make all methods less robust, equally.*
6. **Sources outside the nine papers.** Temperature scaling (Guo et al. 2017), risk–coverage for selective prediction (Geifman & El-Yaniv 2017) and corruption severities (Hendrycks & Dietterich 2019) are not in the bibliography. *Recommendation: add all three, with evidence notes in `literature/notes/`, before the Design phase. Until then, those rows cite them as pending.*
7. **Anything to cut?** If time is short, the first thing to drop is the boundary-band image score, then HD95.

## Expectation

Written before any run. Each hypothesis says what would refute it.

| # | Hypothesis | Basis | Refuted if |
|---|---|---|---|
| H1 | On clean data at full coverage, ensemble ≥ MC dropout ≥ deterministic on Dice and NLL, with small Dice gaps (around 0.01). | Source findings: ensembles improved Dice and NLL in prostate MRI [`mehrtash2020calibration`, p. 7, Table II] and NLL on ImageNet [`lakshminarayanan2017ensembles`, p. 8]. Bayesian vs deterministic MultiResUNet differed by 0.008 Dice on dermoscopy [`singh2022skinet`, p. 14, Table 1]. | MC dropout or the deterministic model beats the ensemble beyond bootstrap intervals. |
| H2 | Temperature scaling lowers NLL and ECE for every method but changes risk–coverage little. | Inference: a single temperature is monotone per pixel, so it can change entropy values more than image order. Mehrtash shows calibration and mask-quality ranking are separate outcomes [lit review §3.2]. | Calibrated scores change area under the risk–coverage curve beyond bootstrap intervals. |
| H3 | On clean data, all three scores beat random retention, and MC dropout's gain over deterministic entropy is small or absent. | Source finding: deterministic entropy already tracks pixel error, and MC dropout stays uncertain on many correct skin pixels [`czolbe2021useful`, pp. 7–8, Fig. 4]. | MC dropout clearly beats deterministic entropy at 80% and 90% coverage. |
| H4 | Under corruption, risk rises for all methods and the ensemble's advantage grows with severity. | Inference from ensembles expressing more uncertainty on unfamiliar inputs [`lakshminarayanan2017ensembles`, pp. 8–9] and foreground entropy tracking acquisition shift [`mehrtash2020calibration`, p. 8]. No source tests dermoscopic corruption severities. | The gap is flat or shrinks with severity. |
| H5 | MC dropout costs about T times the deterministic inference time; the ensemble costs about M times the training and inference time. | Source finding for the direction only: [`kutlu2026uncerkan`, p. 18, Table 12]; exact ratios depend on hardware and batching. | Measured ratios differ by more than 2× from T and M. |

A result where the ensemble wins and MC dropout gains little is still a finding: it prices the reliability each method buys.

## Outcome

Not started. Filled after the Implement and run phase.

## Source key

| Key | Paper | Notes |
|---|---|---|
| `codella2019isic` | Codella et al. 2019, ISIC 2018 challenge | [notes](../../literature/notes/Codella-2019-ISIC-2018-Challenge.md) |
| `ronneberger2015unet` | Ronneberger et al. 2015, U-Net | [notes](../../literature/notes/Ronneberger-2015-U-Net.md) |
| `gal2016dropout` | Gal & Ghahramani 2016, MC dropout | [notes](../../literature/notes/Gal-2016-MC-Dropout.md) |
| `lakshminarayanan2017ensembles` | Lakshminarayanan et al. 2017, deep ensembles | [notes](../../literature/notes/Lakshminarayanan-2017-Deep-Ensembles.md) |
| `czolbe2021useful` | Czolbe et al. 2021, Is segmentation uncertainty useful? | [notes](../../literature/notes/Czolbe-2021-Segmentation-Uncertainty.md) |
| `mehrtash2020calibration` | Mehrtash et al. 2020, calibration in medical segmentation | [notes](../../literature/notes/Mehrtash-2020-Segmentation-Calibration.md) |
| `singh2022skinet` | Singh et al. 2022, SkiNet | [notes](../../literature/notes/Singh-2022-SkiNet.md) |
| `kutlu2026uncerkan` | Kutlu & Çolak 2026, UncerKAN-Mamba | [notes](../../literature/notes/Kutlu-2026-UncerKAN-Mamba.md) |
| lit review | Project literature review | [literature-review.md](../../literature/literature-review.md) |

Page numbers are 1-based local PDF pages, as in the notes.
