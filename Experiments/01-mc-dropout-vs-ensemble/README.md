# 01. MC dropout vs deep ensemble for selective review of lesion masks

**Phase:** 2. Design (draft, awaiting saif's sign-off). Plan signed off 2026-12-01.
**Config:** [`configs/01-mc-dropout-vs-ensemble.yaml`](../../configs/01-mc-dropout-vs-ensemble.yaml) · **Results:** `results/01-mc-dropout-vs-ensemble/` · **Log:** [log.md](log.md)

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

The plan tables below were signed off on 2026-12-01; the exact values are in the [design specification](#design-specification). "Source finding" means a paper reports it; "inference" is my reasoning from sources; "project decision" is a choice the sources do not settle. Paper notes are linked once in the [source key](#source-key).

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
| Training augmentation | Flips, rotations, scale, mild colour jitter. **Exclude** noise, blur, contrast and brightness changes. | Inference: Kutlu et al. trained with noise and blur augmentation [`kutlu2026uncerkan`, p. 8], which blurs the line between "seen" and "shifted" data. Excluding our four test corruptions keeps them a true shift. saif approved this (2026-12-01). **The report must state that these four corruptions were excluded from training augmentation.** |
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
| Temperature | One scalar T per method, fit by pixel NLL on clean validation data, applied to the logit of the final averaged probability. | Project decision recorded in the research question. Source finding: temperature scaling fits one scalar on validation NLL and leaves the argmax, so the thresholded mask, unchanged [`guo2017calibration`, §4.2]. Motivation: Mehrtash et al. find calibration varies by method, task and metric [`mehrtash2020calibration`, pp. 6–7, 12]. |
| Pixel scores | Entropy of the mean probability (all methods). Variance across passes or members (stochastic methods only). Keep them separate. | Source finding: entropy and variance measure different things; p = 0.5 on every pass gives maximal entropy and zero variance [lit review §3.3; `czolbe2021useful`, p. 7]. |
| Image score | Candidates: mean entropy over the image, mean over the predicted foreground, mean over a predicted-boundary band, and the 95th-percentile pixel. Choose one per method on validation by area under the risk–coverage curve. | Source finding: foreground entropy correlates with Dice at −0.92 to −0.77 in MRI [`mehrtash2020calibration`, p. 8, Fig. 3]. Inference: whole-image means are dominated by background, and foreground means miss confidently missed lesions [lit review §3.4], so test several. |
| Empty prediction | If the predicted mask is empty, use the whole-image score. | Project decision: Mehrtash et al. leave this case undefined [lit review §2.6]; it must be fixed before testing. |

### Corruptions

| Choice | Proposal | Why |
|---|---|---|
| Types | Gaussian noise, Gaussian blur, contrast reduction, illumination change (brightness gradient). Applied to test images only; masks unchanged. | From the proposal and research question. Source finding: the only prior noise test used one mild level [`kutlu2026uncerkan`, pp. 16–17], which motivates several severities. |
| Severities | 5 levels per type, with fixed seeds and stated units. | Source finding: ImageNet-C uses five severities per corruption because corruptions occur at varying intensities [`hendrycks2019corruptions`, §4]. |

### Metrics and analysis

| Group | Proposal | Why |
|---|---|---|
| Mask accuracy | Dice, IoU, HD95 in pixels, and the share of masks with IoU < 0.65. | Source finding: the 0.65 failure rule is the ISIC 2018 challenge convention [`codella2019isic`, p. 10]. It is not a clinical safety threshold [lit review §2.1]. |
| Calibration | NLL, Brier, ECE (15 equal-width bins) and reliability diagrams, over the whole image and over a dilated predicted-foreground region. | Source finding: Mehrtash et al. evaluate a foreground region to stop background pixels dominating [`mehrtash2020calibration`, p. 7]. |
| Selective review | Risk–coverage curves with risk = mean (1 − Dice) of accepted images; area under the curve; risk at 80% and 90% coverage; random and oracle references. | Research question definitions. Source finding: coverage and selective risk definitions, and the risk–coverage curve as the full performance profile [`geifman2017selective`, §2, Eq. 1]. |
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

### Plan decisions (signed off by saif, 2026-12-01)

1. Compute: M5 Pro, 24 GB, PyTorch MPS.
2. Split: 1,500 / 547 / 547.
3. Dropout rate: tune over {0.1, 0.3, 0.5}.
4. Ensemble: M = 5 (M = 3 also reported).
5. Training augmentation excludes the four test corruptions, and the report says so.
6. Guo 2017, Geifman 2017 and Hendrycks 2019 added to the bibliography with [evidence notes](../../literature/notes/).
7. If time is short, drop the boundary-band score first, then HD95.

**Purpose (saif, 2026-12-01):** this experiment tests the hypotheses and produces results. The final method is chosen afterwards, and only then written up in the paper and presentation.

## Design specification

Draft for sign-off. Every value here is mirrored in the [config](../../configs/01-mc-dropout-vs-ensemble.yaml). Values marked † are project decisions with no direct source; changing them later needs a log entry.

### D1. Data and split

- **Images:** ISIC 2018 Task 1 training set, 2,594 images with masks [`codella2019isic`, pp. 2–4], stored once in `data/raw/`.
- **Split:** sort image IDs, shuffle with seed 42, take 1,500 / 547 / 547 [`czolbe2021useful`, p. 5]. Saved to `data/splits/isic2018_seed42.csv` before any training.
- **Preprocessing:** image resized to 256 × 256 with bilinear interpolation; mask with nearest-neighbour, then binarised at 0.5 [`czolbe2021useful`, p. 5]. Inputs normalised with ImageNet mean and std, because the encoder was pretrained on ImageNet.†
- **Training augmentation:** horizontal and vertical flips (p = 0.5 each), rotation ±20°, scale 0.9–1.1, hue ±0.02 and saturation ±0.1.† No noise, blur, contrast or brightness.

### D2. Model and training (identical for every model)

- **Network:** U-Net with an ImageNet ResNet34 encoder (`segmentation_models_pytorch`), decoder channels 256-128-64-32-16, one output logit per pixel [`ronneberger2015unet`; `kutlu2026uncerkan`, pp. 8, 12].
- **Loss:** 0.5 · soft Dice + 0.5 · BCE [`kutlu2026uncerkan`, pp. 6–8].
- **Optimiser:** Adam, learning rate 1e-4 [`czolbe2021useful`, pp. 6–7], weight decay 1e-5†, batch size 16†, fp32 on MPS†.
- **Schedule:** up to 100 epochs; learning rate halved after 5 epochs without validation-Dice gain†; early stopping after 15†. Czolbe stopped after 10 [`czolbe2021useful`, pp. 6–7]. The checkpoint with the best validation Dice is kept.
- **Validation during training:** one deterministic pass for every model, including MC dropout, so early stopping is the same for all methods.†

### D3. MC dropout

- **Placement:** element-wise (Bernoulli) dropout on the encoder output (bottleneck) and after each of the five decoder blocks. Element-wise rather than channel-wise follows Gal's per-unit Bernoulli masks [`gal2016dropout`, pp. 3–4]. Concentrating it in the deepest layers echoes Mehrtash's innermost placement [`mehrtash2020calibration`, p. 6].†
- **Inference:** `model.eval()`, then only the dropout modules are switched to train mode; batch norm uses running statistics [lit review §2.3].
- **Rate:** train p ∈ {0.1, 0.3, 0.5} with seed 1. Pick the p with the lowest validation NLL of the T = 20 mean prediction (before temperature scaling). Then train seeds 2 and 3 at that p.
- **Passes:** on validation, with the chosen p, compute NLL and Dice for T ∈ {1, 2, 5, 10, 20, 30, 50}. Fix T as the smallest value whose NLL is within 1% of the T = 50 value.† T is frozen before the test set is touched.

### D4. Deep ensemble and baseline

- **Members:** five models trained with seeds 1–5, no dropout. Seeds change decoder initialisation, data order and augmentation [`lakshminarayanan2017ensembles`, pp. 4–5].
- **Ensemble prediction:** mean of the members' sigmoid probabilities. M = 3 uses members 1–3.
- **Deterministic baseline:** member 1 alone. Members 1–5 used one at a time give the deterministic seed spread.

### D5. Calibration

- For each method and seed, fit one temperature τ > 0 (optimising log τ with L-BFGS) by minimising pixel NLL on the 547 clean validation images [`guo2017calibration`, §4.2].
- **Applied to:** logit(p̄) / τ, where p̄ is the final averaged probability (a single pass for the deterministic model).
- The masks use p̄ > 0.5, so τ leaves every mask, and therefore Dice, unchanged [`guo2017calibration`, §4.2].
- Variance is computed from the raw, unscaled pass or member probabilities [Research question].

### D6. Uncertainty scores

- **Pixel:**
  - Entropy H(p̄) in nats, computed for every method.
  - Variance across passes or members, for MC dropout and the ensemble only [lit review §3.3].
- **Image (candidates):**
  - (a) mean H over all pixels;
  - (b) mean H over the predicted foreground [`mehrtash2020calibration`, p. 8];
  - (c) mean H over a predicted-boundary band of ±5 px;†
  - (d) 95th percentile of H.†
  - The variance versions of (a)–(d) are also computed for the stochastic methods.
- **Empty prediction:** (b) and (c) fall back to (a).
- **Selection:** for each method, choose the candidate with the lowest risk–coverage area on clean validation, computed from uncalibrated and calibrated scores separately. Frozen before testing.

### D7. Corruptions (test set only; masks unchanged)

All are applied to 256 × 256 RGB in [0, 1] and clipped to [0, 1]. Seed = hash(image ID, type, severity), so every machine produces identical pixels.

| Type | Severity 1–5 | Source |
|---|---|---|
| Gaussian noise | σ = 0.08, 0.12, 0.18, 0.26, 0.38 | ImageNet-C reference code [`hendrycks2019corruptions`] |
| Gaussian blur | σ = 1, 2, 3, 4, 6 px | ImageNet-C reference code (defined at 224 px, used unscaled†) |
| Contrast reduction | c = 0.4, 0.3, 0.2, 0.1, 0.05; x ← (x − mean)·c + mean | ImageNet-C reference code |
| Illumination gradient | x ← x · (1 − a·g), with g a linear ramp 0→1 in a seeded direction; a = 0.1, 0.2, 0.3, 0.4, 0.5 | † ImageNet-C brightness is a uniform shift [`hendrycks2019corruptions`, §4]; dermoscopic lighting is uneven, so a spatial ramp is used instead |

Five severities × four types + clean = 21 test conditions × 547 images.

### D8. Metrics

- **Mask:**
  - Dice and IoU per image (a mask with empty prediction and empty reference scores 1).
  - HD95 in pixels at 256 × 256 (set to the image diagonal, 362 px, if either mask is empty†).
  - Failure rate: share of images with IoU < 0.65 [`codella2019isic`, p. 10].
- **Calibration:**
  - Pixel NLL, Brier score, and ECE on the foreground probability, weighted by pixel count, with M equal-width bins as defined in [`guo2017calibration`, §2]. The choice M = 15 is a project decision.†
  - Reliability diagrams.
  - Two regions: the whole image, and the bounding box of (reference ∪ prediction) dilated by 10 px [`mehrtash2020calibration`, p. 7]. The second is reference-based, so it is used for evaluation only.
- **Selective review:**
  - Loss Lᵢ = 1 − Diceᵢ. Accept images in order of increasing score (ties broken by image ID).
  - Risk–coverage curve [`geifman2017selective`, §2].
  - **Primary outcome: the area under the risk–coverage curve, as the mean of R_k over k = 1…N.**
  - Secondary outcomes: risk at 80% and 90% coverage, and retained failure rate.
  - References: random order (expected value) and oracle order (sorted by true loss).
- **Fixed-threshold transfer:** the score threshold that gives 80% coverage on clean validation is applied unchanged to each corrupted test set. Report the coverage and risk actually achieved [Research question].
- **Cost:**
  - Training wall time per model.
  - Inference time: median ms per image at batch 16, after 10 warm-up batches, with `torch.mps.synchronize()`, model forward plus averaging only.
  - Peak MPS memory, and checkpoint size on disk.

### D9. Statistics

- **Paired bootstrap:** 2,000 resamples of the 547 test image IDs, with all 21 conditions of an image kept together. Report 95% percentile intervals for method differences.
- **Seed spread:**
  - deterministic: mean ± SD over 5 single models;
  - MC dropout: mean ± SD over 3 seeds;
  - ensemble: one ensemble only, a stated limitation.
- **Hypothesis checks:** H1–H5 are judged on the test set only after D3 to D6 are frozen. Every result is reported, including null ones.

### D10. Run order

1. `scripts/get_isic2018.py`: download and verify the data; write the split.
2. Train ensemble member seed 1 (the baseline), then measure the real per-run time.
3. Train the dropout sweep (3 runs) and choose p and T on validation.
4. Train ensemble seeds 2–5 and MC dropout seeds 2–3.
5. Fit temperatures and choose image scores on validation, then freeze them (log entry).
6. Run the test evaluation on all 21 conditions; build figures in `analysis/`.

## Expectation

Written before any run. Each hypothesis says what would refute it.

| # | Hypothesis | Basis | Refuted if |
|---|---|---|---|
| H1 | On clean data at full coverage, ensemble ≥ MC dropout ≥ deterministic on Dice and NLL, with small Dice gaps (around 0.01). | Source findings: ensembles improved Dice and NLL in prostate MRI [`mehrtash2020calibration`, p. 7, Table II] and NLL on ImageNet [`lakshminarayanan2017ensembles`, p. 8]. Bayesian vs deterministic MultiResUNet differed by 0.008 Dice on dermoscopy [`singh2022skinet`, p. 14, Table 1]. | MC dropout or the deterministic model beats the ensemble beyond bootstrap intervals. |
| H2 | Temperature scaling lowers NLL and ECE for every method but changes risk–coverage little. | Inference: a single temperature is monotone per pixel, so it can change entropy values more than image order. Mehrtash shows calibration and mask-quality ranking are separate outcomes [lit review §3.2]. | Calibrated scores change area under the risk–coverage curve beyond bootstrap intervals. |
| H3 | On clean data, all three scores beat random retention, and MC dropout's gain over deterministic entropy is small or absent. | Source finding: deterministic entropy already tracks pixel error, and MC dropout stays uncertain on many correct skin pixels [`czolbe2021useful`, pp. 7–8, Fig. 4]. In classification, plain softmax confidence matched MC dropout for selection on CIFAR and beat it on ImageNet [`geifman2017selective`, §1, §5]. | MC dropout clearly beats deterministic entropy at 80% and 90% coverage. |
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
| `guo2017calibration` | Guo et al. 2017, temperature scaling | [notes](../../literature/notes/Guo-2017-Temperature-Scaling.md) |
| `geifman2017selective` | Geifman & El-Yaniv 2017, selective classification | [notes](../../literature/notes/Geifman-2017-Selective-Classification.md) |
| `hendrycks2019corruptions` | Hendrycks & Dietterich 2019, ImageNet-C | [notes](../../literature/notes/Hendrycks-2019-ImageNet-C.md) |
| lit review | Project literature review | [literature-review.md](../../literature/literature-review.md) |

Page numbers are 1-based local PDF pages, as in the notes. The three 2017–2019 additions were read as arXiv HTML and are cited by section (§).
