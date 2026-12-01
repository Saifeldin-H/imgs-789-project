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

The plan tables below were signed off on 2026-12-01. Where a plan value and the [design specification](#design-specification) differ, the design specification is current. "Source finding" means a paper reports it; "inference" is my reasoning from sources; "project decision" is a choice the sources do not settle. Paper notes are linked once in the [source key](#source-key).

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
| Training augmentation | Geometric only (Kutlu's set, see D1). **Exclude** noise, blur, contrast, brightness and colour changes. | Inference: Kutlu et al. trained with noise and blur augmentation [`kutlu2026uncerkan`, p. 8], which blurs the line between "seen" and "shifted" data. Excluding our four test corruptions keeps them a true shift. saif approved this (2026-12-01). **The report must state that these four corruptions were excluded from training augmentation.** |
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
| Calibration | NLL, Brier, ECE (15 equal-width bins) and reliability diagrams, over the whole image and over a dilated foreground box (see D8). | Source finding: Mehrtash et al. evaluate dilated foreground boxes to stop background pixels dominating [`mehrtash2020calibration`, pp. 6–7]. |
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

Draft for sign-off. Every value has a reason. **Source** means a paper used or reports this value (page or section given). **Reason** means no paper fixes the value, and the row explains why it is sensible. All values are mirrored in the [config](../../configs/01-mc-dropout-vs-ensemble.yaml). Any later change needs a log entry.

### D1. Data and split

| Setting | Value | Why |
|---|---|---|
| Images | ISIC 2018 Task 1 training set, 2,594 images with masks, stored once in `data/raw/` | Source: the only Task 1 set with released masks at challenge time [`codella2019isic`, pp. 2–4]. |
| Split sizes | 1,500 / 547 / 547 | Source: same sizes as Czolbe et al. on ISIC 2018 [`czolbe2021useful`, p. 5], the closest prior comparison of these methods. |
| Split seed | 42, applied to sorted image IDs | Source: Kutlu & Çolak split ISIC 2018 with seed 42 [`kutlu2026uncerkan`, p. 8]. Reason: the value itself is arbitrary; what matters is that it is fixed and recorded before training. |
| Resolution | 256 × 256; image bilinear, mask nearest-neighbour then binarised at 0.5 | Source: both ISIC comparators use 256 × 256 [`czolbe2021useful`, p. 5; `kutlu2026uncerkan`, p. 8]. Reason: nearest-neighbour keeps the mask binary. |
| Normalisation | ImageNet mean and std | Reason: the encoder was pretrained on ImageNet-normalised inputs, so the same statistics keep its features meaningful. Kutlu used ISIC-specific statistics instead [`kutlu2026uncerkan`, p. 8]; either is defensible, and this one needs no statistics computed from our data. |
| Geometric augmentation | Horizontal and vertical flips; random 90° rotation; affine (scale 0.8–1.2, rotation ±30°, shear ±10°); elastic deformation | Source: exactly Kutlu's geometric set on ISIC 2018 [`kutlu2026uncerkan`, p. 8]. Elastic deformation is the key augmentation for small biomedical datasets in U-Net [`ronneberger2015unet`, p. 3]. |
| Appearance augmentation | **None** (no noise, blur, colour jitter, contrast or brightness changes; no coarse dropout) | Kutlu trained with blur, noise and colour jitter [`kutlu2026uncerkan`, p. 8]. Reason: those overlap our four test corruptions, so excluding them keeps the corrupted test sets a true shift. Approved by saif on 2026-12-01; **the report must state it.** |

### D2. Model and training (identical for every model)

| Setting | Value | Why |
|---|---|---|
| Network | U-Net, ImageNet ResNet34 encoder (`segmentation_models_pytorch`), one output logit | Source: U-Net architecture [`ronneberger2015unet`, p. 2]. A shared pretrained encoder across all compared methods follows Kutlu's control [`kutlu2026uncerkan`, pp. 8, 12]. |
| Decoder channels | 256-128-64-32-16 | Source: halving the channels at each up-sampling step follows U-Net's expanding path [`ronneberger2015unet`, p. 2, Fig. 1]. Reason: this is also the library default, so others can reproduce it. |
| Loss | 0.5 · soft Dice + 0.5 · BCE | Source: equal BCE and Dice weights on ISIC 2018 [`kutlu2026uncerkan`, pp. 6–8]. |
| Optimiser, learning rate | Adam, 1e-4 for every model | Source: Czolbe used Adam at 1e-4 [`czolbe2021useful`, p. 6]. **Caution:** Czolbe found 1e-5 better for skin-lesion MC dropout (same page). Reason for 1e-4 anyway: one learning rate for every method keeps optimisation identical. If MC dropout's validation Dice trails the deterministic model by more than 0.01, one extra run at 1e-5 is allowed and logged. |
| Weight decay | 1e-4 | Source: Kutlu used 1e-4 [`kutlu2026uncerkan`, p. 8]. Gal & Ghahramani show the L2 weight-decay term is part of the objective that makes dropout approximate Bayesian inference [`gal2016dropout`, p. 3], so it should not be zero. |
| Batch size | 16 | Source: Czolbe used 16 for ISIC 2018 in their active-learning experiments [`czolbe2021useful`, p. 9]; Kutlu used 8 [`kutlu2026uncerkan`, p. 8]. Reason: 16 fits comfortably in 24 GB at 256 × 256. |
| Precision | fp32 | Kutlu used mixed precision on CUDA [`kutlu2026uncerkan`, p. 8]. Reason: mixed precision on Apple MPS is less mature, and calibration metrics are sensitive to small numerical differences, so fp32 avoids a confound. |
| LR schedule | Halve the LR after 5 epochs without validation-Dice gain | Source: Mehrtash reduced the LR by a factor of 0.5–0.8 on validation plateaus [`mehrtash2020calibration`, p. 5]. Reason: patience 5 allows two reductions before early stopping triggers. |
| Early stopping | Stop after 15 epochs without gain; cap 100 epochs; keep the best validation-Dice checkpoint | Source: Czolbe stopped after 10 [`czolbe2021useful`, p. 6], Kutlu after 50 [`kutlu2026uncerkan`, p. 8]. Mehrtash kept the best validation-Dice checkpoint [`mehrtash2020calibration`, p. 5]. Reason: 15 is ten plus room for the LR reductions. If a run reaches the 100-epoch cap, it is logged and extended. |
| Validation during training | One deterministic pass for every model, including MC dropout | Reason: the same stopping rule for every method, and 20 passes per epoch would make MC dropout training about 20 times slower to validate. |

### D3. MC dropout

| Setting | Value | Why |
|---|---|---|
| Dropout type | Element-wise Bernoulli | Source: the Bayesian interpretation uses per-unit Bernoulli masks [`gal2016dropout`, pp. 3–4]. |
| Placement | Bottleneck (encoder output) and after each of the 5 decoder blocks | Source: Mehrtash put dropout in the innermost encoder and decoder layers [`mehrtash2020calibration`, p. 6]; Kutlu put it in decoder stages [`kutlu2026uncerkan`, p. 18]. Reason: the encoder stays pretrained and untouched, so the stochastic part is the part we train. |
| Inference mode | `eval()`, then only the dropout modules switched back to train mode; batch norm uses running statistics | Source: project rule [lit review §2.3]. Reason: batch statistics would make predictions depend on the other images in the batch. |
| Rate grid | p ∈ {0.1, 0.3, 0.5} | Source: these span every published choice here: 0.5 [`czolbe2021useful`, p. 7; `mehrtash2020calibration`, p. 6] and 0.3 [`kutlu2026uncerkan`, p. 14]; 0.1 is Gal's lower range [`gal2016dropout`, p. 5]. |
| Rate selection | Lowest validation NLL of the T = 20 mean prediction, seed 1, before temperature scaling | Source: Czolbe also searched the dropout rate and selected it on validation data [`czolbe2021useful`, p. 7]. NLL is a proper scoring rule for predictive probabilities [`lakshminarayanan2017ensembles`, pp. 1, 3]. T = 20 matches Kutlu [`kutlu2026uncerkan`, p. 14]. |
| Seeds | 1 (from the sweep), plus 2 and 3 | Reason: three seeds give a seed spread at a cost of two extra runs (research question: "Repeat independent training seeds"). |
| Passes T | Smallest T in {1, 2, 5, 10, 20, 30, 50} whose validation NLL is within 1% of the T = 50 value | Source: published T values are 16, 20 and 50 [`czolbe2021useful`, p. 7; `kutlu2026uncerkan`, p. 14; `mehrtash2020calibration`, p. 6], and Gal gives no rule for choosing T [`gal2016dropout`, p. 5]. Reason: 50 is the largest published value, so it is the reference. A 1% NLL gap is smaller than the differences between methods that Mehrtash reports [`mehrtash2020calibration`, p. 7], so a smaller T loses nothing that matters. |

### D4. Deep ensemble and baseline

| Setting | Value | Why |
|---|---|---|
| Members | M = 5, seeds 1–5, no dropout, averaged sigmoid probabilities | Source: independent random initialisation plus probability averaging; five members is the paper's ImageNet setting [`lakshminarayanan2017ensembles`, pp. 3–4, 8]. Approved by saif. |
| Smaller ensemble | M = 3 from members 1–3 | Source: Kutlu used 3 [`kutlu2026uncerkan`, p. 14]. Reason: it shows the cost–benefit trade-off at no extra training. |
| Deterministic baseline | Member 1 alone; members 1–5 one at a time give its seed spread | Reason: identical settings to the ensemble by construction, and one fewer training run. |

### D5. Calibration

| Setting | Value | Why |
|---|---|---|
| Method | One temperature τ per method and seed, fit by minimising pixel NLL on the 547 clean validation images | Source: temperature scaling fit on validation NLL [`guo2017calibration`, §4.2]; the research question fixes clean validation data. |
| Optimiser | L-BFGS on log τ | Reason: one parameter, smooth objective. Optimising log τ keeps τ > 0. |
| Applied to | logit(p̄) / τ, where p̄ is the final averaged probability | Source: research question ("average probabilities before scaling"). |
| Effect on masks | None: masks use p̄ > 0.5, and τ does not move that threshold | Source: temperature scaling does not change the predicted class [`guo2017calibration`, §4.2]. |

### D6. Uncertainty scores

| Setting | Value | Why |
|---|---|---|
| Pixel entropy | H(p̄) in nats, for every method | Source: [`czolbe2021useful`, p. 7]. Mehrtash uses natural logarithms [`mehrtash2020calibration`, p. 5]. |
| Pixel variance | Variance across passes or members, stochastic methods only, from unscaled probabilities | Source: entropy and variance are different quantities [lit review §3.3]. |
| Image score (a) | Mean H over the image | Reason: the simplest aggregate, and the baseline for the others [lit review §3.4]. |
| Image score (b) | Mean H over the predicted foreground (falls back to (a) if the prediction is empty) | Source: foreground entropy correlated with Dice at −0.92 to −0.77 [`mehrtash2020calibration`, p. 8, Fig. 3]. |
| Image score (c) | Mean H in a ±5 px band around the predicted boundary (falls back to (a) if empty) | Reason: errors concentrate at the lesion border. Kutlu's median boundary error on ISIC 2018 at 256 px is HD95 ≈ 12 px [`kutlu2026uncerkan`, p. 10], so a ±5 px band (10 px wide) covers the typical ambiguous rim without spreading into the background. First to drop if time is short (saif). |
| Image score (d) | 95th percentile of H | Source: the literature review proposes a high-entropy pixel quantile as a candidate [lit review §3.4]. Reason: a mean dilutes a small, very uncertain region. |
| Selection | Lowest risk–coverage area on clean validation; frozen before the test set is used | Source: the research question requires aggregation rules to be chosen on validation data. |

### D7. Corruptions (test set only; masks unchanged)

All corruptions are applied to 256 × 256 RGB in [0, 1] and clipped to [0, 1]. The seed is hash(image ID, type, severity), so every machine produces identical pixels.

| Type | Severity 1–5 | Why |
|---|---|---|
| Gaussian noise | σ = 0.08, 0.12, 0.18, 0.26, 0.38 | Source: ImageNet-C reference code [`hendrycks2019corruptions`]. Five levels because corruptions occur at varying intensities [same, §4]. |
| Gaussian blur | σ = 1, 2, 3, 4, 6 px | Source: ImageNet-C reference code. Reason: those values were set for 224 px images; at 256 px they are 12% weaker in relative terms, which is too small to change the ordering of severities, so they are used unscaled. |
| Contrast reduction | c = 0.4, 0.3, 0.2, 0.1, 0.05; x ← (x − mean)·c + mean | Source: ImageNet-C reference code. |
| Illumination gradient | x ← x · (1 − a·g), with g a linear ramp from 0 to 1 in a seeded direction; a = 0.1, 0.2, 0.3, 0.4, 0.5 | Reason: ImageNet-C brightness is a uniform shift [`hendrycks2019corruptions`, §4], while dermoscopic lighting falls off unevenly across the field. The values a reuse ImageNet-C's brightness magnitudes (0.1–0.5, reference code), so severity is comparable. |

### D8. Metrics

| Setting | Value | Why |
|---|---|---|
| Overlap | Dice and IoU per image; empty prediction with empty reference = 1 | Source: proposal metrics; Codella reports Jaccard [`codella2019isic`, p. 10]. Reason: the empty-empty case is a perfect match by definition. |
| Boundary | HD95 in pixels at 256 × 256; 362 px (the image diagonal) if either mask is empty | Source: Kutlu reports HD95 in pixels at 256 × 256 [`kutlu2026uncerkan`, p. 10]. Reason: the diagonal is the largest possible distance, so an empty mask gets the worst score rather than being dropped. |
| Failure rate | Share of images with IoU < 0.65 | Source: the ISIC 2018 failure threshold [`codella2019isic`, p. 10]. |
| Calibration | Pixel NLL, Brier score, ECE with M = 15 equal-width bins, reliability diagrams | Source: ECE definition and M = 15 [`guo2017calibration`, §2, §5 Table 1]. NLL and Brier as proper scoring rules [`lakshminarayanan2017ensembles`, p. 1]. |
| Calibration regions | Whole image, and the bounding box of (reference ∪ prediction) dilated by 10 px; the box is for evaluation only | Source: Mehrtash dilated foreground boxes by 8 mm to stop background pixels dominating [`mehrtash2020calibration`, p. 6]. Reason: ISIC images have no physical pixel size, so 10 px (4% of the image width) stands in for a small fixed margin. |
| Selective review | Loss 1 − Dice; accept in order of increasing score, ties broken by image ID; **primary outcome: area under the risk–coverage curve (mean of R_k, k = 1…N)** | Source: coverage, selective risk and the risk–coverage curve [`geifman2017selective`, §2, Eq. 1]; loss definition from the research question. |
| Coverage points | Risk at 80% and 90% coverage | Reason: the ISIC 2018 leaders had failure rates of 7.9–9.3% [`codella2019isic`, p. 10], so deferring 10–20% of images is the range where a good score could catch most failures. |
| References | Random order (expected value) and oracle order (sorted by true loss) | Source: research question. |
| Threshold transfer | Score threshold giving 80% coverage on clean validation, applied unchanged to each corrupted test set | Source: research question (fixed thresholds can change coverage under shift). |
| Cost | Training wall time; inference median ms per image at batch 1 and batch 16 after 10 warm-up batches with `torch.mps.synchronize()`; peak memory; checkpoint size | Source: Kutlu timed with warm-up, device synchronisation and batch size 1 for single-image clinical use [`kutlu2026uncerkan`, p. 18]. Reason: batch 16 adds a throughput figure. |

### D9. Statistics

| Setting | Value | Why |
|---|---|---|
| Bootstrap | 10,000 paired resamples of the 547 test image IDs, all 21 conditions of an image kept together; 95% percentile intervals | Source: Kutlu used 10,000 paired bootstrap resamples [`kutlu2026uncerkan`, pp. 10, 12]; Mehrtash used only 100 [`mehrtash2020calibration`, p. 6]. Reason: 10,000 is cheap here because the per-image metrics are computed once. Grouping by image is required by the research question. |
| Seed spread | Deterministic: mean ± SD over 5 single models. MC dropout: over 3 seeds. Ensemble: a single ensemble, a stated limitation. | Source: the research question asks for seed variability separately from image sampling [lit review §4.4]. |
| Test discipline | Test set used once, after D3–D6 are frozen; every result reported, including nulls | Source: research question and lit review §4.2 ("keep an untouched test set"). |

### D10. Run order

1. `scripts/get_isic2018.py`: download and verify the data, then write the split.
2. Train ensemble member seed 1 (the baseline) and measure the real time per run.
3. Run the dropout sweep (3 runs), then choose p and T on validation.
4. Train ensemble seeds 2–5 and MC dropout seeds 2–3.
5. Fit temperatures and choose image scores on validation, then freeze them (log entry).
6. Run the test evaluation across all 21 conditions and build figures in `analysis/`.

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
