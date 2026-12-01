# Shared design for experiments 01–06

**Status:** signed off by saif on 2026-12-02 (the plan behind it on 2026-12-01). **Config:** [`configs/_base.yaml`](../../configs/_base.yaml) · **Log:** [log.md](log.md)

Every experiment in `Experiments/` uses these settings unless its own README says otherwise. Keeping them in one place means that the results of different experiments can be compared directly.

## Why these experiments

The ISIC 2018 winner had a mean Jaccard of 0.838, yet 9.3% of its masks scored below 0.65 [`codella2019isic`, p. 10, Table 1]. Average scores can hide bad masks. The project asks whether an uncertainty score can flag those masks for review before anyone sees the reference mask, and what that costs ([Research question.md](<../../Research question.md>)). The contribution is a controlled comparison of established methods, not a new method [lit review §4.1].

Each experiment tests **one hypothesis**. saif's purpose (2026-12-01): test the hypotheses and produce results first, then choose the final form and write it up in the paper and presentation.

## Experiment map

| # | Hypothesis tested | Trains | Needs |
|---|---|---|---|
| [01](../01-baseline-confidence/) | A plain U-Net's own entropy ranks bad masks better than chance | 1 U-Net | — |
| [02](../02-mc-dropout-vs-baseline/) | MC dropout adds little or nothing over that baseline for selective review | 5 MC dropout U-Nets | 01 |
| [03](../03-ensemble-vs-mc-dropout/) | A 5-member ensemble beats MC dropout on Dice, NLL and selective review | 4 U-Nets | 01, 02 |
| [04](../04-temperature-scaling/) | Temperature scaling improves calibration but not ranking | none | 01–03 |
| [05](../05-inference-cost/) | MC dropout costs about T times the baseline, and the ensemble about M times | none | 01–03 |
| [06](../06-corruption-robustness/) | Under corruption, the ensemble's advantage grows with severity | none | 01–03 |

```mermaid
flowchart LR
    S[Shared data, split,<br/>training, metrics] --> E1[01 Baseline<br/>confidence]
    E1 --> E2[02 MC dropout<br/>vs baseline]
    E2 --> E3[03 Ensemble<br/>vs MC dropout]
    E3 --> E4[04 Temperature<br/>scaling]
    E3 --> E5[05 Inference<br/>cost]
    E3 --> E6[06 Corruption<br/>robustness]
```

Training total: 10 runs (1 + 5 + 4). Only 01–03 train anything; 04–06 reuse those models. On saif's M5 Pro (24 GB, MPS) I estimate about 1 hour per run, but that's unverified, and experiment 01 measures the real figure.

## Plan decisions (signed off by saif, 2026-12-01)

1. Compute: M5 Pro, 24 GB, PyTorch MPS.
2. Split: 1,500 / 547 / 547.
3. Dropout rate: tune over {0.1, 0.3, 0.5} (experiment 02).
4. Ensemble: M = 5, with M = 3 also reported (experiment 03).
5. Training augmentation excludes the four test corruptions. **The report must state this.**
6. Guo 2017, Geifman 2017 and Hendrycks 2019 added to the bibliography, each with [evidence notes](../../literature/notes/).
7. If time is short, drop HD95 first. The boundary-band score (c) is kept (saif, 2026-12-02; it replaces the earlier "drop the boundary-band score first").
8. Data is downloaded once and shared, with one committed split.
9. One experiment per hypothesis, each in its own folder with its own plan (2026-12-01).

## Shared settings

Every value below has a reason. **Source** means a paper used or reports this value (page or section given). **Reason** means no paper fixes the value, and the row explains why it is sensible. Any later change needs a log entry.

### S1. Data and split

| Setting | Value | Why |
|---|---|---|
| Images | ISIC 2018 Task 1 training set, 2,594 images with masks, downloaded once to `data/raw/` and verified by file counts and checksums ([data/README.md](../../data/README.md)) | Source: the only Task 1 set with released masks at challenge time [`codella2019isic`, pp. 2–4]. |
| Split sizes | 1,500 / 547 / 547 | Source: same sizes as Czolbe et al. on ISIC 2018 [`czolbe2021useful`, p. 5], the closest prior comparison of these methods. |
| Split seed | 42, applied to sorted image IDs (or to sorted lesion groups; see Grouping) | Source: Kutlu & Çolak split ISIC 2018 with seed 42 [`kutlu2026uncerkan`, p. 8]. Reason: the value itself is arbitrary; what matters is that it is fixed and recorded before training. |
| Grouping | Every corrupted copy of an image stays in that image's split. Group by lesion if ISIC metadata gives lesion IDs (owner decision D9, 2026-12-02): first-fit over the seed-42 permutation of groups sorted by smallest image ID, in the order train, val, test, with exact sizes (experiment 01 plan, step 4b). If no lesion IDs exist, use the plain split and record the limitation. | Reason: neither Czolbe nor Kutlu reports grouping [`czolbe2021useful`, p. 5; `kutlu2026uncerkan`, p. 8]; duplicates of one lesion across splits would inflate test scores. |
| Resolution | 256 × 256; image bilinear, mask nearest-neighbour then binarised at 0.5 | Source: both ISIC comparators use 256 × 256 [`czolbe2021useful`, p. 5; `kutlu2026uncerkan`, p. 8]. Reason: nearest-neighbour keeps the mask binary. |
| Normalisation | ImageNet mean and std | Reason: the encoder was pretrained on ImageNet-normalised inputs, so the same statistics keep its features meaningful. Kutlu used ISIC-specific statistics instead [`kutlu2026uncerkan`, p. 8]; either is defensible, and this one needs no statistics computed from our data. |
| Geometric augmentation | Horizontal and vertical flips; random 90° rotation; affine (scale 0.8–1.2, rotation ±30°, shear ±10°); elastic deformation. Probability 0.5 each for 90° rotation, affine and elastic (flips 0.5 each). Elastic: 3 × 3 grid, Gaussian σ = 5 px, bicubic interpolation. Border fill 0 for image and mask (owner decision D1, 2026-12-02) | Source: exactly Kutlu's geometric set on ISIC 2018 [`kutlu2026uncerkan`, p. 8]. Elastic grid and σ: Ronneberger used a 3 × 3 grid with σ = 10 px on 512 px images [`ronneberger2015unet`, p. 6], so σ = 5 px keeps the same relative size at 256 px. No paper gives the probabilities; 0.5 is a project decision. Border fill 0 is a project decision. Elastic deformation is the key augmentation for small biomedical datasets in U-Net [`ronneberger2015unet`, p. 3]. |
| Appearance augmentation | **None** (no noise, blur, colour jitter, contrast or brightness changes; no coarse dropout) | Kutlu trained with blur, noise and colour jitter [`kutlu2026uncerkan`, p. 8]. Reason: those overlap our four test corruptions, so excluding them keeps the corrupted test sets a true shift. Approved by saif on 2026-12-01; **the report must state it.** |

### S2. Model and training (identical for every model)

| Setting | Value | Why |
|---|---|---|
| Network | U-Net, ImageNet ResNet34 encoder (`segmentation_models_pytorch`), one output logit | Source: U-Net architecture [`ronneberger2015unet`, p. 2]. A shared pretrained encoder across all compared methods follows Kutlu's control [`kutlu2026uncerkan`, pp. 8, 12]. |
| Decoder channels | 256-128-64-32-16 | Source: halving the channels at each up-sampling step follows U-Net's expanding path [`ronneberger2015unet`, p. 2, Fig. 1]. Reason: this is also the library default, so others can reproduce it. |
| Loss | 0.5 · soft Dice + 0.5 · BCE | Source: equal BCE and Dice weights on ISIC 2018 [`kutlu2026uncerkan`, pp. 6–8]. |
| Optimiser, learning rate | Adam (coupled L2 weight decay), 1e-4 for every model | Source: Czolbe used Adam at 1e-4 [`czolbe2021useful`, p. 6]. **Caution:** Czolbe found 1e-5 better for skin-lesion MC dropout (same page). Reason for 1e-4 anyway: one learning rate for every method keeps optimisation identical. If MC dropout's validation Dice trails the deterministic model by more than 0.01, one extra run at 1e-5 is allowed and logged. |
| Weight decay | 1e-4, coupled L2 inside Adam (D14) | Source: the value 1e-4 follows Kutlu, who used AdamW (decoupled decay) [`kutlu2026uncerkan`, p. 8]; this design keeps Adam with coupled L2 on purpose. Gal & Ghahramani show the L2 weight-decay term is part of the objective that makes dropout approximate Bayesian inference [`gal2016dropout`, p. 3], so it should not be zero. |
| Batch size | 16 | Source: Czolbe used 16 for ISIC 2018 in their active-learning experiments [`czolbe2021useful`, p. 9]; Kutlu used 8 [`kutlu2026uncerkan`, p. 8]. Reason: 16 fits comfortably in 24 GB at 256 × 256. |
| Precision | fp32 | Kutlu used mixed precision on CUDA [`kutlu2026uncerkan`, p. 8]. Reason: mixed precision on Apple MPS is less mature, and calibration metrics are sensitive to small numerical differences, so fp32 avoids a confound. |
| LR schedule | Halve the LR at the end of the 6th consecutive epoch without a gain (PyTorch `ReduceLROnPlateau`, patience = 5), and again at the 12th. A gain is val Dice > best + 1e-4 (absolute); the same rule drives the LR, early stopping and the checkpoint (D13). | Source: Mehrtash reduced the LR by a factor of 0.5–0.8 on validation plateaus [`mehrtash2020calibration`, p. 5]. Reason: with halvings at the 6th and 12th epoch without a gain, patience 5 allows two reductions before early stopping triggers at the 15th. |
| Early stopping | Stop at the end of the 15th consecutive epoch without a gain (an LR halving does not reset the count); cap 100 epochs; keep the best validation-Dice checkpoint | Source: Czolbe stopped after 10 [`czolbe2021useful`, p. 6], Kutlu after 50 [`kutlu2026uncerkan`, p. 8]. Mehrtash kept the best validation-Dice checkpoint [`mehrtash2020calibration`, p. 5]. Reason: 15 is ten plus room for the LR reductions. If a run reaches the 100-epoch cap, it is logged and extended. |
| Validation during training | One deterministic pass for every model, including MC dropout | Reason: the same stopping rule for every method, and 20 passes per epoch would make MC dropout training about 20 times slower to validate. |

### S3. Calibration

| Setting | Value | Why |
|---|---|---|
| Method | One temperature τ per method and seed, fit by minimising pixel NLL on the 547 clean validation images | Source: temperature scaling fit on validation NLL [`guo2017calibration`, §4.2]; the research question fixes clean validation data. |
| Optimiser | L-BFGS on log τ | Reason: one parameter, smooth objective. Optimising log τ keeps τ > 0. |
| Applied to | logit(p̄) / τ, where p̄ is the final averaged probability | Source: research question ("average probabilities before scaling"). |
| Effect on masks | None: masks use p̄ > 0.5, and τ does not move that threshold | Source: temperature scaling does not change the predicted class [`guo2017calibration`, §4.2]. |

### S4. Uncertainty scores

| Setting | Value | Why |
|---|---|---|
| Pixel entropy | H(p̄) in nats, for every method | Source: [`czolbe2021useful`, p. 7]. Mehrtash uses natural logarithms [`mehrtash2020calibration`, p. 5]. |
| Pixel variance | Variance across passes or members, stochastic methods only, from unscaled probabilities | Source: entropy and variance are different quantities [lit review §3.3]. |
| Image score (a) | Mean H over the image | Reason: the simplest aggregate, and the baseline for the others [lit review §3.4]. |
| Image score (b) | Mean H over the predicted foreground (falls back to (a) if the prediction is empty) | Source: foreground entropy correlated with Dice at −0.92 to −0.77 [`mehrtash2020calibration`, p. 8, Fig. 3]. |
| Image score (c) | Mean H in a ±5 px band around the predicted boundary (falls back to (a) if empty) | Reason: errors concentrate at the lesion border. Kutlu's mean HD95 on ISIC 2018 at 256 px is 12.21 px [`kutlu2026uncerkan`, p. 10], so a ±5 px band (10 px wide) covers the typical ambiguous rim without spreading into the background. Kept in every experiment (saif, 2026-12-02). The image edge is not a boundary: only the real lesion border counts (owner, 2026-12-02; `border_value=1` in the erosion). |
| Image score (d) | 95th percentile of H | Source: the literature review proposes a high-entropy pixel quantile as a candidate [lit review §3.4]. Reason: a mean dilutes a small, very uncertain region. |
| Boundary entropy maps | A required figure in each experiment: pixel entropy maps near the lesion border for selected validation images, built from saved outputs (logits or entropy) with no extra training | Reason: the owner decided on 2026-12-02 that the report shows where the uncertainty is, not only image scores. Errors concentrate at the border (score (c) row). |
| Selection | For each method, the lowest risk–coverage area on clean validation, chosen in the experiment that introduces that method (01, 02, 03) and frozen before the test set is used | Source: the research question requires aggregation rules to be chosen on validation data. |

### S5. Corruptions (test set only; masks unchanged)

All corruptions are applied to 256 × 256 RGB in [0, 1] and clipped to [0, 1]. The seed is hash(image ID, type, severity), so every machine produces identical pixels.

| Type | Severity 1–5 | Why |
|---|---|---|
| Gaussian noise | σ = 0.08, 0.12, 0.18, 0.26, 0.38 | Source: ImageNet-C reference code [`hendrycks2019corruptions`]. Five levels because corruptions occur at varying intensities [same, §4]. |
| Gaussian blur | σ = 1, 2, 3, 4, 6 px | Source: ImageNet-C reference code. Reason: those values were set for 224 px images; at 256 px they are 12% weaker in relative terms, which is too small to change the ordering of severities, so they are used unscaled. |
| Contrast reduction | c = 0.4, 0.3, 0.2, 0.1, 0.05; x ← (x − mean)·c + mean | Source: ImageNet-C reference code. |
| Illumination gradient | x ← x · (1 − a·g), with g a linear ramp from 0 to 1 in a seeded direction; a = 0.1, 0.2, 0.3, 0.4, 0.5 | Reason: ImageNet-C brightness is a uniform shift [`hendrycks2019corruptions`, §4], while dermoscopic lighting falls off unevenly across the field. The values a reuse ImageNet-C's brightness magnitudes (0.1–0.5, reference code), so severity is comparable. |

### S6. Metrics

| Setting | Value | Why |
|---|---|---|
| Overlap | Dice and IoU per image; empty prediction with empty reference = 1 | Source: proposal metrics; Codella reports Jaccard [`codella2019isic`, p. 10]. Reason: the empty-empty case is a perfect match by definition. |
| Boundary | HD95 in pixels at 256 × 256: 95th percentile of the pooled boundary distances in both directions. 362 px (the image diagonal) if exactly one mask is empty; 0 px if both are empty (D2) | Source: Kutlu reports HD95 in pixels at 256 × 256 [`kutlu2026uncerkan`, p. 10]. Reason: the diagonal is the largest possible distance, so one empty mask gets the worst score rather than being dropped; two empty masks match, as for Dice and IoU. |
| Failure rate | Share of images with IoU < 0.65 | Source: the ISIC 2018 failure threshold [`codella2019isic`, p. 10]. |
| Calibration | Pixel NLL, Brier score, ECE with M = 15 equal-width bins, reliability diagrams | Source: ECE definition and M = 15 [`guo2017calibration`, §2, §5 Table 1]. NLL and Brier as proper scoring rules [`lakshminarayanan2017ensembles`, p. 1]. |
| Calibration regions | Whole image, and the bounding box of (reference ∪ prediction) dilated by 10 px; the box is for evaluation only | Source: Mehrtash dilated foreground boxes by 8 mm to stop background pixels dominating [`mehrtash2020calibration`, p. 6]. Reason: ISIC images have no physical pixel size, so 10 px (4% of the image width) stands in for a small fixed margin. |
| Selective review | Loss 1 − Dice; accept in order of increasing score, ties broken by image ID; **primary outcome: area under the risk–coverage curve (mean of R_k, k = 1…N)** | Source: coverage, selective risk and the risk–coverage curve [`geifman2017selective`, §2, Eq. 1]; loss definition from the research question. |
| Coverage points | Risk at 80% and 90% coverage, at index k = ⌈c · N / 100⌉ computed with integers: `(c * N + 99) // 100` (D3) | Reason: the ISIC 2018 leaders had failure rates of 7.9–9.3% [`codella2019isic`, p. 10], so deferring 10–20% of images is the range where a good score could catch most failures. |
| Secondary: score–loss rank correlation | Spearman ρ between the image score and the loss 1 − Dice, per method | Source: Kutlu reports a rank correlation between uncertainty and error [`kutlu2026uncerkan`, p. 14, Table 8]. Secondary: changes no hypothesis or decision rule (saif, 2026-12-02). |
| Secondary: pixel error detection | AUROC of pixel entropy for the label "the predicted pixel differs from the reference", pixels pooled over the images | Source: Czolbe evaluates uncertainty as a pixel error detector [`czolbe2021useful`, pp. 7–8]. Secondary (saif, 2026-12-02). |
| Secondary: accepted bad masks | At 80% and 90% coverage, the count and the fraction of accepted images with IoU < 0.65 (IoU = 0.65 is not bad) | Source: the ISIC 2018 failure rule [`codella2019isic`, p. 3, Section 2.1]. Secondary (saif, 2026-12-02). |
| References | Random order (expected value) and oracle order (sorted by true loss) | Source: research question. |
| Threshold transfer | Score threshold giving 80% coverage on clean validation, applied unchanged to each corrupted test set | Source: research question (fixed thresholds can change coverage under shift). |
| Cost | Training wall time; inference median ms per image at batch 1 and batch 16 after 10 warm-up batches with `torch.mps.synchronize()`; peak memory; checkpoint size | Source: Kutlu timed with warm-up, device synchronisation and batch size 1 for single-image clinical use [`kutlu2026uncerkan`, p. 18]. Reason: batch 16 adds a throughput figure. |

### S7. Statistics

| Setting | Value | Why |
|---|---|---|
| Bootstrap | 10,000 paired resamples of the 547 test image IDs (in experiment 06, all 21 conditions of an image are kept together); 95% percentile intervals | Source: Kutlu used 10,000 paired bootstrap resamples [`kutlu2026uncerkan`, pp. 10, 12]; Mehrtash used only 100 [`mehrtash2020calibration`, p. 6]. Bootstrap seed 42 for every experiment (D4). Reason: 10,000 is cheap here because the per-image metrics are computed once. Grouping by image is required by the research question. |
| Seed spread | Deterministic: mean ± SD over 5 single models. MC dropout: over 3 seeds. Ensemble: a single ensemble, a stated limitation. | Source: the research question asks for seed variability separately from image sampling [lit review §4.4]. |
| Test discipline | In each experiment, the test set is used once, after that experiment's choices (p, T, τ, image score) are frozen on validation; every result reported, including nulls | Source: research question and lit review §4.2 ("keep an untouched test set"). |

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
