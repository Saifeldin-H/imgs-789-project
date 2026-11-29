# Kutlu and Çolak (2026): UncerKAN-Mamba

## Identity and evidence scope

Hüseyin Kutlu and Cemil Çolak. **“UncerKAN-Mamba: A Clinically Robust, Transparent, and Explainable AI Framework for Low-Latency Skin Lesion Segmentation with Deterministic Single-Pass Uncertainty Estimation.”** *Machine Learning and Knowledge Extraction*, 8, article 153, published 3 June 2026. DOI: [10.3390/make8060153](https://doi.org/10.3390/make8060153).

Source: `literature/papers/Kutlu-2026-UncerKAN-Mamba.pdf`, 35 pages. All PDF pages match printed page numbers. I read all pages, including captions, discussion, declarations, and references. Only the local PDF supplies evidence. Linked supplements and code were not inspected. The publication-formatted file contains revision remnants and inconsistent protocols; numbers below retain their specific locations. Project context came from `proposal/abstract.md`, `literature/reading-order.md`, and `literature/review-latex/README.md`.

## Research question and method

Can deterministic uncertainty provide useful pixel-error signals with less inference cost than repeated stochastic predictions?

The final A4 model combines an ImageNet-pretrained EfficientNet-B4 encoder, UNet++ decoder, Mamba state-space blocks, deep supervision, and a KAN head. Boundary refinement, UGBR, is excluded after a negative ablation (pp. 5–8, Sections 3.1–3.4; Figure 1).

Equation (1) defines state evolution, \(h'=Ah+Bx\), and output, \(y=Ch+Dx\). Mamba flattens spatial features into sequences and uses input-dependent parameters for selective propagation. The KAN approximation uses learned coefficients and B-spline bases:

\[
f_k(x)=\sum_i c_iB_{i,k}(x),\qquad
U_{\rm spline}(p)=\operatorname{Var}_{k\in\{1,2,3,4,5\}}[f_k(p)].
\]

Equation (4) defines the evaluated combined signal:

\[
U(p)=U_{\rm learned}(p)+0.1U_{\rm spline}(p).
\]

The learned component comes from a convolutional subnetwork. Cubic splines are used during training; degrees 1–5 are evaluated during inference. “Single pass” therefore includes five basis evaluations, rather than five full segmentation passes. The variance divisor and uncertainty-head supervision details are not fully specified (pp. 6–8). Equations (5)–(6) combine main, KAN auxiliary, and deep-supervision segmentation losses; each uses equal BCE and Dice-loss weights.

**Interpretation:** spline-degree variance measures deterministic structural sensitivity. Predictive entropy measures dispersion of the class-probability distribution; the paper does not use entropy as its central uncertainty definition. MC dropout and ensemble disagreement measure variation across predictions. These quantities differ from probability calibration and do not automatically provide probabilities of segmentation failure.

## Data and evaluation

ISIC 2018 contains 2594 images, split 1815/389/390 for training/validation/test, using seed 42 and 256 × 256 inputs (pp. 8, 19). This is an internal split, not the official challenge test protocol. PH2 contains 200 external-evaluation images; ISIC 2016 contains 1279. Patient-level separation, cross-dataset duplicate removal, and detailed external-cohort composition are not reported.

Training uses AdamW, mixed precision, batch size eight, extensive geometric and appearance augmentation, and early stopping. Gaussian noise and blur already occur during augmentation. No test-time augmentation is reported. Baselines share the encoder, split, loss, augmentation, and optimization protocol (pp. 8, 12).

Comparators include U-Net, Attention U-Net, UNet++, DeepLabV3+, and MAnet. Uncertainty comparators use MC dropout with 20 samples and dropout probability 0.3, and three independently seeded ensemble models, seeds 42/43/44 (p. 14).

Metrics include Dice, IoU, sensitivity, precision, HD95 in pixels, uncertainty–error Pearson and Spearman correlations, AUROC, AUSE, nEAR, PAvPU, ECE, and latency. AUSE integrates the gap between uncertainty-ranked pixel removal and oracle removal. Figure 9 removes pixels within each image and recomputes residual Dice loss. This is **not image-level selective review**.

Table 8 averages pixel-error AUROC calculated separately within images. Its phrase “image-level AUROC” does not mean poor-mask detection across images. Figure 12 instead pools pixels. ECE binning, weighting, foreground/background treatment, and the exact probability/confidence convention remain insufficiently specified. nEAR and PAvPU also lack complete operational definitions.

## Numerical findings

| Evidence | Findings and location |
|---|---|
| Segmentation | ISIC 2018 Dice 0.8958, 95% CI 0.8818–0.9087; UNet++ 0.8956. IoU 0.8307; HD95 12.21 pixels. Tables 2–3, pp. 10–11. |
| External cohorts | PH2 Dice 0.9214; ISIC 2016 Dice 0.9360. Attention U-Net reaches 0.9400 on ISIC 2016. Tables 2, 4–5, pp. 10–11. |
| Component ablation | Validation Dice: baseline 0.8929; +Mamba 0.8970; +deep supervision 0.8977; +KAN 0.8988; +UGBR 0.8970. Table 7, p. 13. |
| ISIC 2018 uncertainty | KAN/MC dropout/ensembles: Pearson 0.674/0.396/0.502; Spearman 0.778/0.932/0.958; AUROC 0.964/0.889/0.956; AUSE 0.005/0.011/0.005. Table 8, p. 14. |
| Other uncertainty results | PH2 KAN Pearson 0.673 and AUROC 0.948; ISIC 2016 0.731 and 0.971. Ensemble Spearman is 0.968/0.976, respectively. Table 8, p. 14. |
| Calibration | ECE 0.0240/0.0419/0.0126 for ISIC 2018/PH2/ISIC 2016. Table 11, p. 17; Figure 10, pp. 26–27. |
| Runtime | KAN/MC dropout/ensembles median latency 9.68/136.82/23.05 ms; throughput 103.3/7.3/43.4 FPS. Table 12, p. 18. |

The runtime benchmark uses RTX 6000 Ada, FP16, batch size one, CUDA synchronization, warm-up, and three runs. The reported advantage is hardware- and implementation-specific.

Figure 8 shows uncertainty peaks near reference boundaries in four selected cases, Dice 0.85–0.97 (p. 25). Figure 3 includes a severe failure, Dice 0.039 (p. 21). Selected overlays establish spatial behavior in examples, not review effectiveness.

Five training/validation folds reuse the same 390-image test set. Mean test Dice is 0.8938 ± 0.0031 for UncerKAN-Mamba and 0.8923 ± 0.0020 for UNet++ (Table 6, pp. 12–13). These are repeated model evaluations on one test set, not five independent test cohorts.

## Noise experiment and interpretation

A 2 × 2 design compares full training with 40% training, n = 727, under clean inputs and Gaussian noise, σ = 0.05 in normalized tensors. All conditions use the same 390 test images (pp. 16–17, Table 10).

Mean spline uncertainty changes from 0.00250 to 0.00338 with reduced training, approximately +35%. Learned uncertainty changes from 0.01983 to 0.02693, approximately +36%. Noise alone produces 0.00252 and 0.02000, with reported paired Wilcoxon p = 0.30 and 0.98. Reduced-training plus noise gives 0.00337 and 0.02682.

These observations support sensitivity to training-set reduction under this experiment. They do not identify a unique epistemic/aleatoric decomposition. Input corruption also creates distribution shift; one mild noise level cannot establish robustness. No corrupted-input calibration or image-level risk–coverage experiment is reported.

## Limits and credibility

**Author-stated limits:** reduced resolution, small training corpus, unsuccessful UGBR, binary segmentation only, absent prospective/device-diverse validation, missing foundation-model comparisons, and uncertain generalization (p. 30, Section 5.4). The authors acknowledge mild noise and request stronger or structured shifts (p. 17). Section 5.4 still says epistemic uncertainty was not empirically disentangled, despite the earlier factorial experiment.

**Critical assessment:**

- **Statistical evidence needs caution.** Section 4.3 says bootstrap comparisons reconstruct per-image values from summary means/SDs with assumed paired correlation 0.85 (p. 15). Such synthesis cannot recover observed pairing. Reported bootstrap significance therefore does not establish significance in the original observations. Nonsignificant difference tests also do not establish statistical equivalence, despite repeated wording on pp. 12–13.
- **MC dropout protocols differ.** Figure 4 runs encoder/decoder once and samples only the segmentation head (p. 22). Runtime injects dropout at Mamba decoder stages (p. 18). Figure 9 omits dropout after injection causes base error 0.51–0.69 (p. 26). A single fair quality–latency comparison is therefore not established.
- **Spline contribution is unclear.** Combined Pearson remains 0.6689–0.6690 for K = 1–7; K = 1 has zero inter-degree variance. AUROC is 0.9636 at K = 1 versus 0.9617 at K = 5 (Table 1, pp. 7–8). These results support a strong learned-head contribution. An approximation-error upper bound does not prove epistemic validity or monotonic correlation improvement with K.
- **Numerical remnants conflict.** Table 1 reports 24.44 ms and ECE 0.0347 at K = 5; Tables 11–12 report 0.0240 and 9.68 ms. The abstract gives 36–47 FPS. Validation maxima differ: 0.8981 at epoch 139 versus 0.8988 at epoch 136 (pp. 8, 16). Table 13 lists Dice 0.897 instead of 0.8958.
- **Protocols change metric rankings.** Figure 9 AUSE is 0.0088/0.0111 for KAN/ensembles on ISIC 2018, unlike Table 8. PH2 pooled AUROC favors ensembles, 0.940 versus 0.895; Table 8 favors KAN. Figure 12 legends verify these differences (pp. 26–27).
- **Interpretation exceeds evidence.** Pearson correlation is not probability calibration. Pixel rankings do not establish image rankings. Section 4.4 incorrectly calls MC dropout “aleatoric-dominant by construction” (p. 16), contrary to Section 2.3’s epistemic description. Fixed ensemble inference is also deterministic, contrary to p. 30. Boundary concentration and segmentation scores establish neither clinical utility nor regulatory compliance.

## Relevance and citeable claims

The paper motivates measuring uncertainty quality and computation separately. The project should compare validation-defined image scores at matched coverage across noise, blur, contrast, and illumination severities. Risk should equal retained mean mask loss. Keep probability calibration, pixel error detection, and image deferral separate. Table 13’s heterogeneous published scores cannot supply a common ranking.

Safe claims, with attribution:

1. The proposed head combines learned uncertainty with variance across spline degrees 1–5 (pp. 6–7, Equations 2–4).
2. Reported internal-test Dice is 0.8958, close to UNet++ at 0.8956 (pp. 10–12, Tables 2–3).
3. Table 8 reports higher KAN Pearson correlation but higher ensemble Spearman correlation (p. 14).
4. The standardized local benchmark reports 9.68 ms median inference under specified GPU settings (p. 18, Table 12).
5. The mild-noise experiment reports little uncertainty change, unlike reduced training (pp. 16–17, Table 10).

Do **not** claim:

- Proven calibrated epistemic uncertainty, clinical safety, or uniform superiority over dropout and ensembles.
- Validated image-level deferral or robustness across corruption types and severities.
- Direct score comparability with other ISIC splits or guaranteed cross-dataset independence.

## Literature-review summary

Kutlu and Çolak propose UncerKAN-Mamba, a dermoscopic segmentation model with deterministic uncertainty from a learned head and variance across spline degrees. On an internal ISIC 2018 test split, the reported Dice score is 0.8958, close to UNet++ at 0.8956. Their uncertainty comparison reports stronger Pearson error correlation for KAN, whereas ensembles achieve stronger Spearman correlation. The authors also evaluate boundary localization, probability calibration, and inference cost. A standardized GPU benchmark reports 9.68 ms median inference for the proposed method. However, runtime values and uncertainty protocols differ elsewhere in the PDF, and some bootstrap tests reconstruct paired observations from summary statistics. A small Gaussian-noise experiment measures uncertainty response but does not evaluate image-level selective review. The study therefore motivates separate evaluation of mask accuracy, probability calibration, error ranking, and computation. It leaves open whether image-level uncertainty reduces retained segmentation error across multiple corruption types and severities.

## Retained visual evidence

Rendered pages: [8](Kutlu-2026-UncerKAN-Mamba-page-08.png), [14](Kutlu-2026-UncerKAN-Mamba-page-14.png), [17](Kutlu-2026-UncerKAN-Mamba-page-17.png), [18](Kutlu-2026-UncerKAN-Mamba-page-18.png), [25](Kutlu-2026-UncerKAN-Mamba-page-25.png), [26](Kutlu-2026-UncerKAN-Mamba-page-26.png), [27](Kutlu-2026-UncerKAN-Mamba-page-27.png). These verify table values, changing protocols, reliability diagrams, and pooled ROC legends.
