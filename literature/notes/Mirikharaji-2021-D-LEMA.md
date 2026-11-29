# Mirikharaji et al. (2021): D-LEMA evidence note

## Identity and reading record

**Citation:** Zahra Mirikharaji, Kumar Abhishek, Saeed Izadi, and Ghassan Hamarneh. “D-LEMA: Deep Learning Ensembles from Multiple Annotations - Application to Skin Lesion Segmentation.” *IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops*, 2021.

**Source:** `literature/papers/Mirikharaji-2021-D-LEMA.pdf`. All ten PDF pages, including references, were read. PDF pages equal printed pages 1–10. The first-page watermark identifies the CVF Open Access version of the accepted CVPR 2021 workshop paper. The watermark directs readers to IEEE Xplore for the final proceedings version. Proceedings pagination and DOI are not supplied in this local PDF; neither was independently verified. PDF metadata names the authors and workshop venue. Evidence below comes only from this PDF.

Project context came from `proposal/abstract.md`, `literature/reading-order.md`, and `literature/review-latex/README.md`. Retained visual evidence: [method and equations](Mirikharaji-2021-D-LEMA-page-4.png), [data and implementation](Mirikharaji-2021-D-LEMA-page-5.png), and [both numerical tables](Mirikharaji-2021-D-LEMA-page-6.png). These renders were visually checked. Figures 1, 3, and 4 were also visually inspected.

## Research question

Can segmentation models use conflicting annotations without first reducing those annotations to one reference mask? Can an ensemble improve segmentation and predictive probability quality across datasets?

The method addresses annotation disagreement and prediction fusion jointly. The authors argue that discarding disputed annotations wastes information, while unrestricted training with contradictory labels confuses learning (Introduction; Methods, pp. 1–3). Figure 1, p. 3, shows large differences between alternative lesion contours. These examples demonstrate disagreement; they do not establish which contour is correct.

## Method and uncertainty definitions

For image \(X_n\), the dataset contains \(M_n\) annotations. The maximum is \(M=5\), which determines five base networks. Annotations are randomly assigned to five non-contradictory subsets \(C^i\). Each subset contains at most one annotation per image. Subsets are disjoint in annotation membership; images can occur in several subsets. The subsets do **not** represent identified annotators (pp. 3, 5).

Every base network learns from the union \(U\) of available image–annotation pairs. Its assigned subset guides spatial reweighting of annotations in that union. Equation (1), p. 4, selects nonnegative pixel weights to reduce cross-entropy on \(C^i\), through network parameters that depend on those weights. Equation (2) weights each pixel's cross-entropy contribution. Inconsistent annotations can receive near-zero weights. This is a meta-learning scheme, not ordinary averaging of masks before training. Figures 3–4, pp. 7–8, qualitatively show low weights near disagreement regions at iteration 100,000.

The architecture uses encoder–decoder residual and skip connections and cites LinkNet (p. 5, §3.2). It is not presented as U-Net. Each network produces segmentation and aleatoric uncertainty maps. Equation (5), p. 5, specifies Gaussian logit noise:

\[
U^i_{nq}\sim\mathcal N(f^i_{nq},(\sigma^i_{nq})^2).
\]

Here, \(f\) is the predicted logit mean and \(\sigma\) is its standard deviation. The authors interpret this learned, input-dependent noise as aleatoric uncertainty. Ten logit samples support training the aleatoric loss. Equation (3) uses “softmax,” while the surrounding text describes sigmoid outputs. The paper does not fully reconcile that notation.

Equation (4), p. 4, combines base probabilities: \(\hat Y_n=\sum_i\alpha_n^i\hat Y_n^i\). The three variants use equal weights, normalized inverse pixel uncertainty, or normalized inverse image uncertainty. Image uncertainty is the mean of the predicted pixel uncertainty values (pp. 5–6). The text does not clearly specify whether the averaged output is \(\sigma\) or \(\sigma^2\), or how inverse weights avoid division by zero.

For MC dropout, five dropout layers occupy the central encoder and decoder. Dropout probability is 0.3. Inference retains dropout and averages 15 forward passes for each evaluated base model (pp. 6–7). The authors interpret parameter uncertainty through dropout and ensembling as epistemic uncertainty. These interpretations do not establish a quantitatively validated separation of epistemic and aleatoric uncertainty.

Predictive entropy and sample probability variance are **not** the reported uncertainty metrics. Gaussian logit variance differs from variance across dropout predictions. Predictive entropy measures uncertainty in the final probability distribution; neither entropy nor sample variance directly measures calibration. The image scalar controls model fusion. The scalar does not trigger image rejection or human review.

## Data, splits, and implementation

The authors report 2,223 multiply annotated ISIC Archive images, split 80%/20% for training/validation. One validation annotation is randomly selected for model selection (§3.1, p. 5). Integer split counts and random seeds are not reported.

**Count conflict:** the stated annotation groups contain 2,094 images with two masks, 100 with three, 36 with four, and three with five. Those counts sum to **2,233**, not 2,223. The PDF does not resolve the discrepancy. Do not derive exact training counts or total masks from these inconsistent figures.

Tests use the same 2,000 single-reference ISIC Archive images as Ribeiro et al.; PH2 contributes 200 dermoscopic images; DermoFit contributes 1,300 clinical images (p. 5). PH2 and DermoFit provide cross-dataset evaluation. DermoFit differs in imaging modality. This ISIC Archive protocol is not identified as the official ISIC 2018 Task 1 split.

Images are resized to 96 × 96. The paper states per-channel normalization using statistics “across the entire dataset” (p. 5). Whether normalization uses training-only statistics is unclear. Stochastic gradient descent starts at \(10^{-4}\); momentum is 0.99. Batch sizes are 64 for weight maps and two for network parameters. Printed weight decay is \(5\times10^5\), an implausibly large value. Visual verification confirms the positive exponent; a negative exponent must not be silently substituted.

## Metrics, comparators, and numerical findings

Table 1 reports Jaccard percentages with standard errors. The baseline randomly selects one available annotation for each training image during loss optimization. Other comparators include five individual base networks and Ribeiro et al.'s “less is more” method, which filters disagreement (§3.3, pp. 5–6).

| Table 1 method | ISIC Archive | PH2 | DermoFit |
|---|---:|---:|---:|
| Baseline | 68.00 ± 0.56 | 81.30 ± 0.77 | 70.30 ± 0.54 |
| Equal fusion | 72.11 ± 0.51 | 84.96 ± 0.73 | 74.22 ± 0.51 |
| Pixel confidence fusion | 71.46 ± 0.49 | 84.52 ± 0.74 | 73.91 ± 0.53 |
| Image confidence fusion | 72.08 ± 0.49 | 85.20 ± 0.70 | 74.33 ± 0.50 |
| Less is more | 69.20 | 81.25 | 72.55 |

Equal fusion exceeds baseline by 4.11, 3.66, and 3.92 percentage points, respectively. Image weighting improves on equal fusion by −0.03, +0.24, and +0.11 points. Therefore, image weighting does not uniformly improve Jaccard. Pixel weighting performs below equal fusion on all three datasets. No significance test establishes differences between fusion variants. Individual base-model ranges are 69.22–70.37, 82.29–83.46, and 70.87–73.04, respectively (Table 1, p. 6).

Equations (6)–(7), p. 7, define per-image binary NLL and Brier score:

\[
\mathrm{NLL}=-|X_n|^{-1}\sum_q[y_q\log p_q+(1-y_q)\log(1-p_q)],\qquad
\mathrm{Br}=|X_n|^{-1}\sum_q(y_q-p_q)^2.
\]

Both assess probability quality against the reference mask; lower values are better. They are proper scoring rules, not isolated measurements of calibration error. Table 2 uses raw decimal scores, not Table 1's percentage scale.

| Table 2 result | ISIC NLL / Br | PH2 NLL / Br | DermoFit NLL / Br |
|---|---:|---:|---:|
| Five-model ensemble | 0.070 / 0.018 | 0.144 / 0.041 | 0.254 / 0.078 |
| MC dropout range | 0.073–0.078 / 0.019–0.020 | 0.149–0.166 / 0.042–0.048 | 0.272–0.312 / 0.082–0.100 |

The ensemble beats every individual dropout model on both scores in each dataset (Table 2, p. 6). Table 2 provides no uncertainty intervals and does not identify its ensemble fusion variant. Dropout-model NLL and Brier minima need not belong to the same model. No ECE, reliability diagram, post-hoc calibration experiment, boundary metric, or risk–coverage analysis appears.

## What the results establish and their limits

**Established:** this annotation-aware ensemble improves reported overlap against the listed baselines. Its reported probability scores also improve against the individual dropout models. External-dataset testing supports transfer under these particular acquisitions and reference masks. The experiments do not isolate ensembling from annotation reweighting, supervision diversity, and aleatoric modeling.

**Author-stated constraints:** annotator identities are unavailable, so the authors simulate expert knowledge through annotation subsets (p. 5). Training directly on small disjoint subsets can harm generalization (p. 3). The introduction recognizes ambiguous boundaries and the absence of an unquestionable gold standard (pp. 1–2). No dedicated limitations section appears.

**Critical assessment:** single-reference testing cannot validate a full distribution of plausible contours. NLL and Brier improvements support better probabilistic predictions, but do not prove calibration alone improved. Small fusion differences lack significance testing. Split counts, normalization scope, weight decay, and output notation reduce reproducibility. Page 6 incorrectly refers to image-level fusion as row H; Table 1 places image fusion in row I. Runtime, inference budgets, independent repeated runs, controlled corruptions, and clinical outcomes are not evaluated.

## Relevance and citation boundaries

The paper motivates separate evaluation of overlap and probability quality in the proposed ISIC 2018 comparison. Annotation diversity is an additional source of ensemble diversity. A single-reference U-Net project does not reproduce D-LEMA's supervision design. Evaluate image-level deferral separately at matched coverage. Select calibration and review thresholds on validation data. Do not compare raw scores across different datasets or split protocols.

**Safe claims to cite:**

1. D-LEMA uses annotation subsets to guide spatial reweighting in a five-network ensemble (pp. 3–5; Eqs. 1–5).
2. Equal fusion obtains 72.11% Jaccard versus 68.00% baseline on the specified ISIC Archive test set (p. 6, Table 1).
3. The ensemble reports lower NLL and Brier scores than all five individual dropout models across three datasets (p. 6, Table 2).
4. Image-level uncertainty weights ensemble members; the study does not test selective image review (pp. 5–8).
5. Annotator identities are unavailable, so model-specific annotation subsets do not correspond to identified experts (p. 5, §3.3).

**Claims that must not be made:**

- D-LEMA proves calibrated uncertainty or clinically safe deferral under corrupted ISIC 2018 inputs.
- Image confidence weighting consistently beats equal averaging, or improves segmentation significantly.
- A single-mask deep ensemble reproduces evidence about multiple-observer uncertainty.

## Literature-review summary (150 words)

Mirikharaji et al. proposed D-LEMA to learn skin lesion segmentation from conflicting annotations. Five base networks use annotation-specific reference subsets to guide spatial reweighting of all available labels. The networks also predict aleatoric uncertainty, which can weight their fused probabilities. On a 2,000-image ISIC Archive test set, equal fusion achieved 72.11% Jaccard, compared with 68.00% for the baseline. The ensemble also reported lower negative log-likelihood and Brier scores than five individual MC dropout models on ISIC Archive, PH2, and DermoFit. These findings support separate evaluation of segmentation overlap and probability quality. However, proper scoring rules do not isolate calibration, and image-level uncertainty weights model fusion rather than selective human review. Annotation identities were unavailable, and the reported training-image counts conflict. D-LEMA therefore motivates an uncertainty-aware comparison but does not establish review performance under controlled corruption. A single-reference ISIC 2018 experiment also cannot reproduce its evidence about learning from multiple annotations.
