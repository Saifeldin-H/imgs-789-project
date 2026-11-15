# Czolbe et al. (2021): evidence note

## Identity and source boundaries

Steffen Czolbe, Kasra Arnavaz, Oswin Krause, and Aasa Feragen. *Is segmentation uncertainty useful?* 2021. Czolbe and Arnavaz contributed equally. The local document identifies itself as **arXiv:2103.16265v1 [cs.CV], 30 March 2021** (PDF p. 1). It contains 12 pages, including references. PDF and printed page numbers agree on pp. 2–12; the first page has no printed number.

The project identifies a published IPMI 2021 version, DOI 10.1007/978-3-030-78191-0_55. That publication information comes from project context, not verification against the publisher. This note supports claims from the local preprint only. The local PDF does not establish the final chapter's pagination or possible revisions. Its metadata has no title or author fields. All 12 pages, equations, captions, discussion, and references were read. The paper contains nine figures and no tables. Figures 1–9 received visual inspection across their containing pages.

## Research question

The authors ask whether segmentation uncertainty identifies segmentation error and supports active learning. They compare an operationally “unambiguous” single-annotation task with an ambiguous multiple-annotation task. Their distinction concerns available supervision, not proof that skin lesion boundaries lack ambiguity (Sections 1–2, pp. 1–3; Section 5, p. 11).

## Methods and uncertainty definitions

The four methods share a residual U-Net backbone with four encoder and decoder blocks. Each block contains sampling, three convolutions, and a residual connection (Section 4.2, p. 6).

- **Deterministic U-Net:** one fitted parameter set supplies pixel probabilities. Thresholding gives one coherent mask. Sampling independent pixel labels would produce noisy masks (Section 3, pp. 4–5).
- **Ensemble:** four U-Nets supply an empirical prediction distribution. With one label per image, differences arise from initialization and training. With multiple labels, constituent models use disjoint label sets (p. 5).
- **MC dropout:** Bernoulli dropout supplies stochastic parameter realizations. The reported selected dropout probability is 0.5 (pp. 5, 7).
- **Probabilistic U-Net:** a conditional variational autoencoder supplies a latent variable to the segmentation network. The latent dimension is six (pp. 5–6).

Equation (1), p. 3, integrates predictions over the weight posterior:

\[
p(y\mid x,X,A)=\int p(y\mid x,w)p(w\mid X,A,h)\,dw.
\]

Equation (2), p. 4, constructs that posterior from a weight prior and annotation likelihood. The methods approximate or replace this intractable integral. These approximations do not establish that their uncertainty equals actual error.

All models use binary cross-entropy. Probabilistic U-Net adds a KL term with selected weight β=0.0005. Adam uses learning rate 10⁻⁴, except skin MC dropout and probabilistic U-Net, which use 10⁻⁵. Early stopping uses 10 unimproved validation epochs, or 100 for the reduced learning rate. Dropout and β selection minimize validation generalized energy distance (Section 4.2, pp. 6–7).

Section 4.3, p. 7, computes **predictive entropy**, not prediction variance. For stochastic methods, the authors average 16 unthresholded samples first. For U-Net, they use its single softmax output. At pixel \(s\),

\[
\bar p_c(s)=\frac1R\sum_{r=1}^{R}p_c^{(r)}(s),\qquad
H(s)=-\sum_c\bar p_c(s)\log_2\bar p_c(s).
\]

Binary entropy ranges from 0 to 1 bit, with its maximum at probability 0.5. Entropy of the mean differs from mean sample entropy. It also differs from variance across stochastic predictions. A deterministic network can have high predictive entropy with zero between-pass variation.

**Interpretation:** weight sampling concerns model uncertainty, often called epistemic uncertainty. Annotation disagreement concerns ambiguity, often called aleatoric uncertainty. The paper does not estimate a numerical epistemic/aleatoric decomposition or mutual information. Its predictive entropy can reflect both uncertainty sources and model bias. Figure 1 explicitly shows a confident error (p. 2). Entropy is not probability calibration: calibration concerns agreement between predicted probabilities and empirical outcomes.

## Data, splits, and evaluation

**ISIC18:** images resize to 256×256. Each image has one annotation. The authors split 1,500 training, 547 validation, and 547 test samples: 2,594 total (Section 4.1, p. 5). Split identities, seed, patient grouping, and lesion grouping are not reported. These are study-specific splits, not an established reproduction of the official challenge split.

**LIDC-IDRI:** the source has 1,018 CT scans from 1,010 patients. Four radiologists, drawn from twelve, annotate each scan and can revise annotations after viewing anonymized peer annotations. Lesion-containing slices resize to 0.5 mm resolution and crop to 128×128. Patient-wise groups contain 722 training, 144 validation, and 144 test patients. Patch counts are not reported. Among patches marked positive by at least one annotator, approximately 50% of individual annotations are blank (pp. 5–6).

Evaluation separates three questions:

1. Pixel entropy versus TP/FP/FN/TN correctness and expert agreement, using repeated-measure correlation tests (Section 4.3; Figures 4–5).
2. Agreement between sampled mask distributions and annotator distributions, using squared generalized energy distance, \(D^2_{GED}\), and sample diversity (Section 4.4).
3. Active learning: entropy-based image acquisition versus random acquisition, assessed through test-loss curves (Section 4.5).

For distance \(d=1-\mathrm{IoU}\), Equation (3), pp. 8–9, gives

\[
D^2_{GED}=2E[d(y,\hat y)]-E[d(y,y')]-E[d(\hat y,\hat y')].
\]

The first term measures reference–prediction discrepancy. The subtracted terms account for reference and prediction diversity. Lower values indicate better distribution agreement; high diversity alone does not establish accuracy. Expectations use up to 16 samples with replacement. The positive within-model distance \(E[d(\hat y,\hat y')]\) supplies the diversity values in Figure 7.

## Findings with locators

**Pixel error association:** every method has significant uncertainty–error association on both datasets at α=0.01. The paper gives neither correlation coefficients nor exact p-values. MC dropout has a weaker relationship on skin images because correct predictions can retain high entropy (Section 4.3, pp. 7–8). Visually, its skin true-positive median is approximately 0.61 bits; its true-negative median is approximately 0.23. These are plot readings, not tabulated estimates (Figure 4, p. 7). LIDC correctness analysis excludes pixels with annotator disagreement, which restricts that result's scope (Figure 4 caption).

**Expert disagreement:** all methods show significant association with annotator uncertainty at α=0.01. Median model entropy is below 0.1 when experts agree and above 0.7 when they disagree. Partial 3–1 agreement and complete 2–2 disagreement yield only small differences (Section 4.3, p. 8; Figure 5). These results concern LIDC, not ISIC.

**Distribution matching:** probabilistic U-Net best approximates the LIDC annotator distribution, followed by MC dropout and ensemble. The reported pairwise rankings use left-tailed t-tests at α=0.01. Exact GED values and uncertainty intervals are not tabulated (Section 4.4, p. 9; Figure 6, p. 8).

**Diversity:** Figure 7, p. 9, prints the following dataset-level distances:

| Model | Skin | Lung |
|---|---:|---:|
| U-Net | 0.00 | 0.00 |
| Ensemble | 0.10 | 0.27 |
| MC dropout | 0.26 | 0.39 |
| Probabilistic U-Net | 0.07 | 0.43 |

These are sample diversity values, not Dice, IoU accuracy, calibration, or GED. Comparisons across the two datasets do not establish superior performance on either task.

**Active learning:** acquisition starts with 50 images and adds 25 per iteration for ten iterations, reaching 300 images. Training uses 5,000 gradient updates and batch sizes 16 for skin and 32 for lung. This experiment disables validation-based early stopping (Section 4.5, p. 9). The authors report faster test-loss reduction with random acquisition and no uncertainty-acquisition advantage (pp. 9–11; Figure 8). Probabilistic U-Net has no skin active-learning curve, although it appears in earlier skin experiments. The caption's statement that it “only applies” to ambiguous segmentation must be read in this experimental context. Curves lack reported repeat counts or confidence intervals. Test-loss axes differ across panels; the lung ensemble panel reaches about 0.25, versus about 0.03 elsewhere. Do not compare vertical heights across panels.

## Limitations and project relevance

**Author-stated limits:** summed pixel entropies approximate joint image entropy for dependent predictions. LIDC acquisition can favor large foregrounds and ambiguous labels, changing class proportions and learning difficulty. Single-reference supervision cannot reveal observer variance. Bias can produce confident errors. More complex models require additional resources and tuning (Sections 2 and 5, pp. 3, 10–11).

**Critical assessment:** significance alone does not quantify error-detection usefulness. Missing coefficients, repeat counts, intervals, split identifiers, and detailed correlation procedures limit reproducibility. No reliability diagrams, ECE, Brier score, temperature scaling, image-level risk–coverage curves, corruption tests, or runtime measurements appear. Cross-entropy training and test loss do not constitute a calibration assessment. Four ensemble members and sixteen sampled predictions also represent different resource choices.

The study directly motivates the project's deterministic U-Net comparator and entropy baseline. The project should separately measure mask accuracy, probability calibration, and image-level ranking for review. Keep entropy and sample variance separate. Test image-score aggregation and compare risk at matched coverage under each corruption severity. Active learning selects labels for training; selective review defers unreliable test predictions. The negative acquisition result neither proves nor refutes selective-review utility. Segmentation scores and visual heatmaps do not establish clinical benefit.

## Claims safe to cite

- The comparison includes deterministic U-Net, four-member ensembles, MC dropout, and probabilistic U-Net (Sections 3–4.2, pp. 4–7).
- Entropy associates with pixel error, but skin MC dropout retains uncertainty on correct predictions (Section 4.3, pp. 7–8; Figure 4).
- LIDC entropy tracks expert disagreement, with reported median bounds below 0.1 and above 0.7 (p. 8; Figure 5).
- Probabilistic U-Net best matches the tested LIDC annotation distribution under GED (Section 4.4, p. 9; Figure 6).
- Summed-entropy acquisition offers no advantage over random selection in the reported experiments (Sections 4.5–5, pp. 9–11).

## Claims that must not be made

- “MC dropout or ensembles improve ISIC probability calibration.” Calibration is not evaluated.
- “Uncertainty enables reliable image deferral under corrupted inputs.” Neither corruption nor deferral is tested.
- “ISIC is inherently unambiguous, and uncertainty sampling never works.” Both generalizations exceed the supervision and acquisition design.

## Literature-review summary (145 words)

Czolbe et al. compare deterministic U-Net, ensembles, MC dropout, and probabilistic U-Net for segmentation uncertainty on skin lesions and lung nodules. They calculate pixel entropy from model probabilities and compare uncertainty with prediction correctness and expert disagreement. All methods show significant uncertainty–error associations, although MC dropout retains high uncertainty on some correct skin predictions. The deterministic baseline also provides useful pixel uncertainty, which questions the need for a complex model when error localization is the objective. On the multiple-annotation lung dataset, probabilistic U-Net best matches the annotation distribution. However, selecting training images through summed pixel entropy provides no advantage over random acquisition in their experiments. These findings support separate evaluation of segmentation accuracy and uncertainty usefulness. The study does not measure probability calibration, image-level selective review, or robustness to controlled corruption. Its pixel associations therefore motivate the proposed ISIC comparison without establishing reliable image deferral.

## Retained visual evidence

Rendered source pages: [Figure 4](Czolbe-2021-Segmentation-Uncertainty-page-7.png), [Figures 5–6](Czolbe-2021-Segmentation-Uncertainty-page-8.png), [Figure 7](Czolbe-2021-Segmentation-Uncertainty-page-9.png), and [Figures 8–9](Czolbe-2021-Segmentation-Uncertainty-page-10.png). These are source-page renderings, not new experimental results.
