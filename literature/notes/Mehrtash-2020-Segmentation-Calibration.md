# Mehrtash et al. (2020): calibration and segmentation uncertainty

## Identity, source, and reading scope

Alireza Mehrtash, William M. Wells III, Clare M. Tempany, Purang Abolmaesumi, and Tina Kapur. **Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation**. Local version: arXiv:1911.13273v2, 29 June 2020, 21 pages, including references and Appendices A-F. The project identifies the publication as *IEEE Transactions on Medical Imaging* (2020), DOI: 10.1109/TMI.2020.3006437. Journal pagination and final-version corrections are not verified from this PDF. All findings below use the local manuscript, not a publisher copy.

Source: `literature/papers/Mehrtash-2020-Segmentation-Calibration.pdf`. PDF pages and printed pages agree. Supplementary tables and figures restart numbering; appendix names therefore accompany those citations. The full PDF and the three assigned project-context files were read.

## Question and methods

The paper asks whether ensembling improves probability calibration of batch-normalized FCNs, especially models trained with Dice loss. It also tests whether foreground entropy predicts segmentation quality and signals acquisition-domain changes.

The baseline is a reduced-width 2D U-Net with 224 × 224 inputs and outputs. Encoder filter counts are 8, 8, 16, 16, 32, 32, 64, 64, 128, 128. Each application uses 100 independently initialized models per loss, with shuffled training data. Brain inputs contain T1CE, T2, and FLAIR; cardiac and prostate inputs contain one channel. Dice models use sigmoid outputs; cross-entropy (CE) models use softmax. Thus, the loss comparison also changes output activation (p. 5, VI-A).

Equation 1 minimizes class-weighted negative log probability. CE weights are inverse class frequencies from training **and validation** pixels. Equation 2 minimizes weighted negative soft Dice, with a smoothing denominator. Dice weights are uniform across foreground classes, except myocardium receives triple weight. Adam starts at 0.005, with validation-driven reductions, early stopping, and a maximum of 1,000 epochs. Checkpoints maximize validation Dice (pp. 4-5).

Ensembling averages probabilities, not hard masks:

\[
\bar p_{ik}=M^{-1}\sum_{m=1}^{M}p(y_i=k\mid x_i,\theta_m).
\]

Models train independently from scratch; no adversarial training is used (p. 5, Eq. 6). Ensemble sizes are 1, 2, 5, 10, 25, and 50. Repeated subsets come from the same 100-model pool: 50 subsets for prostate/heart and 10 for brain (p. 6). These are not independent datasets.

MC dropout adds probability-0.5 dropout to the three innermost encoder and decoder layers. Inference averages 50 stochastic passes (p. 6, VI-C). The comparison tests this configuration, not every dropout placement or probability.

## Uncertainty and metric definitions

The segment score averages binary foreground-versus-rest entropy over the **predicted** foreground:

\[
H(\hat S_k)=\frac{1}{|\hat S_k|}\sum_{i\in\hat S_k}
[-\bar p_{ik}\ln\bar p_{ik}-(1-\bar p_{ik})\ln(1-\bar p_{ik})].
\]

Equation 7 uses natural logarithms, giving a theoretical range of 0 to ln(2). The score summarizes one class across a volume. It is not full multiclass entropy, sample variance, or the probability that a mask passes a quality threshold (p. 5).

Predictive entropy measures uncertainty in averaged class probabilities. Variance instead measures dispersion across model/pass probabilities. The paper does not empirically separate epistemic uncertainty from aleatoric uncertainty. Its discussion defines epistemic uncertainty as limited model/data knowledge and aleatoric uncertainty as noise or stochastic variation (p. 9). Neither an entropy map nor model disagreement alone establishes a unique causal source.

NLL penalizes low probability assigned to the observed class. Brier score measures squared probability error. Equation 4 includes division by class count K; numerical comparisons require matching normalization. However, Table II contains four-class Brier values above 0.5, the maximum under normalized class probabilities and the printed formula. Sigmoid outputs complicate that bound for Dice models, but brain CE-dropout also reports an upper interval of 0.92. The implemented aggregation/normalization is therefore uncertain. Equations 3-4 also use ambiguous predicted-label indicators where ground-truth indicators are required (p. 4).

ECE weights absolute confidence-versus-accuracy gaps across bins (p. 5, Eq. 5). Tables report ECE in percent. Bin count is not specified. NLL and Brier assess overall probabilistic quality; neither isolates calibration from discrimination. Dice measures overlap, and 95th-percentile Hausdorff distance measures boundary distance in millimetres (pp. 6, 13).

Calibration metrics cover whole volumes and dilated foreground bounding boxes. Boxes expand by 8 mm in-plane and two slices on either side. This reduces domination by easy background pixels (p. 6). Appendix C reliability diagrams suppress bins containing at most 1,000 pixels; these are illustrative examples, not full population summaries (pp. 14-16).

## Data and splits

| Task | Training | Validation | Test | Detail |
|---|---:|---:|---:|---|
| BraTS 2017 brain | 66 | 22 | 102 | CBICA trains/validates; multi-institution TCIA tests |
| ACDC 2017 heart | 40 | 10 | 50 | Only end-diastolic images from 100 patients |
| PROSTATEx prostate | 16 | 4 | 20 | Annotated subset of 40 patients |
| PROMISE12 prostate | 0 | 0 | 35 | External test according to Table I |

Counts represent patients, not slices (p. 3, Table I). Brain classes are non-enhancing tumor, edema, enhancing tumor, and background. Heart classes are right ventricle, myocardium, left ventricle, and background. Prostate is binary. Slice counts and detailed split-selection procedures are not reported.

PROMISE12 has an unresolved count conflict: Section IV-C says 50 public training images were used, but Table I specifies 35 external test patients. The PDF does not explain the difference (pp. 3-4). Do not silently substitute either count.

Preprocessing resamples prostate/heart in-plane to 0.5/2 mm, respectively, and brain to 1 × 1 × 2 mm. Center crops contain 224 × 224 pixels; intensities scale to [0,1] (p. 4).

## Numerical evidence and reporting conflicts

Table II reports these prostate results for the same evaluation setting (p. 7):

| Method | Box NLL | Box Brier | Box ECE % | Volume Dice |
|---|---:|---:|---:|---:|
| CE single | 0.40 | 0.25 | 8.08 | 0.83 |
| Dice single | 0.74 | 0.11 | 5.72 | 0.88 |
| Dice MC dropout | 0.48 | 0.11 | 5.23 | 0.86 |
| Dice ensemble, M=50 | 0.15 | 0.07 | 2.02 | 0.90 |

For Dice single versus ensemble, reported NLL intervals are 0.31-1.60 versus 0.07-0.25. Dice intervals are 0.72-0.93 versus 0.76-0.95. The paper labels these 95% confidence intervals. Section VI-E specifies 100 bootstrap replicates and significance at p<0.01, but resampling units and pairwise testing details remain unclear. Do not reinterpret the intervals as patient-level precision estimates.

Prostate 95th Hausdorff distance improves from 8.22 mm for Dice single to 5.66 mm for its ensemble. Dice dropout gives 9.84 mm (p. 13, Appendix B, Table II). 

Figure 3 reports Pearson correlations between entropy and **logit-transformed Dice**: prostate -0.92, brain -0.78, heart -0.77, all p<0.001 (p. 8). Prostate combines source and target domains. Brain/heart plots pool foreground labels. Example prostate entropies are 0.20 and 0.59 for phased-array and endorectal-coil cases. CE ensembles yield -0.86, -0.72, and -0.78, respectively (p. 20, Appendix E, Fig. 8).

Important conflicts prevent universal conclusions:

- Main Table II repeats brain Dice-single calibration entries exactly in heart Dice-single, including all intervals. It repeats brain Dice-ensemble calibration entries in heart Dice-ensemble. These suspicious duplications are visible in the PDF.
- The text claims consistent Dice-dropout calibration improvement. Brain box NLL instead increases from 0.62 to 1.14. Heart box ECE increases from 13.20% to 36.79% (pp. 6-7).
- CE does not always give lower ECE than Dice: prostate box ECE is 8.08% versus 5.72%. Whole-volume CE prostate ECE worsens with ensembling, from 2.15% to 2.62% (p. 12).
- Figure 2 plots differ visibly from Table II in some NLL levels. Treat the reported five-model relative NLL reductions as approximate author claims, not reconciled estimates.
- Appendix F trains only ten 3D models per condition but describes M=50 ensembles. It reports CE ensemble ECE 9.23%, worse than single-model 8.25% (p. 21). Ensemble construction is unresolved.

## Interpretation and limits

**Established:** In these MRI experiments, probability averaging often improves overlap, boundaries, and probability scores. The clearest prostate evidence supports that conclusion. Foreground entropy associates with mask quality, including acquisition-shift failures. Correlation does not establish calibrated mask-quality prediction, effective clinical review, or risk reduction at fixed coverage.

**Author-stated limits:** The work prioritizes uncertainty over state-of-the-art accuracy, uses smaller 2D networks, and performs limited tuning. External-domain detection is preliminary, with outliers. The entropy score ignores estimation sample count, spatial relationships, and full multiclass structure. Retraining ensembles is expensive; other modalities and uncertainty sources require study (pp. 8-9).

**Critical assessment:** MRI-only results do not establish dermoscopy transfer. Activation/weighting changes confound a pure loss comparison. Pooled correlations can reflect class/domain differences. Predicted-foreground averaging can miss confidently omitted regions; empty-mask handling is unspecified. No risk-coverage curves, operational rejection threshold, OOD AUROC, reader study, or clinical outcome evaluation appears. Synthetic corruption severity and measured runtime are not tested. Reporting conflicts require restrained wording.

## Project use and citation boundaries

Use the score as one candidate for image-level review on ISIC 2018. Compare deterministic confidence, dropout, and ensembles at matched coverage. Keep calibration, mask accuracy, and retained-image risk separate. Define empty-mask handling and fit calibrators/thresholds on validation data. Evaluate clean and corrupted held-out images and inference cost. These are proposed project decisions, not paper findings.

Safe claims:

1. The study compares CE, Dice, MC dropout, and probability ensembles on three MRI tasks (pp. 3-7).
2. Prostate Dice ensembling improves reported box NLL from 0.74 to 0.15 and volume Dice from 0.88 to 0.90 (p. 7, Table II).
3. The segment score averages foreground-versus-rest entropy over predicted foreground (p. 5, Eq. 7).
4. Dice-ensemble entropy correlates inversely with logit Dice; reported r ranges from -0.92 to -0.77 (p. 8, Fig. 3).
5. The authors describe external-domain detection as preliminary and acknowledge outliers (pp. 8-9).

Do not claim:

- Ensembles or CE improve every calibration metric in every setting.
- Entropy isolates epistemic uncertainty or measures annotator disagreement.
- The study establishes safe image deferral, clinical benefit, or robustness on corrupted ISIC images.

## Literature-review summary (151 words)

Mehrtash et al. examine probability calibration and predictive uncertainty in U-Net-like models for brain, cardiac, and prostate MRI segmentation. They compare cross-entropy and Dice training, MC dropout, and independently trained probability ensembles. Their experiments show that overlap accuracy and probability quality require separate evaluation. For prostate segmentation, a 50-model Dice ensemble improves reported foreground-box NLL from 0.74 to 0.15 and volume Dice from 0.88 to 0.90. The authors also average binary entropy over predicted foreground regions. This score correlates inversely with logit-transformed Dice, with reported correlations from -0.92 to -0.77 across tasks. These findings motivate testing foreground entropy for mask review. However, correlation does not establish selective-review performance at matched coverage. The experiments use MRI rather than dermoscopy and do not test controlled corruption severity. Several local-manuscript tables conflict with general claims, so calibration benefits require metric-specific wording. The proposed ISIC comparison must separately test calibration, retained-mask risk, and computational cost.

## Retained visual evidence

Rendered and inspected: `Mehrtash-2020-Segmentation-Calibration-page-07.png` (main table and ensemble plot), `-page-08.png` (entropy correlations), `-page-12.png` (whole-volume exceptions), and `-page-21.png` (3D inconsistency). Other figures received visual inspection through a temporary contact sheet.
