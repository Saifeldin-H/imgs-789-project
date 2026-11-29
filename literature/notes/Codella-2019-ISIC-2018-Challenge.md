# Codella et al.: ISIC 2018 challenge evidence note

## Identity and evidence scope

**Authors:** Noel Codella, Veronica Rotemberg, Philipp Tschandl, M. Emre Celebi, Stephen Dusza, David Gutman, Brian Helba, Aadi Kalloo, Konstantinos Liopyris, Michael Marchetti, Harald Kittler, and Allan Halpern.

**Title:** *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).* **Local version:** arXiv:1902.03368v2, dated 29 March 2019 on PDF page 1. The challenge occurred at MICCAI 2018 in Granada. Treat the supplied file as an arXiv challenge report; publication venue details beyond that are not established here.

**Source:** `literature/papers/Codella-2019-ISIC-2018-Challenge.pdf`. All 12 pages were read, including references, supplementary tables, plots, and captions. PDF page numbers match printed numbers from page 2 onward. Page 1 has no printed page number. No external source was used.

Visual evidence: [page 5, metric comparison](Codella-2019-ISIC-2018-Challenge-page-05.png) and [page 10, Tables 1–2](Codella-2019-ISIC-2018-Challenge-page-10.png).

## Research question and study design

The report asks how challenge evaluation can expose segmentation failures and differences in classification generalization. It describes three tasks: lesion segmentation, dermoscopic attribute detection, and disease classification. The main contribution concerns evaluation protocols, rather than a proposed network or uncertainty estimator (pp. 2–4, Sections 2.1–2.3).

Participants submitted predictions and four-page method descriptions. Tasks could share data or analytics. Additional dermoscopic data were permitted with mandatory metadata disclosure. ImageNet-type pretraining required manuscript disclosure, without a separate metadata field (p. 2, Section 2). Therefore, leaderboard results do not constitute a controlled architecture comparison.

## Data, splits, and comparators

| Task | Training | Validation | Test | Evaluation |
|---|---:|---:|---:|---|
| 1: lesion segmentation | 2,594 images with masks | 100 images | 1,000 images | Mean thresholded Jaccard; ordinary Jaccard and failure rate also analyzed |
| 2: five attributes | 2,594 images; 12,970 masks | 100 images | 1,000 images | Dataset-pooled Jaccard |
| 3: seven diagnoses | 10,015 images | 193 images | 1,512 images | Balanced accuracy; accuracy and disease-specific AUC also analyzed |

Counts come from pp. 2–4, Sections 2.1–2.3. Validation and test reference labels were withheld. Task 1 patient-level separation, duplicate handling, lesion-level grouping, mask creation details, and diagnostic subgroup sizes are not reported here. No inference-time probability threshold for converting predictions into binary masks is specified.

Only Task 3 has an explicitly described institutional test partition: 1,196 internal images from sources consistent with training in Austria and Australia. Its 316 external images came from Turkey, New Zealand, Sweden, and Argentina (p. 4, Section 2.3). Do not assign these partitions to segmentation.

Comparators comprise challenge submissions and alternative scoring rules. The report does not isolate deterministic U-Net, MC dropout, or deep ensembles. It gives no controlled training budget or uncertainty-computation comparison.

## Metrics and uncertainty definitions

For a predicted lesion set \(P_i\) and reference set \(G_i\), ordinary Jaccard is intersection over union:

\[
J_i=\frac{|P_i\cap G_i|}{|P_i\cup G_i|}.
\]

The following equations formalize the prose protocol; the paper does not print them:

\[
TJ_i=\begin{cases}0,&J_i<0.65,\\J_i,&J_i\geq0.65,\end{cases}
\quad \overline{TJ}=\frac1N\sum_i TJ_i,
\quad F=\frac1N\sum_i\mathbf1[J_i<0.65].
\]

Thresholded Jaccard retains the original score above the threshold. It is neither a binary success rate nor Jaccard calculated after pooling pixels. Equality at 0.65 is retained under the stated “below” rule (p. 3, Section 2.1).

The threshold derives from previously reported agreement among three experts on 100 images from the 2016 challenge. Agreement values were 0.743, 0.754, and 0.861; their mean was 0.786 and range 0.118. Authors rounded the lowest agreement to 0.75 and subtracted a rounded range of 0.10. The resulting 0.65 threshold approximates unusually poor agreement. It does not measure each ISIC 2018 image's annotation distribution.

Task 2 instead pools TP, FP, and FN across the dataset. The authors use pooling because an absent attribute can make individual-image Jaccard undefined (p. 3, Section 2.2). Task 3 balanced accuracy means average class recall after a mutually exclusive classification decision (p. 4, Section 2.3).

**Uncertainty scope:** No predictive entropy, stochastic prediction variance, epistemic/aleatoric decomposition, probability calibration measure, or image-level deferral score is evaluated. Annotator variability concerns reference ambiguity. It is not an estimated posterior uncertainty distribution. Failure rate uses known reference masks after prediction; it is not prospective detection of unreliable masks. Thresholded Jaccard is an outcome metric, not a confidence threshold. No risk–coverage experiment appears.

## Numerical findings and what they establish

**Segmentation:** Section 3.1 reports 112 submissions and a winning thresholded Jaccard of 0.802 (p. 4). Table 1 provides the precise leading results (p. 10):

| Rank | Failure fraction | Thresholded Jaccard | Mean Jaccard |
|---|---:|---:|---:|
| 1 | 0.093 | 0.802 | 0.838 |
| 2 | 0.079 | 0.801 | 0.838 |
| 3 | 0.083 | 0.799 | 0.834 |
| 4 | 0.085 | 0.798 | 0.838 |
| 5 | 0.084 | 0.796 | 0.837 |

Thus, high mean overlap coexists with substantial failure fractions. All five listed leaders fail on **7.9–9.3%**, rather than over 10%, of test images. The winner has a higher failure fraction than the runner-up. Thresholded Jaccard still balances failure frequency against overlap among retained nonzero scores.

For the winner, melanoma failure fraction is 0.095, seborrheic keratosis 0.310, and benign nevi 0.066. Corresponding mean Jaccard values are 0.832, 0.698, and 0.856 (p. 10, Table 1). Across the five leaders, seborrheic-keratosis failure fractions range from 0.195 to 0.310. Supplementary Figure 5 shows disease-stratified distributions across submissions (p. 9). Subgroup counts are absent, so subgroup precision cannot be assessed.

The metric-comparison plot shows fitted slopes of −0.8857 for thresholded Jaccard and −0.5686 for Jaccard against failure fraction. Respective \(R^2\) values are 0.9753 and 0.9703 (p. 5, upper Figure 2A). Both measures correlate strongly with failures. The steeper thresholded score reflects stronger penalties. The rank plot shows changes in participant ordering (same page, Figure 2B). Neither plot establishes clinical utility.

**Other tasks:** Attribute detection had 26 submissions and a reported best average score of 0.473 (p. 5, Section 3.2). The methods specify dataset-pooled counting; “average” aggregation across attributes is not fully detailed. These scores are not comparable to Task 1 image-averaged scores.

Classification had 141 submissions and best balanced accuracy 0.885 (p. 6, Section 3.3). Table 2 reports the winner's internal balanced accuracy as 0.875 and external balanced accuracy as 0.925 (p. 10). The report observes that many submissions perform worse externally, while some leaders do not. Figures on pp. 6–7 display differences in generalization and ranking. Supplementary Figure 6 contains disease-specific ROC curves for 12 leading submissions (p. 11). Figure 7 shows disease-specific AUC distributions (p. 12). These are classification findings, not segmentation robustness results.

## Limitations and source cautions

**Author-stated:** Multiple annotators and annotation systems per image would support a better comparison against observer variability. The authors consider the required manual work infeasible (p. 3). They propose thresholding as an approximation. They also suggest poor attribute agreement as a possible explanation for weak attribute results (p. 5). They do not test that causal explanation here.

**Critical assessment:**

- The 0.65 cutoff is a heuristic from another challenge sample. It is not an independently validated clinical failure threshold.
- The abstract says top algorithms fail on over 10% “on average” (p. 1). Table 1 shows every listed leader below 10%. Use table-specific wording.
- Participant counts conflict: the abstract lists 115/25/159, whereas results list 112/26/141. The latter sum to 279; discussion reports 299 (p. 7).
- Figure numbers repeat. Page 4 and page 5 both have Figure 2. Pages 6–7 contain several Figure 4 captions. Some text references mismatch. Always cite page and panel.
- Page 5 says the correlation slope is closer to 1, although plotted slopes are negative. Interpret magnitude near one, without repeating the sign error.
- The page 5 failure axis says “% Failure” but runs from zero to one. Table 1 uses fractions. For example, 0.093 means 9.3%.
- No uncertainty intervals, calibration results, corruption tests, prospective review experiment, or clinical outcome analysis support the central segmentation findings.

## Relevance to the proposed project

Use this paper to define the ISIC 2018 Task 1 protocol and motivate explicit reporting of poor masks. Report ordinary Dice/IoU separately from thresholded Jaccard and the fraction below 0.65. Label 0.65 as the challenge convention.

The proposed project must test whether uncertainty identifies those failures before reference masks are available. Probability calibration, pixel uncertainty, and image-level review remain separate outcomes. Compare retained mask loss at equal coverage under clean and corrupted images. Those experiments extend beyond this report; the report does not establish their results. A custom held-out split cannot support a raw leaderboard comparison against the official 1,000-image test set.

## Claims safe to cite

1. ISIC 2018 Task 1 provided 2,594 training, 100 validation, and 1,000 test images (p. 2, Section 2.1).
2. Thresholded Jaccard assigns zero to masks with IoU below 0.65 (p. 3, Section 2.1).
3. The winning submission achieved mean Jaccard 0.838, thresholded Jaccard 0.802, and failure fraction 0.093 (p. 10, Table 1).
4. The five leading submissions had overall failure fractions of 0.079–0.093 despite mean Jaccard of 0.834–0.838 (p. 10, Table 1).
5. The explicit internal/external institutional partition belongs to disease classification (p. 4, Section 2.3).

## Claims that must not be made

- “Every top segmentation method failed on more than 10% of images.” Table 1 contradicts that statement.
- “The challenge proved MC dropout or ensembles improve calibration, corruption robustness, or image-level review.” Those comparisons are absent.
- “IoU ≥0.65 establishes clinical safety or captures per-image annotator uncertainty.” The threshold is an evaluation approximation.

## Literature-review summary (145 words)

Codella et al. describe the ISIC 2018 challenge and introduce thresholded Jaccard for lesion segmentation. Task 1 provided 2,594 training images, 100 validation images, and 1,000 test images. The metric assigns zero to segmentations with Jaccard below 0.65 and otherwise retains their overlap score. The threshold approximates unacceptable disagreement using earlier interobserver measurements, rather than multiple annotations for each test image. The leading submission achieved mean Jaccard 0.838 and thresholded Jaccard 0.802, with 9.3% of test masks below the threshold. Across the five leaders, failure fractions ranged from 7.9% to 9.3%. These results show why average overlap alone can obscure poor individual masks. However, the report does not estimate predictive uncertainty, assess probability calibration, or test selective review. It therefore supports the proposed project's dataset description and failure definition, while leaving uncertainty-based identification of poor masks under controlled image corruption as a separate empirical question.
