# Literature review: uncertainty-aware skin lesion segmentation

**Project:** IMGS-789 Final Project  
**Date:** 15 November 2026  
**Scope:** All nine papers supplied in `Resources/`

## Main conclusion

The papers support uncertainty estimation as a useful research tool, but uncertainty does not automatically identify poor segmentation masks. Three outcomes require separate evaluation: mask accuracy, pixel probability calibration, and image selection for review.

The strongest project rationale is a controlled comparison of deterministic confidence, Monte Carlo (MC) dropout, and deep ensembles. The comparison should measure retained mask error at equal coverage across several image corruptions and severity levels. Computational cost supplies a fourth practical outcome.

Combining U-Net, MC dropout, and calibration does not establish a new method. Existing studies already examine those components, uncertainty thresholds, and some noise experiments. The proposed contribution is an evaluation with a specific decision target. The nine supplied papers support that rationale; they do not establish that the wider literature lacks the same experiment.

## How to use the review

Section 1 provides a connected literature review draft. Sections 2–4 explain the papers, their relationships, and the project implications. Section 5 records citation risks. Section 6 supplies references and links to detailed evidence notes.

One Orca worker read each complete local PDF. Each worker checked important figures or tables and produced an evidence note. The coordinator combined those notes and checked central numerical claims against extracted source passages. All page references below use 1-based local PDF pages. Several PDFs are preprints; findings therefore refer to the supplied versions.

# 1. Integrated literature review draft

## Research problem

Skin lesion segmentation predicts a lesion mask from a dermoscopic image. High average overlap can conceal poor individual masks. Codella et al. illustrate that problem through ISIC 2018 Task 1. Their leading submission achieved mean Jaccard of 0.838, but 9.3% of masks fell below Jaccard 0.65. The challenge assigned zero to masks below that threshold [1, p. 10, Table 1]. These results motivate failure detection in addition to average accuracy. The threshold remains a challenge convention, rather than a validated clinical safety boundary.

The relevant question is whether predictive uncertainty identifies unreliable masks before reference masks become available. A useful review policy must retain lower-error masks at a given review workload. Pixel uncertainty, probability calibration, and image-level selection provide different evidence about that objective.

## Methodological foundations

U-Net combines a contracting path for image context with an expanding path for spatial localization. Skip connections concatenate corresponding feature maps. Ronneberger et al. demonstrate strong microscopy segmentation results with extensive augmentation and limited annotated images [2, pp. 2–7]. Their study supports the segmentation backbone. It does not evaluate uncertainty calibration or image review.

Gal and Ghahramani interpret dropout training as approximate Bayesian inference. MC dropout retains dropout during inference and averages repeated stochastic predictions [3, pp. 2–4]. Variation across predictions can express approximate model disagreement. The approximation does not guarantee calibrated probabilities or a complete description of prediction error.

Deep ensembles provide a complementary method. Lakshminarayanan et al. train independently initialized networks and average their predictive probabilities. Their regression and classification experiments often improve probability scores and express uncertainty on unfamiliar inputs [4, pp. 4–9]. Those findings motivate an ensemble comparator, but do not directly establish performance on lesion masks. Ensembles also require additional training and model storage.

## Evidence from segmentation studies

Czolbe et al. provide the closest foundational comparison on ISIC 2018. They compare deterministic U-Net, a four-member ensemble, MC dropout, and probabilistic U-Net. Pixel entropy associates with prediction error, but MC dropout retains high uncertainty on some correct skin predictions [5, pp. 7–8, Figure 4]. The deterministic model also supplies an uncertainty signal. A comparison therefore needs deterministic confidence as a baseline. Their negative active-learning result concerns selection of training labels. It does not determine whether uncertainty supports review of test masks.

Mehrtash et al. show why segmentation accuracy and probability quality require separate evaluation. In prostate MRI, their Dice-trained ensemble improves reported Dice from 0.88 to 0.90 and foreground-box negative log-likelihood from 0.74 to 0.15. Foreground-box expected calibration error falls from 5.72% to 2.02% [6, p. 7, Table II]. Mean foreground entropy also correlates inversely with logit-transformed Dice across their MRI tasks [6, p. 8, Figure 3]. These findings motivate calibration assessment and candidate image scores. MRI results and correlations do not establish dermoscopic review performance.

Annotation disagreement supplies another uncertainty source. D-LEMA uses multiple lesion annotations to guide spatial reweighting within a five-network ensemble. Equal fusion achieves 72.11% Jaccard against a 68.00% baseline on its ISIC Archive test set [7, p. 6, Table 1]. The ensemble also improves NLL and Brier scores against individual dropout models [7, p. 6, Table 2]. However, proper scoring rules do not isolate calibration. A single-reference experiment cannot reproduce the study's evidence about learning from conflicting annotations.

SkiNet connects uncertainty to an operational pipeline. A segmentation uncertainty threshold determines whether classification receives a segmented image or the original image. A separate classification threshold requests physician review [8, pp. 6–7]. Its Bayesian MultiResUNet reports Dice of 0.852 against 0.844 for deterministic MultiResUNet [8, p. 14, Table 1]. Missing split details and image-score definitions limit reproducibility. Classification routing does not establish retained segmentation risk at equal coverage.

UncerKAN-Mamba broadens the comparison to deterministic uncertainty. A learned head and spline-degree variation provide an uncertainty signal without repeated full-network sampling. The paper reports segmentation, boundary, calibration, pixel-ranking, and runtime results, plus a mild Gaussian-noise experiment [9, pp. 10–18]. Its pixel sparsification analysis removes uncertain pixels within images. That procedure differs from deferring whole masks. Conflicting runtime values and changing uncertainty protocols also limit a single superiority claim.

## Gap and project rationale

Together, the studies support evaluation of uncertainty for a defined decision. The proposed project can test whether image-level uncertainty reduces retained mask loss under noise, blur, contrast reduction, and illumination changes. Methods should use the same held-out images and compare risk at equal coverage. Calibration and score selection require validation data; test data must remain separate.

The contribution is evidence about reliability, workload, and cost under controlled conditions. The experiment cannot establish clinical benefit, full observer uncertainty, or universal robustness. Its results can show when a specific uncertainty method improves mask selection beyond deterministic confidence.

# 2. Paper summaries and important points

## 2.1 Codella et al. — ISIC 2018 Challenge [1]

**Purpose and design.** This challenge report describes lesion segmentation, attribute detection, and disease classification. Task 1 provides 2,594 training images, 100 validation images, and 1,000 test images. Validation and test references were withheld [pp. 2–4].

**Important result.** Thresholded Jaccard assigns zero when an image's IoU is below 0.65. Otherwise, the score retains that image's IoU. The winning submission reports ordinary Jaccard 0.838, thresholded Jaccard 0.802, and failure fraction 0.093. The five leaders have failure fractions of 7.9–9.3% [p. 10, Table 1]. Thus, strong mean overlap coexists with poor masks.

**Interpretation.** Report average overlap and the frequency of poor masks. Do not confuse the reference-based IoU threshold with a prospective uncertainty threshold.

**Limits.** The 0.65 rule approximates disagreement from an earlier annotation study. The report does not evaluate uncertainty-based failure detection. The institutional external-test partition concerns classification, not segmentation. Additional training data were allowed, so the leaderboard does not isolate architecture effects.

**Project use.** Cite the dataset and scoring protocol. A custom split of the 2,594 training images requires a separate description. Its scores are not directly comparable with the official test leaderboard.

![ISIC 2018 challenge segmentation failure fractions](paper-notes/Codella-2019-ISIC-2018-Challenge-page-10.png)

*Source evidence: Codella et al. [1], PDF p. 10, Tables 1–2. Table 1 reports the segmentation results discussed above.*

## 2.2 Ronneberger et al. — U-Net [2]

**Purpose and method.** U-Net targets precise biomedical segmentation with few annotated images. Its encoder extracts context, while its decoder combines upsampled features with corresponding encoder features. Elastic augmentation and cell-border weighting support training [pp. 2–6].

**Important result.** The microscopy experiments report IoU 0.9203 on PhC-U373 and 0.7756 on DIC-HeLa [p. 7, Table 2]. These tasks use 35 and 20 partially annotated training images. The electron-microscopy experiment reports warping error 0.0003529 and averages predictions from seven rotated inputs [p. 6].

**Interpretation.** The paper supplies an architecture reference. Its reported strengths combine architecture, augmentation, loss weighting, and inference choices. The experiments do not isolate every component.

**Limits.** No uncertainty calibration, mask review, or dermoscopy experiment appears. Training dropout does not constitute an MC dropout evaluation. Original U-Net uses unpadded convolutions and feature cropping. A padded model with a pretrained encoder is an adaptation.

**Project use.** Specify the actual encoder, pretraining, padding, loss, dropout placement, and augmentation. Hold those choices consistent across uncertainty comparisons where feasible.

![Original U-Net encoder-decoder architecture](paper-notes/Ronneberger-2015-U-Net-page-02.png)

*Source evidence: Ronneberger et al. [2], PDF p. 2, Figure 1. The original architecture uses unpadded convolutions and feature cropping.*

## 2.3 Gal and Ghahramani — MC Dropout [3]

**Purpose and method.** The paper connects dropout training with approximate variational inference. During inference, repeated dropout masks produce different network outputs. Their average approximates a predictive mean [pp. 2–4].

**Important result.** Dropout obtains the highest displayed mean predictive log-likelihood across ten regression datasets in Table 1. RMSE does not improve uniformly [p. 7]. A rotated MNIST example illustrates uncertainty that a point prediction can conceal [p. 6]. These experiments support the method, rather than a segmentation-specific result.

**Interpretation.** MC dropout approximates Bayesian inference; it does not recover the exact weight posterior. Its Gaussian regression variance includes an observation-noise term. That term cannot be copied directly into binary segmentation probability variance.

**Limits.** The local PDF lacks its cited appendix. The classification uncertainty illustration uses one transformed example. No segmentation calibration or matched-coverage review experiment appears. Repeated passes require additional computation, even when hardware permits parallel execution.

**Project use.** Average sigmoid probabilities across stochastic passes. Validate dropout configuration and pass count. Keep batch-normalization statistics fixed during stochastic inference; activate only the intended dropout layers. This implementation rule is a project recommendation.

![MC dropout predictive inference equations](paper-notes/Gal-2016-MC-Dropout-page-4.png)

*Source evidence: Gal and Ghahramani [3], PDF p. 4. These equations describe approximate predictive inference; they do not validate segmentation calibration.*

## 2.4 Lakshminarayanan et al. — Deep Ensembles [4]

**Purpose and method.** Independently initialized probabilistic networks train on the full dataset. Their predicted probabilities form an equally weighted mixture. Bootstrap resampling is not required in the proposed recipe [pp. 4–5].

**Important result.** On ImageNet, increasing the ensemble from one to five members reduces top-1 error from 22.166% to 19.104%. NLL falls from 0.959 to 0.809 [p. 8, Figure 4]. Regression results also show that improved probability scores need not improve RMSE. Ensembles do not lead every dataset and metric.

**Interpretation.** Independent initialization creates useful diversity without explicit Bayesian posterior inference. Correlated errors can remain because members share data and model design.

**Limits.** The experiments concern regression and classification. Unknown-class inputs differ from corrupted examples of known lesions. Confidence filtering is illustrated without reporting coverage [p. 9, Figure 6]. The result cannot establish superiority at equal review workload.

**Project use.** Use independently trained U-Nets and average probabilities. Record ensemble size, training cost, inference cost, and storage. A small ensemble is a practical comparator; five members are a starting configuration, not an established optimum.

![Deep ensemble ImageNet results and unfamiliar-input uncertainty](paper-notes/Lakshminarayanan-2017-Deep-Ensembles-page-08.png)

*Source evidence: Lakshminarayanan et al. [4], PDF p. 8, Figures 3–5. Figure 4 contains the ImageNet results. Preserve the displayed Brier scaling.*

## 2.5 Czolbe et al. — Is Segmentation Uncertainty Useful? [5]

**Purpose and design.** This study compares deterministic U-Net, four-member ensembles, MC dropout, and probabilistic U-Net. ISIC 2018 supplies one reference per image. LIDC-IDRI supplies multiple lung-nodule annotations. The ISIC split contains 1,500 training, 547 validation, and 547 test images [pp. 5–7].

**Important result.** Pixel entropy associates significantly with error for all methods. MC dropout shows a weaker relationship on skin images because correct predictions can remain uncertain [pp. 7–8, Figure 4]. The paper does not report correlation magnitudes. Probabilistic U-Net best matches the tested lung annotation distribution under generalized energy distance [pp. 8–9]. Entropy-based active learning shows no advantage over random acquisition [pp. 9–11].

**Interpretation.** Error association does not establish decision usefulness. A deterministic probability map can already identify uncertain pixels. Multiple plausible masks and accurate failure detection are separate objectives.

**Limits.** The paper does not evaluate probability calibration, image-level selective review, corruption severity, or runtime. Single annotation availability does not prove that skin boundaries lack ambiguity. Active learning selects training labels; mask review selects predictions for additional attention.

**Project use.** Treat this study as the central comparator. Include deterministic entropy, then test whether stochastic methods improve image-level ranking beyond that baseline.

![Segmentation uncertainty grouped by prediction correctness](paper-notes/Czolbe-2021-Segmentation-Uncertainty-page-7.png)

*Source evidence: Czolbe et al. [5], PDF p. 7, Figure 4. Correct skin predictions can retain high MC dropout entropy.*

## 2.6 Mehrtash et al. — Calibration in Medical Segmentation [6]

**Purpose and method.** The authors compare cross-entropy and Dice training, MC dropout, and probability ensembles in brain, cardiac, and prostate MRI. Their reduced-width 2D U-Net supports ensembles with up to 50 members. MC dropout averages 50 passes [pp. 3–6].

**Important result.** For prostate segmentation, Dice ensembling improves volume Dice from 0.88 to 0.90. Foreground-box NLL falls from 0.74 to 0.15, and ECE falls from 5.72% to 2.02% [p. 7, Table II]. Mean predicted-foreground entropy correlates with logit-transformed Dice at −0.92, −0.78, and −0.77 across the three tasks [p. 8, Figure 3].

**Interpretation.** Segmentation quality, probability quality, and mask-quality ranking require distinct measurements. Foreground entropy provides a candidate image score. The study also reduces background dominance by evaluating dilated foreground regions.

**Limits.** MRI findings do not establish dermoscopy transfer. Calibration benefits vary by task and metric. The local manuscript contains duplicated table entries and contradictory general statements. Correlations pool classes or acquisition domains in some analyses. Predicted-foreground averaging can miss confidently omitted lesions; empty-mask handling is unspecified.

**Project use.** Evaluate calibration globally and within relevant regions. Compare foreground entropy with other aggregation rules. Specify empty-mask behavior before test evaluation. Do not claim that ensembling improves every calibration metric.

![MRI segmentation accuracy and probability-quality comparisons](paper-notes/Mehrtash-2020-Segmentation-Calibration-page-07.png)

*Source evidence: Mehrtash et al. [6], PDF p. 7, Table II and Figure 2. Interpret each task and metric separately; the local manuscript contains reporting conflicts.*

## 2.7 Mirikharaji et al. — D-LEMA [7]

**Purpose and method.** D-LEMA learns from conflicting lesion annotations. Five networks use annotation subsets to guide spatial reweighting of training labels. Each network also predicts Gaussian logit noise. Fusion can use equal, pixel-confidence, or image-confidence weights [pp. 3–5].

**Important result.** Equal fusion raises reported Jaccard from 68.00% to 72.11% on a 2,000-image ISIC Archive test set. Improvements also occur on PH2 and DermoFit [p. 6, Table 1]. The ensemble reports ISIC NLL 0.070 and Brier 0.018, lower than every individual dropout comparator [p. 6, Table 2]. Image-confidence fusion does not uniformly improve on equal fusion.

**Interpretation.** The experiment combines ensemble diversity, annotation reweighting, and learned noise. Its gains cannot be assigned to ordinary ensembling alone. NLL and Brier measure probability quality without isolating calibration.

**Limits.** Reported training-image totals conflict: 2,223 stated images versus 2,233 from annotation-group counts. Annotator identities are unavailable. The ISIC protocol differs from official ISIC 2018 Task 1. Single-reference tests cannot validate the full distribution of acceptable boundaries.

**Project use.** Explain why annotation ambiguity matters. State that a single-reference U-Net comparison does not reproduce D-LEMA. Its image-level uncertainty weights model fusion; it does not defer whole images for review.

![D-LEMA overlap and probability scores across three datasets](paper-notes/Mirikharaji-2021-D-LEMA-page-6.png)

*Source evidence: Mirikharaji et al. [7], PDF p. 6, Tables 1–2. Jaccard percentages and decimal probability scores use different scales.*

## 2.8 Singh et al. — SkiNet [8]

**Purpose and method.** SkiNet combines Bayesian MultiResUNet segmentation with Bayesian DenseNet-169 classification. MC dropout and test-time augmentation generate predictions. Entropy of averaged probabilities supplies a normalized uncertainty score [pp. 6–13].

**Important result.** Bayesian MultiResUNet reports Dice 0.852 against 0.844 for deterministic MultiResUNet [p. 14, Table 1]. A segmentation score below 0.25 permits classification of the segmented image. Otherwise, classification uses the original image. A separate classification score above 0.35 requests physician review [pp. 6–7]. Figure 6 supplies three segmentation examples [p. 15].

**Interpretation.** This paper gives direct dermoscopic precedent for uncertainty-based routing. However, routing a classification input differs from reviewing a segmentation mask. Its reported 88.46% classification accuracy is not a segmentation result.

**Limits.** Segmentation split counts, stochastic sample counts, pixel-to-image aggregation, and normalization population are unspecified. Equation 11 prints Jaccard distance but labels the measure as an index. Min–max normalization is not probability calibration. The uncertainty-category metric counts desirable correctness/uncertainty combinations; it is not ECE or retained-mask risk.

**Project use.** Cite the threshold-based workflow as precedent. Define a reproducible image score and select any threshold on validation data. Do not transfer SkiNet's numeric thresholds to another setup.

![SkiNet segmentation comparisons and example uncertainty maps](paper-notes/Singh-2022-SkiNet-page-15.png)

*Source evidence: Singh et al. [8], PDF p. 15, Figures 5–6. These selected examples do not establish population-level mask-review performance.*

## 2.9 Kutlu and Çolak — UncerKAN-Mamba [9]

**Purpose and method.** The model combines an EfficientNet-B4 encoder, UNet++ decoder, Mamba blocks, and a KAN head. Uncertainty combines a learned component with variation across spline degrees 1–5 [pp. 5–8]. Degree variation measures structural sensitivity; it is not posterior weight sampling.

**Important result.** On a 390-image internal ISIC test set, reported Dice is 0.8958, compared with UNet++ at 0.8956 [pp. 10–11]. Table 8 reports higher Pearson error correlation for KAN, but higher Spearman correlation for ensembles [p. 14]. Table 12 reports median latency of 9.68 ms, versus 136.82 ms for MC dropout and 23.05 ms for three ensemble models [p. 18]. These values apply to the stated GPU protocol.

**Interpretation.** Ranking quality and inference cost can favor different methods. Its pixel sparsification removes uncertain pixels within each image. The analysis does not measure whole-image deferral. The Gaussian-noise experiment uses one mild level and does not establish robustness across severities [pp. 16–17].

**Limits.** Runtime and ECE values conflict across sections. MC dropout configurations change between analyses. The paper reconstructs Table 8 paired bootstrap observations from summary statistics with assumed correlation 0.85 [p. 15]. Those tests cannot recover the observed pairing. Nonsignificant difference tests do not establish statistical equivalence.

**Project use.** Treat this study as evidence that recent work already covers uncertainty, boundary behavior, calibration, noise, and cost. Cite specific tables with their protocols. Do not claim clinical readiness or uniform superiority.

![UncerKAN-Mamba uncertainty comparison with dropout and ensembles](paper-notes/Kutlu-2026-UncerKAN-Mamba-page-14.png)

*Source evidence: Kutlu and Çolak [9], PDF p. 14, Table 8. Pixel uncertainty metrics differ from whole-image review metrics.*

# 3. Synthesis across the papers

## 3.1 Evidence map

| Study | Main evidence | Decision the evidence supports | Remaining project question |
|---|---|---|---|
| Codella [1] | Strong mean overlap coexists with poor masks | Evaluate individual failures | Can confidence identify failures prospectively? |
| U-Net [2] | Effective multiscale segmentation architecture | Select a controlled backbone | How reliable are its probabilities and masks? |
| MC dropout [3] | Approximate Bayesian stochastic inference | Construct an uncertainty comparator | Does stochastic variation improve mask selection? |
| Deep ensembles [4] | Probability averaging and unfamiliar-input uncertainty | Construct an independent-model comparator | Is the gain worth training and inference cost? |
| Czolbe [5] | Pixel entropy associates with error | Retain a deterministic entropy baseline | Does pixel evidence transfer to whole-mask ranking? |
| Mehrtash [6] | MRI calibration and foreground entropy findings | Measure calibration and test image scores | Do the findings transfer to dermoscopy and corruption? |
| D-LEMA [7] | Learning from conflicting annotations | Recognize supervision uncertainty | What can single-reference testing actually establish? |
| SkiNet [8] | Threshold-based segmentation/classification routing | Define an explicit operational decision | Does review reduce retained mask error at equal coverage? |
| UncerKAN-Mamba [9] | Deterministic pixel uncertainty and cost measurements | Compare uncertainty quality with computation | Do whole-image rankings remain useful across corruptions? |

These rows describe different experiments. Their raw Dice, IoU, calibration, and latency values do not form a common leaderboard.

## 3.2 Four distinctions that control the review

**Accuracy versus calibration.** Dice and IoU compare masks with reference masks. Calibration compares stated probabilities with observed frequencies. A model can improve overlap while producing less reliable probabilities. Mehrtash supplies direct motivation for separate measurements [6].

**Calibration versus selection.** Better probability calibration does not guarantee better ranking of poor masks. A score can rank errors well while its numeric values lack a probability interpretation. Evaluate calibration and retained-risk curves independently.

**Pixel selection versus image review.** A boundary heatmap identifies locations. Whole-image review needs one score per mask. Pixel sparsification in UncerKAN-Mamba and pixel correlations in Czolbe do not establish that image ranking [5, 9].

**Model disagreement versus annotation disagreement.** MC dropout and independent models vary predictions. Multiple annotations reveal variation in reference contours. These sources can interact, but a single reference cannot identify the complete observer distribution [5, 7].

## 3.3 Entropy and variance are different quantities

For binary lesion probability at pixel s, average T stochastic probabilities:

\[
\bar p(s)=\frac{1}{T}\sum_{t=1}^{T}p_t(s).
\]

Predictive entropy is

\[
H(s)=-\bar p(s)\log\bar p(s)-[1-\bar p(s)]\log[1-\bar p(s)].
\]

Between-prediction variance is

\[
V(s)=\frac{1}{T}\sum_t[p_t(s)-\bar p(s)]^2.
\]

Identical probabilities of 0.5 give maximum binary entropy and zero between-prediction variance. Thus, entropy of the mean is not model disagreement. A deterministic network can supply entropy but has no stochastic between-pass variance.

A related quantity is entropy of the mean minus mean sample entropy. That quantity measures disagreement under the sampling interpretation. Such an interpretation depends on the model approximation. None of these quantities automatically isolates the physical cause of uncertainty.

Logarithm base changes entropy units. Base two gives a binary maximum of one bit; natural logarithms give a maximum of ln(2). Raw thresholds require consistent definitions and units.

## 3.4 Why image-score aggregation matters

Mean entropy over every pixel can be dominated by background. Summed entropy can increase with image size or uncertain-region area. Predicted-foreground entropy can overlook confident omissions. Boundary entropy requires a predicted boundary, rather than a reference boundary, at inference.

Therefore, define candidate image scores before test evaluation. A small comparison can include mean image entropy, predicted-foreground entropy, and a high-entropy pixel quantile. Use a deterministic entropy comparator with the same aggregation. For stochastic methods, compare entropy and variance separately. Validation data should determine score selection and empty-mask handling.

Do not normalize scores using the complete test cohort. Such normalization can change thresholds when the cohort changes. Fit normalization parameters on validation data if the selected score needs normalization.

# 4. Project rationale and evaluation plan

The following choices are recommendations for the project, rather than findings from the papers.

## 4.1 Review question and bounded contribution

**Question:** At equal retained-image coverage, do MC dropout or deep ensembles reduce mean mask error beyond deterministic confidence under controlled dermoscopic corruption?

**Secondary questions:** Does calibration improve probability quality? Does calibration also change image ranking? Which gains remain across corruption types and severities? What computation does each method require?

**Defensible contribution:** A reproducible comparison of mask accuracy, probability calibration, selective review, and cost under a fixed protocol.

**Unsupported contribution:** A new Bayesian segmentation architecture, the first uncertainty-aware lesion model, or proven clinical referral safety.

The supplied collection supports a project rationale. A claim of literature-wide novelty requires a separate search beyond these nine papers.

## 4.2 Controlled comparison

| Component | Proposed control |
|---|---|
| Data | Fixed train, validation, and test partitions; group by patient or lesion where identifiers permit |
| Backbone | Same documented U-Net adaptation, input size, pretraining, loss, and augmentation |
| Deterministic comparator | Probability mask plus entropy/confidence ranking |
| MC dropout | Documented dropout training and placement; validation-selected pass count |
| Ensemble | Independently trained members; probability averaging; documented model count |
| Calibration | Fit on validation data; record the probability or logit transformation and its order relative to averaging |
| Corruption | Same held-out images across noise, blur, contrast, and illumination conditions; explicit severity and random seeds |
| Thresholds | Validation-defined where a fixed deployment threshold is evaluated |
| Cost | Same hardware, precision, image size, batch size, synchronization, and timing scope |

Do not inject dropout only after deterministic training and assume the result represents trained MC dropout. Preserve batch-normalization behavior during stochastic inference. Keep an untouched test set throughout score and calibration selection.

Apply appearance corruptions without changing mask geometry. Report clipping, intensity scale, and parameter units. These details affect corruption severity and reproducibility.

## 4.3 Outcomes

**Mask accuracy:** Report Dice, IoU, and a defined boundary metric. HD95 needs units; boundary F-score needs a tolerance. Include failure frequency below IoU 0.65 as the challenge-based secondary outcome.

**Probability quality:** Report NLL, binary Brier score, ECE, and reliability diagrams. State binning, probability conventions, and weighting. Separate whole-image results from a defined region analysis to expose background dominance. Reference-based regions can support retrospective evaluation; they cannot supply deployment scores.

**Selective review:** Let L_i = 1 − Dice_i. Rank images by an uncertainty score, with lower scores retained first. For k retained images out of N:

\[
C_k=\frac{k}{N},\qquad R_k=\frac{1}{k}\sum_{i\in A_k}L_i.
\]

Here, C is coverage and R is retained risk. A useful method lowers R at the same C. Report risk–coverage curves and a stated area calculation. Add reference-based oracle ranking and random ranking as explanatory bounds and baselines. The oracle requires known mask losses and cannot operate prospectively.

Evaluate a small set of validation-defined coverage targets. Also report retained failure frequency if poor-mask screening is a practical objective. Specify tie handling. Full-coverage risk reflects segmentation quality; lower-coverage behavior also reflects selection quality.

Coverage-based curves describe ranking retrospectively. A fixed uncertainty threshold represents a different deployment policy: coverage can change under corruption. Report that change when testing threshold transfer.

**Computation:** Report training time, inference latency, model storage, and peak memory where available. State whether preprocessing, probability aggregation, calibration, and score calculation are included. Repeated passes and ensemble models require distinct accounting.

## 4.4 Uncertainty in the comparison

Use paired image-level comparisons because methods process the same images. Bootstrap image identities, or patient groups where available, rather than treating pixels as independent samples. Retain all corruption versions of an image within its resampled group when pooling conditions.

Confidence intervals across test images describe image-sampling uncertainty. They do not replace variation across independent training seeds. A small number of repeated training runs can expose that additional source of variation if resources permit.

Fit a calibrator on clean validation data when testing transfer from clean conditions. If calibration uses corrupted validation data, label that comparison separately. Do not use corrupted test labels to adapt the calibrator.

## 4.5 Limits of the proposed experiment

Synthetic corruption does not reproduce every device, acquisition, skin-tone, or clinical shift. One reference mask does not measure all plausible contours. Good ranking does not prove that clinicians benefit from the score. A retrospective comparison cannot establish diagnosis improvement or clinical safety.

These limits preserve a clear, achievable scope: identify when a method improves review decisions under a documented experimental protocol.

# 5. Citation and interpretation cautions

| Paper | Material caution | Safe treatment |
|---|---|---|
| Codella [1] | Abstract wording about failures above 10% differs from the five listed leaders | Cite Table 1: 7.9–9.3% for those five submissions |
| U-Net [2] | Printed weighted log-probability objective lacks the negative sign expected for minimization | Describe the architecture; explain the sign if reproducing the objective |
| Gal [3] | Local appendix absent; standard-error and standard-deviation wording conflicts | Cite the displayed means; avoid unsupported significance or precision claims |
| Deep ensembles [4] | ImageNet Brier values use class normalization and a displayed ×10⁻³ scale | Preserve both normalizations; omit raw cross-paper Brier comparisons |
| Czolbe [5] | Statistical significance lacks reported correlation magnitudes | State association without inventing effect size or review performance |
| Mehrtash [6] | Repeated table entries, metric exceptions, and an unresolved appendix ensemble count | Use specific task/metric findings; avoid universal calibration claims |
| D-LEMA [7] | Training counts conflict; image weighting is fusion rather than rejection | Preserve the count uncertainty and distinguish the decision |
| SkiNet [8] | Split and aggregation details absent; printed Jaccard equation conflicts with its label | Prefer reported Dice and explicit routing behavior |
| UncerKAN-Mamba [9] | Conflicting ECE/runtime values, changing dropout protocols, and synthesized pairing | Attribute values to a named table; avoid universal superiority and original-data significance claims |

These cautions concern the supplied files. Final publisher versions, supplements, and code could resolve some points. No such resolution is assumed here.

# 6. References and detailed evidence

The original BibTeX keys remain unchanged below. Detailed notes include numerical findings, evidence locations, author-stated limitations, critical assessments, and claims to avoid. Retained source-page images accompany the notes.

1. **Codella, N., et al. (2019).** *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).* Local arXiv:1902.03368v2. Key: `codella2019isic`. [Detailed evidence](paper-notes/Codella-2019-ISIC-2018-Challenge.md).
2. **Ronneberger, O., Fischer, P., and Brox, T. (2015).** *U-Net: Convolutional Networks for Biomedical Image Segmentation.* Local arXiv:1505.04597v1. Project bibliography identifies MICCAI 2015. Key: `ronneberger2015unet`. [Detailed evidence](paper-notes/Ronneberger-2015-U-Net.md).
3. **Gal, Y., and Ghahramani, Z. (2016).** *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML, volume 48. Key: `gal2016dropout`. [Detailed evidence](paper-notes/Gal-2016-MC-Dropout.md).
4. **Lakshminarayanan, B., Pritzel, A., and Blundell, C. (2017).** *Simple and Scalable Predictive Uncertainty Estimation Using Deep Ensembles.* NIPS 2017. Key: `lakshminarayanan2017ensembles`. [Detailed evidence](paper-notes/Lakshminarayanan-2017-Deep-Ensembles.md).
5. **Czolbe, S., Arnavaz, K., Krause, O., and Feragen, A. (2021).** *Is Segmentation Uncertainty Useful?* Local arXiv:2103.16265v1. Project bibliography identifies IPMI 2021. Key: `czolbe2021useful`. [Detailed evidence](paper-notes/Czolbe-2021-Segmentation-Uncertainty.md).
6. **Mehrtash, A., Wells, W. M. III, Tempany, C. M., Abolmaesumi, P., and Kapur, T. (2020).** *Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation.* Local arXiv:1911.13273v2. Project bibliography identifies IEEE TMI 2020. Key: `mehrtash2020calibration`. [Detailed evidence](paper-notes/Mehrtash-2020-Segmentation-Calibration.md).
7. **Mirikharaji, Z., Abhishek, K., Izadi, S., and Hamarneh, G. (2021).** *D-LEMA: Deep Learning Ensembles From Multiple Annotations – Application to Skin Lesion Segmentation.* CVPR Workshops accepted open-access version. Key: `mirikharaji2021dlema`. [Detailed evidence](paper-notes/Mirikharaji-2021-D-LEMA.md).
8. **Singh, R. K., Gorantla, R., Allada, S. G. R., and Narra, P. (2022).** *SkiNet: A Deep Learning Framework for Skin Lesion Diagnosis With Uncertainty Estimation and Explainability.* PLOS ONE 17(10), e0276836. DOI: 10.1371/journal.pone.0276836. Key: `singh2022skinet`. [Detailed evidence](paper-notes/Singh-2022-SkiNet.md).
9. **Kutlu, H., and Çolak, C. (2026).** *UncerKAN-Mamba: A Clinically Robust, Transparent, and Explainable AI Framework for Low-Latency Skin Lesion Segmentation With Deterministic Single-Pass Uncertainty Estimation.* Machine Learning and Knowledge Extraction 8, article 153. DOI: 10.3390/make8060153. Key: `kutlu2026uncerkan`. [Detailed evidence](paper-notes/Kutlu-2026-UncerKAN-Mamba.md).

## Source and artifact record

- Original PDFs: `Resources/` in the IMGS-789 Final project folder.
- Project context: `Project - main.md`, `reading order.md`, and `Literature-Review/README.md`.
- Proposal context: `Artifacts/IMGS789_Project_Proposal_Saifeldin_Hassan.pdf`.
- Main document: `Artifacts/literature-review.md`.
- Detailed notes and retained source images: the adjacent `paper-notes/` directory.
- The LaTeX template and the original bibliography remain unchanged.

The integrated draft is a starting text for the course review. It has not been typeset or verified against the template's two-page body limit.
