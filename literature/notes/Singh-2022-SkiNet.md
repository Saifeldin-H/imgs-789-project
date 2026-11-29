# Singh et al. (2022): SkiNet evidence note

## Identity and reading scope

Rajeev Kumar Singh, Rohan Gorantla, Sai Giridhar Rao Allada, and Pratap Narra. **“SkiNet: A deep learning framework for skin lesion diagnosis with uncertainty estimation and explainability.”** *PLOS ONE* 17(10), e0276836, published October 31, 2022. DOI: 10.1371/journal.pone.0276836 (p. 1).

Source: local `literature/papers/Singh-2022-SkiNet.pdf`, 26 pages. PDF and printed page numbers agree. The document has published PLOS formatting. No external version comparison was performed. All pages were read, including captions, discussion, conclusion, and references. Project context came from `proposal/abstract.md`, `literature/reading-order.md`, and `literature/review-latex/README.md`.

Retained visual checks: [entropy equation, p. 8](Singh-2022-SkiNet-page-08.png), [metric equations, p. 13](Singh-2022-SkiNet-page-13.png), [Table 1, p. 14](Singh-2022-SkiNet-page-14.png), [Figures 5–6, p. 15](Singh-2022-SkiNet-page-15.png), and [Table 7, p. 18](Singh-2022-SkiNet-page-18.png).

## Research question and method

SkiNet asks whether segmentation, uncertainty estimation, and saliency explanations can support a two-stage skin-lesion classification pipeline. Its primary endpoint concerns classification, rather than selective acceptance of segmentation masks.

Bayesian MultiResUNet segments the lesion. Bayesian DenseNet-169 classifies the processed image. Algorithm 1 uses a segmentation uncertainty threshold of 0.25. Below that threshold, the classifier receives the segmented image. Otherwise, the classifier receives the original image. A classification threshold of 0.35 triggers a physician’s second opinion. The authors selected both thresholds experimentally to improve performance; no validation selection protocol is specified (pp. 6–7).

MultiResUNet uses multiscale convolution blocks and residual convolution paths between encoder and decoder. Bayesian MultiResUNet adds dropout, with a selected rate of 0.5. The final segmentation layer uses sigmoid activation. Figures 2–4 describe the architecture (pp. 10–12). Classification candidates include ResNet-50, DenseNet-169, VGG19, Xception, and Inception. Bayesian versions were trained for the two strongest classification candidates (pp. 11–12).

### Uncertainty definitions and equations

Equation 1 averages predicted probabilities over B dropout samples:

`μe ≈ (1/B) Σb p(y | x, Wb)`.

Dropout remains active during inference. The authors interpret this procedure as approximate epistemic uncertainty estimation. Equation 2 averages predictions from V augmented inputs with fixed weights. The authors interpret this procedure as aleatoric uncertainty estimation. Equation 3 combines augmentation and active dropout over M iterations (pp. 7–8).

Equation 4 computes predictive entropy of the averaged probability vector:

`φ = −Σn pn log(pn)`.

Entropy measures dispersion across predicted classes. It is not variance across stochastic predictions. Entropy of a dropout-averaged prediction does not isolate epistemic uncertainty. The paper does not calculate a mutual-information decomposition. Likewise, augmentation sensitivity is an operational proxy for data uncertainty, rather than proof of irreducible noise. The combined estimator averages jointly perturbed predictions; it does not add two independent uncertainty components.

Equation 12 applies min–max normalization:

`φnorm = (φ − φmin)/(φmax − φmin)`.

The normalization population and handling of equal extrema are unspecified (p. 13). The paper also omits a reproducible definition for converting pixel uncertainty into the image-level segmentation score. Sampling counts B, V, and M are symbolic; their experimental values are not reported. Test-time transformation distributions and spatial realignment details are also unclear.

## Data, training, and evaluation

Task 1 supplies approximately 2,594 RGB images with reference masks. Images become 224 × 224 using bicubic interpolation and normalization to [0,1]. Task 3 supplies 10,015 images across seven diagnostic classes. Offline augmentation produces 13,302 classification images at 450 × 600. Augmentations include horizontal/vertical flips and rotations between −65° and 65° (p. 6).

Training, validation, and segmentation test counts are not reported. Neither split ratios nor patient/lesion grouping procedures are specified. Table 7 implies 2,661 classification test predictions, because each column sums to that number. This is a derived count, not a documented split protocol. Whether augmentation preceded splitting is unclear; leakage cannot be established or excluded.

Training uses Adam, binary cross-entropy, learning rate 0.001, and an RTX 2080 Ti. Segmentation uses batch size 16 and approximately 70 epochs. Bayesian DenseNet-169 and ResNet-50 use batch sizes 16 and 32, respectively, with approximately 30 epochs (p. 12).

Segmentation metrics are Dice and a reported Jaccard index. Classification metrics include accuracy and classwise F1. The uncertainty evaluation divides classification predictions into correct-certain, correct-uncertain, incorrect-certain, and incorrect-uncertain categories (pp. 12–14).

Equation 13 defines `A = (Lcc + Liu)/N`. This counts correct-certain and incorrect-uncertain predictions as desirable. The authors call A “diagnostic accuracy.” A differs from classification accuracy, calibration error, and error among accepted predictions. Explainability evaluation blurs images, restores salient pixels, and measures classification accuracy on reconstructed images (p. 14).

No deep ensemble comparator, reliability diagram, ECE, Brier score, NLL evaluation, boundary metric, or risk–coverage curve is reported. No controlled corruption-severity experiment or inference runtime comparison appears.

## Numerical findings and evidence limits

**Segmentation:** Table 1 (p. 14) reports the following values. These scores are unitless fractions.

| Model | Dice | Reported Jaccard |
|---|---:|---:|
| U-Net | 0.813 | 0.734 |
| Bayesian U-Net | 0.846 | 0.760 |
| MultiResUNet | 0.844 | 0.759 |
| Bayesian MultiResUNet | 0.852 | 0.767 |

Bayesian MultiResUNet exceeds deterministic MultiResUNet by 0.008 Dice and 0.008 reported Jaccard. Against U-Net, the differences are 0.039 and 0.033. These are within-paper comparisons. Unreported splits, variation across runs, and confidence intervals restrict interpretation.

**Figure 6:** Three segmentation cases show normalized aleatoric/epistemic/combined scores of 0.169/0.239/0.176, 0.452/0.456/0.447, and 0.491/0.580/0.491 (p. 15). Only the first case falls below 0.25 for all estimators. The authors interpret similar combined and aleatoric maps as greater aleatoric influence (pp. 14–15). Three examples do not establish dataset-wide error detection or uncertainty decomposition. Figure 5 provides two qualitative boundary comparisons; no quantitative boundary evaluation accompanies them.

**Classification:** Tables 2–3 report DenseNet-169 accuracy of 86.67% and Bayesian DenseNet-169 accuracy of 87.35% (p. 16). Experiment 5 reports SkiNet accuracy of 88.46%, versus 87.35% for the standalone Bayesian classifier (p. 17). The reported A values are 73.65% and 70.01%. These percentage metrics must not be presented as segmentation scores.

**Uncertain subsets:** Table 5 reports 209 misclassifications among 946 aleatoric-uncertain images, 91/251 epistemic-uncertain images, and 202/1,030 combined-uncertain images (p. 17). These correspond to approximately 22.1%, 36.3%, and 19.6%. Different selected subset sizes prevent interpreting these percentages as matched-coverage superiority. They concern classification, not mask quality.

**Table 7 audit:** Standalone counts are cc=1,602, cu=722, ic=76, iu=261. SkiNet counts are 1,727, 627, 74, and 233 (p. 18). Derived accepted fractions are 63.06% and 67.68%; incorrect fractions among accepted predictions are 4.53% and 4.11%. These unequal-coverage classification points do not provide a segmentation risk–coverage comparison. Standalone accuracy reconstructed from counts is 87.34%, slightly different from the reported 87.35%. SkiNet A reconstructs as 73.66%, versus reported 73.65%.

**Explanations and examples:** Table 6 reports reconstructed-image classification accuracy of 73% for GradCAM/Guided Backprop, 77% for Guided GradCAM, and 84% for XRAI (p. 17). Tables 8–10 show three classification examples: uncertainty changes 0.68→0.30, 0.45→0.04, and 0.34→0.12 (pp. 19–21). These examples illustrate the pipeline; they do not validate clinical benefit.

## Limitations and suspicious claims

### Author-stated qualifications

The authors explicitly call their Bayesian networks approximate because exact neural-network Bayesian inference is intractable (p. 12). They state that dropout can degrade performance, requiring empirical configuration selection (p. 11). They acknowledge correct predictions can remain uncertain because of image noise (pp. 17–18). The conclusion proposes attention-based interpretation as future work (p. 21). No dedicated limitations section addresses split validity or calibration.

### Critical assessment

- **Metric inconsistency:** Equation 11 prints `1 − intersection/union`, which is Jaccard distance, despite the “Jaccard index” label (p. 13). Table 1 treats higher values as better overlap. The implementation is unavailable in the PDF, so retain “reported Jaccard” when citing results.
- **Entropy scale:** The assertion that entropy range depends on Monte Carlo sample count is misleading (p. 13). For fixed class count and logarithm base, entropy has a fixed theoretical bound. Sample count affects the estimate. Min–max normalization does not calibrate probabilities.
- **Reproducibility:** Missing splits, sampling counts, score aggregation, and normalization rules prevent faithful reconstruction. Threshold transfer to another cohort is unsupported.
- **Overinterpretation:** The paper links explanations to generalization and reduced misdiagnosis (pp. 3, 21). No prospective clinician study, external cohort, or controlled OOD test establishes those effects. The McNemar result reported as p=0.000 concerns classification models, not segmentation or calibration (p. 15).

## Relevance and safe citation boundaries

SkiNet provides precedent for an image-level segmentation uncertainty gate in dermoscopy. However, uncertain segmentation causes routing to the original-image classifier, not direct mask deferral to a reviewer. Human review follows the separate classification gate. The IMGS-789 comparison should specify its pixel-to-image score, select thresholds on validation data, and compare retained mask loss at matched coverage. Probability calibration and corruption robustness require separate experiments. SkiNet does not establish either outcome.

Safe claims with locators:

1. SkiNet combines uncertainty-aware segmentation and classification, with separate thresholds of 0.25 and 0.35 (pp. 6–7, Algorithm 1).
2. Its uncertainty score uses entropy of averaged probabilities and min–max normalization (pp. 7–8, Eqs. 1–4; p. 13, Eq. 12).
3. Bayesian MultiResUNet reports Dice 0.852, versus 0.844 for deterministic MultiResUNet, under the paper’s unspecified split (p. 14, Table 1).
4. Figure 6 illustrates segmentation uncertainty maps and image scores for three cases (p. 15).
5. SkiNet reports classification accuracy of 88.46%; its distinct uncertainty-category metric A is 73.65% (p. 17, Experiment 5).

Claims that must NOT be made:

- SkiNet proves calibrated segmentation probabilities or a clean separation of epistemic and aleatoric uncertainty.
- SkiNet proves image-level mask deferral reduces retained segmentation error at matched coverage under corruption.
- SkiNet establishes clinical utility, external generalization, or superiority over deep ensembles.

## Literature-review summary (141 words)

Singh et al. proposed SkiNet, a two-stage dermoscopy framework combining Bayesian MultiResUNet segmentation with Bayesian DenseNet-169 classification. Monte Carlo dropout and test-time augmentation generate repeated predictions, and entropy of their averaged probabilities provides an uncertainty score. An image-level segmentation threshold determines whether classification receives the segmented image or the original image. A separate classification threshold requests a physician’s second opinion. On ISIC 2018 Task 1, Bayesian MultiResUNet achieved reported Dice of 0.852, compared with 0.844 for deterministic MultiResUNet. However, the paper does not specify the segmentation evaluation split or the pixel-to-image uncertainty aggregation. Its uncertainty-category accuracy concerns classification and does not measure probability calibration or retained mask error. Three segmentation examples illustrate uncertainty thresholds without validating mask selection across a test population. SkiNet therefore motivates uncertainty-based routing, while leaving matched-coverage segmentation review, calibration, corruption sensitivity, and computational cost for controlled evaluation.
