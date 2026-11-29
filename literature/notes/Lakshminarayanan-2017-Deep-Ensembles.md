# Lakshminarayanan et al. (2017): Deep Ensembles

## Identity, scope, and local evidence

**Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell.** “Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.” *31st Conference on Neural Information Processing Systems (NIPS 2017)*, Long Beach, California. The authors list DeepMind as their affiliation (PDF p. 1). Proceedings volume, proceedings page range, and DOI are not stated in this local file.

**Source:** `literature/papers/Lakshminarayanan-2017-Deep-Ensembles.pdf`. All 12 PDF pages were read, including captions, Table 1, the Figure 4 numerical table, discussion, and references. PDF page numbers match printed numbers on pp. 2–12; the first page has no printed number. No external source supplied evidence.

**Version caveat:** This file contains nine substantive pages and three reference pages. Referenced Appendices A and B, Table 2, and Figures 10–12 are absent. Their results cannot be verified here. Section 3.4 calls the ImageNet results “Table 4,” but the displayed numerical table has the caption **Figure 4** (pp. 7–8). Retained visual evidence: `Lakshminarayanan-2017-Deep-Ensembles-page-06.png`, `...-page-08.png`, and `...-page-09.png` in this directory.

## Research question

Can independently trained probabilistic neural networks provide useful predictive uncertainty without Bayesian weight inference? The paper tests predictive probability quality, accuracy, and uncertainty on unfamiliar classes. The experiments concern regression and image classification, not segmentation or clinical decisions (pp. 1–2, 5–9).

## Method and uncertainty definitions

Each network predicts a conditional distribution. Members use the full training dataset, independent parameter initialization, and shuffled training examples. Bootstrap sampling is unnecessary in their recipe and worsened their experiments (p. 4, §2.4). Members do not share weights. The recommended ensemble size is five (p. 5, Algorithm 1).

For classification, the ensemble averages **probabilities**, not logits or hard labels:

\[
p_E(y\mid x)=\frac1M\sum_{m=1}^{M}p_{\theta_m}(y\mid x).
\]

Cross-entropy training minimizes negative log likelihood (NLL). The paper also discusses the Brier score as a proper scoring rule (pp. 3, 5). A proper score favors the true conditional distribution in expectation. Finite training, limited models, and distribution shift still prevent a calibration guarantee.

For regression, each member predicts a mean and positive variance. The Gaussian NLL is

\[
\ell_m=\tfrac12\log\sigma_m^2(x)+\frac{(y-\mu_m(x))^2}{2\sigma_m^2(x)}+C.
\]

Softplus ensures positive variance, with a small added floor for stability (p. 3, Eq. 1 and footnote 2). The loss balances residual fit against predicted spread. The ensemble forms a Gaussian mixture. For convenient quantiles and predictive probabilities, the authors approximate the mixture with a Gaussian that matches its moments:

\[
\mu_E=\frac1M\sum_m\mu_m,\qquad
\sigma_E^2=\frac1M\sum_m\sigma_m^2+
\frac1M\sum_m(\mu_m-\mu_E)^2.
\]

The first term represents average conditional variance; the second represents disagreement between predicted means (p. 5, §2.4). These terms support aleatoric-like and epistemic-like interpretations. They do not prove that either source is separately identifiable or correctly estimated. The authors describe target ambiguity and model uncertainty qualitatively in §4 (p. 9).

Optional adversarial training adds the original loss and the loss for
\(x'=x+\epsilon\operatorname{sign}(\nabla_x\ell)\).
The default perturbation is 1% of each feature’s training range (pp. 4–5). The purpose is local predictive smoothness. This procedure differs from testing Gaussian noise, blur, or illumination corruption.

For unknown-class classification, the authors examine **predictive entropy** of the averaged distribution (pp. 7–8). In standard notation, \(H[p_E]=-\sum_k p_E(k)\log p_E(k)\). Entropy describes overall categorical uncertainty; it is not regression variance or a pure epistemic measure. Footnote 9 defines disagreement as \(\sum_m\mathrm{KL}(p_m\|p_E)\), without division by \(M\) (p. 7). Dividing that quantity by \(M\) gives \(H[p_E]-M^{-1}\sum_mH[p_m]\). This identity is an explanatory derivation, not a reported uncertainty decomposition experiment.

## Data, splits, and comparators

- **Toy regression:** 20 training examples, \(y=x^3+\varepsilon\), with \(\varepsilon\sim\mathcal N(0,3^2)\). Figure 1 compares five MSE-trained networks, one NLL-trained network, adversarial training, and a five-member probabilistic ensemble (pp. 5–6).
- **Ten regression benchmarks:** Boston housing, Concrete, Energy, Kin8nm, Naval propulsion plant, Power plant, Protein, Wine, Yacht, and Year Prediction MSD. The paper reports 20 train–test folds per dataset, except Protein with five and Year Prediction MSD with one split. Dataset sample counts, split fractions, and validation counts are not supplied locally (p. 6, §3.3).
- **Regression architecture:** one ReLU hidden layer, 50 units for smaller datasets and 100 for Protein and Year Prediction MSD. Training uses 40 epochs and five ensemble members. PBP and MC-dropout results come from the respective earlier papers, rather than fresh common-code replications (p. 6).
- **MNIST/SVHN:** MNIST uses three hidden layers, 200 units each, ReLU, and batch normalization. MC dropout uses rate 0.1 after nonlinearities; rate 0.5 performed worse. SVHN uses a VGG-style CNN. Exact sample counts and validation protocols are not reported here. MNIST’s standard train/test split is identified (pp. 6–7).
- **ImageNet:** ILSVRC-2012 with Inception and single-crop evaluation. The paper varies ensemble size without adversarial training because of computational constraints. Evaluation sample counts and model-training details are not supplied (p. 7).
- **Unknown classes:** MNIST to NotMNIST test examples; SVHN to CIFAR-10 test examples; ImageNet dogs as known classes and non-dogs as unknown classes. Counts and mixture proportions are not stated. SVHN/CIFAR-10 images have dimensions 32 × 32 × 3 (pp. 7–8).

Figure 2 compares plain ensembles, random-direction augmentation, adversarial augmentation, and MC dropout. Its horizontal axis compares member count with stochastic dropout sample count. Equal counts do not imply equal training resources. The general setup specifies Adam, batch size 100, and learning rate 0.1 unless otherwise stated (p. 5).

## Metrics and precise findings

NLL evaluates predictive distributions; lower values are better. Regression also uses RMSE. Classification uses error rate and Brier score:

\[
\mathrm{BS}=K^{-1}\sum_{k=1}^{K}(t_k-p_E(k))^2.
\]

This **class-normalized** definition matters when comparing scales. NLL and Brier combine several aspects of probability quality; neither isolates calibration error. No ECE or reliability diagram appears in the available main paper.

**Regression:** Table 1 (p. 6) shows an important accuracy/probability distinction. On Energy, ensemble NLL is **1.38 ± 0.22**, versus **1.99 ± 0.09** for MC dropout. Ensemble RMSE is worse: **2.09 ± 0.29**, versus **1.66 ± 0.19**. On Yacht, ensemble NLL is **1.18 ± 0.21**, versus **1.55 ± 0.12**; RMSE is **1.58 ± 0.48**, versus **1.11 ± 0.38**. The displayed ± quantities are not explicitly defined locally. Do not label them confidence intervals or standard errors.

Ensembles do not win every NLL comparison: Concrete gives **3.06 ± 0.18**, versus dropout’s **3.04 ± 0.09**; Wine gives **0.94 ± 0.12**, versus **0.93 ± 0.06** (Table 1). Negative continuous-density NLL values elsewhere in the table are mathematically possible. Rounded Naval RMSE **0.00 ± 0.00** does not establish zero error.

**ImageNet:** Figure 4’s table (p. 8) reports the following single-crop results:

| Members | Top-1 error (%) | Top-5 error (%) | NLL | Brier, displayed ×10⁻³ |
|---|---:|---:|---:|---:|
| 1 | 22.166 | 6.129 | 0.959 | 0.317 |
| 5 | 19.104 | 4.637 | 0.809 | 0.280 |
| 10 | 18.675 | 4.364 | 0.789 | 0.275 |

The Brier heading includes **×10⁻³**, confirmed visually. Thus the first displayed value denotes 0.000317, consistent with class normalization. Reporting 0.317 as the unscaled Brier score would misrepresent the table.

**Unfamiliar classes:** Figures 3 and 5 (p. 8) show greater entropy for unfamiliar examples as ensemble size increases. Dropout retains a low-entropy mode for some unfamiliar inputs. These are distribution plots, without AUROC, detection thresholds, or uncertainty intervals.

**Selective prediction:** Figure 6 (p. 9) retains examples when maximum class probability exceeds a threshold. At threshold 0.9, ensemble variants reach approximately **85–89% accuracy**, versus approximately **49%** for dropout. These are visual estimates, not tabulated measurements. Coverage is absent. The result supports a classification selection example, not superiority at matched coverage.

## Limits and project relevance

**Author-stated:** Gaussian outputs can be too restrictive; maximum-likelihood mean/variance fitting can overfit (p. 3). Adversarial training gives inconsistent additional benefit (pp. 7, 9). Ensembles require \(M\) times the parameters; distillation and shared-parameter variants remain future directions (p. 9). ImageNet computational limits restrict the comparison (p. 7).

**Critical assessment:** Missing appendices and sample counts limit reproducibility. Classification curves lack repeated-run uncertainty. Proper-score improvements alone do not establish calibration under every shift. Unknown categories differ from corrupted images of known lesions. Shared training data can yield correlated errors despite independent initialization. The paper supplies no U-Net, ISIC, segmentation, annotation-disagreement, or clinical-utility evidence.

For this project, the paper supports an independently initialized U-Net ensemble with probability averaging and explicit computational accounting. Treat five members as a starting configuration, not an optimal size. Evaluate probability calibration separately from Dice and boundary errors. Pixel entropy or member variance requires a defined aggregation before image-level review. Compare retained mask loss at matched coverage, with thresholds and calibration fitted on validation data. Figure 6 motivates that decision experiment but does not perform it.

## Claims safe to cite

1. Independent networks trained on the full dataset can form an equally weighted probability ensemble (pp. 4–5, §2.4).
2. Learned regression variance plus ensemble disagreement contributes to total predictive variance (pp. 3, 5).
3. ImageNet error, NLL, and normalized Brier score improve across the reported ensemble sizes (p. 8, Figure 4).
4. The reported unfamiliar-class experiments show higher ensemble uncertainty than MC dropout for many unfamiliar examples (pp. 7–8, Figures 3 and 5).
5. Confidence filtering improves classification accuracy in the mixed MNIST/NotMNIST example; coverage is not reported (p. 9, Figure 6).

## Claims that must not be made

- Deep ensembles guarantee calibrated probabilities or outperform MC dropout on every task and metric.
- The paper proves improved ISIC mask review, corruption robustness, or clinical safety.
- Predictive entropy isolates epistemic uncertainty, or Figure 6 proves lower risk at matched coverage.

## Literature-review summary (135 words)

Lakshminarayanan et al. propose deep ensembles as a practical non-Bayesian method for predictive uncertainty estimation. Independently initialized probabilistic networks use the same training data, and their predicted probabilities are averaged. Regression networks additionally learn conditional variance through Gaussian negative log likelihood. Across regression and classification benchmarks, ensembles often improve predictive probability scores, although lower RMSE does not always follow. On ImageNet, ten members reduce top-1 error from 22.166% to 18.675% and NLL from 0.959 to 0.789. Ensembles also express greater uncertainty on unfamiliar classes. A confidence-filtering experiment motivates selective prediction, but omits retained coverage. These findings justify an ensemble comparator for uncertainty-aware segmentation. They do not establish calibrated lesion probabilities, reliable image-level mask review, or robustness to dermoscopic corruption. The proposed project must evaluate those outcomes separately and compare retained mask error at matched coverage.
