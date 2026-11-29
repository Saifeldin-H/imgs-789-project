# Gal and Ghahramani (2016): MC dropout evidence note

## Identity and evidence scope

**Yarin Gal and Zoubin Ghahramani.** “Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.” *Proceedings of the 33rd International Conference on Machine Learning*, New York, 2016, JMLR: W&CP, volume 48.

Source: `literature/papers/Gal-2016-MC-Dropout.pdf`. All evidence below comes from this local PDF. The file contains ten pages: eight main-text pages and two reference pages. The PDF repeatedly cites an appendix, but the appendix is absent. Thus, detailed proofs, solar-irradiance results, and some experimental settings cannot be checked. Proceedings article pagination is not printed; all locators below use **1-based PDF pages**. PDF metadata dates the file to 25 May 2016.

I read all ten pages, including captions, Table 1, conclusions, and references. I visually checked equations on page 4 and figures/tables on pages 5–8. Retained evidence: [page 4](Gal-2016-MC-Dropout-page-4.png), [page 5](Gal-2016-MC-Dropout-page-5.png), [page 6](Gal-2016-MC-Dropout-page-6.png), [page 7](Gal-2016-MC-Dropout-page-7.png), and [page 8](Gal-2016-MC-Dropout-page-8.png).

## Research question and method

Can ordinary dropout training support approximate Bayesian inference and useful model uncertainty without a separate Bayesian network implementation? The paper links dropout networks to approximate inference in deep Gaussian processes. The training objective combines average prediction loss and L2 weight regularization (pages 2–3, Section 3, Equations 1–4).

The approximate posterior uses masked weight matrices:

\[
W_i=M_i\operatorname{diag}(z_i),\qquad z_{i,j}\sim\operatorname{Bernoulli}(p_i).
\]

Here, \(p_i\) is the **retention probability**, although experiment descriptions use “dropout probability” for removal rates. This distinction matters for implementation. The method minimizes a variational objective containing expected negative log-likelihood and a KL divergence to the prior. The correspondence uses approximations; MC dropout does not recover an exact posterior (page 3).

At inference, independently sampled dropout masks remain active. For outputs \(f_t(x)\), the approximate predictive mean is

\[
\bar f(x)=\frac1T\sum_{t=1}^{T}f_t(x).
\]

This estimates integration over the approximate weight posterior. A single deterministic pass with scaled weights is a different approximation (page 4, Equations 5–6).

For the Gaussian regression likelihood, the predictive covariance estimate is

\[
\widehat\Sigma(x)=\tau^{-1}I+
\frac1T\sum_t f_t(x)f_t(x)^\top-\bar f(x)\bar f(x)^\top.
\]

Column-vector notation above is equivalent to the paper's row-vector outer products. The denominator is \(T\), as in the Monte Carlo moment estimate. The stochastic-output covariance represents approximate model disagreement. The additional \(\tau^{-1}I\) represents observation noise under the Gaussian likelihood. Equation 7 relates precision to retention probability, prior length-scale, training size, and weight decay:

\[
\tau=\frac{pl^2}{2N\lambda}.
\]

The relationship depends on the paper's loss and regularization conventions. Do not transfer the regression noise term directly to binary segmentation probabilities. The classification derivation uses softmax loss and sets \(\tau=1\) (page 3, footnote 2).

## Uncertainty definitions and project interpretation

For segmentation, average **probabilities** across passes: \(\bar p_c=T^{-1}\sum_t p_{t,c}\). Predictive entropy is \(H(\bar p)=-\sum_c\bar p_c\log\bar p_c\). Probability variance measures disagreement across stochastic predictions. Entropy and variance measure different properties. Identical predictions near probability 0.5 can give high binary entropy and zero between-pass variance.

These formulas clarify the project; the paper does not evaluate segmentation entropy maps. Section 5.2 mentions entropy and variation ratios without reporting a quantitative comparison. Model uncertainty motivates an epistemic interpretation, but predictive entropy alone does not isolate epistemic uncertainty. The regression likelihood supplies a restricted, constant observation-noise component. The paper does not demonstrate a general epistemic/aleatoric decomposition for ambiguous lesion boundaries.

Probability calibration concerns agreement between probabilities and observed outcome frequencies. Predictive log-likelihood evaluates predictive distributions, but improved likelihood alone does not establish calibration. Image-level deferral requires an aggregation rule and measured retained-image risk. Neither follows directly from pixel uncertainty.

## Data, comparisons, and evaluation

- **Qualitative regression:** CO2 concentrations from Mauna Loa and reconstructed solar irradiance, each approximately 200 observations. Both datasets are centered and normalized. CO2 training uses observations left of the Figure 2 cutoff; evaluation covers the full domain. Exact counts and cutoff indices are absent. Solar interpolation results are in the unavailable appendix (pages 4–5).
- **CO2 models:** Four or five hidden layers, 1,024 hidden units, ReLU or TanH, and dropout removal probabilities 0.1 or 0.2. Comparators include deterministic weight averaging and a squared-exponential Gaussian process. Figure 2 uses \(T=1000\); Figure 3 illustrates \(T=10\) (page 5).
- **Classification:** LeNet trained on the “full MNIST dataset,” with dropout before the final fully connected inner-product layer, removal probability 0.5, and \(10^6\) training iterations. Exact training/test counts are not stated. The uncertainty demonstration uses one digit-1 image at 12 rotations and 100 stochastic passes per input. This is not a population-level error or calibration evaluation (page 6, Section 5.2, Figure 4).
- **Quantitative regression:** Ten datasets: Boston Housing, Concrete Strength, Energy Efficiency, Kin8nm, Naval Propulsion, Power Plant, Protein Structure, Wine Quality Red, Yacht Hydrodynamics, and Year Prediction MSD. Table 1 compares dropout, Graves-style variational inference (VI), and probabilistic back-propagation (PBP). Metrics are RMSE, lower better, and predictive log-likelihood (LL), higher better. Dataset sizes, feature counts, and split proportions are not supplied. Results average 20 random splits, except Protein with five and Year with one (pages 6–7).
- **Optimization:** The small regression networks use 50 units, dropout probabilities 0.05 or 0.005, Adam, and mini-batches of 32. Bayesian optimization selects precision using validation LL; prior length-scale is usually \(10^{-2}\). The description mentions 40 iterations and tenfold additional training after selection; exact epoch accounting is insufficiently specified locally (pages 6–7).
- **Reinforcement learning:** A simulated 2D agent has nine three-color sensors and five actions. A dropout Q-network with Thompson sampling is compared with the original epsilon-greedy agent. Both use the same network structure. Sample counts and repeated-run uncertainty are not reported (pages 7–8).

## Numerical findings and what they establish

Selected **within-dataset** comparisons follow. Entries reproduce Table 1's reported mean ± uncertainty values; the header calls these “Std. Errors.”

| Dataset | PBP RMSE | Dropout RMSE | PBP LL | Dropout LL |
|---|---:|---:|---:|---:|
| Boston Housing | 3.01 ± 0.18 | 2.97 ± 0.85 | −2.57 ± 0.09 | −2.46 ± 0.25 |
| Concrete Strength | 5.67 ± 0.09 | 5.23 ± 0.53 | −3.16 ± 0.02 | −3.04 ± 0.09 |
| Protein Structure | 4.73 ± 0.01 | 4.36 ± 0.04 | −2.97 ± 0.00 | −2.89 ± 0.01 |
| Yacht Hydrodynamics | 1.02 ± 0.05 | 1.11 ± 0.38 | −1.63 ± 0.02 | −1.55 ± 0.12 |
| Year Prediction MSD | 8.879 ± NA | 8.849 ± NA | −3.603 ± NA | −3.588 ± NA |

**Locator:** page 7, Table 1. Dropout has the largest displayed mean LL on all ten datasets. PBP has better Yacht RMSE. Kin8nm and Naval RMSE values tie at displayed precision. Therefore, the prose claim of significant superiority needs qualification. No corresponding significance tests appear here. The prose also refers to “standard deviation,” which conflicts with the table header. Keep the reported uncertainty label explicit.

Boston dropout median RMSE is 2.68, with IQR [2.45, 3.35]; median LL is −2.34, with IQR [−2.54, −2.29]. These differ from means because the authors report outliers. A zero-dropout comparison gives Boston RMSE 3.07 and LL −2.59, versus dropout means 2.97 and −2.46 (page 7, Section 5.3).

Figure 2 shows incorrect extrapolation means despite uncertainty estimates. ReLU uncertainty increases away from data; TanH uncertainty remains bounded. The TanH panel uses an enlarged uncertainty scale; the text specifies eight times standard deviation. Figure 3's ten-pass example is illustrative, not a convergence guarantee (page 5).

For Naval, dropout takes 276 seconds including optimization and 95 seconds for final training, versus PBP's 220 seconds. Kin8nm times are 188, 65, and 156 seconds, respectively (page 7). These are implementation-specific training comparisons, not segmentation inference benchmarks.

Thompson sampling exceeds average reward 1 within 25 batches after burn-in; epsilon-greedy takes 175. The omitted burn-in lasts 25 batches. Improvement levels off near 1,000 batches (page 8, Figure 6). This establishes a task-specific exploration result, not deferral performance.

## Limitations

**Author-stated:** Predictive distributions can be highly multimodal, so two moments give only partial information (page 4). Networks fail to capture CO2 periodicity, and uncertainty depends on activation choice (page 5). Outliers affect means (page 7). Dropout exploration continues after epsilon-greedy mainly exploits (page 8).

**Critical assessment:** The absent appendix prevents full replication. Classification evidence uses a single transformed example. No ECE, Brier score, reliability diagram, segmentation metric, or risk-coverage curve appears. The description of mean ± two standard deviations as “95% confidence” does not demonstrate empirical coverage, particularly for multimodal predictions. Concurrent passes can reduce elapsed time, but page 4's constant-runtime claim assumes sufficient parallel resources. Repeated passes still require additional computation and memory. No clinical utility follows from these experiments.

## Relevance and citation boundaries

The paper supplies the foundation for keeping dropout active in the project's U-Net. The project must separately test probability calibration, corrupted-input behavior, image-level aggregation, and risk at matched coverage. Select pass count and any score thresholds using validation data. Measure inference cost directly. The paper provides no comparison with independently trained deep ensembles.

**Safe claims to cite:**

1. Dropout supports approximate variational inference, rather than exact Bayesian inference (pages 2–3, Section 3).
2. MC dropout averages repeated stochastic inference passes (page 4, Equation 6).
3. Regression predictive covariance includes model disagreement and inverse precision (page 4, Section 4).
4. A rotated-MNIST example illustrates uncertainty hidden by point predictions (page 6, Figure 4).
5. Dropout achieves better displayed mean LL than PBP and VI on ten regression datasets (page 7, Table 1).

**Do not claim:** MC dropout guarantees calibrated lesion probabilities; ten passes suffice for every U-Net; or dropout uncertainty establishes safe clinical referral or superior image-level deferral.

## Literature-review summary (133 words)

Gal and Ghahramani interpret dropout training as approximate Bayesian inference in deep Gaussian processes. Their method retains dropout during inference and averages stochastic predictions to estimate a predictive distribution. For Gaussian regression, predictive variance combines variation across network outputs with an observation-noise term. Experiments include qualitative regression extrapolation, a rotated-MNIST example, ten regression benchmarks, and simulated reinforcement learning. Dropout obtains the highest displayed mean predictive log-likelihood across the ten regression datasets, although RMSE does not improve uniformly. The paper supports MC dropout as an accessible method for approximate model uncertainty. However, the study does not evaluate medical segmentation, probability calibration curves, or image-level selective review. For skin lesion segmentation, the work therefore provides a methodological foundation. Calibration, uncertainty aggregation, retained-mask risk, corruption sensitivity, and inference cost require separate evaluation on held-out dermoscopic images.
