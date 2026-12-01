# Geifman and El-Yaniv (2017): selective classification evidence note

**Yonatan Geifman and Ran El-Yaniv.** "Selective Classification for Deep Neural Networks." NeurIPS 2017. arXiv:1705.08500v2. Key: `geifman2017selective`.

**Evidence scope.** Read on 2026-12-01 from the arXiv HTML rendering of v2 (PDF not downloadable from the cloud). Locators are **section numbers**. Tables and figures were not checked.

## What the paper shows

- **Definitions.** A selective classifier is a pair (f, g) where g accepts or rejects. Coverage φ(f, g) = E[g(x)] is the accepted probability mass; selective risk R(f, g) = E[ℓ(f(x), y) g(x)] / φ(f, g) (Section 2, Eq. 1).
- **Risk–coverage curve.** "Risk as a function of coverage" specifies the whole performance profile of a selective classifier (Section 2).
- **Confidence functions compared.** Softmax response (SR: maximum softmax probability) and MC dropout are both used as rejection scores (Sections 1, 4).
- **Key result.** Both SR and MC dropout give effective selective classification; they are nearly identical on CIFAR-10/100, and the **simpler SR is significantly better on ImageNet** (Section 1 summary of Section 5).
- The paper's main contribution is a threshold-selection method with a high-probability risk guarantee (Section 3); experiment 01 does not use that guarantee.

## Limits for this project

- Image classification with 0/1 loss. Our loss is 1 − Dice per image, and our score aggregates pixel uncertainty.
- The comparison of SR vs MC dropout is one data point that a deterministic confidence can match or beat MC dropout for selection; it is not evidence about segmentation.

## Project use

Source for coverage, selective risk and the risk–coverage curve in experiment 01. Supports H3 (MC dropout may not beat deterministic confidence for selection).
