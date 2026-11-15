# Reading order

Start with Czolbe et al. It gives you the closest comparison to your project and helps you decide what to look for in the other papers.

| Order | Paper | Focus |
|---|---|---|
| 1 | [Czolbe et al., *Is Segmentation Uncertainty Useful?*](Resources/Czolbe-2021-Segmentation-Uncertainty.pdf) | Read Section 4.3 and Figure 4. Compare how well MC dropout and ensembles locate pixel errors on ISIC 2018. |
| 2 | [Codella et al., *ISIC 2018 Challenge*](Resources/Codella-2019-ISIC-2018-Challenge.pdf) | Read the Task 1 protocol and results. Note how the challenge scores poor masks. |
| 3 | [Ronneberger et al., *U-Net*](Resources/Ronneberger-2015-U-Net.pdf) | Skim Figure 1 and the architecture section to understand the baseline. |
| 4 | [Gal and Ghahramani, *Dropout as a Bayesian Approximation*](Resources/Gal-2016-MC-Dropout.pdf) | Focus on why dropout stays active at inference and what repeated passes estimate. |
| 5 | [Lakshminarayanan et al., *Deep Ensembles*](Resources/Lakshminarayanan-2017-Deep-Ensembles.pdf) | Focus on how independently trained models combine predictions and express uncertainty. |
| 6 | [Mehrtash et al., *Confidence Calibration and Predictive Uncertainty*](Resources/Mehrtash-2020-Segmentation-Calibration.pdf) | Compare the evidence for mask accuracy, probability calibration, and mask quality prediction. |
| 7 | [Mirikharaji et al., *D-LEMA*](Resources/Mirikharaji-2021-D-LEMA.pdf) | Read Tables 1–2. Note what multiple annotators reveal about ambiguous lesion boundaries. |
| 8 | [Singh et al., *SkiNet*](Resources/Singh-2022-SkiNet.pdf) | Focus on the segmentation stage and Figure 6. Note how the authors use an image-level uncertainty threshold. |
| 9 | [Kutlu and Çolak, *UncerKAN-Mamba*](Resources/Kutlu-2026-UncerKAN-Mamba.pdf) | Read the boundary, runtime, and Gaussian noise experiments. Use them to narrow the gap your project tests. |

For the two-page review, read **1 and 6–9** closely. Skim **2–5** for the dataset and methods. For each core paper, record one finding and one limit that matters to your experiment.
