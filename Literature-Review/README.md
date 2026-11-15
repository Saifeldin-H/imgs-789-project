# IMGS-789 literature review

Edit `main.tex`. Replace the bracketed prompts with your analysis. Use `\cite{key}` for numbered citations and keep only the citations that support the final text. The body has a two-page limit, excluding references. A page break starts references on a separate page. The template does not enforce body length.

Build with `latexmk -pdf -halt-on-error main.tex` from this folder. Use a TeX installation with IEEEtran and BibTeX, or open `main.tex` and `references.bib` together in Overleaf.

## Core studies to synthesize

All PDFs are in the sibling `Resources/` folder. BibTeX cites the published versions where available.

| Study | Use in the review | Evidence limit |
|---|---|---|
| [Czolbe et al., IPMI 2021](https://doi.org/10.1007/978-3-030-78191-0_55), Sec. 4.3 and Fig. 4 | Closest baseline comparison: U-Net, MC dropout, and ensembles on ISIC 2018. Pixel uncertainty correlated with error, but MC dropout retained high uncertainty on some correct skin predictions. | Pixel associations do not establish image-level deferral performance. The active learning experiment tests a different decision. |
| [Mirikharaji et al., CVPR Workshops 2021](https://openaccess.thecvf.com/content/CVPR2021W/ISIC/html/Mirikharaji_D-LEMA_Deep_Learning_Ensembles_From_Multiple_Annotations_-_Application_to_CVPRW_2021_paper.html), Tables 1–2 | D-LEMA combines dermoscopy models trained with multiple annotations. It evaluates overlap and probability quality using separate measures. | Annotation diversity is part of the method. A single-reference benchmark cannot reproduce that evidence about observer disagreement. |
| [Singh et al., PLOS ONE 2022](https://doi.org/10.1371/journal.pone.0276836), Fig. 6 and segmentation experiments | SkiNet uses MC dropout and test-time augmentation on ISIC 2018, with uncertainty thresholds and a separate classification stage. | Treat its threshold and case examples as precedent. They do not establish risk at matched coverage across corruption severities. |
| [Mehrtash et al., IEEE TMI 2020](https://doi.org/10.1109/TMI.2020.3006437), Secs. III–IV | The MRI experiments separate segmentation quality from probability calibration. Ensembling improved calibration in their experiments. | The results motivate a dermoscopy test. They do not establish that the same calibration gains transfer. |
| [Kutlu and Çolak, MAKE 2026](https://doi.org/10.3390/make8060153), Secs. 4–5 | Compares single-pass uncertainty with MC dropout and ensembles. It evaluates boundary behavior, calibration, and runtime. It also includes a Gaussian noise experiment. | Use as a recent benchmark. The noise experiment differs from comparing image-level deferral across several perturbations and severities. |

Use [Codella et al.](https://arxiv.org/abs/1902.03368) for ISIC 2018 Task 1, [Ronneberger et al.](https://doi.org/10.1007/978-3-319-24574-4_28) for U-Net, [Gal and Ghahramani](https://proceedings.mlr.press/v48/gal16.html) for MC dropout, and [Lakshminarayanan et al.](https://papers.nips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html) for deep ensembles. These are supporting references.

## Keep the review focused

Use the introduction to define the question: how reliably can uncertainty identify poor masks under controlled image degradation? Then synthesize the studies by theme: predictive methods, calibration, and mask review. Close with the testable gap and the limits of the proposed experiment.

Keep three outcomes separate: overlap and boundary error, pixel probability calibration, and image-level ranking for review. For the third outcome, define risk as mean mask loss among retained images and coverage as the fraction retained. Compare methods at the same coverage against the deterministic baseline's confidence ranking.

Treat the project as a controlled comparison. Prior work already covers the model comparison and some noise tests. The proposed contribution is testing whether an image-level score reduces retained mask error across several corruption types and severities, and measuring the cost. Fit any calibrator and choose decision thresholds on validation data. Keep the test set separate and reuse the same held-out images across corruption conditions. Synthetic degradation does not establish clinical performance, and a single mask does not measure annotator disagreement.
