# 01. MC dropout vs deep ensemble: log

Append-only. Newest entry at the bottom. Record failed runs and changed decisions too.

### 2026-12-01: Method chosen, Plan phase opened

- **What:** saif approved the method: pretrained U-Net with MC dropout and temperature scaling, a deterministic U-Net baseline, and a 3–5 member deep ensemble as the comparison, evaluated by risk–coverage on clean and corrupted ISIC 2018 images. Created this folder and drafted the plan in [README.md](README.md).
- **Why:** MC dropout needs one trained model, so it fits the Mac; the ensemble is the stronger but costlier reference [`lakshminarayanan2017ensembles`, p. 8; `mehrtash2020calibration`, p. 7]. Transformer and Mamba backbones were dropped to avoid an uncontrolled variable.
- **Result:** Plan draft with seven open questions for saif. No code, no runs.
- **Next:** saif answers the open questions and signs off the plan; then the Design phase freezes the settings in `configs/01-mc-dropout-vs-ensemble.yaml`.

### 2026-12-01: Compute and shared data settled

- **What:** saif answered open question 1: M5 Pro, 24 GB RAM, so training uses the PyTorch MPS backend. saif asked to download the dataset once and reuse it across experiments. Added a shared-data rule: ISIC 2018 lives once in `data/raw/` (gitignored), the split is committed as `data/splits/isic2018_seed42.csv` (gitignore exception added), and corruptions are regenerated from a fixed seed.
- **Why:** one copy and one split make every experiment comparable and avoid repeated downloads.
- **Result:** Plan updated. Questions 2–7 still open.
- **Next:** saif answers questions 2–7; the download/verify and split scripts are written in the Implement phase.

### 2026-12-01: Plan signed off, Design drafted

- **What:** saif accepted every recommendation for questions 2–7: a 1,500/547/547 split, tuning the dropout rate over {0.1, 0.3, 0.5}, M = 5, excluding the test corruptions from training augmentation (which the report must state), adding three sources, and the cut order. saif also restated the purpose: test the hypotheses and generate results, then choose the final form for the paper and presentation.
- **Sources added:** `guo2017calibration`, `geifman2017selective`, `hendrycks2019corruptions` were added to the bibliography, with notes in `literature/notes/`. The cloud and the Mac shell could not download the PDFs (proxy 403), so they were read as arXiv HTML in the browser and are cited by section. ImageNet-C parameters were taken from the authors' reference code on GitHub.
- **Result:** Design specification D1–D10 added to the README; [config](../../configs/01-mc-dropout-vs-ensemble.yaml) written. H3's basis now also cites Geifman (SR ≈ or > MC dropout for selection); the hypothesis itself is unchanged.
- **Next:** saif signs off the design; then implementation, starting with the data script and the baseline run.

### 2026-12-01: Every design value given a source or reason

- **What:** saif asked for a cited reason behind every number. Searched the nine local PDFs (pdftotext) and the three arXiv texts, then rewrote D1–D10 as tables with a "Why" column.
- **Changed values** (to follow a source rather than my guess):
  - Augmentation now uses Kutlu's geometric set (flips, 90° rotation, scale 0.8–1.2, ±30°, shear ±10°, elastic) with no colour jitter.
  - Weight decay changed from 1e-5 to 1e-4 (Kutlu; Gal's objective includes L2).
  - Bootstrap resamples changed from 2,000 to 10,000 (Kutlu).
  - Timing now at batch 1 (Kutlu) and batch 16.
  - ECE M = 15 confirmed from Guo Table 1.
- **New caution:** Czolbe found a 1e-5 learning rate better for skin-lesion MC dropout (p. 6). Kept 1e-4 for all methods, with a logged 1e-5 fallback if MC dropout's validation Dice trails by more than 0.01.
- **Still reason-only (no paper fixes the value):**
  - normalisation statistics, fp32, scheduler patience 5, early stopping 15, the 1% T rule, the ±5 px boundary band, unscaled blur, the illumination ramp, the 10 px box margin, and the empty-mask conventions.
  - Each has a written reason in the README.
