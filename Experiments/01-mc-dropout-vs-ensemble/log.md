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
