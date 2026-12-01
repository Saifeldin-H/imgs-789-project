# 01. MC dropout vs deep ensemble: log

Append-only. Newest entry at the bottom. Record failed runs and changed decisions too.

### 2026-12-01: Method chosen, Plan phase opened

- **What:** saif approved the method: pretrained U-Net with MC dropout and temperature scaling, a deterministic U-Net baseline, and a 3–5 member deep ensemble as the comparison, evaluated by risk–coverage on clean and corrupted ISIC 2018 images. Created this folder and drafted the plan in [README.md](README.md).
- **Why:** MC dropout needs one trained model, so it fits the Mac; the ensemble is the stronger but costlier reference [`lakshminarayanan2017ensembles`, p. 8; `mehrtash2020calibration`, p. 7]. Transformer and Mamba backbones were dropped to avoid an uncontrolled variable.
- **Result:** Plan draft with seven open questions for saif. No code, no runs.
- **Next:** saif answers the open questions and signs off the plan; then the Design phase freezes the settings in `configs/01-mc-dropout-vs-ensemble.yaml`.
