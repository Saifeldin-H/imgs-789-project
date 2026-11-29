# Scripts

Command-line entry points go in this folder. They call code in `src/uncertainty_seg/` and read settings from `configs/`. Planned scripts:

- `train`: train one model or one ensemble member from a configuration file.
- `evaluate`: compute masks, uncertainty scores, accuracy, calibration, and risk–coverage results on clean and corrupted test images.
- `corrupt`: make the controlled corruption variants (noise, blur, contrast reduction, illumination change) at the specified severities.

No scripts exist yet.

## Repository checks

- `check_links.py`: examine all relative Markdown links and images in tracked and untracked Markdown files. Run `python3 scripts/check_links.py .` from the repository root. The script exits with status 1 if a link target does not exist.
