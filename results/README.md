# Results

Git ignores all contents of this folder except this README. This is the default results root. For real runs, set `RESULTS_ROOT` to a folder outside the repository. Each experiment writes to `<results root>/<NN-short-name>/`, named after its configuration file in `configs/`.

A run folder holds:

- metrics (accuracy, calibration, risk–coverage, and timing) as CSV or JSON;
- references to model checkpoints (paths and checksums; Git does not store the weights);
- training and evaluation logs, and a copy of the configuration that the run used.

Final figures do not go here. Make them with the scripts in `analysis/` and copy the ones that a document uses to `analysis/figures/`.
