# Small result files

Small outputs of the night-1 run, committed so that the numbers in the Experiments READMEs and the presentation can be checked. Model weights, probability arrays and the other per-image files stay out of Git.

| File | Content |
|---|---|
| `night1-summary.json` | Copy of the run summary (decisions, metrics with intervals, cuts, timings). The results root is stored as `.`. |
| `headlines/NN-*.json` | The `test/headline.json` of each experiment 01–06: the hypothesis, the decision and its metrics. |
| `01-per-image-test.csv` | Per-image test metrics and scores of the experiment 01 baseline (seed 1, 547 images). |

The summary field `runner.state` reads `running` because the summary was written before the backup stage ended. All 33 stages finished with 0 failed.
