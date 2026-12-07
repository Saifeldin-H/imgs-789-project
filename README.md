# IMGS-789 final project: uncertainty-aware skin lesion segmentation

This project compares deterministic U-Net confidence, Monte Carlo (MC) dropout, and deep ensembles for skin lesion segmentation on ISIC 2018 Task 1. It tests the methods on clean images and under controlled degradation (noise, blur, contrast reduction, and illumination change). It measures mask accuracy, probability calibration, image-level selective review (risk at matched coverage), and computational cost separately. The [research question](<Research question.md>) gives the exact question and the proposed evaluation controls. The [research log](<Research log.md>) records all work and its current status.

## Aim

The expected outcome of this work is to improve identification of unreliable segmentation predictions and stronger correspondence between estimated uncertainty and actual segmentation errors. The project will quantify the computation cost of uncertainty estimation and identify if selective review can reduce the frequency of accepted inaccurate segmentations. The final outcome will be a reproducible experiment and evaluation of the practical advantages and limitations of Bayesian uncertainty estimation in medical image segmentation.

Source: [proposal abstract](proposal/abstract.md), last paragraph.

## Folder map

| Path | Contents |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Rules for agents that work in this repository |
| [`Research question.md`](<Research question.md>) | Research question, definitions, and proposed evaluation controls |
| [`Research log.md`](<Research log.md>) | Sequential record of work, decisions, and verification |
| [`proposal/`](proposal/) | Project abstract and the submitted proposal PDF |
| [`literature/`](literature/) | Source papers, paper notes, extended review, reading order, and the two-page LaTeX review |
| [`src/uncertainty_seg/`](src/uncertainty_seg/) | Python package (data, models, predictors, uncertainty scores, evaluation, calibration, experiment stages, overnight runner) |
| [`Experiments/`](Experiments/) | One folder per experiment, one hypothesis each: README (overview, details, expectation, outcome) and log; shared settings in `_shared/` |
| [`configs/`](configs/) | `_base.yaml` and one YAML file per experiment |
| [`scripts/`](scripts/) | Command-line entry points: data, training, evaluation, experiment stages, overnight runner |
| [`tests/`](tests/) | Unit tests |
| [`data/`](data/) | ISIC 2018 Task 1 data (not in Git), plus the committed split and checksum files |
| [`results/`](results/) | Default folder for run outputs (not in Git) |
| [`analysis/`](analysis/) | Figure and table scripts, and small committed result files in `analysis/data/` |
| [`presentation/`](presentation/) | Final presentation |
| [`report/`](report/) | Final report LaTeX source |

## Set up

Python 3.12 and every package are installed by [`uv`](https://docs.astral.sh/uv/). The versions are pinned in `uv.lock` and `.python-version`. The environment is `.venv/` in this folder (not in Git).

```sh
uv sync --frozen
uv run --frozen pytest -q          # 214 passed, 1 skipped (about 2 minutes)
```

Run every command below from the repository root with `uv run --frozen`.

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `ISIC_DATA_ROOT` | Folder that holds the ISIC 2018 download and its `processed/` cache | `data/raw` |
| `RESULTS_ROOT` | Folder for all run outputs. Use a folder outside the repository for real runs | `results/` |
| `RESULTS_BACKUP_DIR` | Target of the runner backup stage | `~/imgs-789-results-backup` |

```sh
export ISIC_DATA_ROOT=<data folder>
export RESULTS_ROOT=<results folder>
```

## Data

The download is about 11 GB. The scripts check the zip files, the byte counts and the SHA-256 values in `data/checksums/isic2018_task1.sha256`.

```sh
uv run --frozen python scripts/get_isic2018.py          # download, verify, extract (deletes the archives; add --keep-archives to keep them)
uv run --frozen python scripts/get_isic2018.py --verify-only
uv run --frozen python scripts/make_split.py --check    # rebuild the seed-42 split and compare with data/splits/
uv run --frozen python scripts/preprocess_isic2018.py   # 256 px cache in $ISIC_DATA_ROOT/processed/isic2018_256
```

Layout after these steps: `$ISIC_DATA_ROOT/ISIC2018_Task1-2_Training_Input/`, `$ISIC_DATA_ROOT/ISIC2018_Task1_Training_GroundTruth/`, and `$ISIC_DATA_ROOT/processed/isic2018_256/`. The split (1,500 train, 547 validation, 547 test) is committed in `data/splits/`. See [`data/README.md`](data/README.md).

## Reproduce all experiments (one command)

`scripts/run_all.py` runs every stage of experiments 01 to 06 in the right order, then writes a summary and a backup. It resumes: it skips each stage that has a done marker.

```sh
uv run --frozen python scripts/run_all.py --plan                  # list every stage, estimate and projected end
uv run --frozen python scripts/run_all.py --allow-test --deadline 08:00   # run in the foreground
uv run --frozen python scripts/run_all.py --detach --allow-test           # run in the background (macOS: under caffeinate)
```

- The runner needs a clean `git status`, the split file, the processed data, and 20 GB of free disk. Else it exits with code 2.
- `--allow-test` lets each test stage open the test set once. Without it the runner skips the test stages and everything after them.
- The default device is `mps` (Apple GPU). On a computer without MPS, add `--device cpu`. CPU runs are much slower and the times below do not apply.
- Total time on an Apple M5 Pro (MPS): about 4.8 hours (285 minutes). Training takes about 20 minutes per model. The runner trains 10 models (11 if the experiment 02 fallback run is needed).
- Run one stage: `--only <stage id>` (for example `--only 01-val`). Its needs must be done. The stage ids are in the `--plan` output.
- Progress files and the rules of the runner are in [`scripts/README.md`](scripts/README.md).

## Reproduce one experiment

Every experiment reads the split and the 256 px cache, and writes to `$RESULTS_ROOT/<NN-short-name>/`. The estimates are for the M5 Pro run. A test stage opens the test set once per results root. A second test run needs `--rerun-reason "<text>"` and is recorded.

| Experiment | Needs | Trains | Time |
|---|---|---|---|
| [01 Baseline confidence](Experiments/01-baseline-confidence/README.md) | data | 1 model | about 30 min |
| [02 MC dropout vs baseline](Experiments/02-mc-dropout-vs-baseline/README.md) | 01 | 5 models (6 with the fallback run) | about 2.5 h |
| [03 Ensemble vs MC dropout](Experiments/03-ensemble-vs-mc-dropout/README.md) | 01, 02 | 4 models | about 1.5 h |
| [04 Temperature scaling](Experiments/04-temperature-scaling/README.md) | 02, 03 | none | about 20 min |
| [05 Inference cost](Experiments/05-inference-cost/README.md) | 02, 03 | none | about 10 min |
| [06 Corruption robustness](Experiments/06-corruption-robustness/README.md) | 04 | none | about 1.5 h |

Run the experiments in this order. A command that follows another experiment reads that experiment's output.

### 01 Baseline confidence

```sh
uv run --frozen python scripts/train.py --config configs/01-baseline-confidence.yaml --seed 1 --out $RESULTS_ROOT/01-baseline-confidence/seed1
uv run --frozen python scripts/evaluate.py --method deterministic --run $RESULTS_ROOT/01-baseline-confidence/seed1 --split val
uv run --frozen python scripts/evaluate.py --method deterministic --run $RESULTS_ROOT/01-baseline-confidence/seed1 --split test
uv run --frozen python -m analysis.01_baseline_confidence --run $RESULTS_ROOT/01-baseline-confidence/seed1 --results-root $RESULTS_ROOT --out $RESULTS_ROOT/01-baseline-confidence/seed1/figures --data-out $RESULTS_ROOT/01-baseline-confidence/seed1/figures/01-per-image-test.csv
```

Output: `seed1/best.pt`, `run.json`, `train_log.csv`, `val/`, `test/` (with `headline.json`), and the figures and tables. Without `--out` and `--data-out`, the figure script writes into `analysis/figures/` and over `analysis/data/01-per-image-test.csv`, which is committed. Training takes about 20 minutes, each evaluation 3 minutes.

### 02 MC dropout vs baseline

```sh
for p in 0.1 0.3 0.5; do
  uv run --frozen python scripts/train.py --config configs/02-mc-dropout-vs-baseline.yaml --seed 1 --dropout-p $p --out $RESULTS_ROOT/02-mc-dropout-vs-baseline/p$p/seed1
done
for s in select-rate select-passes fallback train-fallback train-seeds val test; do
  uv run --frozen python scripts/exp02.py $s --config configs/02-mc-dropout-vs-baseline.yaml
done
uv run --frozen python scripts/exp02.py figures --config configs/02-mc-dropout-vs-baseline.yaml --out-figures $RESULTS_ROOT/02-mc-dropout-vs-baseline/figures
```

Run `01` val and test first: stages `val` and `test` read the baseline. Output: the selected rate and pass count in `selection.json`, seeds 2 and 3 (and a lower-rate run if the fallback is needed), `test/headline.json`, figures. Time: 3 trainings of 20 minutes, then about 30 minutes of selection, 40 minutes for two more seeds, and 20 minutes for val and test.

### 03 Ensemble vs MC dropout

```sh
uv run --frozen python scripts/run_all.py --only 03-ensemble-size     # writes ensemble_size.json (M = 5); needs a clean git status
for s in 2 3 4 5; do
  uv run --frozen python scripts/train.py --config configs/03-ensemble-vs-mc-dropout.yaml --seed $s --out $RESULTS_ROOT/03-ensemble-vs-mc-dropout/seed$s
done
for st in val test; do uv run --frozen python scripts/exp03.py --stage $st --config configs/03-ensemble-vs-mc-dropout.yaml; done
uv run --frozen python scripts/exp03.py --stage figures --config configs/03-ensemble-vs-mc-dropout.yaml --fig-dir $RESULTS_ROOT/03-ensemble-vs-mc-dropout/figures
```

The ensemble is the baseline (seed 1) and the four new models (seeds 2 to 5). Time: 4 trainings of 20 minutes and about 10 minutes of evaluation.

### 04 Temperature scaling

```sh
uv run --frozen python scripts/exp04.py --stage fit  --config configs/04-temperature-scaling.yaml
uv run --frozen python scripts/exp04.py --stage test --config configs/04-temperature-scaling.yaml
uv run --frozen python scripts/exp04.py --stage figures --config configs/04-temperature-scaling.yaml --fig-dir $RESULTS_ROOT/04-temperature-scaling/figures
```

No training. Fits one temperature per method on validation data, then applies it to the test set. Time: about 20 minutes.

### 05 Inference cost

```sh
uv run --frozen python scripts/exp05.py --stage time    --config configs/05-inference-cost.yaml
uv run --frozen python scripts/exp05.py --stage figures --config configs/05-inference-cost.yaml --fig-dir $RESULTS_ROOT/05-inference-cost/figures
```

Time per image of each method on this device (`cost.json`). The values depend on the hardware. Time: about 10 minutes. Add `--timing-batches 1` for a quick check.

### 06 Corruption robustness

```sh
for st in thresholds test; do uv run --frozen python scripts/exp06.py $st --config configs/06-corruption-robustness.yaml; done
uv run --frozen python scripts/exp06.py figures --config configs/06-corruption-robustness.yaml --fig-dir $RESULTS_ROOT/06-corruption-robustness/figures
```

No training. The test stage applies 4 corruptions at 5 severities to the test images and takes about 90 minutes. Output: `test/summary.json`, `06-aurc-vs-severity.png`, and the AURC table.

## Summary and figures for the report and the deck

```sh
uv run --frozen python -m uncertainty_seg.summary --results-root $RESULTS_ROOT     # summary/summary.json and summary/figures/
```

- Each figure script writes a PNG (and often a PDF), a CSV table and a Markdown table into its `figures/` folder. Copy the files that a document uses into `analysis/figures/` and commit them.
- The report takes its figures from `report/figures/` and its numbers from the experiment READMEs. The bibliography is [`literature/review-latex/references.bib`](literature/review-latex/references.bib).
- Small result files that back the numbers in the READMEs and the deck are in [`analysis/data/`](analysis/data/README.md).
- The deck is `presentation/IMGS789_Final_Presentation.pptx`. See [`presentation/README.md`](presentation/README.md).
- Build the literature review and the report with `latexmk` or `pdflatex` and `bibtex` in `literature/review-latex/` and `report/`.

## Checks

```sh
uv run --frozen pytest -q
python3 scripts/check_links.py .     # all relative Markdown links and images
```

## Workflow phases

1. **Experiment:** prepare the data in `data/`, implement `src/uncertainty_seg/`, define runs in `configs/`, and run them with `scripts/`. Outputs go to `$RESULTS_ROOT`.
2. **Analysis:** read the results in `analysis/` scripts and write the final figures to `analysis/figures/`.
3. **Presentation:** build the final slides in `presentation/` from `analysis/figures/`.
4. **Report:** write the final report in the section files under `report/sections/` (included by `report/main.tex`), with the bibliography in `literature/review-latex/references.bib`.
