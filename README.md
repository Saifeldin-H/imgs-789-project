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
| [`src/uncertainty_seg/`](src/uncertainty_seg/) | Python package: `data`, `models`, `uncertainty`, `evaluation` |
| [`Experiments/`](Experiments/) | One folder per experiment, one hypothesis each: README (overview, details, expectation, outcome) and log; shared settings in `_shared/` |
| [`configs/`](configs/) | One YAML file per experiment |
| [`scripts/`](scripts/) | Train, evaluate, and corrupt entry points |
| [`tests/`](tests/) | Unit tests |
| [`data/`](data/) | ISIC 2018 Task 1 data (not in Git) |
| [`results/`](results/) | Run outputs (not in Git) |
| [`analysis/`](analysis/) | Notebooks, figure scripts, and final figures |
| [`presentation/`](presentation/) | Final presentation |
| [`report/`](report/) | Final report LaTeX source |

## Set up

Python 3.12 and every package are installed by `uv`. The environment is `.venv/` in this folder (not in Git). `uv.lock` and `.python-version` are committed.

```sh
brew install uv
uv sync --frozen
uv run --frozen pytest -q
```

## Workflow phases

1. **Experiment:** prepare the data in `data/`, implement `src/uncertainty_seg/`, define runs in `configs/`, and run them with `scripts/`. Outputs go to `results/`.
2. **Analysis:** read `results/` in `analysis/` and write the final figures to `analysis/figures/`.
3. **Presentation:** build the final slides in `presentation/` from `analysis/figures/`.
4. **Report:** write the final report in the section files under `report/sections/` (included by `report/main.tex`), with the figures from `analysis/figures/` and the bibliography in `literature/review-latex/references.bib`.
