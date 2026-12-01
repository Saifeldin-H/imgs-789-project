# Scripts

Command-line entry points go in this folder. They call code in `src/uncertainty_seg/` and read settings from `configs/`. Run each script from the repository root with `uv run --frozen python scripts/<name>.py`.

## Data

- `get_isic2018.py`: download and verify ISIC 2018 Task 1.
- `preprocess_isic2018.py`: write the 256 px cache to `$ISIC_DATA_ROOT/processed/isic2018_256`.
- `make_split.py`: build or examine the seed-42 split in `data/splits/`.

## Stages

- `train.py`: train one model (`--config`, `--seed`, `--out`, `--dropout-p`, `--lr`).
- `evaluate.py`: experiment 01 val or test stage of one run.
- `exp02.py` to `exp06.py`: the stages of experiments 02 to 06. Each script lists its stages in its docstring.

Results root for every script: `--results-root`, else the env var `RESULTS_ROOT`.

## Overnight runner: `run_all.py`

`run_all.py` runs every training and evaluation stage of experiments 01 to 06 in sequence, then the summary and the backup. The stage list and its rules are in `src/uncertainty_seg/runner.py` (plan part 3, 5.1 and 5.2).

Start the night run (the command returns at once and prints the runner pid):

```sh
RESULTS_ROOT=<results root> ISIC_DATA_ROOT=<data root> \
  uv run --frozen python scripts/run_all.py --detach --allow-test --deadline 08:00 --backup-dir <backup dir>
```

Set `RESULTS_ROOT` to a folder outside the repo. The default `<repo>/results` is for tests and small runs.

- `--detach`: start the runner in its own session under `caffeinate -i`, with stdin closed. The end of the shell or chat does not stop it.
- `--allow-test`: the owner signed off automatic test use. Without it, the runner skips each test stage and the stages that need it.
- `--deadline HH:MM`: do not start a stage whose estimate ends after this local time. The summary and the backup always run.
- `--plan`: print every stage (done or pending), its estimate and the projected end. Writes nothing.
- `--only STAGE`: run one stage. Its needs must be done.
- `--results-root` (default env `RESULTS_ROOT`, else `<repo>/results`), `--data-root` (default env `ISIC_DATA_ROOT`, else `data.root` of the configs), `--backup-dir` (default env `RESULTS_BACKUP_DIR`, else `~/imgs-789-results-backup`), `--device` (default `mps`), `--config-dir` (dry runs only).

Rules:

1. Pre-flight: `git status --porcelain` is empty, the split file and the processed data exist, and 20 GB of disk is free. Else exit 2.
2. Each stage runs as its own child process in its own session. Its output goes to `_runner/logs/<NN>_<id>.log`, and the same file is hard-linked as `run.log` in the stage run dir.
3. A stage is done when its marker exists: `run.json` with `stop_reason` for training, `<stage>.done.json` for the other stages. A new start skips done stages. A training dir without `run.json` is renamed to `<dir>.partial-<UTC>`.
4. A training stage gets one retry. A test stage never retries and never gets `--rerun-reason`. A test stage starts only after the val marker of its experiment exists. A failed stage skips every stage that needs it.
5. A stage `status.json` in state `running` whose process is gone counts as failed. A test stage in that state, or with a test lock and no done marker, is never started again.
6. The `backup` stage copies the results root with `rsync -a`, writes `backup.done.json` (file count, bytes, `best.pt` SHA-256 of every model dir), and never fails the night.

Progress files under the results root:

| Path | Content |
|---|---|
| `_runner/status.json` | Current stage, finished, failed, skipped, measured minutes, projected end |
| `_runner/state.jsonl` | One line per stage start, end, skip and retry |
| `_runner/runner.log`, `_runner/runner.pid` | Runner output and pid (detached start) |
| `summary/summary.json`, `summary/figures/*.png` | Headline of each experiment ("not run" if missing) and the figures |

Stop the runner: `kill $(cat $RESULTS_ROOT/_runner/runner.pid)`. The current stage keeps running in its own session. A new start waits for it, then continues.

## Repository checks

- `check_links.py`: examine all relative Markdown links and images in tracked and untracked Markdown files. Run `python3 scripts/check_links.py .` from the repository root. The script exits with status 1 if a link target does not exist.
