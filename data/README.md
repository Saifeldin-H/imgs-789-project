# Data

Git ignores all contents of this folder except this README, `data/splits/` and `data/checksums/`. Do not commit images, masks, or archives.

## Layout

- `data/splits/`: **committed.** One CSV per split (`image_id,partition`). Every experiment reads a split from here, so all experiments share one data partition unless an experiment's README says otherwise.
- `data/raw/`: the ISIC 2018 Task 1 (lesion boundary segmentation) images and ground-truth masks, as downloaded from the ISIC challenge site. Do not change these files.
- `data/checksums/isic2018_task1.sha256`: **committed.** SHA-256 of the two archives and the 5,188 extracted files (`shasum -a 256` format, D7).
- `data/processed/`: resized images, split files, and generated corruption variants. The 256 px cache is `<data root>/processed/isic2018_256/`.

## Split rule

Split by original ISIC image ID **before** corruption. Every corruption variant of an image stays in the same partition (train, validation, or test) as its original image. Record the split as a file of image IDs, so that all methods use the same split.

## Shared across experiments

Download ISIC 2018 Task 1 once into `data/raw/` and reuse it in every experiment. A download-and-verify script (planned: `scripts/get_isic2018.py`) checks file counts and checksums so each machine holds identical data. The data root can be overridden with the `ISIC_DATA_ROOT` environment variable or the config file, for example to use an external drive.

Corrupted test images are not stored: they are regenerated on the fly from the clean image, the corruption type, the severity and a fixed seed, so every experiment and machine sees identical pixels. An optional cache in `data/processed/` may speed this up but is never the source of truth.

## Commands

The archives moved to `https://isic-archive.s3.amazonaws.com/challenges/2018/`. The old `isic-challenge-data` URLs return a small HTML page with HTTP 200, so the script examines the zip signature, the byte count and (for the ground truth) the MD5.

```sh
export ISIC_DATA_ROOT=data/raw                        # optional: any folder outside the repo also works
uv run --frozen python scripts/get_isic2018.py        # download, verify, extract, write or compare the manifest
uv run --frozen python scripts/get_isic2018.py --verify-only
uv run --frozen python scripts/make_split.py --check  # rebuild the split from the manifest IDs and compare
uv run --frozen python scripts/preprocess_isic2018.py # 256 px cache in $ISIC_DATA_ROOT/processed/isic2018_256
```

The script deletes the 11.2 GB archives after all checks pass (D8). Use `--keep-archives` to keep them.
