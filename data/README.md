# Data

Git ignores all contents of this folder except this README. Do not commit images, masks, or archives.

## Layout

- `data/raw/`: the ISIC 2018 Task 1 (lesion boundary segmentation) images and ground-truth masks, as downloaded from the ISIC challenge site. Do not change these files.
- `data/processed/`: resized images, split files, and generated corruption variants.

## Split rule

Split by original ISIC image ID **before** corruption. Every corruption variant of an image stays in the same partition (train, validation, or test) as its original image. Record the split as a file of image IDs, so that all methods use the same split.
