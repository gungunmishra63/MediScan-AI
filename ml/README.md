# Machine Learning Workspace

This directory contains dataset documentation, preprocessing, training, evaluation, inference, and explainability code.

## Dataset selected: NIH ChestX-ray14
Read [the dataset card](../docs/dataset-card.md) and [local storage instructions](data/README.md) before downloading anything. The dataset is multi-label: one image can have several findings. The 14 finding columns are independent binary labels; `No Finding` is represented by all-zero finding columns.

## Current preprocessing files
- `preprocessing/prepare_splits.py`: converts the official metadata CSV to multi-hot labels and creates train/validation/test partitions grouped by patient ID.
- `preprocessing/validate_splits.py`: checks required columns, binary labels, duplicate images, patient leakage, and optionally missing PNG files.
- `requirements.txt`: dependencies for the preprocessing stage.

Run commands and expected local folders are documented in [data/README.md](data/README.md). Dataset files and model artifacts stay out of Git.

## Planned modules
- `preprocessing/`: image validation and transformations.
- `training/`: baseline and transfer-learning scripts.
- `evaluation/`: metrics, reports, and error analysis.
- `inference/`: model loading and prediction interface.
- `explainability/`: Grad-CAM implementation.
- `artifacts/`: local model outputs (ignored by Git).

Next: inspect class balance and image quality, then implement a reproducible PyTorch Dataset/DataLoader and baseline model.
