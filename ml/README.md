# Machine Learning Workspace

This directory contains dataset documentation, preprocessing, training, evaluation, inference, and explainability code.

## Dataset selected: NIH ChestX-ray14
Read [the dataset card](../docs/dataset-card.md) and [local storage instructions](data/README.md) before downloading anything. This is a multi-label task: one image can have several findings. The 14 finding columns are independent binary labels; `No Finding` is represented by all-zero finding columns.

## Implemented
- `preprocessing/prepare_splits.py`: converts official metadata into multi-hot labels and creates train/validation/test partitions grouped by patient ID.
- `preprocessing/validate_splits.py`: checks required columns, binary labels, duplicate images, patient leakage, and optionally missing PNG files.
- `data/nih_dataset.py`: PyTorch Dataset returning an image tensor, 14-value target tensor, and image filename.
- `preprocessing/image_transforms.py`: consistent resize and ImageNet normalization; training-only small rotation, with no horizontal flip.
- `tests/test_prepare_splits.py`: tests multi-label parsing, unknown-label rejection, and patient-level split isolation.

## Dependencies and commands
Install preprocessing dependencies:
```powershell
python -m pip install -r ml/requirements.txt
```

Install PyTorch separately using the official selector for your CPU/GPU environment:
https://pytorch.org/get-started/locally/

Then install the project training profile:
```powershell
python -m pip install -r ml/requirements-training.txt
```

Dataset download, folder layout, and preprocessing commands are documented in [data/README.md](data/README.md). Keep raw data and model artifacts out of Git.

## Next
After the dataset is available locally, run preprocessing and integrity checks, inspect class balance, then implement the baseline model and training loop.
