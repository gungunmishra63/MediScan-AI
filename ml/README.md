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

Dataset download, folder layout, and preprocessing commands are documented in [data/README.md](data/README.md). A ready-to-run [Google Colab notebook](https://colab.research.google.com/github/gungunmishra63/MediScan-AI/blob/main/notebooks/MediScan_AI_Real_NIH_ChestXray14_Pipeline.ipynb) is available for downloading the real dataset, training on a GPU, and generating real Grad-CAM images. Keep raw data and model artifacts out of Git.

## Baseline model added
- `models/resnet_baseline.py`: ResNet-18 with 14 independent output logits.
- `training/train_baseline.py`: reproducible training loop using BCEWithLogitsLoss and Adam; saves the best validation-loss checkpoint and JSON training history.
- Metrics include micro/macro F1, macro precision/recall, and macro ROC-AUC where mathematically defined.

Run from the repository root after downloading the dataset and preparing split CSVs:
```powershell
python -m ml.training.train_baseline --splits-dir ml/data/processed/splits --image-root ml/data/raw/images --epochs 5 --batch-size 16
```

If the runtime has no internet access for pretrained weights, add `--no-pretrained`. Install the PyTorch build appropriate to the runtime using https://pytorch.org/get-started/locally/.

## Grad-CAM explainability
- `explainability/gradcam.py`: class-specific Grad-CAM generation and overlay helper.
- `explainability/generate_gradcam.py`: command-line tool to save the original input, heatmap, and overlay as PNG files.
- `requirements-explainability.txt`: optional visualization dependencies.

Install the visualization dependencies and run after training:
```powershell
python -m pip install -r ml/requirements-explainability.txt
python -m ml.explainability.generate_gradcam --image ml/data/raw/images/images_001/00000001_000.png --checkpoint ml/artifacts/resnet18_best.pt --label Atelectasis
```
Replace the example image path with an image that exists in your local NIH dataset. PNG outputs are saved to `ml/artifacts/gradcam/` and are intentionally excluded from Git.

See [Grad-CAM documentation](explainability/README.md) and the [workflow diagram](../docs/images/gradcam-workflow.svg).

## Next
After data becomes available, run preprocessing, integrity checks, and class-balance review before training. Then evaluate on the held-out test split; do not use the test split to tune the model.


Visuals: [system architecture](../docs/images/project-architecture.svg) · [Grad-CAM workflow](../docs/images/gradcam-workflow.svg)
