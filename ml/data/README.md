# Local Dataset Storage

Download NIH ChestX-ray14 only from the official source:
https://nihcc.app.box.com/v/ChestXray-NIHCC

Keep the downloaded archives and extracted images on your own machine, Google Drive/Colab, or approved research storage. Do not upload the dataset to this Git repository. Do not commit images, archives, generated image crops, or patient-level metadata to this Git repository.

Expected local layout:
```text
ml/data/
├── raw/
│   ├── Data_Entry_2017.csv
│   └── images/
│       ├── images_001/
│       ├── images_002/
│       └── ...
└── processed/
    └── splits/
        ├── train.csv
        ├── validation.csv
        ├── test.csv
        └── summary.json
```

Run preprocessing from the repository root:
```powershell
python -m pip install -r ml/requirements.txt
python ml/preprocessing/prepare_splits.py --metadata-csv ml/data/raw/Data_Entry_2017.csv --output-dir ml/data/processed/splits
python ml/preprocessing/validate_splits.py --splits-dir ml/data/processed/splits --image-root ml/data/raw/images
```

The split script uses patient IDs as groups, so images belonging to the same patient are kept in exactly one partition. The seed defaults to 42. The output CSVs contain filenames and labels, not absolute paths, so they can be moved between machines.

The dataset is multi-label: each of the 14 finding columns is independently 0 or 1. `No Finding` is represented by all fourteen finding columns being zero.


## Cloud execution (recommended while local PC is unavailable)

Open the [MediScan AI real NIH dataset Colab notebook](https://colab.research.google.com/github/gungunmishra63/MediScan-AI/blob/main/notebooks/MediScan_AI_Real_NIH_ChestXray14_Pipeline.ipynb). It downloads the real NIH ChestX-ray14 data through the [Kaggle mirror](https://www.kaggle.com/datasets/nih-chest-xrays/data), extracts the image archives, prepares patient-level partitions, trains the baseline on a Colab GPU, and generates real Grad-CAM PNGs. The notebook reads Kaggle credentials from Colab Secrets; never put API keys in source code. The original dataset source and attribution are documented above.
