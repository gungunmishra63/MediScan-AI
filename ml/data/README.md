# Local Dataset Storage

Download NIH ChestX-ray14 only from the official source:
https://nihcc.app.box.com/v/ChestXray-NIHCC

Keep the downloaded archives and extracted images on your own machine or approved research storage. Do not commit images, archives, generated image crops, or patient-level metadata to this Git repository.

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
