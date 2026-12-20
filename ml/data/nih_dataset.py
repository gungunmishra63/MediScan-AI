"""PyTorch Dataset for the NIH ChestX-ray14 split CSVs.

Expected CSV columns are produced by preprocessing/prepare_splits.py.
Image files are discovered recursively under image_root by filename.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]


class NIHChestXrayDataset(Dataset):
    """Load images and 14-dimensional multi-hot targets for one split."""

    def __init__(self, csv_file: str | Path, image_root: str | Path, transform=None):
        self.csv_file = Path(csv_file)
        self.image_root = Path(image_root)
        self.transform = transform

        if not self.csv_file.is_file():
            raise FileNotFoundError(f"Split CSV not found: {self.csv_file}")
        if not self.image_root.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_root}")

        self.frame = pd.read_csv(self.csv_file)
        required = {"image", *LABELS}
        missing = required - set(self.frame.columns)
        if missing:
            raise ValueError(f"Split CSV is missing columns: {sorted(missing)}")

        # Index once instead of recursively searching the disk for every item.
        self.image_paths: dict[str, Path] = {}
        for path in self.image_root.rglob("*"):
            if path.is_file() and path.suffix.lower() == ".png":
                if path.name in self.image_paths:
                    raise ValueError(
                        f"Duplicate image filename found in image root: {path.name}"
                    )
                self.image_paths[path.name] = path

        missing_images = sorted(set(self.frame["image"].astype(str)) - set(self.image_paths))
        if missing_images:
            raise FileNotFoundError(
                f"{len(missing_images)} images referenced by the CSV are missing; "
                f"examples: {missing_images[:5]}"
            )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[index]
        image_name = str(row["image"])
        image_path = self.image_paths[image_name]

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        labels = torch.tensor(
            row[LABELS].to_numpy(dtype="float32"),
            dtype=torch.float32,
        )
        return {
            "image": image,
            "labels": labels,
            "image_id": image_name,
        }
