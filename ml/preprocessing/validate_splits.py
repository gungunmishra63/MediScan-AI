"""Validate split CSVs and optionally verify that referenced images exist."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    args = parser.parse_args()

    partitions = {
        name: pd.read_csv(args.splits_dir / f"{name}.csv")
        for name in ("train", "validation", "test")
    }
    required = {"image", "patient_id", *LABELS}
    for name, frame in partitions.items():
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name}.csv is missing columns: {sorted(missing)}")
        if frame["image"].duplicated().any():
            raise ValueError(f"Duplicate image filenames in {name}.csv")
        if not frame[LABELS].isin([0, 1]).all().all():
            raise ValueError(f"Labels in {name}.csv must contain only 0 or 1.")

    patient_sets = {
        name: set(frame["patient_id"].astype(str))
        for name, frame in partitions.items()
    }
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    for left, right in pairs:
        overlap = patient_sets[left] & patient_sets[right]
        if overlap:
            raise ValueError(
                f"Patient leakage between {left} and {right}: "
                f"{len(overlap)} overlapping patient IDs."
            )

    all_images = pd.concat(
        [frame["image"] for frame in partitions.values()], ignore_index=True
    )
    if all_images.duplicated().any():
        raise ValueError("The same image appears in more than one split.")

    if args.image_root:
        if not args.image_root.is_dir():
            raise FileNotFoundError(args.image_root)
        available = {path.name for path in args.image_root.rglob("*.png")}
        missing_images = sorted(set(all_images) - available)
        if missing_images:
            raise FileNotFoundError(
                f"{len(missing_images)} image files are missing; "
                f"examples: {missing_images[:10]}"
            )

    print("PASS: split files, binary labels, unique images, and patient separation.")
    if args.image_root:
        print("PASS: every referenced PNG image exists under the image root.")


if __name__ == "__main__":
    main()
