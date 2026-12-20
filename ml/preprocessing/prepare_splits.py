"""Prepare reproducible patient-level train/validation/test CSVs for NIH ChestX-ray14.

This script does not download images or upload data. Run it after obtaining the
dataset from the official NIH source and extracting it locally.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]
REQUIRED_COLUMNS = {"Image Index", "Finding Labels", "Patient ID"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_multihot_table(metadata: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")

    if metadata["Image Index"].duplicated().any():
        duplicates = metadata.loc[
            metadata["Image Index"].duplicated(), "Image Index"
        ].head(5).tolist()
        raise ValueError(f"Duplicate image filenames found, examples: {duplicates}")

    if metadata["Patient ID"].isna().any():
        raise ValueError("Patient ID contains missing values; cannot prevent leakage.")

    known_labels = set(LABELS) | {"No Finding"}
    parsed = metadata["Finding Labels"].fillna("").map(
        lambda value: {label.strip() for label in value.split("|") if label.strip()}
    )
    observed = set().union(*parsed.tolist()) if len(parsed) else set()
    unknown = observed - known_labels
    if unknown:
        raise ValueError(f"Unknown labels found in metadata: {sorted(unknown)}")

    result = pd.DataFrame({
        "image": metadata["Image Index"].astype(str),
        "patient_id": metadata["Patient ID"].astype(str),
    })

    # No Finding is represented by all-zero finding columns; it is not a
    # fifteenth disease label.
    for label in LABELS:
        result[label] = parsed.map(lambda labels: int(label in labels)).astype("int8")

    if (result[LABELS].sum(axis=1) == 0).sum() == 0:
        raise ValueError("Expected at least one No Finding / all-zero example.")

    return result


def split_by_patient(
    table: pd.DataFrame,
    test_fraction: float,
    validation_fraction: float,
    seed: int,
) -> dict[str, pd.DataFrame]:
    if not 0 < test_fraction < 1:
        raise ValueError("--test-fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1.")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("Test and validation fractions must sum to less than 1.")

    groups = table["patient_id"]
    first = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    train_val_idx, test_idx = next(first.split(table, groups=groups))
    train_val = table.iloc[train_val_idx].reset_index(drop=True)
    test = table.iloc[test_idx].reset_index(drop=True)

    # Convert the requested overall validation fraction into a fraction of
    # the remaining train+validation partition.
    relative_val_fraction = validation_fraction / (1.0 - test_fraction)
    second = GroupShuffleSplit(
        n_splits=1, test_size=relative_val_fraction, random_state=seed
    )
    train_idx, val_idx = next(
        second.split(train_val, groups=train_val["patient_id"])
    )

    return {
        "train": train_val.iloc[train_idx].reset_index(drop=True),
        "validation": train_val.iloc[val_idx].reset_index(drop=True),
        "test": test,
    }


def main() -> None:
    args = parse_args()
    if not args.metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {args.metadata_csv}")

    metadata = pd.read_csv(args.metadata_csv)
    table = make_multihot_table(metadata)
    partitions = split_by_patient(
        table, args.test_fraction, args.validation_fraction, args.seed
    )

    patient_sets = {
        name: set(part["patient_id"]) for name, part in partitions.items()
    }
    if (
        patient_sets["train"] & patient_sets["validation"]
        or patient_sets["train"] & patient_sets["test"]
        or patient_sets["validation"] & patient_sets["test"]
    ):
        raise RuntimeError("Patient leakage detected between partitions.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": args.seed,
        "requested_fractions": {
            "train": 1 - args.test_fraction - args.validation_fraction,
            "validation": args.validation_fraction,
            "test": args.test_fraction,
        },
        "actual_partitions": {},
        "labels": LABELS,
        "patient_overlap": False,
    }

    for name, part in partitions.items():
        part.to_csv(args.output_dir / f"{name}.csv", index=False)
        summary["actual_partitions"][name] = {
            "images": int(len(part)),
            "patients": int(part["patient_id"].nunique()),
            "positive_image_counts": {
                label: int(part[label].sum()) for label in LABELS
            },
            "no_finding_images": int((part[LABELS].sum(axis=1) == 0).sum()),
        }

    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Saved patient-separated splits to: {args.output_dir.resolve()}")
    for name, stats in summary["actual_partitions"].items():
        print(
            f"{name}: {stats['images']} images, "
            f"{stats['patients']} patients, "
            f"{stats['no_finding_images']} No Finding examples"
        )


if __name__ == "__main__":
    main()
