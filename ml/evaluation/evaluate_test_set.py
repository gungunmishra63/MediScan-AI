"""Evaluate a trained checkpoint once on the held-out NIH test split.

The test split is used only here, after model/checkpoint selection is complete.
Metrics are research metrics, not clinical performance guarantees.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.data.nih_dataset import LABELS, NIHChestXrayDataset
from ml.models.resnet_baseline import build_model
from ml.preprocessing.image_transforms import build_image_transform
from torch.utils.data import DataLoader


def calculate_per_label_metrics(
    targets: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> list[dict]:
    """Return threshold metrics and ranking metrics for each finding."""
    if targets.ndim != 2 or probabilities.shape != targets.shape:
        raise ValueError("targets and probabilities must be matching 2D arrays.")
    if targets.shape[1] != len(LABELS) or targets.shape[0] == 0:
        raise ValueError(f"Expected a non-empty matrix with {len(LABELS)} labels.")
    if not np.isin(targets, [0, 1]).all():
        raise ValueError("targets must contain only binary 0/1 values.")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite values between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    predictions = (probabilities >= threshold).astype(np.int32)
    rows = []
    for index, label in enumerate(LABELS):
        truth = targets[:, index].astype(np.int32)
        predicted = predictions[:, index]
        positives = int(truth.sum())
        negatives = int(len(truth) - positives)
        true_negative = int(((truth == 0) & (predicted == 0)).sum())
        false_positive = int(((truth == 0) & (predicted == 1)).sum())
        row = {
            "label": label,
            "support_positive": positives,
            "support_negative": negatives,
            "threshold": float(threshold),
            "precision": float(precision_score(truth, predicted, zero_division=0)),
            "recall_sensitivity": float(recall_score(truth, predicted, zero_division=0)),
            "f1": float(f1_score(truth, predicted, zero_division=0)),
            "specificity": float(true_negative / negatives) if negatives else None,
            "accuracy": float(accuracy_score(truth, predicted)),
            "roc_auc": float(roc_auc_score(truth, probabilities[:, index])) if positives and negatives else None,
            "average_precision": float(average_precision_score(truth, probabilities[:, index])) if positives else None,
        }
        rows.append(row)
    return rows


def calculate_summary_metrics(targets: np.ndarray, probabilities: np.ndarray, per_label: list[dict]) -> dict:
    predictions = (probabilities >= 0.5).astype(np.int32)
    aucs = [row["roc_auc"] for row in per_label if row["roc_auc"] is not None]
    aps = [row["average_precision"] for row in per_label if row["average_precision"] is not None]
    return {
        "images_evaluated": int(targets.shape[0]),
        "labels": len(LABELS),
        "threshold": 0.5,
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "macro_recall_sensitivity": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "macro_roc_auc": float(np.mean(aucs)) if aucs else None,
        "labels_with_defined_roc_auc": len(aucs),
        "macro_average_precision": float(np.mean(aps)) if aps else None,
        "labels_with_defined_average_precision": len(aps),
        "warning": "Research evaluation only. Scores are not calibrated clinical probabilities and are not validated for diagnosis or treatment.",
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/artifacts/resnet18_best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("ml/artifacts/evaluation"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if checkpoint.get("architecture") != "resnet18":
        raise ValueError("Checkpoint architecture is not resnet18.")
    if checkpoint.get("labels") != LABELS:
        raise ValueError("Checkpoint label order does not match the project label order.")

    image_size = int(checkpoint.get("image_size", 224))
    dataset = NIHChestXrayDataset(
        args.splits_dir / "test.csv",
        args.image_root,
        build_image_transform(image_size, training=False),
    )
    if len(dataset) == 0:
        raise ValueError("The test split is empty.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_targets, all_probabilities = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["image"].to(device))
            all_targets.append(batch["labels"].cpu().numpy())
            all_probabilities.append(torch.sigmoid(logits).cpu().numpy())

    targets = np.concatenate(all_targets, axis=0)
    probabilities = np.concatenate(all_probabilities, axis=0)
    per_label = calculate_per_label_metrics(targets, probabilities)
    summary = calculate_summary_metrics(targets, probabilities, per_label)
    report = {
        "model_checkpoint": str(args.checkpoint),
        "architecture": "resnet18",
        "device": str(device),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_validation_loss": checkpoint.get("validation_loss"),
        "summary": summary,
        "per_label": per_label,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "test_metrics.json"
    csv_path = args.output_dir / "per_label_metrics.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_label[0].keys()))
        writer.writeheader()
        writer.writerows(per_label)

    print(json.dumps(summary, indent=2))
    print(f"Per-label report: {csv_path.resolve()}")
    print(f"Full report: {json_path.resolve()}")


if __name__ == "__main__":
    main()
