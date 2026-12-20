"""Train a ResNet-18 baseline on prepared NIH ChestX-ray14 split CSVs."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from ml.data.nih_dataset import LABELS, NIHChestXrayDataset
from ml.evaluation.thresholds import select_f1_thresholds
from ml.models.resnet_baseline import build_model
from ml.preprocessing.image_transforms import build_image_transform


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pos-weight", type=float, default=20.0)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_pos_weights(label_frame, max_weight: float = 20.0) -> torch.Tensor:
    """Compute capped negative/positive ratios from training labels only.

    A label with no positives or no negatives receives weight 1.0 because its
    ratio is undefined and it cannot provide a useful class-balance signal.
    """
    if max_weight < 1.0:
        raise ValueError("max_weight must be at least 1.0.")

    missing = set(LABELS) - set(label_frame.columns)
    if missing:
        raise ValueError(f"Training labels are missing columns: {sorted(missing)}")

    values = label_frame[LABELS].to_numpy(dtype=np.float64)
    if values.size == 0 or not np.isin(values, [0.0, 1.0]).all():
        raise ValueError("Training labels must be a non-empty multi-hot 0/1 matrix.")

    positives = values.sum(axis=0)
    negatives = values.shape[0] - positives
    weights = np.ones(len(LABELS), dtype=np.float32)
    valid = (positives > 0) & (negatives > 0)
    weights[valid] = np.minimum(negatives[valid] / positives[valid], max_weight)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_targets, all_probabilities = [], []

    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["labels"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        all_targets.append(targets.detach().cpu().numpy())
        all_probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())

    targets_np = np.concatenate(all_targets, axis=0)
    probabilities_np = np.concatenate(all_probabilities, axis=0)
    return total_loss / len(loader.dataset), targets_np, probabilities_np


def calculate_metrics(targets, probabilities):
    predictions = (probabilities >= 0.5).astype("int32")
    metrics = {
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(targets, predictions, average="macro", zero_division=0)),
    }

    auc_values = []
    for index in range(targets.shape[1]):
        # ROC-AUC is undefined if a split contains only positives or only negatives.
        if len(np.unique(targets[:, index])) == 2:
            auc_values.append(roc_auc_score(targets[:, index], probabilities[:, index]))
    metrics["macro_roc_auc"] = float(np.mean(auc_values)) if auc_values else None
    metrics["labels_with_defined_auc"] = len(auc_values)
    return metrics


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.max_pos_weight < 1:
        raise ValueError("epochs, batch size, and learning rate must be positive; max-pos-weight must be at least 1.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_data = NIHChestXrayDataset(
        args.splits_dir / "train.csv",
        args.image_root,
        build_image_transform(args.image_size, training=True),
    )
    val_data = NIHChestXrayDataset(
        args.splits_dir / "validation.csv",
        args.image_root,
        build_image_transform(args.image_size, training=False),
    )

    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )

    model = build_model(pretrained=not args.no_pretrained).to(device)
    pos_weight = calculate_pos_weights(train_data.frame, args.max_pos_weight).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_loss = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_targets, val_probabilities = run_epoch(
            model, val_loader, criterion, device
        )
        metrics = calculate_metrics(val_targets, val_probabilities)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            **metrics,
        }
        history.append(row)
        print(json.dumps(row))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "labels": LABELS,
                    "image_size": args.image_size,
                    "architecture": "resnet18",
                    "seed": args.seed,
                    "epoch": epoch,
                    "validation_loss": val_loss,
                    "pos_weight": pos_weight.detach().cpu().tolist(),
                },
                args.output_dir / "resnet18_best.pt",
            )

    # Freeze per-label F1 thresholds from the selected checkpoint's validation predictions.
    checkpoint_path = args.output_dir / "resnet18_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, final_val_targets, final_val_probabilities = run_epoch(
        model, val_loader, criterion, device
    )
    validation_thresholds = select_f1_thresholds(final_val_targets, final_val_probabilities)
    checkpoint["validation_thresholds"] = validation_thresholds
    checkpoint["threshold_selection"] = "per-label F1 maximization on validation split"
    torch.save(checkpoint, checkpoint_path)

    with (args.output_dir / "training_history.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "device": str(device),
                "seed": args.seed,
                "labels": LABELS,
                "pos_weight": pos_weight.detach().cpu().tolist(),
                "max_pos_weight": args.max_pos_weight,
                "history": history,
                "warning": "Research baseline only; not clinically validated.",
            },
            handle,
            indent=2,
        )
    print(f"Best validation loss: {best_val_loss:.5f}")
    print(f"Artifacts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
