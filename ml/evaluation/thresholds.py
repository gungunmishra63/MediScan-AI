"""Validation-only decision-threshold selection utilities."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def select_f1_thresholds(targets: np.ndarray, probabilities: np.ndarray) -> list[float]:
    """Choose one F1-maximizing threshold per label using validation data only.

    Labels without both classes use 0.5 because a validation-derived optimum
    cannot be estimated reliably for them. Ties use the first maximizing
    threshold returned by precision_recall_curve.
    """
    if targets.ndim != 2 or probabilities.shape != targets.shape or targets.shape[0] == 0:
        raise ValueError("targets and probabilities must be matching non-empty 2D arrays.")
    if not np.isin(targets, [0, 1]).all():
        raise ValueError("targets must contain only binary 0/1 values.")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite values between 0 and 1.")

    thresholds: list[float] = []
    for index in range(targets.shape[1]):
        truth = targets[:, index].astype(np.int32)
        if len(np.unique(truth)) < 2:
            thresholds.append(0.5)
            continue
        precision, recall, candidates = precision_recall_curve(truth, probabilities[:, index])
        if len(candidates) == 0:
            thresholds.append(0.5)
            continue
        denominator = precision[:-1] + recall[:-1]
        f1 = np.divide(
            2 * precision[:-1] * recall[:-1],
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        thresholds.append(float(candidates[int(np.argmax(f1))]))
    return thresholds
