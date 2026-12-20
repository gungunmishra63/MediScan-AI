"""Unit tests for held-out evaluation metric calculations."""
import numpy as np
import pytest

from ml.data.nih_dataset import LABELS
from ml.evaluation.evaluate_test_set import (
    calculate_per_label_metrics,
    calculate_summary_metrics,
)
from ml.evaluation.thresholds import select_f1_thresholds


def _arrays():
    targets = np.zeros((4, len(LABELS)), dtype=np.int32)
    probabilities = np.zeros((4, len(LABELS)), dtype=np.float32)
    targets[:, 0] = [1, 1, 0, 0]
    probabilities[:, 0] = [0.9, 0.8, 0.2, 0.1]
    # One class with no positives exercises undefined average precision.
    targets[:, 1] = 0
    probabilities[:, 1] = [0.1, 0.2, 0.3, 0.4]
    # One class with no negatives exercises undefined ROC-AUC.
    targets[:, 2] = 1
    probabilities[:, 2] = [0.9, 0.8, 0.7, 0.6]
    return targets, probabilities


def test_per_label_metrics_report_perfect_separable_class():
    targets, probabilities = _arrays()
    rows = calculate_per_label_metrics(targets, probabilities)
    assert rows[0]["precision"] == pytest.approx(1.0)
    assert rows[0]["recall_sensitivity"] == pytest.approx(1.0)
    assert rows[0]["specificity"] == pytest.approx(1.0)
    assert rows[0]["roc_auc"] == pytest.approx(1.0)
    assert rows[0]["average_precision"] == pytest.approx(1.0)
    assert rows[0]["true_positive"] == 2
    assert rows[0]["false_positive"] == 0
    assert rows[0]["true_negative"] == 2
    assert rows[0]["false_negative"] == 0


def test_undefined_ranking_metrics_are_null():
    targets, probabilities = _arrays()
    rows = calculate_per_label_metrics(targets, probabilities)
    assert rows[1]["roc_auc"] is None
    assert rows[1]["average_precision"] is None
    assert rows[2]["roc_auc"] is None


def test_summary_includes_image_count_and_macro_metrics():
    targets, probabilities = _arrays()
    rows = calculate_per_label_metrics(targets, probabilities)
    summary = calculate_summary_metrics(targets, probabilities, rows)
    assert summary["images_evaluated"] == 4
    assert summary["labels"] == len(LABELS)
    assert summary["labels_with_defined_roc_auc"] == 1


@pytest.mark.parametrize(
    "targets, probabilities",
    [
        (np.zeros((2, 14)), np.zeros((3, 14))),
        (np.zeros((0, 14)), np.zeros((0, 14))),
        (np.full((2, 14), 2), np.zeros((2, 14))),
        (np.zeros((2, 14)), np.full((2, 14), 1.5)),
    ],
)
def test_invalid_metric_inputs_are_rejected(targets, probabilities):
    with pytest.raises(ValueError):
        calculate_per_label_metrics(targets, probabilities)


def test_validation_threshold_selection_finds_separating_cutoff():
    targets = np.zeros((4, len(LABELS)), dtype=np.int32)
    probabilities = np.full((4, len(LABELS)), 0.1, dtype=np.float32)
    targets[:, 0] = [1, 1, 0, 0]
    probabilities[:, 0] = [0.9, 0.8, 0.2, 0.1]
    thresholds = select_f1_thresholds(targets, probabilities)
    assert len(thresholds) == len(LABELS)
    assert thresholds[0] == pytest.approx(0.8)
    assert thresholds[1:] == [0.5] * (len(LABELS) - 1)


def test_per_label_metrics_apply_distinct_thresholds():
    targets, probabilities = _arrays()
    thresholds = [0.5] * len(LABELS)
    thresholds[0] = 0.85
    rows = calculate_per_label_metrics(targets, probabilities, thresholds)
    assert rows[0]["threshold"] == pytest.approx(0.85)
    assert rows[0]["recall_sensitivity"] == pytest.approx(0.5)


def test_validation_threshold_selection_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        select_f1_thresholds(np.zeros((2, 14)), np.zeros((3, 14)))
    with pytest.raises(ValueError):
        select_f1_thresholds(np.full((2, 14), 2), np.zeros((2, 14)))
    with pytest.raises(ValueError):
        select_f1_thresholds(np.zeros((2, 14)), np.full((2, 14), np.nan))


def test_metric_calculation_rejects_wrong_threshold_count():
    targets, probabilities = _arrays()
    with pytest.raises(ValueError):
        calculate_per_label_metrics(targets, probabilities, [0.5, 0.5])
