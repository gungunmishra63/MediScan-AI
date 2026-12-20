"""Tests for training utilities that do not require downloading NIH images."""
import numpy as np
import pandas as pd
import pytest
import torch

from ml.data.nih_dataset import LABELS
from ml.training.train_baseline import calculate_pos_weights


def _frame(rows):
    return pd.DataFrame(rows, columns=LABELS)


def test_calculate_pos_weights_uses_negative_to_positive_ratio_and_cap():
    rows = np.zeros((10, len(LABELS)), dtype=np.float32)
    rows[:2, 0] = 1
    rows[:1, 1] = 1
    rows[:, 2] = 1
    weights = calculate_pos_weights(_frame(rows), max_weight=5)

    assert weights.dtype == torch.float32
    assert weights[0].item() == pytest.approx(4.0)
    assert weights[1].item() == pytest.approx(5.0)
    # All-positive and all-negative columns have no defined ratio.
    assert weights[2].item() == pytest.approx(1.0)
    assert weights[3].item() == pytest.approx(1.0)


def test_calculate_pos_weights_rejects_invalid_values():
    rows = np.zeros((2, len(LABELS)), dtype=np.float32)
    rows[0, 0] = 2
    with pytest.raises(ValueError, match="0/1"):
        calculate_pos_weights(_frame(rows))


def test_calculate_pos_weights_requires_all_label_columns():
    with pytest.raises(ValueError, match="missing columns"):
        calculate_pos_weights(pd.DataFrame({"image": ["sample.png"]}))
