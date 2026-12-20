import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from ml.explainability.gradcam import create_gradcam_overlay, generate_gradcam


class TinyConvClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(4, 3)

    def forward(self, x):
        x = torch.relu(self.features(x))
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def test_gradcam_returns_normalized_heatmap_and_logit():
    model = TinyConvClassifier()
    image = torch.randn(1, 3, 32, 32)

    heatmap, logit = generate_gradcam(
        model, image, target_class=1, target_layer=model.features
    )

    assert heatmap.shape == (32, 32)
    assert heatmap.dtype == np.float32
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0
    assert isinstance(logit, float)


def test_gradcam_rejects_batch_larger_than_one():
    model = TinyConvClassifier()
    image = torch.randn(2, 3, 32, 32)

    with pytest.raises(ValueError, match="shape"):
        generate_gradcam(model, image, target_class=0, target_layer=model.features)


def test_overlay_matches_original_image_dimensions():
    original = Image.new("RGB", (80, 60), color="white")
    heatmap = np.random.default_rng(7).random((16, 16), dtype=np.float32)

    overlay = create_gradcam_overlay(original, heatmap, alpha=0.35)

    assert overlay.size == original.size
    assert overlay.mode == "RGB"


def test_overlay_rejects_invalid_alpha():
    original = Image.new("RGB", (20, 20), color="white")
    with pytest.raises(ValueError, match="alpha"):
        create_gradcam_overlay(original, np.zeros((10, 10)), alpha=1.5)
