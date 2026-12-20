"""ResNet-18 baseline for 14-label chest X-ray classification."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

NUM_LABELS = 14


def build_model(pretrained: bool = True):
    """Create a ResNet-18 model that emits one logit per finding label."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, NUM_LABELS)
    return model
