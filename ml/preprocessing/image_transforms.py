"""Image transforms shared by training, validation, and inference."""
from __future__ import annotations

from torchvision import transforms


def build_image_transform(image_size: int = 224, training: bool = False):
    """Build a consistent RGB/ImageNet-normalized transform.

    No horizontal flip is used by default because left/right orientation can
    carry clinical meaning. Training uses only a small rotation as a mild
    augmentation; validation and inference remain deterministic.
    """
    if image_size <= 0:
        raise ValueError("image_size must be a positive integer.")

    operations = [transforms.Resize((image_size, image_size))]
    if training:
        operations.append(transforms.RandomRotation(degrees=5))

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])
    return transforms.Compose(operations)
