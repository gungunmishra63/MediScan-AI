"""Grad-CAM utilities for CNN image-classification models.

Grad-CAM highlights spatial regions that influence one selected output logit.
It is a model-attribution visualization, not a medical explanation or proof
that a finding is present.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    target_layer: torch.nn.Module | None = None,
) -> tuple[np.ndarray, float]:
    """Return a normalized 2-D heatmap and selected class logit.

    Args:
        model: A classification model returning shape [batch, classes].
        input_tensor: Preprocessed image tensor with shape [1, channels, height, width].
        target_class: Output index to explain.
        target_layer: CNN feature layer. Defaults to model.layer4[-1] for ResNet.

    Returns:
        (heatmap, logit), where heatmap is float32 in [0, 1].

    Note:
        This implementation explains one image and one output class per call.
    """
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError("input_tensor must have shape [1, channels, height, width].")

    if target_layer is None:
        if not hasattr(model, "layer4"):
            raise ValueError("Pass target_layer explicitly for models without model.layer4.")
        target_layer = model.layer4[-1]

    was_training = model.training
    model.eval()
    captured: dict[str, torch.Tensor] = {}

    def capture_activation(_module, _inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("The selected target layer must return a tensor.")
        output.retain_grad()
        captured["activation"] = output

    hook = target_layer.register_forward_hook(capture_activation)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(input_tensor)
            if logits.ndim != 2:
                raise ValueError("Model output must have shape [batch, classes].")
            if not 0 <= target_class < logits.shape[1]:
                raise ValueError(
                    f"target_class must be between 0 and {logits.shape[1] - 1}."
                )
            selected_logit = logits[0, target_class]
            selected_logit.backward()

        activations = captured.get("activation")
        if activations is None or activations.grad is None:
            raise RuntimeError(
                "Gradients were not captured. Choose a differentiable CNN feature layer."
            )

        gradients = activations.grad
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam = cam.detach()
        cam_min = cam.min()
        cam_max = cam.max()
        if (cam_max - cam_min).item() > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        heatmap = cam.cpu().numpy().astype(np.float32)
        return heatmap, float(selected_logit.detach().cpu().item())
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def create_gradcam_overlay(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> Image.Image:
    """Blend a red/yellow Grad-CAM heatmap over the original image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    if heatmap.ndim != 2:
        raise ValueError("heatmap must be a 2-D array.")

    image = original_image.convert("RGB")
    normalized = np.nan_to_num(heatmap, nan=0.0, posinf=1.0, neginf=0.0)
    normalized = np.clip(normalized, 0.0, 1.0)
    grayscale = Image.fromarray((normalized * 255).astype(np.uint8), mode="L")
    grayscale = grayscale.resize(image.size, Image.Resampling.BILINEAR)
    colored = ImageOps.colorize(
        grayscale,
        black="#000000",
        white="#ffcc00",
        blackpoint=0,
        whitepoint=255,
    )
    return Image.blend(image, colored, alpha=alpha)


def save_gradcam_overlay(
    original_image: Image.Image,
    heatmap: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.4,
) -> Path:
    """Create and save a Grad-CAM overlay, creating parent folders as needed."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    overlay = create_gradcam_overlay(original_image, heatmap, alpha=alpha)
    overlay.save(destination, format="PNG")
    return destination
