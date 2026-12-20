"""Lazy bridge to the trained ResNet model; never substitutes fabricated predictions."""
from pathlib import Path
from threading import Lock
from typing import Any
from PIL import Image
from app.core.config import get_settings

LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
_lock = Lock()
_model: Any = None
_transform: Any = None
_device: Any = None
_load_error: str | None = None
_torch: Any = None

def _load_model() -> bool:
    global _model, _transform, _device, _load_error, _torch
    if _model is not None:
        return True
    settings = get_settings()
    checkpoint_path = Path(settings.model_path)
    if not checkpoint_path.is_file():
        _load_error = "Trained model checkpoint is not available. Complete the NIH dataset training pipeline first."
        return False
    with _lock:
        if _model is not None:
            return True
        try:
            import torch
            _torch = torch
            from ml.models.resnet_baseline import build_model
            from ml.preprocessing.image_transforms import build_image_transform
            requested = settings.model_device
            _device = torch.device(requested if requested == "cpu" or torch.cuda.is_available() else "cpu")
            checkpoint = torch.load(checkpoint_path, map_location=_device, weights_only=True)
            _model = build_model(pretrained=False)
            state = checkpoint.get("model_state_dict", checkpoint)
            _model.load_state_dict(state)
            _model.to(_device).eval()
            _transform = build_image_transform(image_size=int(checkpoint.get("image_size", 224)), training=False)
            _load_error = None
            return True
        except Exception as exc:
            _load_error = f"{type(exc).__name__}: {exc}"
            _model = None
            _transform = None
            _device = None
            return False

def model_status() -> tuple[bool, str | None]:
    available = _load_model()
    return available, _load_error

def predict(image: Image.Image) -> list[dict[str, float | str]]:
    if not _load_model():
        raise RuntimeError(_load_error or "Trained model checkpoint is unavailable.")
    tensor = _transform(image).unsqueeze(0).to(_device)
    with _torch.inference_mode():
        logits = _model(tensor)[0]
        scores = _torch.sigmoid(logits).detach().cpu().tolist()
    return [{"label": label, "score": float(score), "score_type": "uncalibrated_sigmoid_score"} for label, score in zip(LABELS, scores)]

def generate_explanation_overlay(image: Image.Image, target_class: int, alpha: float = 0.4) -> tuple[Image.Image, float]:
    """Generate a class-specific Grad-CAM overlay using the same loaded model and transform."""
    if not _load_model():
        raise RuntimeError(_load_error or "Trained model checkpoint is unavailable.")
    from ml.explainability.gradcam import generate_gradcam, create_gradcam_overlay
    tensor = _transform(image).unsqueeze(0).to(_device)
    heatmap, logit = generate_gradcam(_model, tensor, target_class=target_class, target_layer=_model.layer4[-1])
    return create_gradcam_overlay(image, heatmap, alpha=alpha), float(_torch.sigmoid(_torch.tensor(logit)).item())
