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

def model_status() -> tuple[bool, str | None]:
    settings = get_settings()
    path = Path(settings.model_path)
    return path.is_file() and _model is not None, _load_error

def predict(image: Image.Image) -> list[dict[str, float | str]]:
    global _model, _transform, _device, _load_error
    settings = get_settings()
    checkpoint_path = Path(settings.model_path)
    if not checkpoint_path.is_file():
        raise RuntimeError("Trained model checkpoint is not available. Complete the NIH dataset training pipeline first.")
    with _lock:
        if _model is None:
            try:
                import torch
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
            except Exception as exc:
                _load_error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError("The trained model could not be loaded. Check the checkpoint and ML dependencies.") from exc
    import torch
    tensor = _transform(image).unsqueeze(0).to(_device)
    with torch.inference_mode():
        logits = _model(tensor)[0]
        scores = torch.sigmoid(logits).detach().cpu().tolist()
    return [{"label": label, "score": float(score), "score_type": "uncalibrated_sigmoid_score"} for label, score in zip(LABELS, scores)]
