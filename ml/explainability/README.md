# Grad-CAM Explainability

Grad-CAM creates a coarse heatmap of image regions that influence one selected model output. For the ResNet-18 baseline, the default target layer is the final convolutional block, `model.layer4[-1]`.

## Example

Run from the repository root after installing the ML dependencies and obtaining a trained checkpoint:

```python
from PIL import Image
import torch

from ml.models.resnet_baseline import build_model
from ml.preprocessing.image_transforms import build_image_transform
from ml.explainability.gradcam import generate_gradcam, save_gradcam_overlay

checkpoint = torch.load("ml/artifacts/resnet18_best.pt", map_location="cpu")
model = build_model(pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

image = Image.open("path/to/chest_xray.png").convert("RGB")
transform = build_image_transform(checkpoint.get("image_size", 224), training=False)
input_tensor = transform(image).unsqueeze(0)

# Explain one output index (0 through 13).
heatmap, selected_logit = generate_gradcam(model, input_tensor, target_class=0)
save_gradcam_overlay(image, heatmap, "ml/artifacts/gradcam_overlay.png")

print("Selected output logit:", selected_logit)
```

The selected logit is a raw model score, not a calibrated probability. To display a sigmoid score separately, apply `torch.sigmoid` to the corresponding model logit.

## Interpretation and limitations

- The heatmap indicates regions that influenced a particular model output; it does not prove a disease is present.
- Grad-CAM is coarse and can be unstable or misleading.
- A visually plausible heatmap does not establish model correctness or clinical validity.
- Explain one class at a time. Different output classes can produce different heatmaps.
- Always display the original image and heatmap together, and retain the research-only disclaimer.
