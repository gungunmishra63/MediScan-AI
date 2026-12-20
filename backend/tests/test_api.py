from io import BytesIO
from fastapi.testclient import TestClient
from PIL import Image
import app.main as api

def make_png():
    buffer = BytesIO()
    Image.new("RGB", (96, 96), "gray").save(buffer, format="PNG")
    return buffer.getvalue()

def test_health_reports_untrained_model_as_degraded(monkeypatch):
    monkeypatch.setattr(api, "model_status", lambda: (False, None))
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["model_loaded"] is False

def test_analysis_fails_closed_when_model_is_unavailable(monkeypatch):
    def unavailable(_image):
        raise RuntimeError("checkpoint missing")
    monkeypatch.setattr(api, "predict", unavailable)
    response = TestClient(api.app).post("/api/v1/analyses", files={"file": ("xray.png", make_png(), "image/png")})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "MODEL_UNAVAILABLE"


def test_analysis_returns_real_gradcam_payload_when_available(monkeypatch):
    import base64
    from PIL import Image
    monkeypatch.setattr(api, "predict", lambda _image: [{"label": label, "score": 0.2 + index / 100, "score_type": "uncalibrated_sigmoid_score"} for index, label in enumerate(api.LABELS)])
    monkeypatch.setattr(api, "generate_explanation_overlay", lambda image, _index: (image, 0.33))
    response = TestClient(api.app).post("/api/v1/analyses", files={"file": ("xray.png", make_png(), "image/png")})
    assert response.status_code == 200
    payload = response.json()
    assert payload["gradcam_available"] is True
    assert payload["gradcam_label"] == api.LABELS[-1]
    decoded = base64.b64decode(payload["gradcam_overlay_base64"])
    assert decoded.startswith(b"\\x89PNG\\r\\n\\x1a\\n")
