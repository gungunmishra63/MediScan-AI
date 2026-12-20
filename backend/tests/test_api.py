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
