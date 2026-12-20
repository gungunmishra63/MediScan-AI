# Backend — FastAPI

The backend validates uploaded images and calls the project's trained ResNet-18 model through a lazy inference adapter. It deliberately does **not** generate sample/fake scores when a checkpoint is missing.

## Structure
- `app/main.py`: API routes and app configuration.
- `app/core/config.py`: environment-backed settings.
- `app/services/image_validation.py`: MIME, size, image integrity, and dimensions checks.
- `app/services/inference.py`: lazy loading of the trained model, 14-label inference, and class-specific Grad-CAM overlay generation.
- `tests/`: image-validation tests.

## Run locally
From the repository root:

```bash
python -m venv .venv
# activate the environment, then:
pip install -r backend/requirements.txt
pip install -r ml/requirements.txt
pip install -r ml/requirements-training.txt
uvicorn app.main:app --app-dir backend --reload
```

Open `http://127.0.0.1:8000/docs`. Health check: `GET /health`.

Upload a JPEG/PNG to `POST /api/v1/analyses` using the `file` form field. Until `MODEL_PATH` points to a trained project checkpoint, the API returns HTTP 503 with `MODEL_UNAVAILABLE`; it never pretends that a simulated response is a model prediction.

## Configuration
Copy the root `.env.example` to `.env` and set `MODEL_PATH` to the trained checkpoint. Database persistence and agent orchestration are separate integration steps; the SQL schema and LangGraph workflow are present but are not yet wired into the HTTP route. Never commit `.env`, API keys, medical images, or trained weights.

## Important boundary
This is an educational research prototype, not a medical device. Scores are uncalibrated and must not be used for diagnosis, treatment, or triage.
