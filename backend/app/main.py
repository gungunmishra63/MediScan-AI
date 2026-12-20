"""FastAPI application entry point."""
from uuid import uuid4
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.schemas import HealthResponse, AnalysisResult
from app.services.image_validation import read_validated_image
from app.services.inference import model_status, predict
from datetime import datetime, timezone

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0", description="Research-only chest X-ray image analysis prototype.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["*"])

@app.get("/", tags=["meta"])
def root():
    return {"service": settings.app_name, "docs": "/docs", "disclaimer": "Research prototype only; not for clinical use."}

@app.get("/health", response_model=HealthResponse, tags=["health"])
def health():
    loaded, _ = model_status()
    return HealthResponse(status="ok" if loaded else "degraded", service=settings.app_name, model_loaded=loaded, database_configured=bool(settings.database_url or settings.mysql_database),)

@app.post(f"{settings.api_v1_prefix}/analyses", response_model=AnalysisResult, tags=["analysis"])
async def create_analysis(file: UploadFile = File(...)):
    _, image = await read_validated_image(file, max_bytes=settings.max_upload_bytes, allowed_types=settings.allowed_image_types)
    try:
        findings = predict(image)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": str(exc)}) from exc
    return AnalysisResult(analysis_id=str(uuid4()), status="completed", filename=file.filename or "uploaded-image", created_at=datetime.now(timezone.utc), findings=findings, gradcam_available=False, explanation="Scores are raw outputs transformed with sigmoid and are not calibrated clinical probabilities.")

@app.get(f"{settings.api_v1_prefix}/analyses/{{analysis_id}}", tags=["analysis"])
def get_analysis(analysis_id: str):
    raise HTTPException(status_code=501, detail="Analysis history persistence is being added in the database phase.")
