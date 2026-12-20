"""FastAPI application entry point."""
import base64
from datetime import datetime, timezone
from io import BytesIO
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.core.config import get_settings
from app.schemas import HealthResponse, AnalysisResult
from app.db import database_enabled, get_db, init_database
from app.services.image_validation import read_validated_image
from app.services.inference import LABELS, model_status, predict, generate_explanation_overlay
from app.services.persistence import get_analysis, save_analysis, save_evidence, save_agent_result

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.3.0", description="Research-only chest X-ray image analysis prototype.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["*"])

@app.on_event("startup")
def startup():
    if database_enabled():
        init_database()

@app.get("/", tags=["meta"])
def root():
    return {"service": settings.app_name, "docs": "/docs", "disclaimer": "Research prototype only; not for clinical use."}

@app.get("/health", response_model=HealthResponse, tags=["health"])
def health():
    loaded, _ = model_status()
    db_enabled = database_enabled()
    return HealthResponse(status="ok" if loaded else "degraded", service=settings.app_name, model_loaded=loaded, database_enabled=db_enabled)

@app.post(f"{settings.api_v1_prefix}/analyses", response_model=AnalysisResult, tags=["analysis"])
async def create_analysis(file: UploadFile = File(...), db: Session | None = Depends(get_db)):
    image_bytes, image = await read_validated_image(file, max_bytes=settings.max_upload_bytes, allowed_types=settings.allowed_image_types)
    try:
        findings = predict(image)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": str(exc)}) from exc

    analysis_id = save_analysis(db, image_bytes, file.filename, findings)
    # Explain the highest-scoring model output by default. This is attribution,
    # not a diagnosis or proof that the finding is present.
    top_finding = max(findings, key=lambda item: float(item["score"]))
    gradcam_label = str(top_finding["label"])
    gradcam_overlay_base64 = None
    agent_warnings = []
    try:
        overlay, _ = generate_explanation_overlay(image, LABELS.index(gradcam_label))
        buffer = BytesIO()
        overlay.save(buffer, format="PNG", optimize=True)
        gradcam_overlay_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception as exc:
        agent_warnings.append(f"Grad-CAM unavailable: {type(exc).__name__}.")

    agent_explanation = None
    evidence = []
    verification = None
    try:
        from agents.graph import run_analysis_agents
        agent_result = run_analysis_agents(analysis_id, findings)
        agent_explanation = agent_result.get("explanation")
        evidence = agent_result.get("evidence", [])
        agent_warnings.extend(agent_result.get("warnings", []))
        verification = agent_result.get("verification")
        save_evidence(db, analysis_id, evidence)
    except ImportError:
        agent_warnings.append("Agent workflow is not installed. Install agents/requirements.txt to enable it.")
    except Exception as exc:
        agent_warnings.append(f"Agent workflow unavailable: {type(exc).__name__}.")
    save_agent_result(db, analysis_id, agent_explanation, verification)

    return AnalysisResult(analysis_id=analysis_id, status="completed", filename=file.filename or "uploaded-image", created_at=datetime.now(timezone.utc), findings=findings, gradcam_available=gradcam_overlay_base64 is not None, gradcam_label=gradcam_label if gradcam_overlay_base64 else None, gradcam_overlay_base64=gradcam_overlay_base64, agent_explanation=agent_explanation, evidence=evidence, agent_warnings=agent_warnings, verification=verification)

@app.get(f"{settings.api_v1_prefix}/analyses/{{analysis_id}}", response_model=AnalysisResult, tags=["analysis"])
def read_analysis(analysis_id: str, db: Session | None = Depends(get_db)):
    if db is None:
        raise HTTPException(status_code=503, detail={"code": "DATABASE_DISABLED", "message": "Set DATABASE_URL to enable persistent analysis history."})
    row = get_analysis(db, analysis_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    findings = [{"label": item.label, "score": item.sigmoid_score, "score_type": item.score_type} for item in row.findings]
    from app.models import EvidenceSource
    sources = db.scalars(select(EvidenceSource).where(EvidenceSource.analysis_id == analysis_id)).all()
    evidence = [{"title": item.title, "url": item.url, "content": item.source_snippet or ""} for item in sources]
    return AnalysisResult(analysis_id=row.analysis_id, status=row.status, filename="uploaded-image", created_at=row.created_at, findings=findings, evidence=evidence, agent_explanation=row.agent_explanation, verification=row.verification_json, gradcam_available=False, agent_warnings=["Grad-CAM overlays are returned only with the original upload response and are not persisted." ])
