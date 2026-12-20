"""Stable API response schemas. Scores are raw model outputs unless stated otherwise."""
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    model_loaded: bool
    database_configured: bool

class AnalysisAccepted(BaseModel):
    analysis_id: str
    status: Literal["accepted"] = "accepted"
    filename: str
    message: str
    disclaimer: str = "Research prototype only; not for diagnosis, treatment, or triage."

class AnalysisResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    analysis_id: str
    status: str
    filename: str
    created_at: datetime
    findings: list[dict] = Field(default_factory=list)
    gradcam_available: bool = False
    explanation: str | None = None
    disclaimer: str = "Research prototype only; not for diagnosis, treatment, or triage."
