"""Stable API response schemas. Scores are raw model outputs unless stated otherwise."""
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    model_loaded: bool
    database_enabled: bool

class AnalysisResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    analysis_id: str
    status: str
    filename: str
    created_at: datetime
    findings: list[dict] = Field(default_factory=list)
    gradcam_available: bool = False
    gradcam_label: str | None = None
    gradcam_overlay_base64: str | None = None
    agent_explanation: str | None = None
    evidence: list[dict] = Field(default_factory=list)
    agent_warnings: list[str] = Field(default_factory=list)
    verification: dict | None = None
    disclaimer: str = "Research prototype only; not for diagnosis, treatment, or triage."
