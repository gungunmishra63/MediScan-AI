"""Minimal ORM models aligned with database/schema/001_initial.sql."""
from datetime import datetime
from sqlalchemy import DateTime, Float, ForeignKey, String, Text, JSON, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db import Base

class Analysis(Base):
    __tablename__ = "analyses"
    analysis_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    image_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="completed")
    model_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    agent_explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    verification_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    findings: Mapped[list["AnalysisFinding"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")

class AnalysisFinding(Base):
    __tablename__ = "analysis_findings"
    finding_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.analysis_id", ondelete="CASCADE"), nullable=False)
    label: Mapped[str] = mapped_column(String(80), nullable=False)
    sigmoid_score: Mapped[float] = mapped_column(Float, nullable=False)
    score_type: Mapped[str] = mapped_column(String(50), nullable=False, default="uncalibrated_sigmoid_score")
    analysis: Mapped[Analysis] = relationship(back_populates="findings")


class EvidenceSource(Base):
    __tablename__ = "evidence_sources"
    source_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.analysis_id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    source_snippet: Mapped[str | None] = mapped_column(String(4000), nullable=True)
