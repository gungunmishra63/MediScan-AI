"""Typed state shared by the MediScan LangGraph workflow."""
from typing import Any, TypedDict

class Evidence(TypedDict, total=False):
    title: str
    url: str
    content: str
    score: float

class AnalysisState(TypedDict, total=False):
    analysis_id: str
    findings: list[dict[str, Any]]
    evidence: list[Evidence]
    research_query: str
    explanation: str
    verification: dict[str, Any]
    warnings: list[str]
