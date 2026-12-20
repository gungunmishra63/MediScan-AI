"""Persistence helpers for completed analyses; stores hashes and scores, not image bytes."""
import hashlib
from uuid import uuid4
from sqlalchemy.orm import Session
from app.models import Analysis, AnalysisFinding

def save_analysis(session: Session | None, image_bytes: bytes, filename: str | None, findings: list[dict]) -> str:
    analysis_id = str(uuid4())
    if session is None:
        return analysis_id
    row = Analysis(analysis_id=analysis_id, image_sha256=hashlib.sha256(image_bytes).hexdigest(), original_filename=None, status="completed", model_name="resnet18-nih-chestxray14")
    row.findings = [AnalysisFinding(label=item["label"], sigmoid_score=float(item["score"]), score_type=str(item.get("score_type", "uncalibrated_sigmoid_score"))) for item in findings]
    session.add(row)
    session.commit()
    return analysis_id

def get_analysis(session: Session, analysis_id: str):
    return session.get(Analysis, analysis_id)


def save_evidence(session: Session | None, analysis_id: str, evidence: list[dict]) -> None:
    if session is None or not evidence:
        return
    from app.models import EvidenceSource
    rows = []
    for item in evidence:
        url = str(item.get("url", ""))
        if not url.startswith("https://"):
            continue
        rows.append(EvidenceSource(analysis_id=analysis_id, title=str(item.get("title", "Untitled source"))[:500], url=url[:2048], source_snippet=str(item.get("content", ""))[:4000] or None))
    if rows:
        session.add_all(rows)
        session.commit()


def save_agent_result(session: Session | None, analysis_id: str, explanation: str | None, verification: dict | None) -> None:
    if session is None:
        return
    row = session.get(Analysis, analysis_id)
    if row is None:
        return
    row.agent_explanation = explanation
    row.verification_json = verification
    session.commit()
