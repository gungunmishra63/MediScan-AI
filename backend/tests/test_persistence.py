from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from app.db import Base
from app.models import Analysis, EvidenceSource
from app.services.persistence import get_analysis, save_analysis, save_evidence, save_agent_result

def test_analysis_and_evidence_round_trip_in_sqlite():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        findings = [{"label": "Effusion", "score": 0.42, "score_type": "uncalibrated_sigmoid_score"}]
        analysis_id = save_analysis(session, b"test-image-bytes", "private-upload-name.png", findings)
        save_agent_result(session, analysis_id, "A cautious evidence summary.", {"source_url_format_check": True, "claim_level_verification": False})
        save_evidence(session, analysis_id, [
            {"title": "Research paper", "url": "https://example.org/paper", "content": "A short abstract."},
            {"title": "Unsafe URL", "url": "http://example.org/no", "content": "Should be skipped."},
        ])
        row = get_analysis(session, analysis_id)
        assert row is not None
        assert row.original_filename is None
        assert row.agent_explanation == "A cautious evidence summary."
        assert row.verification_json["claim_level_verification"] is False
        assert len(row.findings) == 1
        assert row.findings[0].label == "Effusion"
        sources = session.scalars(select(EvidenceSource).where(EvidenceSource.analysis_id == analysis_id)).all()
        assert len(sources) == 1
        assert sources[0].url == "https://example.org/paper"
        assert sources[0].source_snippet == "A short abstract."
