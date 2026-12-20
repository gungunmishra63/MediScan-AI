"""Optional SQLAlchemy persistence. Disabled unless DATABASE_URL is explicitly configured."""
from collections.abc import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from app.core.config import get_settings

class Base(DeclarativeBase):
    pass

settings = get_settings()
_engine = create_engine(settings.database_url, pool_pre_ping=True) if settings.database_url else None
SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False) if _engine else None

def init_database() -> None:
    if _engine is not None:
        from app.models import Analysis, AnalysisFinding, EvidenceSource  # noqa: F401
        Base.metadata.create_all(bind=_engine)

def get_db() -> Generator[Session | None, None, None]:
    if SessionLocal is None:
        yield None
        return
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()

def database_enabled() -> bool:
    return _engine is not None
