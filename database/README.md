# Database

Run schema/001_initial.sql against MySQL 8+ to create the metadata schema.

- analyses: processing status, SHA-256 image fingerprint, model metadata, timestamps.
- analysis_findings: one row per model label and its uncalibrated score.
- evidence_sources: schema reserved for traceable literature URLs and short retrieved snippets; API persistence of evidence is not wired yet.

The FastAPI service optionally persists analysis metadata and model scores when DATABASE_URL is explicitly configured. It does not store image bytes or the original upload filename. The database must exist before the API starts; schema/001_initial.sql creates it. Configure database credentials through local environment variables, never in Git.
