# Database

Run schema/001_initial.sql against MySQL 8+ to create the metadata schema.

- analyses: processing status, SHA-256 image fingerprint, model metadata, timestamps.
- analysis_findings: one row per model label and its uncalibrated score.
- evidence_sources: traceable literature URLs and short retrieved snippets.
- analyses.agent_explanation and analyses.verification_json: optional agent summary and verification metadata.

For a fresh database, run schema/001_initial.sql. If you already created the older schema before agent-result fields were added, run schema/002_agent_results.sql once. Do not run migration 002 after the updated 001 file, because 001 already includes those columns.

The FastAPI service optionally persists analysis metadata, model scores, evidence sources, and agent verification output when DATABASE_URL is explicitly configured. It does not store image bytes or the original upload filename. The database must exist before the API starts; schema/001_initial.sql creates it. Configure database credentials through local environment variables, never in Git.
