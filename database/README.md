# Database

Run `schema/001_initial.sql` against MySQL 8+ to create the minimal metadata schema.

- `analyses`: processing status, SHA-256 image fingerprint, model metadata, timestamps.
- `analysis_findings`: one row per model label and its uncalibrated score.
- `evidence_sources`: traceable literature URLs and short retrieved snippets.

The schema intentionally does not store image bytes or direct patient identifiers. Configure database credentials through local environment variables, never in Git. The API's persistence integration is a subsequent step; creating this schema does not mean the current API is already writing to it.
