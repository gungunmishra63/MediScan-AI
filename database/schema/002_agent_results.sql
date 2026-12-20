-- Apply once to databases created with the earlier 001_initial.sql version.
-- MySQL 8+.
ALTER TABLE analyses
    ADD COLUMN agent_explanation TEXT NULL,
    ADD COLUMN verification_json JSON NULL;
