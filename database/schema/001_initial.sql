-- MediScan AI minimal research metadata schema (MySQL 8+).
-- Do not store X-ray bytes, names, dates of birth, or other direct identifiers here.
CREATE DATABASE IF NOT EXISTS mediscan_ai CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE mediscan_ai;

CREATE TABLE IF NOT EXISTS analyses (
    analysis_id CHAR(36) NOT NULL PRIMARY KEY,
    image_sha256 CHAR(64) NOT NULL,
    original_filename VARCHAR(255) NULL,
    status ENUM('accepted', 'processing', 'completed', 'failed') NOT NULL DEFAULT 'accepted',
    model_name VARCHAR(100) NULL,
    model_version VARCHAR(100) NULL,
    agent_explanation TEXT NULL,
    verification_json JSON NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP NULL,
    disclaimer_version VARCHAR(30) NOT NULL DEFAULT 'research-only-v1',
    INDEX idx_analyses_created_at (created_at),
    INDEX idx_analyses_status (status)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS analysis_findings (
    finding_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    analysis_id CHAR(36) NOT NULL,
    label VARCHAR(80) NOT NULL,
    raw_logit FLOAT NULL,
    sigmoid_score FLOAT NOT NULL,
    score_type VARCHAR(50) NOT NULL DEFAULT 'uncalibrated_sigmoid_score',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_findings_analysis FOREIGN KEY (analysis_id) REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    UNIQUE KEY uq_analysis_label (analysis_id, label)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS evidence_sources (
    source_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    analysis_id CHAR(36) NOT NULL,
    title VARCHAR(500) NOT NULL,
    url VARCHAR(2048) NOT NULL,
    source_snippet TEXT NULL,
    retrieved_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_sources_analysis FOREIGN KEY (analysis_id) REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    INDEX idx_sources_analysis (analysis_id)
) ENGINE=InnoDB;
