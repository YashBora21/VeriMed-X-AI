-- =============================================================
-- VeriMed-X  —  Database Schema
-- backend/db/schema.sql
--
-- Run once:
--   psql -U postgres -d verimedx -f backend/db/schema.sql
--
-- Requires: PostgreSQL >= 14 + pgvector extension
--   Ubuntu: apt install postgresql-16-pgvector
--   Mac:    brew install pgvector
-- =============================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "pgcrypto";


-- =============================================================
-- TABLE 1: query_sessions
-- One row per user query submitted to the pipeline.
-- Stores the full final_response blob for audit and eval reuse.
-- =============================================================

CREATE TABLE IF NOT EXISTS query_sessions (
    session_id          TEXT        PRIMARY KEY,
    query               TEXT        NOT NULL,
    -- Full final_response JSON from format_output_node.
    -- JSONB for indexed field-level queries (confidence, has_conflict).
    final_response      JSONB       NOT NULL,
    overall_confidence  FLOAT       NOT NULL DEFAULT 0.0,
    reflection_count    INT         NOT NULL DEFAULT 0,
    has_conflict        BOOLEAN     NOT NULL DEFAULT FALSE,
    claim_count         INT         NOT NULL DEFAULT 0,
    -- Set by the API layer (HTTP request → response wall clock).
    processing_time_ms  FLOAT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_confidence
    ON query_sessions (overall_confidence);

CREATE INDEX IF NOT EXISTS idx_sessions_created
    ON query_sessions (created_at DESC);


-- =============================================================
-- TABLE 2: claim_ledger
-- One row per verified AtomicClaim.
-- Central store for claim reuse and evaluation metrics.
-- =============================================================

CREATE TABLE IF NOT EXISTS claim_ledger (
    id                       BIGSERIAL   PRIMARY KEY,

    -- Stable identifier within session ("C001", "C002", ...)
    claim_id                 TEXT        NOT NULL,

    -- Original claim text (hedging preserved — never stripped)
    claim_text               TEXT        NOT NULL,

    -- 384-dim embedding of claim_text (all-MiniLM-L6-v2).
    -- Used for cosine-similarity reuse in find_similar_claim().
    claim_embedding          VECTOR(384),

    -- Verification result
    verdict                  TEXT        NOT NULL
                             CHECK (verdict IN (
                                 'SUPPORTED',
                                 'NOT_SUPPORTED',
                                 'CONTRADICTED',
                                 'EVIDENCE_INCONCLUSIVE',
                                 'INSUFFICIENT_EVIDENCE'
                             )),
    confidence               FLOAT       NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    nli_score                FLOAT       NOT NULL CHECK (nli_score BETWEEN 0.0 AND 1.0),
    authority_weighted_score FLOAT       NOT NULL CHECK (authority_weighted_score BETWEEN 0.0 AND 1.0),
    evidence_strength        TEXT        NOT NULL CHECK (evidence_strength IN ('Weak', 'Moderate', 'Strong')),

    -- Priority: dosage / contraindication / interaction / monitoring
    is_priority              BOOLEAN     NOT NULL DEFAULT FALSE,

    -- Medical qualifiers for context-aware reuse (population, dose, comparator, outcome, polarity)
    qualifiers               JSONB       NOT NULL DEFAULT '{}',
    source_version           TEXT,
    is_stale                 BOOLEAN     NOT NULL DEFAULT FALSE,

    -- Safety miss: priority claim that returned NOT_SUPPORTED or INSUFFICIENT.
    -- Computed at insert time; queryable without re-evaluating the expression.
    is_safety_miss           BOOLEAN     NOT NULL DEFAULT FALSE,

    -- Chunk citation labels from the source sentence
    cited_chunks             TEXT[]      NOT NULL DEFAULT '{}',

    -- Top supporting source metadata (for display without joining)
    top_source_name          TEXT,
    top_source_pmid          TEXT,
    top_source_url           TEXT,
    top_authority_score      FLOAT,

    -- Reasoning string from VerificationAgent
    reasoning                TEXT,

    -- Simplified evidence arrays (source metadata only, no chunk text)
    supporting_evidence      JSONB       NOT NULL DEFAULT '[]',
    contradicting_evidence   JSONB       NOT NULL DEFAULT '[]',

    -- Parent session
    session_id               TEXT        NOT NULL
                             REFERENCES query_sessions(session_id) ON DELETE CASCADE,
    query                    TEXT        NOT NULL,
    position                 INT         NOT NULL DEFAULT 1,

    created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ledger_session
    ON claim_ledger (session_id, claim_id);

CREATE INDEX IF NOT EXISTS idx_ledger_verdict
    ON claim_ledger (verdict);

-- Partial index: only index rows where a safety miss occurred.
-- Much smaller than a full-table index; fast for safety audits.
CREATE INDEX IF NOT EXISTS idx_ledger_safety_miss
    ON claim_ledger (is_safety_miss)
    WHERE is_safety_miss = TRUE;

-- Semantic similarity index (IVFFlat, cosine distance).
-- IVFFlat chosen over HNSW: lower memory at BE-project scale
-- (tens of thousands of claims). Switch to HNSW if latency
-- becomes an issue with hundreds of thousands of rows.
-- Requires >= 300 rows before the index is used; claim_ledger.py
-- falls back to sequential scan below that threshold.
CREATE INDEX IF NOT EXISTS idx_ledger_embedding
    ON claim_ledger USING ivfflat (claim_embedding vector_cosine_ops)
    WITH (lists = 100);


-- =============================================================
-- TABLE 3: source_authority_log
-- One row per evidence chunk retrieved per session.
-- Feeds the evaluation dashboard: corpus quality, Tier distribution.
-- =============================================================

CREATE TABLE IF NOT EXISTS source_authority_log (
    id              BIGSERIAL   PRIMARY KEY,
    session_id      TEXT        NOT NULL
                    REFERENCES query_sessions(session_id) ON DELETE CASCADE,
    source_name     TEXT        NOT NULL,
    source_type     TEXT        NOT NULL,
    authority_score FLOAT       NOT NULL,
    pmid            TEXT,
    title           TEXT,
    year            INT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_source_log_session
    ON source_authority_log (session_id);

CREATE INDEX IF NOT EXISTS idx_source_log_source
    ON source_authority_log (source_name);


-- =============================================================
-- VIEWS  (evaluation dashboard)
-- =============================================================

CREATE OR REPLACE VIEW verdict_distribution AS
SELECT
    verdict,
    COUNT(*)                                             AS count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2)  AS pct
FROM claim_ledger
GROUP BY verdict
ORDER BY count DESC;


CREATE OR REPLACE VIEW safety_miss_rate AS
SELECT
    COUNT(*)                                                   AS total_priority_claims,
    SUM(CASE WHEN is_safety_miss THEN 1 ELSE 0 END)            AS safety_misses,
    ROUND(
        SUM(CASE WHEN is_safety_miss THEN 1 ELSE 0 END)
        * 100.0 / NULLIF(COUNT(*), 0), 2
    )                                                          AS miss_rate_pct
FROM claim_ledger
WHERE is_priority = TRUE;


CREATE OR REPLACE VIEW confidence_by_verdict AS
SELECT
    verdict,
    ROUND(AVG(confidence)::NUMERIC, 3)  AS mean_confidence,
    ROUND(MIN(confidence)::NUMERIC, 3)  AS min_confidence,
    ROUND(MAX(confidence)::NUMERIC, 3)  AS max_confidence,
    COUNT(*)                            AS n
FROM claim_ledger
WHERE verdict != 'INSUFFICIENT_EVIDENCE'
GROUP BY verdict
ORDER BY mean_confidence DESC;


-- =============================================================
-- TABLE 4: papers
-- Canonical metadata store for bootstrap, live PubMed, and
-- registry-ingested papers/guidelines.
-- Supports deduplication by pmid and snapshot_date filtering.
-- =============================================================

CREATE TABLE IF NOT EXISTS papers (
    id               BIGSERIAL   PRIMARY KEY,
    pmid             TEXT        UNIQUE,
    doi              TEXT,
    title            TEXT        NOT NULL,
    abstract         TEXT        NOT NULL,
    source           TEXT        NOT NULL DEFAULT 'pubmed',
    source_type      TEXT        NOT NULL DEFAULT 'paper',
    publication_type TEXT        NOT NULL DEFAULT 'pubmed_abstract',
    authority_score  FLOAT       NOT NULL DEFAULT 0.65,
    year             INT,
    journal          TEXT,
    first_seen_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    origin           TEXT        NOT NULL DEFAULT 'bootstrap'
                     CHECK (origin IN ('bootstrap', 'live', 'registry')),
    is_retracted     BOOLEAN     NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_papers_first_seen
    ON papers (first_seen_at);

CREATE INDEX IF NOT EXISTS idx_papers_origin
    ON papers (origin);
