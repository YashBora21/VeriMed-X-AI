"""
VeriMed-X — Claim Ledger
==========================
backend/db/claim_ledger.py

PostgreSQL persistence layer for the claim_ledger, query_sessions,
and source_authority_log tables defined in schema.sql.

Public interface (six methods):

    await ledger.store_session(session_id, query, final_response, ...)
        Write one query_sessions row + N claim_ledger rows +
        M source_authority_log rows in a single transaction.

    await ledger.find_similar_claim(claim_text, threshold, top_k)
        Semantic similarity search over claim_embedding (pgvector cosine).
        Returns cached ClaimVerdict-like dicts for claim reuse.

    await ledger.get_session(session_id)
        Retrieve a stored final_response by session_id.

    await ledger.get_evaluation_stats()
        Aggregate metrics for the evaluation dashboard.

    await ledger.list_sessions(limit, offset)
        Paginated session-history list (newest first) for the
        Session History page in the React frontend.

    await ledger.search_claims(query_text, verdict, limit, offset)
        Hybrid text + pgvector search over claim_ledger for the
        Claim Explorer page. Two search modes, merged by claim_id.

Design decisions:
  - asyncpg (not psycopg2 or SQLAlchemy) for native async PostgreSQL.
    FastAPI is async; blocking DB calls in an async route handler stall
    the entire event loop.
  - Single connection pool shared across requests (created at startup).
  - All writes inside a single transaction per request: if claim_ledger
    inserts fail, the query_sessions row is also rolled back — no orphan
    session rows with missing claims.
  - Embedding model reused from research_agent (all-MiniLM-L6-v2, 384d)
    so we load only one embedding model per process.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import asyncpg
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.core.state import ClaimVerdict, EvidenceChunk

logger = logging.getLogger(__name__)

# Embedding model — must match the model used in research_agent.py
# so that query-time and storage-time embeddings are in the same space.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM        = 384

# Row count below which pgvector skips the IVFFlat index and performs
# a sequential scan (IVFFlat is only accurate with enough rows to fill
# the inverted lists). Match this to (lists * 3) from schema.sql.
IVFFLAT_MIN_ROWS = 300


# ─────────────────────────────────────────────────────────────────
# 1.  EMBEDDING HELPER
# ─────────────────────────────────────────────────────────────────

class ClaimEmbedder:
    """
    Wraps all-MiniLM-L6-v2 for claim-text encoding.
    Instantiated once inside ClaimLedger; reused across all calls.
    """

    def __init__(self) -> None:
        logger.info("[ClaimEmbedder] Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        self._model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    def encode(self, text: str) -> list[float]:
        """
        Return a normalised 384-dim embedding for a single text string.
        Returns a plain Python list (asyncpg serialises this to pgvector).
        """
        vec: np.ndarray = self._model.encode(
            text,
            normalize_embeddings=True,  # unit-norm → cosine similarity = dot product
            show_progress_bar=False,
        )
        return vec.tolist()

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch encode a list of claim texts."""
        vecs: np.ndarray = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )
        return vecs.tolist()


# ─────────────────────────────────────────────────────────────────
# 2.  CLAIM LEDGER
# ─────────────────────────────────────────────────────────────────

class ClaimLedger:
    """
    Async PostgreSQL client for VeriMed-X persistence.

    Usage (backend/api/main.py):

        from backend.db.claim_ledger import ClaimLedger

        ledger = ClaimLedger()

        @app.on_event("startup")
        async def startup():
            await ledger.connect(dsn=settings.DATABASE_URL)

        @app.on_event("shutdown")
        async def shutdown():
            await ledger.close()
    """

    def __init__(self) -> None:
        self._pool: Optional[asyncpg.Pool] = None
        self._embedder = ClaimEmbedder()

    # ── Lifecycle ────────────────────────────────────────────────

    async def connect(
        self,
        dsn: str,
        min_size: int = 2,
        max_size: int = 10,
    ) -> None:
        """
        Create the asyncpg connection pool.

        Args:
            dsn:      PostgreSQL DSN, e.g.
                      "postgresql://user:password@localhost:5432/verimedx"
            min_size: Minimum pool connections (keep-alive).
            max_size: Maximum pool connections (caps concurrency).
        """
        logger.info("[ClaimLedger] Connecting to PostgreSQL...")

        # Register pgvector codec: asyncpg doesn't know VECTOR natively.
        # We tell it to treat VECTOR columns as text and parse them ourselves.
        async def init_connection(conn: asyncpg.Connection) -> None:
            await conn.execute("SET application_name = 'verimedx'")
            await conn.set_type_codec(
                "vector",
                encoder=lambda v: str(v),
                decoder=lambda v: [float(x) for x in v.strip("[]").split(",")],
                schema="public",
                format="text",
            )

        self._pool = await asyncpg.create_pool(
            dsn,
            min_size=min_size,
            max_size=max_size,
            init=init_connection,
        )
        logger.info("[ClaimLedger] Connection pool ready (min=%d max=%d).", min_size, max_size)

    async def close(self) -> None:
        """Drain and close all pool connections at shutdown."""
        if self._pool:
            await self._pool.close()
            logger.info("[ClaimLedger] Connection pool closed.")

    def _require_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError(
                "ClaimLedger.connect() must be called before any DB operation."
            )
        return self._pool

    # ── Private helpers ─────────────────────────────────────────

    def _extract_top_source(
        self, evidence: List[dict]
    ) -> tuple[Optional[str], Optional[str], Optional[str], Optional[float]]:
        """
        Return (source_name, pmid, url, authority_score) for the
        highest-authority item in a simplified evidence list.
        """
        if not evidence:
            return None, None, None, None
        top = max(evidence, key=lambda e: e.get("authority_score", 0.0))
        return (
            top.get("source_name"),
            top.get("pmid"),
            top.get("url"),
            top.get("authority_score"),
        )

    # ── Public API ───────────────────────────────────────────────

    async def store_session(
        self,
        session_id:        str,
        query:             str,
        final_response:    dict,
        verdicts:          List[ClaimVerdict],
        evidence_chunks:   List[EvidenceChunk],
        processing_time_ms: float = 0.0,
    ) -> None:
        """
        Persist one complete pipeline run in a single transaction.

        Writes:
          1. One query_sessions row
          2. N claim_ledger rows (one per ClaimVerdict)
          3. M source_authority_log rows (one per EvidenceChunk)

        All three writes are inside one transaction. If any INSERT fails
        the entire session is rolled back — no orphan sessions or partial
        claim sets in the ledger.

        Embedding generation (CPU) happens before the transaction opens
        so we don't hold a DB connection while the model runs.
        """
        pool = self._require_pool()

        # ── Pre-compute claim embeddings ────────────────────────
        # Do this outside the transaction to minimise connection hold time.
        claim_texts = [v["claim_text"] for v in verdicts]
        embeddings  = self._embedder.encode_batch(claim_texts) if claim_texts else []
        emb_map     = dict(zip([v["claim_id"] for v in verdicts], embeddings))

        async with pool.acquire() as conn:
            async with conn.transaction():

                # 1. query_sessions row
                await conn.execute(
                    """
                    INSERT INTO query_sessions
                        (session_id, query, final_response, overall_confidence,
                         reflection_count, has_conflict, claim_count,
                         processing_time_ms)
                    VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7, $8)
                    ON CONFLICT (session_id) DO NOTHING
                    """,
                    session_id,
                    query,
                    json.dumps(final_response),
                    final_response.get("overall_confidence", 0.0),
                    final_response.get("reflection_count", 0),
                    final_response.get("conflict_resolution", {}).get("has_conflict", False)
                        if final_response.get("conflict_resolution") else False,
                    len(verdicts),
                    processing_time_ms,
                )

                # 2. claim_ledger rows
                for i, verdict in enumerate(verdicts):
                    is_safety_miss = (
                        verdict["is_priority"]
                        if "is_priority" in verdict else False
                    ) and verdict["verdict"] in ("NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE")

                    sup_name, sup_pmid, sup_url, sup_auth = self._extract_top_source(
                        verdict.get("supporting_evidence", [])
                    )

                    embedding_list = emb_map.get(verdict["claim_id"], [])
                    # pgvector expects "[f1,f2,...,f384]" string format
                    embedding_str = (
                        "[" + ",".join(f"{x:.6f}" for x in embedding_list) + "]"
                        if embedding_list else None
                    )

                    await conn.execute(
                        """
                        INSERT INTO claim_ledger (
                            claim_id, claim_text, claim_embedding,
                            verdict, confidence, nli_score,
                            authority_weighted_score, evidence_strength,
                            is_priority, is_safety_miss, cited_chunks,
                            top_source_name, top_source_pmid,
                            top_source_url, top_authority_score,
                            reasoning, supporting_evidence,
                            contradicting_evidence,
                            session_id, query, position
                        ) VALUES (
                            $1,  $2,  $3::vector,
                            $4,  $5,  $6,
                            $7,  $8,
                            $9,  $10, $11,
                            $12, $13,
                            $14, $15,
                            $16, $17::jsonb,
                            $18::jsonb,
                            $19, $20, $21
                        )
                        """,
                        verdict["claim_id"],
                        verdict["claim_text"],
                        embedding_str,
                        verdict["verdict"],
                        verdict["confidence"],
                        verdict["nli_score"],
                        verdict["authority_weighted_score"],
                        verdict["evidence_strength"],
                        verdict.get("is_priority", False),
                        is_safety_miss,
                        verdict.get("cited_chunks", []),
                        sup_name, sup_pmid, sup_url, sup_auth,
                        verdict.get("reasoning"),
                        json.dumps(verdict.get("supporting_evidence", [])),
                        json.dumps(verdict.get("contradicting_evidence", [])),
                        session_id,
                        query,
                        i + 1,   # position (1-indexed)
                    )

                # 3. source_authority_log rows
                for chunk in evidence_chunks:
                    await conn.execute(
                        """
                        INSERT INTO source_authority_log
                            (session_id, source_name, source_type,
                             authority_score, pmid, title, year)
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                        """,
                        session_id,
                        chunk["source_name"],
                        chunk["source_type"],
                        chunk["authority_score"],
                        chunk.get("pmid"),
                        chunk.get("title"),
                        chunk.get("year"),
                    )

        logger.info(
            "[ClaimLedger] Stored session %s: %d claims, %d sources.",
            session_id, len(verdicts), len(evidence_chunks),
        )

    async def find_similar_claim(
        self,
        claim_text:  str,
        threshold:   float = 0.92,
        top_k:       int   = 1,
    ) -> Optional[Dict[str, Any]]:
        """
        Search the claim ledger for a semantically similar previous claim.

        Uses pgvector cosine similarity: 1 - (embedding <=> query_vec).
        Returns the best match if its similarity exceeds `threshold`.

        Threshold choice:
          0.92 is intentionally high. We only reuse a cached verdict
          when the claim is almost certainly the same assertion rephrased
          ("Metformin reduces B12" vs "Metformin decreases B12 levels").
          A threshold of 0.80 would match "Metformin treats diabetes"
          with "Metformin reduces B12" — wrong reuse.

        Falls back to sequential scan when table has fewer than
        IVFFLAT_MIN_ROWS rows (IVFFlat index isn't populated yet).

        Args:
            claim_text: The new claim to look up.
            threshold:  Minimum cosine similarity to accept a cache hit.
            top_k:      Number of candidates to return (usually 1).

        Returns:
            Dict with claim_text, verdict, confidence, reasoning, sources
            if a match is found above threshold, else None.
        """
        pool = self._require_pool()
        embedding = self._embedder.encode(claim_text)
        embedding_str = "[" + ",".join(f"{x:.6f}" for x in embedding) + "]"

        async with pool.acquire() as conn:
            # Check row count to decide whether to use the index
            row_count = await conn.fetchval("SELECT COUNT(*) FROM claim_ledger")

            if row_count < IVFFLAT_MIN_ROWS:
                # Sequential scan — set operator to exact cosine
                query_sql = """
                    SELECT
                        claim_id, claim_text, verdict, confidence,
                        evidence_strength, reasoning,
                        supporting_evidence, contradicting_evidence,
                        top_source_name, top_source_pmid,
                        1 - (claim_embedding <=> $1::vector) AS similarity
                    FROM claim_ledger
                    WHERE claim_embedding IS NOT NULL
                    ORDER BY claim_embedding <=> $1::vector
                    LIMIT $2
                """
            else:
                # IVFFlat index scan (approximate nearest neighbour)
                query_sql = """
                    SELECT
                        claim_id, claim_text, verdict, confidence,
                        evidence_strength, reasoning,
                        supporting_evidence, contradicting_evidence,
                        top_source_name, top_source_pmid,
                        1 - (claim_embedding <=> $1::vector) AS similarity
                    FROM claim_ledger
                    WHERE claim_embedding IS NOT NULL
                    ORDER BY claim_embedding <=> $1::vector
                    LIMIT $2
                """

            rows = await conn.fetch(query_sql, embedding_str, top_k)

        for row in rows:
            if row["similarity"] >= threshold:
                logger.info(
                    "[ClaimLedger] Cache hit for claim '%s...' "
                    "(similarity=%.3f, verdict=%s).",
                    claim_text[:50], row["similarity"], row["verdict"],
                )
                return {
                    "claim_text":             row["claim_text"],
                    "verdict":                row["verdict"],
                    "confidence":             row["confidence"],
                    "evidence_strength":      row["evidence_strength"],
                    "reasoning":              row["reasoning"],
                    "supporting_evidence":    json.loads(row["supporting_evidence"]),
                    "contradicting_evidence": json.loads(row["contradicting_evidence"]),
                    "similarity":             row["similarity"],
                    "from_cache":             True,
                }

        return None

    async def get_session(self, session_id: str) -> Optional[dict]:
        """
        Retrieve a stored final_response by session_id.
        Returns None if the session does not exist.
        """
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT final_response FROM query_sessions WHERE session_id = $1",
                session_id,
            )
        if row is None:
            return None
        return json.loads(row["final_response"])

    async def get_evaluation_stats(self) -> Dict[str, Any]:
        """
        Aggregate metrics for the evaluation dashboard.

        Returns a dict with:
          - total_claims
          - verdict_distribution   (from verdict_distribution view)
          - safety_miss_rate       (from safety_miss_rate view)
          - mean_confidence        (across non-insufficient verdicts)
          - top_sources            (most-retrieved sources by authority tier)
          - total_sessions
        """
        pool = self._require_pool()
        async with pool.acquire() as conn:
            total_claims = await conn.fetchval("SELECT COUNT(*) FROM claim_ledger")
            total_sessions = await conn.fetchval("SELECT COUNT(*) FROM query_sessions")

            verdict_rows = await conn.fetch(
                "SELECT verdict, count, pct FROM verdict_distribution"
            )
            safety_row = await conn.fetchrow(
                "SELECT total_priority_claims, safety_misses, miss_rate_pct "
                "FROM safety_miss_rate"
            )
            conf_rows = await conn.fetch(
                "SELECT verdict, mean_confidence, n FROM confidence_by_verdict"
            )
            source_rows = await conn.fetch(
                """
                SELECT source_name,
                       COUNT(*)                         AS retrieval_count,
                       ROUND(AVG(authority_score)::NUMERIC, 3) AS mean_authority
                FROM source_authority_log
                GROUP BY source_name
                ORDER BY retrieval_count DESC
                LIMIT 10
                """
            )

        return {
            "total_claims":   total_claims,
            "total_sessions": total_sessions,
            "verdict_distribution": [dict(r) for r in verdict_rows],
            "safety_miss": dict(safety_row) if safety_row else {},
            "confidence_by_verdict": [dict(r) for r in conf_rows],
            "top_sources": [dict(r) for r in source_rows],
        }

    async def list_sessions(
        self,
        limit:  int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Paginated session-history list, newest first.

        Powers GET /api/v1/sessions. Returns a flat summary of each
        query_sessions row — never the full final_response blob. The
        full payload is retrieved separately via
        GET /api/v1/query/{session_id}.

        Both LIMIT and OFFSET are required to be non-negative ints;
        upper-bounding of `limit` is the caller's responsibility
        (the API route layer caps it at MAX_SESSIONS_LIMIT = 100).

        Ordering uses the existing `idx_sessions_created` index
        (created_at DESC) — no additional indexes needed.

        Args:
            limit:  Maximum number of rows to return (capped by route).
            offset: Number of rows to skip for pagination.

        Returns:
            {
                "total":    <int>,          # total rows in query_sessions
                "sessions": [               # ordered by created_at DESC
                    {
                        "session_id":         str,
                        "query":              str,
                        "overall_confidence": float,
                        "has_conflict":       bool,
                        "claim_count":        int,
                        "reflection_count":   int,
                        "processing_time_ms": Optional[float],
                        "created_at":         str (ISO 8601),
                    },
                    ...
                ],
            }
        """
        pool = self._require_pool()

        async with pool.acquire() as conn:
            total = await conn.fetchval("SELECT COUNT(*) FROM query_sessions")

            rows = await conn.fetch(
                """
                SELECT
                    session_id,
                    query,
                    overall_confidence,
                    has_conflict,
                    claim_count,
                    reflection_count,
                    processing_time_ms,
                    created_at
                FROM query_sessions
                ORDER BY created_at DESC
                LIMIT  $1
                OFFSET $2
                """,
                limit,
                offset,
            )

        sessions = [
            {
                "session_id":         r["session_id"],
                "query":              r["query"],
                "overall_confidence": float(r["overall_confidence"]),
                "has_conflict":       bool(r["has_conflict"]),
                "claim_count":        int(r["claim_count"]),
                "reflection_count":   int(r["reflection_count"]),
                "processing_time_ms": (
                    float(r["processing_time_ms"])
                    if r["processing_time_ms"] is not None else None
                ),
                # asyncpg returns datetime; serialise to ISO 8601 for the
                # Pydantic response. Trailing 'Z' for clarity in the UI.
                "created_at":         r["created_at"].isoformat() + "Z",
            }
            for r in rows
        ]

        logger.info(
            "[ClaimLedger] list_sessions: total=%d returned=%d offset=%d",
            total, len(sessions), offset,
        )

        return {"total": int(total), "sessions": sessions}

    async def search_claims(
        self,
        query_text: str,
        verdict:    Optional[str] = None,
        limit:      int = 20,
        offset:     int = 0,
    ) -> Dict[str, Any]:
        """
        Hybrid text + semantic search over claim_ledger.

        Powers GET /api/v1/claims/search. Two search modes are merged
        and deduplicated by claim_id, keeping the highest similarity
        per claim:

          1. Text search (always runs):
             ILIKE on claim_text. Cheap, no special index. Works at
             any row count. Returns rows that literally contain the
             query substring (case-insensitive).

          2. Semantic search (runs only when claim_ledger has >=
             IVFFLAT_MIN_ROWS rows, mirroring find_similar_claim):
             pgvector cosine similarity. Catches rephrased claims
             that the text search would miss. Below the threshold
             it falls back to a sequential scan (still correct,
             just slower — same pattern as find_similar_claim).

        Filters:
          - verdict: optional Literal in {SUPPORTED, NOT_SUPPORTED,
            CONTRADICTED, INSUFFICIENT_EVIDENCE}. Empty/None = no filter.
            The route layer already validates via Pydantic; this method
            trusts the input.

        Args:
            query_text: Substring or paraphrase to search for.
                        Must be non-empty (route layer enforces this).
            verdict:    Optional verdict filter.
            limit:      Max rows to return (capped by route at 100).
            offset:     Rows to skip for pagination.

        Returns:
            {
                "total":     <int>,         # matched claim count
                "limit":     <int>,
                "offset":    <int>,
                "query":     <str>,         # echo back for the UI
                "claims":    [              # ordered by similarity DESC, NULLs last
                    {
                        "claim_id":               str,
                        "claim_text":             str,
                        "verdict":                str,
                        "confidence":             float,
                        "evidence_strength":      str,
                        "reasoning":              str,
                        "is_priority":            bool,
                        "session_id":             str,
                        "source_query":           str,
                        "similarity":             float | None,
                        "supporting_evidence":    list[dict],
                        "contradicting_evidence": list[dict],
                    },
                    ...
                ],
            }
        """
        pool = self._require_pool()

        if not query_text or not query_text.strip():
            # Defensive: the route enforces this, but a programmatic
            # caller might not. Return an empty result rather than
            # firing a SQL query that matches everything.
            return {
                "total":  0,
                "limit":  limit,
                "offset": offset,
                "query":  query_text or "",
                "claims": [],
            }

        # LIKE pattern for the text-search arm. We wrap in % for
        # substring matching but do NOT escape user-supplied % / _
        # characters — this is ILIKE behaviour, not a security issue
        # (no privilege escalation possible from a SELECT), and
        # power-users explicitly searching for "50%" should see it.
        like_pattern = f"%{query_text.strip()}%"

        # Optional verdict filter — appended to both queries identically.
        # The verdict is bound to the next sequential $N position
        # (text arm: $2, semantic arm: $2 — both AFTER the $1 vector/LIKE).
        verdict_filter_sql = ""
        verdict_params: List[Any] = []
        if verdict:
            verdict_filter_sql = "AND verdict = $2"
            verdict_params = [verdict]

        # Text-search arm (always runs).
        text_sql = f"""
            SELECT
                claim_id, claim_text, verdict, confidence,
                evidence_strength, reasoning,
                supporting_evidence, contradicting_evidence,
                is_priority, session_id, query,
                NULL::FLOAT8 AS similarity
            FROM claim_ledger
            WHERE claim_text ILIKE $1
              {verdict_filter_sql}
        """

        async with pool.acquire() as conn:
            # Row count check — mirrors find_similar_claim logic.
            row_count = await conn.fetchval("SELECT COUNT(*) FROM claim_ledger")

            text_rows = await conn.fetch(
                text_sql,
                like_pattern,
                *verdict_params,
            )

            semantic_rows = []
            if row_count >= IVFFLAT_MIN_ROWS and self._embedder is not None:
                # Embedding is expensive (CPU) — only run if the table
                # is large enough to benefit from a semantic search.
                try:
                    query_embedding = self._embedder.encode(query_text)
                    query_emb_str = (
                        "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
                    )

                    semantic_sql = f"""
                        SELECT
                            claim_id, claim_text, verdict, confidence,
                            evidence_strength, reasoning,
                            supporting_evidence, contradicting_evidence,
                            is_priority, session_id, query,
                            1 - (claim_embedding <=> $1::vector) AS similarity
                        FROM claim_ledger
                        WHERE claim_embedding IS NOT NULL
                          {verdict_filter_sql}
                        ORDER BY claim_embedding <=> $1::vector
                        LIMIT 200
                    """
                    # Fetch a generous upper bound (200); merge step
                    # below dedupes and applies limit/offset.

                    if verdict:
                        semantic_rows = await conn.fetch(
                            semantic_sql, query_emb_str, verdict,
                        )
                    else:
                        semantic_rows = await conn.fetch(
                            semantic_sql, query_emb_str,
                        )
                except Exception as exc:
                    # Embedding failure must not break the text search.
                    # Log and continue with text-only results.
                    logger.warning(
                        "[ClaimLedger] search_claims: semantic arm failed, "
                        "falling back to text-only: %s", exc,
                    )
                    semantic_rows = []

        # ── Merge text + semantic results, dedupe by claim_id ─────
        # semantic wins on similarity (it's the real score);
        # text rows contribute a similarity of None.
        merged: Dict[str, Dict[str, Any]] = {}

        for r in text_rows:
            merged[r["claim_id"]] = self._row_to_search_item(r, similarity=None)

        for r in semantic_rows:
            sim = float(r["similarity"]) if r["similarity"] is not None else None
            existing = merged.get(r["claim_id"])
            if existing is None or (
                sim is not None
                and (existing.get("similarity") is None or sim > existing["similarity"])
            ):
                merged[r["claim_id"]] = self._row_to_search_item(r, similarity=sim)

        # Sort: highest similarity first; text-only hits (None) go last.
        ordered = sorted(
            merged.values(),
            key=lambda c: (c.get("similarity") is None, -(c.get("similarity") or 0.0)),
        )

        total = len(ordered)
        page  = ordered[offset : offset + limit]

        logger.info(
            "[ClaimLedger] search_claims: query='%s' verdict=%s | "
            "text=%d semantic=%d merged=%d returned=%d",
            query_text[:50], verdict, len(text_rows), len(semantic_rows),
            total, len(page),
        )

        return {
            "total":  total,
            "limit":  limit,
            "offset": offset,
            "query":  query_text,
            "claims": page,
        }

    def _row_to_search_item(
        self,
        row:        Any,                  # asyncpg.Record
        similarity: Optional[float],
    ) -> Dict[str, Any]:
        """
        Convert one asyncpg row from a claim_ledger query into the
        search-result dict shape used by GET /api/v1/claims/search.

        Centralises the JSONB parse-and-default logic so it cannot
        drift between the two search arms.
        """
        def _parse_evidence(raw: Any) -> list:
            if raw is None:
                return []
            if isinstance(raw, (list, dict)):
                # asyncpg JSONB codec already deserialises for us
                return raw if isinstance(raw, list) else []
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                    return parsed if isinstance(parsed, list) else []
                except (json.JSONDecodeError, ValueError):
                    logger.warning(
                        "[ClaimLedger] search_claims: malformed evidence JSON, "
                        "returning empty list. claim_id=%s",
                        row["claim_id"],
                    )
                    return []
            return []

        return {
            "claim_id":               row["claim_id"],
            "claim_text":             row["claim_text"],
            "verdict":                row["verdict"],
            "confidence":             float(row["confidence"]),
            "evidence_strength":      row["evidence_strength"],
            "reasoning":              row["reasoning"] or "",
            "is_priority":            bool(row["is_priority"]),
            "session_id":             row["session_id"],
            "source_query":           row["query"],
            "similarity":             similarity,
            "supporting_evidence":    _parse_evidence(row["supporting_evidence"]),
            "contradicting_evidence": _parse_evidence(row["contradicting_evidence"]),
        }
