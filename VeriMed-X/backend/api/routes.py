"""
VeriMed-X — API Routes
========================
backend/api/routes.py

Endpoints:
    POST /api/v1/query               Run the full pipeline on a query
    GET  /api/v1/query/{session_id}  Retrieve a stored session result
    GET  /api/v1/metrics             Evaluation dashboard statistics
    GET  /api/v1/health              Service health check

Key design decisions:

  Async pipeline:
    The Verification node is async (it awaits the claim-ledger cache),
    so the graph is driven with `await pipeline.ainvoke(state)`. Sync
    nodes (research, synthesizer, claim extractor) are run by LangGraph
    in its executor, and NLI inference is offloaded with
    asyncio.to_thread, so the event loop stays free during a query.
    (Sync .invoke() raises TypeError on a graph with an async node.)

  DB persistence as a best-effort fire-and-forget:
    If store_session() fails (DB down, constraint violation) the
    HTTP response is still returned to the client. A persistence
    failure should never surface as a 500 to the user. The error
    is logged for ops visibility.

  session_id as the correlation key:
    One UUID ties together the HTTP response, the claim_ledger rows,
    and the query_sessions row. The client can use it to retrieve
    stored results later via GET /api/v1/query/{session_id}.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, status

from backend.api.schemas import (
    ClaimSearchItem,
    ClaimSearchResponse,
    ConfidenceByVerdict,
    ErrorResponse,
    GroundingReportResponse,
    HealthResponse,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
    SafetyMissStat,
    SessionListItem,
    SessionListResponse,
    SessionResponse,
    SourceStat,
    VerdictDistributionItem,
)
from backend.core.graph import get_verimedx_app
from backend.core.state import make_initial_state

# ledger singleton lives in dependencies.py to avoid circular imports
from backend.api.dependencies import ledger

logger = logging.getLogger(__name__)

router = APIRouter()

# Upper bounds for the paginated history endpoints. Keeps a single
# client from pulling the entire ledger in one request and exhausting
# the connection pool. Matches the FRONTEND_BRIEF §4 default of 20.
MAX_SESSIONS_LIMIT = 100
MAX_CLAIMS_LIMIT  = 100


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def _build_query_response(
    final_response: dict,
    session_id: str,
    processing_time_ms: float,
) -> QueryResponse:
    """
    Convert the pipeline's final_response dict into a typed QueryResponse.

    This is the only place where internal dict keys are mapped to the
    public Pydantic schema — keeping the translation in one function
    makes schema changes easy to find and update.
    """
    from backend.api.schemas import (
        ClaimVerdictResponse,
        ConflictResolutionResponse,
        EvidenceSourceResponse,
    )

    def _build_evidence(items: list) -> list:
        return [EvidenceSourceResponse(**e) for e in items]

    claims = [
        ClaimVerdictResponse(
            claim_id               = c["claim_id"],
            claim_text             = c["claim_text"],
            verdict                = c["verdict"],
            confidence             = c["confidence"],
            nli_score              = c.get("nli_score", 0.0),
            is_priority            = c.get("is_priority", False),
            evidence_strength      = c["evidence_strength"],
            reasoning              = c["reasoning"],
            supporting_evidence    = _build_evidence(c.get("supporting_evidence", [])),
            contradicting_evidence = _build_evidence(c.get("contradicting_evidence", [])),
        )
        for c in final_response.get("claims", [])
    ]

    cr_raw = final_response.get("conflict_resolution")
    conflict_resolution = None
    if cr_raw and cr_raw.get("has_conflict"):
        conflict_resolution = ConflictResolutionResponse(**cr_raw)

    gr_raw = final_response.get("grounding_report", {})
    grounding_report = GroundingReportResponse(**gr_raw) if gr_raw else None

    return QueryResponse(
        query_id            = session_id,
        query               = final_response["query"],
        draft_answer        = final_response.get("draft_answer", ""),
        claims              = claims,
        conflict_resolution = conflict_resolution,
        overall_confidence  = final_response.get("overall_confidence", 0.0),
        reflection_count    = final_response.get("reflection_count", 0),
        processing_time_ms  = processing_time_ms,
        grounding_report    = grounding_report,
    )


# ─────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────

@router.post(
    "/query",
    response_model  = QueryResponse,
    status_code     = status.HTTP_200_OK,
    summary         = "Verify a medical question",
    description     = (
        "Runs the full VeriMed-X pipeline: retrieval → synthesis → "
        "claim extraction → NLI verification → conflict resolution. "
        "Returns per-claim verdicts with confidence scores and source citations."
    ),
)
async def run_query(request: QueryRequest) -> QueryResponse:
    """
    Main endpoint. Accepts a medical question and returns a fully
    verified answer with per-claim verdicts.

    Pipeline latency: ~8-14 s on CPU (DeBERTa inference is the
    bottleneck). Use POST /api/v1/query with an async client and
    a timeout of at least 30 s.
    """
    session_id = request.session_id or str(uuid.uuid4())
    start_time = time.perf_counter()

    logger.info("[routes] Query received | session=%s | query='%s'",
                session_id, request.query[:80])

    # ── Run pipeline (async) ─────────────────────────────────────
    try:
        pipeline = get_verimedx_app()   # cached singleton — instant
        state    = make_initial_state(request.query, session_id)

        # The verification node is async, so the graph must be driven
        # with ainvoke(). Sync nodes are run in LangGraph's own executor.
        result = await pipeline.ainvoke(state)
    except Exception as exc:
        logger.exception("[routes] Pipeline error for session=%s", session_id)
        raise HTTPException(
            status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail      = f"Pipeline execution failed: {exc}",
        )

    processing_time_ms = (time.perf_counter() - start_time) * 1000
    final_response     = result.get("final_response", {})

    logger.info(
        "[routes] Pipeline complete | session=%s | confidence=%.3f | "
        "claims=%d | time=%.0f ms",
        session_id,
        final_response.get("overall_confidence", 0.0),
        len(final_response.get("claims", [])),
        processing_time_ms,
    )

    # ── Build typed response ─────────────────────────────────────
    response = _build_query_response(final_response, session_id, processing_time_ms)

    # ── Persist to claim ledger (best-effort) ────────────────────
    # DB failure must not cause the HTTP response to fail.
    # The client already has the result; persistence is for the
    # evaluation dashboard and claim reuse — not for the user response.
    if ledger._pool is not None:
        try:
            verdicts        = result.get("verdicts", [])
            evidence_chunks = result.get("evidence_chunks", [])

            await ledger.store_session(
                session_id         = session_id,
                query              = request.query,
                final_response     = final_response,
                verdicts           = verdicts,
                evidence_chunks    = evidence_chunks,
                processing_time_ms = processing_time_ms,
            )
        except Exception as db_exc:
            # Log but do not re-raise — the client has their answer
            logger.error(
                "[routes] Claim ledger persistence failed for session=%s: %s",
                session_id, db_exc,
            )

    return response


@router.get(
    "/query/{session_id}",
    response_model = QueryResponse,
    summary        = "Retrieve a stored query result",
)
async def get_session(session_id: str) -> QueryResponse:
    """
    Retrieve a previously stored pipeline result by session_id.

    Useful for:
      - Client-side result caching (avoid re-running the pipeline)
      - Sharing verified answers by session link
      - Debugging specific sessions in the evaluation dashboard
    """
    if ledger._pool is None:
        raise HTTPException(
            status_code = status.HTTP_503_SERVICE_UNAVAILABLE,
            detail      = "Database not connected. Session retrieval unavailable.",
        )

    stored = await ledger.get_session(session_id)
    if stored is None:
        raise HTTPException(
            status_code = status.HTTP_404_NOT_FOUND,
            detail      = f"Session '{session_id}' not found.",
        )

    # processing_time_ms not stored in final_response blob — use 0.0 as sentinel
    return _build_query_response(stored, session_id, processing_time_ms=0.0)


@router.get(
    "/metrics",
    response_model = MetricsResponse,
    summary        = "Evaluation dashboard statistics",
)
async def get_metrics() -> MetricsResponse:
    """
    Aggregate evaluation metrics from the claim ledger.

    Returns verdict distribution, safety miss rate, confidence
    bands per verdict, and top retrieved sources by frequency.
    Used by the evaluation dashboard to track system performance
    across all stored queries.
    """
    if ledger._pool is None:
        raise HTTPException(
            status_code = status.HTTP_503_SERVICE_UNAVAILABLE,
            detail      = "Database not connected. Metrics unavailable.",
        )

    try:
        stats = await ledger.get_evaluation_stats()
    except Exception as exc:
        logger.exception("[routes] Metrics query failed")
        raise HTTPException(
            status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail      = f"Metrics query failed: {exc}",
        )

    sm = stats.get("safety_miss") or {}
    safety_miss = SafetyMissStat(
        total_priority_claims=sm.get("total_priority_claims") or 0,
        safety_misses=sm.get("safety_misses") or 0,
        miss_rate_pct=sm.get("miss_rate_pct"),
    )

    return MetricsResponse(
        total_claims  = stats["total_claims"],
        total_sessions = stats["total_sessions"],
        verdict_distribution  = [VerdictDistributionItem(**r) for r in stats["verdict_distribution"]],
        safety_miss           = safety_miss,
        confidence_by_verdict = [
            ConfidenceByVerdict(
                verdict=r["verdict"],
                mean_confidence=float(r["mean_confidence"]),
                min_confidence=float(r.get("min_confidence", r["mean_confidence"])),
                max_confidence=float(r.get("max_confidence", r["mean_confidence"])),
                n=int(r["n"]),
            )
            for r in stats["confidence_by_verdict"]
        ],
        top_sources           = [SourceStat(**r) for r in stats["top_sources"]],
    )


@router.get(
    "/health",
    response_model = HealthResponse,
    summary        = "Service health check",
)
async def health_check() -> HealthResponse:
    """
    Lightweight liveness probe.

    Returns:
      ok       — pipeline loaded and database connected
      degraded — pipeline loaded but database not connected
      error    — pipeline not loaded (startup failed)

    Use this as the liveness probe URL in Docker/k8s:
      livenessProbe:
        httpGet:
          path: /api/v1/health
          port: 8000
    """
    pipeline_loaded = False
    try:
        get_verimedx_app()   # raises if not initialised
        pipeline_loaded = True
    except Exception:
        pass

    db_connected = ledger._pool is not None

    if not pipeline_loaded:
        overall = "error"
    elif not db_connected:
        overall = "degraded"
    else:
        overall = "ok"

    return HealthResponse(
        status             = overall,
        version            = "1.0.0",
        pipeline_loaded    = pipeline_loaded,
        database_connected = db_connected,
    )


# ─────────────────────────────────────────────────────────────────
# SESSION HISTORY  (GET /api/v1/sessions)
# ─────────────────────────────────────────────────────────────────
# Powers the Session History page in the React frontend. The full
# final_response blob is intentionally not returned here — clients
# fetch it on demand via GET /api/v1/query/{session_id}.

@router.get(
    "/sessions",
    response_model = SessionListResponse,
    summary        = "List past query sessions (newest first)",
    description   = (
        "Returns a paginated, lightweight summary of every stored "
        "session. The full verified result for a session is fetched "
        "separately via GET /api/v1/query/{session_id}. "
        "`limit` is capped at 100 to protect the connection pool."
    ),
)
async def list_sessions(
    limit:  int = Query(
        20, ge=1, le=MAX_SESSIONS_LIMIT,
        description="Max rows to return (1-100, default 20).",
    ),
    offset: int = Query(
        0, ge=0,
        description="Rows to skip for pagination (default 0).",
    ),
) -> SessionListResponse:
    if ledger._pool is None:
        raise HTTPException(
            status_code = status.HTTP_503_SERVICE_UNAVAILABLE,
            detail      = "Database not connected. Session history unavailable.",
        )

    try:
        result = await ledger.list_sessions(limit=limit, offset=offset)
    except Exception as exc:
        logger.exception("[routes] list_sessions failed")
        raise HTTPException(
            status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail      = f"Session list query failed: {exc}",
        )

    return SessionListResponse(
        total    = result["total"],
        sessions = [SessionListItem(**s) for s in result["sessions"]],
    )


# ─────────────────────────────────────────────────────────────────
# CLAIM EXPLORER  (GET /api/v1/claims/search)
# ─────────────────────────────────────────────────────────────────
# Powers the Claim Explorer page. Hybrid ILIKE + (optional) pgvector
# search over claim_ledger, merged by claim_id. The semantic arm
# activates only when the ledger has enough rows to benefit from
# the IVFFlat index (>= IVFFLAT_MIN_ROWS in claim_ledger.py).

# Verdict Literal mirror — duplicated here (rather than imported from
# backend.api.schemas) because FastAPI's Query() needs the values at
# decoration time, and keeping the query-string contract close to
# the route improves discoverability.
_CLAIM_VERDICTS = ("SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")


@router.get(
    "/claims/search",
    response_model = ClaimSearchResponse,
    summary        = "Search the claim ledger (text + semantic)",
    description   = (
        "Hybrid search over the claim_ledger table. Always runs an "
        "ILIKE substring search; adds a pgvector cosine search when "
        "the ledger has enough rows to benefit (>= 300). The optional "
        "`verdict` filter narrows the result set to one verdict class."
    ),
)
async def search_claims(
    q: str = Query(
        ...,
        min_length = 1,
        max_length = 500,
        description = "Search text (substring and/or paraphrase).",
    ),
    verdict: Optional[str] = Query(
        None,
        description = (
            "Optional verdict filter. One of SUPPORTED, NOT_SUPPORTED, "
            "CONTRADICTED, INSUFFICIENT_EVIDENCE. Case-sensitive."
        ),
    ),
    limit:  int = Query(
        20, ge=1, le=MAX_CLAIMS_LIMIT,
        description = "Max rows to return (1-100, default 20).",
    ),
    offset: int = Query(
        0, ge=0,
        description = "Rows to skip for pagination (default 0).",
    ),
) -> ClaimSearchResponse:
    if ledger._pool is None:
        raise HTTPException(
            status_code = status.HTTP_503_SERVICE_UNAVAILABLE,
            detail      = "Database not connected. Claim search unavailable.",
        )

    # Pydantic does not constrain `verdict` to a Literal in Query()
    # without importing the schema's type — so we validate explicitly.
    # Doing it here (vs via Annotated + Literal) keeps the route
    # readable and returns a 422 with a clear error message.
    if verdict is not None and verdict not in _CLAIM_VERDICTS:
        raise HTTPException(
            status_code = status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail = (
                f"Invalid verdict '{verdict}'. Must be one of: "
                f"{', '.join(_CLAIM_VERDICTS)}."
            ),
        )

    try:
        result = await ledger.search_claims(
            query_text = q,
            verdict    = verdict,
            limit      = limit,
            offset     = offset,
        )
    except Exception as exc:
        logger.exception("[routes] search_claims failed")
        raise HTTPException(
            status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail      = f"Claim search query failed: {exc}",
        )

    return ClaimSearchResponse(
        total  = result["total"],
        limit  = result["limit"],
        offset = result["offset"],
        query  = result["query"],
        claims = [ClaimSearchItem(**c) for c in result["claims"]],
    )
