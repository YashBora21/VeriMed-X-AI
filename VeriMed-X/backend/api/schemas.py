"""
VeriMed-X — API Schemas
=========================
backend/api/schemas.py

Pydantic v2 models for all HTTP request and response bodies.

Design notes:
  - Response models mirror final_response from format_output_node,
    not internal VeriMedXState TypedDicts. Internal state uses plain
    dicts for LangGraph compatibility; Pydantic models are the
    public contract with API consumers.
  - EvidenceSourceResponse contains source metadata only (no chunk text).
    Raw passage text never leaves the backend — it is corpus content
    that should not be surfaced wholesale to frontend clients.
  - Confidence/score fields are range-constrained [0.0, 1.0] at the
    schema boundary so invalid pipeline outputs are caught early.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────────────────────────
# REQUEST
# ─────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Body for POST /api/v1/query.

    session_id is optional — if omitted, the API generates a UUID.
    Supplying one lets clients retrieve stored results via
    GET /api/v1/query/{session_id}.
    """
    query:      str           = Field(
                                    ...,
                                    min_length=5,
                                    max_length=1000,
                                    description="Medical question to verify.",
                                )
    session_id: Optional[str] = Field(
                                    None,
                                    description="Optional client-supplied session ID.",
                                )

    @field_validator("query")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


# ─────────────────────────────────────────────────────────────────
# RESPONSE COMPONENTS
# ─────────────────────────────────────────────────────────────────

class EvidenceSourceResponse(BaseModel):
    """
    Simplified source metadata attached to each supporting or
    contradicting evidence entry.

    Full chunk text is not sent. `excerpt` carries a short span of the
    matched passage (Explainability NFR: every verdict shows the
    evidence it was judged against).
    """
    source_name:     str
    source_type:     str
    authority_score: float        = Field(..., ge=0.0, le=1.0)
    pmid:            Optional[str] = None
    url:             Optional[str] = None
    title:           Optional[str] = None
    year:            Optional[int] = None
    excerpt:         Optional[str] = None   # first ~300 chars of the matched chunk


class ClaimVerdictResponse(BaseModel):
    """Per-claim verification result displayed to the user."""
    claim_id:   str
    claim_text: str

    verdict: Literal[
        "SUPPORTED",
        "NOT_SUPPORTED",
        "CONTRADICTED",
        "EVIDENCE_INCONCLUSIVE",
        "INSUFFICIENT_EVIDENCE",
    ]

    confidence:             float = Field(..., ge=0.0, le=1.0)
    nli_score:              float = Field(0.0, ge=0.0, le=1.0)   # best-chunk DeBERTa entailment
    is_priority:            bool  = False                         # dosage / contraindication / interaction
    evidence_strength:      Literal["Weak", "Moderate", "Strong"]
    reasoning:              str
    supporting_evidence:    List[EvidenceSourceResponse] = []
    contradicting_evidence: List[EvidenceSourceResponse] = []


class ConflictResolutionResponse(BaseModel):
    """
    Summary of evidence conflicts across all claims in a response.
    Present only when has_conflict is True.
    """
    has_conflict:          bool
    supporting_count:      int        # claims SUPPORTED
    contradicting_count:   int        # claims CONTRADICTED
    inconclusive_count:    int = 0    # claims EVIDENCE_INCONCLUSIVE
    supporting_sources:    int = 0    # distinct supporting studies/guidelines (FR8a)
    contradicting_sources: int = 0    # distinct contradicting studies/guidelines (FR8a)
    evidence_strength:     str
    final_verdict:       str


class GroundingReportResponse(BaseModel):
    """
    Synthesis quality metadata produced by the Synthesizer Agent.
    Useful for evaluation and debugging; not shown in the standard UI.
    """
    grounding_score:        float = Field(..., ge=0.0, le=1.0)
    valid_citations:        List[str] = []
    hallucinated_citations: List[str] = []
    ungrounded_sentences:   List[str] = []


# ─────────────────────────────────────────────────────────────────
# MAIN RESPONSE
# ─────────────────────────────────────────────────────────────────

class QueryResponse(BaseModel):
    """
    Full response for POST /api/v1/query.

    Frontend rendering guide:
      draft_answer        → paragraph display, annotated with verdict badges
      claims              → per-claim verdict cards (verdict, confidence, sources)
      conflict_resolution → "Evidence Inconclusive" banner when present
      overall_confidence  → summary confidence meter at top of page
    """
    query_id:            str     # equals the session_id used for storage
    query:               str
    draft_answer:        str
    claims:              List[ClaimVerdictResponse]
    conflict_resolution: Optional[ConflictResolutionResponse] = None
    overall_confidence:  float   = Field(..., ge=0.0, le=1.0)
    reflection_count:    int     = Field(..., ge=0)
    processing_time_ms:  float
    grounding_report:    Optional[GroundingReportResponse] = None


class SessionResponse(BaseModel):
    """Lightweight metadata for GET /api/v1/query/{session_id}."""
    session_id:         str
    query:              str
    overall_confidence: float
    has_conflict:       bool
    claim_count:        int
    reflection_count:   int
    processing_time_ms: Optional[float] = None
    created_at:         str              # ISO 8601 from DB


# ─────────────────────────────────────────────────────────────────
# EVALUATION + HEALTH
# ─────────────────────────────────────────────────────────────────

class VerdictDistributionItem(BaseModel):
    verdict: str
    count:   int
    pct:     float

class ConfidenceByVerdict(BaseModel):
    verdict:         str
    mean_confidence: float
    min_confidence:  float
    max_confidence:  float
    n:               int

class SourceStat(BaseModel):
    source_name:     str
    retrieval_count: int
    mean_authority:  float

class SafetyMissStat(BaseModel):
    total_priority_claims: int
    safety_misses:         int
    miss_rate_pct:         Optional[float] = None

class MetricsResponse(BaseModel):
    """Response for GET /api/v1/metrics — evaluation dashboard data."""
    total_claims:          int
    total_sessions:        int
    verdict_distribution:  List[VerdictDistributionItem]
    safety_miss:           SafetyMissStat
    confidence_by_verdict: List[ConfidenceByVerdict]
    top_sources:           List[SourceStat]


class HealthResponse(BaseModel):
    """Response for GET /api/v1/health."""
    status:             Literal["ok", "degraded", "error"]
    version:            str
    pipeline_loaded:    bool
    database_connected: bool


class ErrorResponse(BaseModel):
    """Returned on 4xx / 5xx errors."""
    error:    str
    detail:   Optional[str] = None
    query_id: Optional[str] = None


# ─────────────────────────────────────────────────────────────────
# SESSION HISTORY  (GET /api/v1/sessions)
# ─────────────────────────────────────────────────────────────────
#
# Response shape required by docs/FRONTEND_BRIEF.md §4 and §12
# ("Tell your backend teammate to add" endpoint). The contract is
# { total, sessions: [...] } where each session is a flat summary
# row that can re-open the full result via GET /api/v1/query/{id}.
#
# Built against the existing query_sessions table — no schema change.
# Kept additive: no existing model was renamed, removed, or retyped.

class SessionListItem(BaseModel):
    """
    Lightweight row for the Session History list view.
    Mirrors query_sessions columns; the full final_response is
    retrieved separately via GET /api/v1/query/{session_id}.
    """
    session_id:         str
    query:              str
    overall_confidence: float            = Field(..., ge=0.0, le=1.0)
    has_conflict:       bool
    claim_count:        int              = Field(..., ge=0)
    reflection_count:   int              = Field(..., ge=0)
    processing_time_ms: Optional[float]  = None
    created_at:         str              # ISO 8601 from DB (TIMESTAMPTZ → str)


class SessionListResponse(BaseModel):
    """Response for GET /api/v1/sessions — paginated, newest first."""
    total:    int
    sessions: List[SessionListItem]


# ─────────────────────────────────────────────────────────────────
# CLAIM EXPLORER  (GET /api/v1/claims/search)
# ─────────────────────────────────────────────────────────────────
#
# Response shape for the Claim Explorer page (FRONTEND_BRIEF §2 + §12).
# Two search modes:
#   1. q present → ILIKE on claim_text (cheap; uses no special index)
#   2. q present AND claim embeddings exist (>= 300 rows) → also
#      re-ranks via pgvector cosine and merges. This is the
#      "semantic search" the spec calls for in FR9.
#
# Each hit is a ClaimSearchItem reusing the same fields as
# ClaimVerdictResponse for compatibility with the React ClaimCard.
# Evidence arrays are simplified metadata only (no chunk text) — same
# exclusion rule as ClaimVerdictResponse.

class ClaimSearchItem(BaseModel):
    """
    Single claim search result. Field names match ClaimVerdictResponse
    so the React ClaimCard component can render either source.
    """
    claim_id:               str
    claim_text:             str
    verdict: Literal[
        "SUPPORTED",
        "NOT_SUPPORTED",
        "CONTRADICTED",
        "INSUFFICIENT_EVIDENCE",
    ]
    confidence:             float = Field(..., ge=0.0, le=1.0)
    evidence_strength:      Literal["Weak", "Moderate", "Strong"]
    reasoning:              str
    is_priority:            bool = False
    session_id:             str
    source_query:           str
    similarity:             Optional[float] = Field(None, ge=0.0, le=1.0)
    supporting_evidence:    List[EvidenceSourceResponse] = []
    contradicting_evidence: List[EvidenceSourceResponse] = []


class ClaimSearchResponse(BaseModel):
    """Response for GET /api/v1/claims/search."""
    total:  int
    limit:  int
    offset: int
    query:  str
    claims: List[ClaimSearchItem]
