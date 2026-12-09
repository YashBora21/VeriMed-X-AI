"""
VeriMed-X — Shared LangGraph State Schema
==========================================
This is the single source of truth for the data that flows through
all four agents in the LangGraph pipeline.

Every agent receives this state dict and returns a PARTIAL update
(only the keys it owns). LangGraph merges these updates back into
the full state for the next node.

Design rationale:
- TypedDict (not Pydantic) because LangGraph works directly with dicts.
- Optional fields are None until their owning agent populates them.
- reflection_count is owned by the orchestrator, not any single agent.
"""

from __future__ import annotations
from typing import TypedDict, List, Optional


# ─────────────────────────────────────────────────────────────────
# Sub-schemas (used as values inside VeriMedXState)
# ─────────────────────────────────────────────────────────────────

class EvidenceChunk(TypedDict):
    """
    A single retrieved evidence passage with full provenance.
    Produced by: Research Agent
    Consumed by: Synthesizer Agent, Verification Agent
    """
    chunk_id: str               # UUID assigned at retrieval time
    text: str                   # the raw passage text
    source: str                 # internal key: "pubmed" | "who" | "icmr" | "review" | "other"
    source_name: str            # display name: "PubMed" | "WHO" | "ICMR" | "Review Article"
    source_type: str            # "paper" | "guideline" | "review"
    publication_type: str       # "rct" | "systematic_review" | "cohort" | "guideline" | ...
    authority_score: float      # 0.0–1.0; computed from AUTHORITY_SCORES table
    pmid: Optional[str]         # PubMed ID, if applicable
    url: Optional[str]          # direct link to source document
    title: Optional[str]        # document/paper title
    year: Optional[int]         # publication year
    origin: Optional[str]       # "bootstrap" | "live" | "registry"
    retrieved_at: Optional[str] # ISO-8601 timestamp when retrieved


class AtomicClaim(TypedDict):
    """
    A single, independently verifiable factual assertion extracted
    from the draft answer.
    Produced by: Claim Extractor Agent
    Consumed by: Verification Agent
    """
    claim_id: str               # "C001", "C002", ... (stable within a query)
    claim_text: str             # the assertion as a complete sentence; original wording preserved
    position: int               # order of appearance in the draft answer (1-indexed)
    is_priority: bool           # True for dosage / contraindication / drug-interaction claims
    cited_chunks: List[str]     # ["CHUNK_001", "CHUNK_003"] — labels cited in source sentence
    is_grounded: bool           # True if at least one [CHUNK_XXX] citation was present
    is_insufficient: bool       # True if claim is an "INSUFFICIENT EVIDENCE" statement


class ClaimVerdict(TypedDict):
    """
    The verification result for a single atomic claim.
    Produced by: Verification Agent
    Consumed by: format_output node, PostgreSQL claim ledger
    """
    claim_id: str
    claim_text: str
    verdict: str                # SUPPORTED | NOT_SUPPORTED | CONTRADICTED | EVIDENCE_INCONCLUSIVE | INSUFFICIENT_EVIDENCE
    confidence: float           # 0.0–1.0; authority-weighted NLI score
    nli_score: float            # raw DeBERTa entailment probability (before authority weighting)
    authority_weighted_score: float
    evidence_strength: str      # Weak | Moderate | Strong
    supporting_evidence: List[EvidenceChunk]
    contradicting_evidence: List[EvidenceChunk]
    reasoning: str              # human-readable explanation of the verdict
    is_priority: bool           # copied from AtomicClaim for ledger is_safety_miss
    qualifiers: Optional[dict]  # population, dose, comparator, outcome, polarity


class ConflictResolution(TypedDict):
    """
    Summary of evidence conflicts detected by the Evidence Conflict Resolver.
    Produced by: Verification Agent (post-processing step)
    Consumed by: format_output node
    """
    has_conflict: bool
    supporting_count: int       # claims SUPPORTED
    contradicting_count: int    # claims CONTRADICTED
    inconclusive_count: int     # claims EVIDENCE_INCONCLUSIVE
    supporting_sources: int     # distinct studies/guidelines supporting any claim (FR8a)
    contradicting_sources: int  # distinct studies/guidelines contradicting any claim (FR8a)
    evidence_strength: str      # Weak | Moderate | Strong
    final_verdict: str          # human-readable summary


# ─────────────────────────────────────────────────────────────────
# Root State
# ─────────────────────────────────────────────────────────────────

class VeriMedXState(TypedDict):
    """
    The complete state dict for the VeriMed-X LangGraph pipeline.

    Ownership map (which agent writes which keys):
    ┌─────────────────────────┬───────────────────────────┐
    │ Key(s)                  │ Owner                     │
    ├─────────────────────────┼───────────────────────────┤
    │ query, session_id       │ API layer (input)         │
    │ evidence_chunks         │ Research Agent            │
    │ retrieval_query         │ Research Agent            │
    │ draft_answer            │ Synthesizer Agent         │
    │ claims                  │ Claim Extractor           │
    │ verdicts                │ Verification Agent        │
    │ has_conflict            │ Verification Agent        │
    │ conflict_resolution     │ Verification Agent        │
    │ reflection_count        │ Orchestrator (router)     │
    │ overall_confidence      │ Verification Agent        │
    │ needs_reflection        │ Orchestrator (router)     │
    │ final_response          │ format_output node        │
    │ processing_time_ms      │ format_output node        │
    │ error                   │ Any node (on exception)   │
    └─────────────────────────┴───────────────────────────┘
    """

    # ── Input (set once by API layer before graph runs) ───────────
    query: str
    session_id: str

    # ── Research Agent ────────────────────────────────────────────
    evidence_chunks: List[EvidenceChunk]
    retrieval_query: str           # logged sub-queries joined for debugging
    retrieval_status: str          # local_only | live_fetched | live_failed | no_evidence
    snapshot_date: Optional[str]   # ISO-8601 date cutoff for reproducible evals

    # ── Synthesizer Agent ─────────────────────────────────────────
    draft_answer:     str
    chunk_label_map:  dict    # {"CHUNK_001": "<uuid>", ...} — resolves citations to real chunks
    grounding_report: dict    # GroundingReport.__dict__ — citation validation results

    # ── Claim Extractor ───────────────────────────────────────────
    claims: List[AtomicClaim]

    # ── Verification Agent ────────────────────────────────────────
    verdicts: List[ClaimVerdict]
    has_conflict: bool
    conflict_resolution: Optional[ConflictResolution]
    overall_confidence: float      # mean confidence across all verified claims

    # ── Reflection Control (managed by graph router) ──────────────
    reflection_count: int          # starts at 0; capped at 2
    needs_reflection: bool         # set by router after verification

    # ── Final Output ──────────────────────────────────────────────
    final_response: Optional[dict]
    processing_time_ms: float
    error: Optional[str]

    # ── Claim-Cache Observability (Verification Agent) ───────────
    # Populated by the Verification Agent during the cache-lookup
    # pre-step. cache_hits lists claim_ids that were served from the
    # claim ledger (no NLI run); cache_misses lists claim_ids that
    # fell through to the NLI verifier. Reserved for the v1.1
    # dashboard tile that shows the cache hit rate.
    cache_hits:   List[str]
    cache_misses: List[str]
    from_cache:   bool   # reserved — set when the entire response was cache-served


# ─────────────────────────────────────────────────────────────────
# Initial State Factory
# ─────────────────────────────────────────────────────────────────

def make_initial_state(query: str, session_id: str) -> VeriMedXState:
    """
    Returns a fully initialised state dict with safe defaults.
    Call this in the API layer before invoking the LangGraph graph.

    Example:
        state = make_initial_state("Can Metformin cause B12 deficiency?", "sess_abc123")
        result = await app.ainvoke(state)
    """
    return VeriMedXState(
        query=query,
        session_id=session_id,
        evidence_chunks=[],
        retrieval_query="",
        retrieval_status="local_only",
        snapshot_date=None,
        draft_answer="",
        chunk_label_map={},
        grounding_report={},
        claims=[],
        verdicts=[],
        has_conflict=False,
        conflict_resolution=None,
        overall_confidence=0.0,
        reflection_count=0,
        needs_reflection=False,
        final_response=None,
        processing_time_ms=0.0,
        error=None,
        cache_hits=[],
        cache_misses=[],
        from_cache=False,
    )
