"""
VeriMed-X — LangGraph Orchestration Graph
==========================================
backend/core/graph.py

Wires all four agents into a compilable LangGraph StateGraph.
This is the only file that knows the full pipeline topology.
Individual agents have no knowledge of their neighbours.

Graph topology:

    START
      │
      ▼
    [research]            ResearchAgent: hybrid retrieval, authority scoring
      │
      ▼
    [synthesizer]         SynthesizerAgent: grounded draft answer
      │
      ▼
    [claim_extractor]     ClaimExtractorAgent: atomic decomposition
      │
      ▼
    [verification]        VerificationAgent: DeBERTa NLI + conflict resolution
      │
      ▼ conditional: reflection_router
      │
      ├── "reflect" ──► [prepare_reflection] ──► [research]
      │                  increments reflection_count
      │
      └── "output"  ──► [format_output] ──► END

Reflection fires when ANY of these is true:
  • overall_confidence < threshold          (weak verification)
  • insufficient_evidence_ratio > threshold  (mostly empty retrieval)
AND all of these hold:
  • reflection_count < max_passes           (under the hard cap)
  • NOT has_conflict                        (genuine disagreement ≠ missing evidence)
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

from langgraph.graph import END, StateGraph

from backend.agents.claim_extractor import build_claim_extractor_agent
from backend.agents.research_agent import build_research_agent
from backend.agents.synthesizer_agent import build_synthesizer_agent
from backend.agents.verification_agent import build_verification_agent
from backend.api.dependencies import ledger
from backend.config.settings import VeriMedXConfig
from backend.core.state import EvidenceChunk, VeriMedXState, make_initial_state

logger = logging.getLogger(__name__)


def _safe_ledger():
    """
    Return the singleton ledger, or None if its DB pool is not yet wired.

    The ledger is instantiated at module-import time (in dependencies.py)
    but the asyncpg pool is only created during the FastAPI lifespan
    startup. If the pipeline is built before startup (e.g. in tests, or
    when the DB is unreachable), passing None to the verification agent
    makes it fall through to the normal NLI path — no crash, no warning.
    """
    if ledger is None:
        return None
    if getattr(ledger, "_pool", None) is None:
        return None
    return ledger


# ─────────────────────────────────────────────────────────────────
# 1.  GRAPH NODES
# ─────────────────────────────────────────────────────────────────

def _prepare_reflection_node(state: VeriMedXState) -> dict:
    """
    Intermediate node on the reflection path.
    Increments reflection_count before routing back to the Research Agent.

    Why a dedicated node (not inside the router or the Research Agent)?
    - Conditional edge functions cannot return state updates in LangGraph.
    - The Research Agent should not know about the reflection mechanism.
    - An explicit node makes the increment visible in the graph topology.
    """
    new_count = state.get("reflection_count", 0) + 1
    logger.info(
        "[Graph] Entering reflection pass %d for query: '%s'",
        new_count, state["query"][:60],
    )
    return {"reflection_count": new_count}


def _simplify_evidence(chunk: EvidenceChunk) -> dict:
    """
    Strip full chunk text from evidence objects before sending to the frontend.

    The frontend needs source metadata for display (source name, PMID, link,
    authority score) plus a short excerpt of the matched passage, so each
    verdict shows the evidence span it was judged against (Explainability
    NFR). The full text stays internal to keep payloads small.
    """
    return {
        "source_name":    chunk["source_name"],
        "source_type":    chunk["source_type"],
        "authority_score": chunk["authority_score"],
        "pmid":           chunk.get("pmid"),
        "url":            chunk.get("url"),
        "title":          chunk.get("title"),
        "year":           chunk.get("year"),
        # Short span of the matched passage so each verdict shows the
        # evidence it was judged against (Explainability NFR).
        "excerpt":        (chunk.get("text") or "")[:300] or None,
    }


def _format_output_node(state: VeriMedXState) -> dict:
    """
    Terminal node before END.

    Assembles final_response for the API layer. Calls no model or LLM.

    Changes vs. initial version:
    - supporting_evidence and contradicting_evidence are now simplified
      dicts (source metadata only) rather than full EvidenceChunk objects.
    - processing_time_ms is NOT set here — the API layer measures it from
      HTTP request receipt to response send.
    """
    verdicts            = state.get("verdicts", [])
    conflict_resolution = state.get("conflict_resolution")

    claim_summaries = [
        {
            "claim_id":               v["claim_id"],
            "claim_text":             v["claim_text"],
            "verdict":                v["verdict"],
            "confidence":             v["confidence"],
            "nli_score":              v.get("nli_score", 0.0),
            "is_priority":            v.get("is_priority", False),
            "evidence_strength":      v["evidence_strength"],
            "reasoning":              v["reasoning"],
            # Evidence objects simplified: text field removed
            "supporting_evidence":    [_simplify_evidence(e) for e in v["supporting_evidence"]],
            "contradicting_evidence": [_simplify_evidence(e) for e in v["contradicting_evidence"]],
        }
        for v in verdicts
    ]

    final_response = {
        "query":               state["query"],
        "session_id":          state["session_id"],
        "draft_answer":        state.get("draft_answer", ""),
        "chunk_label_map":     state.get("chunk_label_map", {}),
        "claims":              claim_summaries,
        "conflict_resolution": conflict_resolution,
        "overall_confidence":  state.get("overall_confidence", 0.0),
        "reflection_count":    state.get("reflection_count", 0),
        "grounding_report":    state.get("grounding_report", {}),
    }

    logger.info(
        "[Graph] Pipeline complete — %d claims | confidence: %.3f | "
        "reflection passes: %d | conflict: %s",
        len(verdicts),
        state.get("overall_confidence", 0.0),
        state.get("reflection_count", 0),
        conflict_resolution["has_conflict"] if conflict_resolution else False,
    )

    return {"final_response": final_response}


# ─────────────────────────────────────────────────────────────────
# 2.  REFLECTION ROUTER
# ─────────────────────────────────────────────────────────────────

def make_reflection_router(
    confidence_threshold: float,
    max_passes: int,
    insufficient_ratio_threshold: float,
):
    """
    Factory returning a router closure with thresholds baked in.

    Routes to "reflect" when ALL of:
      1. (overall_confidence < confidence_threshold
         OR insufficient_evidence_ratio > insufficient_ratio_threshold)
         — weak verification OR mostly-empty retrieval
      2. reflection_count < max_passes
         — under the hard cap
      3. NOT has_conflict
         — genuine disagreement between sources is not a retrieval problem;
           more papers won't resolve scientific controversy

    Routes to "output" in all other cases.

    The insufficient_ratio check catches the edge case the confidence
    check alone misses: 7 of 8 claims INSUFFICIENT_EVIDENCE (excluded
    from the confidence mean) + 1 SUPPORTED at 0.80 → confidence looks
    fine, but retrieval was almost completely empty.
    """
    def router(state: VeriMedXState) -> Literal["reflect", "output"]:
        overall_confidence = state.get("overall_confidence", 0.0)
        reflection_count   = state.get("reflection_count", 0)
        has_conflict       = state.get("has_conflict", False)
        verdicts           = state.get("verdicts", [])

        # Compute INSUFFICIENT_EVIDENCE ratio
        if verdicts:
            n_insufficient     = sum(1 for v in verdicts if v["verdict"] == "INSUFFICIENT_EVIDENCE")
            insufficient_ratio = n_insufficient / len(verdicts)
        else:
            insufficient_ratio = 0.0

        weak_result = (
            overall_confidence < confidence_threshold
            or insufficient_ratio > insufficient_ratio_threshold
        )

        should_reflect = (
            weak_result
            and reflection_count < max_passes
            and not has_conflict
        )

        decision = "reflect" if should_reflect else "output"

        logger.info(
            "[ReflectionRouter] confidence=%.3f (thr=%.2f) | "
            "insufficient_ratio=%.2f (thr=%.2f) | "
            "passes=%d/%d | conflict=%s -> %s",
            overall_confidence, confidence_threshold,
            insufficient_ratio, insufficient_ratio_threshold,
            reflection_count, max_passes,
            has_conflict, decision.upper(),
        )
        return decision

    return router


# ─────────────────────────────────────────────────────────────────
# 3.  GRAPH BUILDER
# ─────────────────────────────────────────────────────────────────

def build_graph(config: VeriMedXConfig):
    """
    Instantiate all agents with their per-agent models and compile
    the LangGraph StateGraph.

    Expensive call: loads DeBERTa (~3-5 s, ~400 MB) and FAISS indices.
    Call ONCE at app startup via get_verimedx_app(config).
    """
    logger.info("[Graph] Building VeriMed-X pipeline...")

    # ── Agents — each gets its own model from config ─────────────
    research_agent = build_research_agent(
        index_dir    = config.index_dir,
        groq_api_key = config.groq_api_key,
        top_k        = config.top_k_retrieval,
        llm_model    = config.research_model,
    )
    synthesizer_agent = build_synthesizer_agent(
        groq_api_key = config.groq_api_key,
        llm_model    = config.synthesizer_model,
    )
    claim_extractor = build_claim_extractor_agent(
        groq_api_key = config.groq_api_key,
        llm_model    = config.claim_extractor_model,
    )
    verification_agent = build_verification_agent(
        device = config.device,
        ledger = _safe_ledger(),
    )

    reflection_router = make_reflection_router(
        confidence_threshold      = config.reflection_confidence_threshold,
        max_passes                = config.max_reflection_passes,
        insufficient_ratio_threshold = config.insufficient_evidence_ratio_threshold,
    )

    # ── StateGraph ───────────────────────────────────────────────
    graph = StateGraph(VeriMedXState)

    graph.add_node("research",           research_agent.as_node())
    graph.add_node("synthesizer",        synthesizer_agent.as_node())
    graph.add_node("claim_extractor",    claim_extractor.as_node())
    graph.add_node("verification",       verification_agent.as_node())
    graph.add_node("prepare_reflection", _prepare_reflection_node)
    graph.add_node("format_output",      _format_output_node)

    graph.set_entry_point("research")
    graph.add_edge("research",        "synthesizer")
    graph.add_edge("synthesizer",     "claim_extractor")
    graph.add_edge("claim_extractor", "verification")

    graph.add_conditional_edges(
        source   = "verification",
        path     = reflection_router,
        path_map = {"reflect": "prepare_reflection", "output": "format_output"},
    )

    graph.add_edge("prepare_reflection", "research")
    graph.add_edge("format_output", END)

    compiled = graph.compile()
    logger.info("[Graph] Pipeline compiled successfully.")
    return compiled


# ─────────────────────────────────────────────────────────────────
# 4.  SINGLETON ACCESSOR
# ─────────────────────────────────────────────────────────────────

_app_instance: Optional[object]        = None
_app_config:   Optional[VeriMedXConfig] = None


def get_verimedx_app(config: Optional[VeriMedXConfig] = None):
    """
    Return the compiled VeriMed-X pipeline, building on first call
    and returning the cached instance on all subsequent calls.

    Args:
        config: Required on the FIRST call only.

    Usage (backend/api/main.py):

        from backend.config.settings import VeriMedXConfig
        from backend.core.graph import get_verimedx_app, make_initial_state

        config = VeriMedXConfig(
            groq_api_key          = settings.GROQ_API_KEY,
            claim_extractor_model = "openai/gpt-oss-20b",   # faster for extraction
        )

        @app.on_event("startup")
        async def startup():
            get_verimedx_app(config)

        @app.post("/api/v1/query")
        async def query(req: QueryRequest):
            pipeline = get_verimedx_app()
            state    = make_initial_state(req.query, req.session_id)
            result   = await pipeline.ainvoke(state)
            return result["final_response"]
    """
    global _app_instance, _app_config

    if _app_instance is None:
        if config is None:
            raise ValueError(
                "get_verimedx_app() requires a VeriMedXConfig on the first call."
            )
        _app_instance = build_graph(config)
        _app_config   = config
        logger.info("[Graph] VeriMed-X application instance cached.")

    return _app_instance


# ─────────────────────────────────────────────────────────────────
# 5.  SMOKE TEST  (python -m backend.core.graph)
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os, sys
    logging.basicConfig(
        level=logging.INFO, stream=sys.stdout,
        format="%(levelname)s  %(name)s  %(message)s",
    )

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        print("Set GROQ_API_KEY env var before running the smoke test.")
        sys.exit(1)

    cfg = VeriMedXConfig(
        groq_api_key          = api_key,
        claim_extractor_model = "openai/gpt-oss-20b",
    )

    pipeline = get_verimedx_app(cfg)
    state    = make_initial_state(
        "Can Metformin cause Vitamin B12 deficiency?",
        session_id="smoke_test_001",
    )
    import asyncio
    result = asyncio.run(pipeline.ainvoke(state))
    final  = result.get("final_response", {})

    print(f"\nOverall confidence : {final.get('overall_confidence', 0):.2%}")
    print(f"Reflection passes  : {final.get('reflection_count', 0)}")
    print(f"Claims extracted   : {len(final.get('claims', []))}\n")

    BADGES = {
        "SUPPORTED": "SUPPORTED", "CONTRADICTED": "CONTRADICTED",
        "NOT_SUPPORTED": "NOT SUPPORTED", "INSUFFICIENT_EVIDENCE": "INSUFFICIENT",
    }
    for c in final.get("claims", []):
        print(
            f"  [{c['claim_id']}] {c['claim_text'][:75]}\n"
            f"         {BADGES.get(c['verdict'], c['verdict'])} "
            f"— {c['confidence']:.0%} ({c['evidence_strength']})\n"
        )

    cr = final.get("conflict_resolution")
    if cr and cr.get("has_conflict"):
        print(f"Conflict: {cr['final_verdict']}")
