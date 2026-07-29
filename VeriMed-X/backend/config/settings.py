"""
VeriMed-X — Centralised Configuration
=======================================
backend/config/settings.py

Single source of truth for all pipeline parameters.
Imported by graph.py, agents, and the evaluation script.

Previously this dataclass lived in backend/core/graph.py.
Moved here so graph.py owns only orchestration topology, not config.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VeriMedXConfig:
    """
    Complete configuration for the VeriMed-X pipeline.

    Instantiate once in backend/api/main.py at startup and pass to
    get_verimedx_app(config). All agents receive their own parameters
    from this single object — no scattered env-var reads inside agents.

    Per-agent model rationale:
      Research + Synthesizer need strong multi-step reasoning (70b).
      Claim Extractor is structured extraction — a smaller/faster
      model works equally well. Swap claim_extractor_model to
      "gemma2-9b-it" or a Gemini Flash variant after benchmarking.
    """

    # ── Required ─────────────────────────────────────────────────
    groq_api_key: str

    # ── Infrastructure ───────────────────────────────────────────
    index_dir: str = "data/indices"
    device:    str = "cpu"             # "cpu" or "cuda" for DeBERTa NLI

    # ── Per-Agent LLM Models ─────────────────────────────────────
    research_model:        str = "llama-3.1-70b-versatile"
    synthesizer_model:     str = "llama-3.1-70b-versatile"
    claim_extractor_model: str = "llama-3.1-70b-versatile"

    # ── Retrieval ────────────────────────────────────────────────
    top_k_retrieval: int = 12

    # ── Reflection ───────────────────────────────────────────────
    reflection_confidence_threshold: float = 0.65
    # Mean confidence across verifiable claims must exceed this
    # before the router accepts the result without a reflection pass.

    max_reflection_passes: int = 2
    # Hard cap: 0 = initial pass, 1 = first reflection, 2 = second.
    # After max_reflection_passes the router always routes to output.

    insufficient_evidence_ratio_threshold: float = 0.60
    # Trigger reflection if this fraction of verdicts are
    # INSUFFICIENT_EVIDENCE, even when overall_confidence looks fine.
    #
    # Edge case the old router missed:
    #   8 claims, 7 INSUFFICIENT_EVIDENCE (excluded from mean),
    #   1 SUPPORTED at 0.80 → old overall_confidence = 0.80 → no reflect.
    #   insufficient_ratio = 0.875 > 0.60 → new router reflects.
