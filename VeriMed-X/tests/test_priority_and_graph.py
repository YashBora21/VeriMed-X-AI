"""
Regression tests for:
  * priority (safety-critical) claim detection: whole-word matching, spec §10 categories
  * the compiled LangGraph pipeline being driven with ainvoke (bug B2): the
    verification node is async, so sync invoke() would raise TypeError.
"""
from __future__ import annotations

import asyncio

import pytest

from backend.agents.claim_extractor import _is_priority


@pytest.mark.parametrize("text", [
    "Vitamin B12 replacement (oral 1-2 mg daily or intramuscular) is recommended.",
    "Metformin is contraindicated when eGFR is below 30.",
    "Warfarin interacts with amiodarone, increasing bleeding risk.",
    "Start metformin 500mg twice daily with meals.",
    "Digoxin toxicity can cause fatal arrhythmias.",
    "Consider dose reduction of metformin in renal impairment.",
    "Give 1000 µg of vitamin B12 intramuscularly each month.",
])
def test_priority_claims_detected(text):
    assert _is_priority(text)


@pytest.mark.parametrize("text", [
    "Metformin interferes with vitamin B12 absorption.",
    "Prophylactic calcium supplementation is described as a management strategy.",
    "Long-term metformin therapy is associated with vitamin B12 deficiency.",
    "Periodic monitoring of vitamin B12 status is recommended.",
    "Community health units screen patients for diabetes.",
    "The exact mechanism has not been definitively established.",
])
def test_non_priority_claims_not_flagged(text):
    assert not _is_priority(text)


def test_compiled_graph_runs_with_ainvoke(monkeypatch):
    """Build the real graph topology with stub agents and run it end-to-end."""
    import backend.core.graph as g
    from backend.agents.verification_agent import VerificationAgent
    from backend.config.settings import VeriMedXConfig
    from backend.core.state import make_initial_state

    chunk = dict(chunk_id="c0", text="Metformin lowers B12.", source="pubmed", source_name="PubMed",
                 source_type="paper", publication_type="cohort_study", authority_score=0.85,
                 pmid="1", url=None, title="t", year=2020, origin="bootstrap", retrieved_at=None)

    class _Node:
        def __init__(self, fn):
            self.fn = fn

        def as_node(self):
            return self.fn

    class _NLI:
        def score_pairs(self, pairs, batch_size=8):
            return [{"entailment": 0.97, "neutral": 0.02, "contradiction": 0.01} for _ in pairs]

    monkeypatch.setattr(g, "build_research_agent", lambda **kw: _Node(
        lambda s: {"evidence_chunks": [chunk], "retrieval_query": "q", "retrieval_status": "local_only"}))
    monkeypatch.setattr(g, "build_synthesizer_agent", lambda **kw: _Node(
        lambda s: {"draft_answer": "Metformin lowers B12. [CHUNK_001]",
                   "chunk_label_map": {"CHUNK_001": "c0"}, "grounding_report": {}}))
    monkeypatch.setattr(g, "build_claim_extractor_agent", lambda **kw: _Node(
        lambda s: {"claims": [dict(claim_id="C001", claim_text="Metformin lowers B12.", position=1,
                                   is_priority=False, cited_chunks=["CHUNK_001"], is_grounded=True,
                                   is_insufficient=False)]}))
    monkeypatch.setattr(g, "build_verification_agent",
                        lambda **kw: VerificationAgent(nli_verifier=_NLI(), ledger=None))

    app = g.build_graph(VeriMedXConfig(groq_api_key="x"))
    result = asyncio.run(app.ainvoke(make_initial_state("Does metformin lower B12?", "t1")))

    final = result["final_response"]
    assert final["claims"][0]["verdict"] == "SUPPORTED"
    assert abs(final["claims"][0]["nli_score"] - 0.97) < 1e-3  # (numpy is stubbed in conftest; no pytest.approx)
    assert final["claims"][0]["supporting_evidence"][0]["excerpt"] == "Metformin lowers B12."
    assert result["reflection_count"] == 0


# ── Evidence-gap ("INSUFFICIENT EVIDENCE" rephrased) detection ──────────
# Real claim texts from the 2026-12-09 evaluation that reached NLI and came
# back CONTRADICTED although they only describe missing evidence.
from backend.agents.claim_extractor import _is_evidence_gap  # noqa: E402


@pytest.mark.parametrize("text", [
    "Semaglutide's mechanism of action for inducing weight loss in adults with obesity is not described in the retrieved evidence.",
    "The corpus lacks guidance on dosing, therapeutic monitoring, or safety measures specific to digoxin.",
    "No clinical studies, effect sizes, or patient population data related to digoxin toxicity are present in the evidence.",
    "Overall, the evidence set focuses exclusively on diabetes management and does not address any aspect of digoxin.",
    "Metformin safety concerns in severe renal impairment are not explained by any mechanistic information in the retrieved WHO guideline excerpts.",
    "The WHO guidelines do not present clinical trial data quantifying the incidence of severe hypoglycaemia.",
    "INSUFFICIENT EVIDENCE: No evidence on reversibility after discontinuation.",
])
def test_evidence_gap_statements_detected(text):
    assert _is_evidence_gap(text)


@pytest.mark.parametrize("text", [
    "Metformin is contraindicated in people with chronic kidney disease whose eGFR is < 30 mL/min/1.73 m2.",
    "The WHO guideline defines diabetes when HbA1c is >= 6.5% (48 mmol/mol).",
    "Long-term metformin therapy is associated with reduced serum vitamin B12 levels.",
    "Metformin does not cause hypoglycaemia when used as monotherapy.",
    "Patients lacking intrinsic factor cannot absorb oral vitamin B12.",
])
def test_medical_claims_not_flagged_as_gaps(text):
    assert not _is_evidence_gap(text)
