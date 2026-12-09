"""Tests for Phase D: medical qualifier reuse, stale invalidation, and 4-way evaluator."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from backend.agents.verification_agent import check_claim_cache
from backend.core.qualifiers import extract_qualifiers, qualifiers_match
from evaluation.evaluator import evaluate_conditions


def _make_claim(text: str, is_priority: bool = False) -> dict:
    return {
        "claim_id": "C001",
        "claim_text": text,
        "position": 1,
        "is_priority": is_priority,
        "cited_chunks": ["CHUNK_001"],
        "is_grounded": True,
        "is_insufficient": False,
    }


def _mock_ledger(hit: dict) -> MagicMock:
    ledger = MagicMock()
    ledger._pool = MagicMock()
    ledger.find_similar_claim = AsyncMock(return_value=hit)
    return ledger


def test_extract_qualifiers_detects_polarity_dose_population_outcome():
    q1 = extract_qualifiers("Metformin 1000 mg reduces HbA1c in type 2 diabetes patients.")
    assert q1["polarity"] == "positive"
    assert q1["dose"] == "1000mg"
    assert q1["population"] == "t2dm"
    assert q1["outcome"] == "hba1c"

    q2 = extract_qualifiers("Metformin does not cause vitamin B12 deficiency in pediatric patients.")
    assert q2["polarity"] == "negative"
    assert q2["population"] == "pediatric"
    assert q2["outcome"] == "b12_deficiency"


def test_cache_rejects_qualifier_mismatch_and_stale_hits():
    # Polarity mismatch -> must miss cache and re-verify
    hit_pos = {
        "verdict": "SUPPORTED",
        "similarity": 0.95,
        "is_stale": False,
        "qualifiers": extract_qualifiers("Metformin causes vitamin B12 deficiency."),
    }
    ledger = _mock_ledger(hit_pos)
    neg_claim = _make_claim("Metformin does not cause vitamin B12 deficiency.")
    assert check_claim_cache(ledger, neg_claim) is None

    # Stale hit -> must miss cache and re-verify
    hit_stale = {
        "verdict": "SUPPORTED",
        "similarity": 0.98,
        "is_stale": True,
        "qualifiers": extract_qualifiers("Metformin causes vitamin B12 deficiency."),
    }
    assert check_claim_cache(_mock_ledger(hit_stale), _make_claim("Metformin causes vitamin B12 deficiency.")) is None

    # Matching qualifiers & not stale -> cache hit
    assert check_claim_cache(ledger, _make_claim("Metformin causes vitamin B12 deficiency.")) is not None


def test_evaluator_four_conditions():
    records = [
        {
            "claim_text": "Metformin does not cause vitamin B12 deficiency.",
            "gold_verdict": "CONTRADICTED",
            "nli_verdict": "CONTRADICTED",
            "cached_hit": {
                "verdict": "SUPPORTED",
                "similarity": 0.95,
                "is_stale": False,
                "qualifiers": extract_qualifiers("Metformin causes vitamin B12 deficiency."),
            },
        },
        {
            "claim_text": "Metformin lowers HbA1c in type 2 diabetes.",
            "gold_verdict": "SUPPORTED",
            "nli_verdict": "SUPPORTED",
            "cached_hit": {
                "verdict": "SUPPORTED",
                "similarity": 0.96,
                "is_stale": False,
                "qualifiers": extract_qualifiers("Metformin lowers HbA1c in type 2 diabetes."),
            },
        },
    ]

    results = {r.condition: r for r in evaluate_conditions(records)}
    assert results["similarity_only_reuse"].invalid_reuses == 1
    assert results["qualifier_checked_reuse"].invalid_reuses == 0
    assert results["qualifier_checked_reuse"].accuracy == 1.0
