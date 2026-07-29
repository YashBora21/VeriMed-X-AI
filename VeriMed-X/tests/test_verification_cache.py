"""
Tests for the verification-cache feature (Task 1).

The Verification Agent should consult ClaimLedger.find_similar_claim()
for each claim and reuse the cached verdict when similarity is above
the threshold. Safety rules:

  - Priority claims (is_priority=True) ALWAYS re-verify, never cached.
  - Cached verdicts of INSUFFICIENT_EVIDENCE are never reused forward.
  - If the ledger is not wired (None or no pool), the agent runs the
    normal NLI path silently — it must never crash the pipeline.

The cache logic is exposed as a module-level function (`check_claim_cache`)
so it can be unit-tested without instantiating the 400MB DeBERTa NLI model.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from tests.conftest import _FakeConn, _FakePool, install_fake_conn


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _claim(claim_id: str, text: str, is_priority: bool = False,
           is_insufficient: bool = False) -> Dict[str, Any]:
    return {
        "claim_id":       claim_id,
        "claim_text":     text,
        "position":       int(claim_id.lstrip("C")) if claim_id.startswith("C") else 1,
        "is_priority":    is_priority,
        "cited_chunks":   [],
        "is_grounded":    True,
        "is_insufficient": is_insufficient,
    }


def _cache_hit_conn(verdict: str = "SUPPORTED", confidence: float = 0.95,
                    similarity: float = 0.96) -> _FakeConn:
    """FakeConn that returns a single cache-hit row from find_similar_claim()."""
    conn = _FakeConn()
    async def fetchval(sql, *args):
        conn.calls.append(("fetchval", sql, args))
        return 1500  # row_count > IVFFLAT_MIN_ROWS
    async def fetch(sql, *args):
        conn.calls.append(("fetch", sql, args))
        if "claim_embedding" in sql:
            return [{
                "claim_id":               "C_OLD",
                "claim_text":             "old claim text",
                "verdict":                verdict,
                "confidence":             confidence,
                "evidence_strength":      "Strong",
                "reasoning":              "cached reasoning",
                "supporting_evidence":    json.dumps([{"pmid": "12345"}]),
                "contradicting_evidence": json.dumps([]),
                "top_source_name":        "PubMed",
                "top_source_pmid":        "12345",
                "similarity":             similarity,
            }]
        return []
    conn.fetchval = fetchval
    conn.fetch = fetch
    return conn


def _cache_miss_conn() -> _FakeConn:
    """FakeConn that returns zero rows from find_similar_claim()."""
    conn = _FakeConn()
    async def fetchval(sql, *args):
        conn.calls.append(("fetchval", sql, args))
        return 1500
    async def fetch(sql, *args):
        conn.calls.append(("fetch", sql, args))
        return []
    conn.fetchval = fetchval
    conn.fetch = fetch
    return conn


def _make_ledger_with_pool(conn: _FakeConn):
    """Build a ClaimLedger with a fake pool ready to hand out `conn`."""
    from backend.db.claim_ledger import ClaimLedger
    ledger = ClaimLedger()
    pool = _FakePool()
    ledger._pool = pool
    install_fake_conn(pool, conn)
    return ledger


# ─────────────────────────────────────────────────────────────────
# 1.  CACHE HIT: non-priority claim reuses the cached verdict
# ─────────────────────────────────────────────────────────────────

def test_non_priority_claim_with_cache_hit_reuses_verdict():
    from backend.agents.verification_agent import check_claim_cache

    claim = _claim("C001", "Metformin reduces Vitamin B12 levels")
    ledger = _make_ledger_with_pool(_cache_hit_conn(verdict="SUPPORTED", confidence=0.95))

    hit = check_claim_cache(ledger, claim, threshold=0.92)

    assert hit is not None
    assert hit["verdict"] == "SUPPORTED"
    assert hit["confidence"] == 0.95
    assert hit["from_cache"] is True


# ─────────────────────────────────────────────────────────────────
# 2.  PRIORITY CLAIM: always re-verifies, even if cache hit exists
# ─────────────────────────────────────────────────────────────────

def test_priority_claim_always_re_verifies_even_with_cache_hit():
    from backend.agents.verification_agent import check_claim_cache

    claim = _claim("C001", "Metformin 500mg dosage", is_priority=True)
    # Even though a hit would be returned, the function must short-circuit.
    ledger = _make_ledger_with_pool(_cache_hit_conn(verdict="SUPPORTED"))

    hit = check_claim_cache(ledger, claim, threshold=0.92)

    assert hit is None  # priority claims are never served from cache


# ─────────────────────────────────────────────────────────────────
# 3.  CACHE HIT but verdict = INSUFFICIENT_EVIDENCE → not reused
# ─────────────────────────────────────────────────────────────────

def test_cache_hit_with_insufficient_verdict_is_not_reused():
    from backend.agents.verification_agent import check_claim_cache

    claim = _claim("C001", "Some claim")
    ledger = _make_ledger_with_pool(_cache_hit_conn(verdict="INSUFFICIENT_EVIDENCE"))

    hit = check_claim_cache(ledger, claim, threshold=0.92)

    assert hit is None  # INSUFFICIENT_EVIDENCE never propagates forward


# ─────────────────────────────────────────────────────────────────
# 4.  No ledger wired → returns None (NLI path runs normally)
# ─────────────────────────────────────────────────────────────────

def test_check_with_no_ledger_returns_none():
    from backend.agents.verification_agent import check_claim_cache
    claim = _claim("C001", "Some claim")
    hit = check_claim_cache(None, claim, threshold=0.92)
    assert hit is None


# ─────────────────────────────────────────────────────────────────
# 5.  Ledger present but _pool is None → returns None
# ─────────────────────────────────────────────────────────────────

def test_check_with_ledger_but_no_pool_returns_none():
    from backend.agents.verification_agent import check_claim_cache
    from backend.db.claim_ledger import ClaimLedger
    claim = _claim("C001", "Some claim")
    ledger = ClaimLedger()  # _pool is None by default
    hit = check_claim_cache(ledger, claim, threshold=0.92)
    assert hit is None


# ─────────────────────────────────────────────────────────────────
# 6.  CACHE MISS (no similar verdict) → returns None
# ─────────────────────────────────────────────────────────────────

def test_cache_miss_returns_none():
    from backend.agents.verification_agent import check_claim_cache
    claim = _claim("C001", "Some claim")
    ledger = _make_ledger_with_pool(_cache_miss_conn())
    hit = check_claim_cache(ledger, claim, threshold=0.92)
    assert hit is None


# ─────────────────────────────────────────────────────────────────
# 7.  Similarity below threshold → returns None
# ─────────────────────────────────────────────────────────────────

def test_cache_hit_below_threshold_returns_none():
    """If the best match's similarity is < threshold, treat as a miss."""
    from backend.agents.verification_agent import check_claim_cache
    claim = _claim("C001", "Some claim")
    # similarity 0.85 < threshold 0.92 → must be rejected
    ledger = _make_ledger_with_pool(_cache_hit_conn(similarity=0.85))
    hit = check_claim_cache(ledger, claim, threshold=0.92)
    assert hit is None


# ─────────────────────────────────────────────────────────────────
# 8.  State schema: make_initial_state includes the cache fields
# ─────────────────────────────────────────────────────────────────

def test_initial_state_has_cache_fields():
    from backend.core.state import make_initial_state
    s = make_initial_state("test", "s1")
    assert "cache_hits"   in s
    assert "cache_misses" in s
    assert "from_cache"   in s
    assert s["cache_hits"]   == []
    assert s["cache_misses"] == []
    assert s["from_cache"]   is False


# ─────────────────────────────────────────────────────────────────
# 9.  run() integration: the agent returns cache_hits/cache_misses
# ─────────────────────────────────────────────────────────────────

def test_agent_run_returns_cache_fields_in_state_update():
    """
    The agent's run() is async (because it now awaits the cache lookup).
    Call it via asyncio.run() to keep the test itself sync.
    """
    import asyncio
    from backend.agents import verification_agent as va
    from backend.core.state import make_initial_state

    # Stub NLIVerifier so we don't load the real DeBERTa
    class _StubNLI:
        def score_pairs(self, pairs, batch_size=8):
            # Return uniform low-confidence scores so the verdict is INSUFFICIENT
            # (which the agent will then treat as a normal NLI result).
            return [{"entailment": 0.20, "neutral": 0.70, "contradiction": 0.10}
                    for _ in pairs]

    state = make_initial_state("test", "s1")
    state["claims"] = [
        _claim("C001", "Metformin reduces Vitamin B12 levels"),
        _claim("C002", "Metformin 500mg dosage", is_priority=True),
    ]
    state["evidence_chunks"] = [{
        "chunk_id":        "CHUNK_001",
        "text":            "Some retrieved evidence.",
        "source":          "pubmed",
        "source_name":     "PubMed",
        "source_type":     "paper",
        "publication_type":"rct",
        "authority_score": 0.90,
        "pmid":            "12345678",
        "url":             "https://pubmed.ncbi.nlm.nih.gov/12345678",
        "title":           "Test",
        "year":            2020,
    }]

    # Two scenarios: ledger returns a hit for C001 (so C001 is cache-hit),
    # but the priority claim C002 should be skipped.
    ledger = _make_ledger_with_pool(_cache_hit_conn(verdict="SUPPORTED"))

    agent = va.VerificationAgent(nli_verifier=_StubNLI(), ledger=ledger)
    result = asyncio.run(agent.run(state))

    assert "cache_hits"   in result
    assert "cache_misses" in result
    assert "C001" in result["cache_hits"]
    assert "C002" in result["cache_misses"]  # priority claim is a miss
    assert len(result["verdicts"]) == 2
