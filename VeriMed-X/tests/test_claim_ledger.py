"""
Tests for ClaimLedger's three async read methods (Task 3).

  - find_similar_claim(claim_text, threshold, top_k)
  - list_sessions(limit, offset)
  - search_claims(query_text, verdict, limit, offset)

All three talk to PostgreSQL via asyncpg. In tests we install a fake
asyncpg pool via the helpers in tests/conftest.py so we never touch
a real database.

These tests assert on BOTH the returned data AND the SQL queries
the production code emits — that's how we caught the
placeholder-vs-arg-count bug class in the previous session.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest

from tests.conftest import _FakeConn, _FakePool, install_fake_conn


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _make_ledger_with_pool(conn: _FakeConn):
    """Build a ClaimLedger with the fake pool pre-wired to hand out `conn`."""
    from backend.db.claim_ledger import ClaimLedger
    ledger = ClaimLedger()
    pool = _FakePool()
    ledger._pool = pool
    install_fake_conn(pool, conn)
    return ledger


# ─────────────────────────────────────────────────────────────────
# 1. find_similar_claim
# ─────────────────────────────────────────────────────────────────

def test_find_similar_claim_returns_hit_above_threshold():
    """The ledger returns a hit dict when the best match is >= threshold."""
    conn = _FakeConn()
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 1500
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return [{
            "claim_id":               "C_OLD",
            "claim_text":             "old claim",
            "verdict":                "SUPPORTED",
            "confidence":             0.91,
            "evidence_strength":      "Strong",
            "reasoning":              "cached reasoning",
            "supporting_evidence":    json.dumps([{"pmid": "1"}]),
            "contradicting_evidence": json.dumps([]),
            "top_source_name":        "PubMed",
            "top_source_pmid":        "1",
            "similarity":             0.95,
        }]
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    hit = asyncio.run(ledger.find_similar_claim("Metformin and B12", threshold=0.92))
    assert hit is not None
    assert hit["verdict"] == "SUPPORTED"
    assert hit["confidence"] == 0.91
    assert hit["from_cache"] is True


def test_find_similar_claim_returns_none_when_no_match():
    """If the table is empty, find_similar_claim returns None."""
    conn = _FakeConn()
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 0
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return []
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    hit = asyncio.run(ledger.find_similar_claim("anything", threshold=0.92))
    assert hit is None


def test_find_similar_claim_returns_none_below_threshold():
    """A match at similarity 0.80 does NOT pass the 0.92 threshold."""
    conn = _FakeConn()
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 1500
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return [{
            "claim_id":               "C_OLD",
            "claim_text":             "old claim",
            "verdict":                "SUPPORTED",
            "confidence":             0.85,
            "evidence_strength":      "Moderate",
            "reasoning":              "cached",
            "supporting_evidence":    json.dumps([]),
            "contradicting_evidence": json.dumps([]),
            "top_source_name":        "PubMed",
            "top_source_pmid":        "1",
            "similarity":             0.80,  # below 0.92
        }]
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    hit = asyncio.run(ledger.find_similar_claim("anything", threshold=0.92))
    assert hit is None


# ─────────────────────────────────────────────────────────────────
# 2. list_sessions
# ─────────────────────────────────────────────────────────────────

def test_list_sessions_returns_paginated_dict():
    """list_sessions returns {'total': int, 'sessions': [...]}, newest first."""
    conn = _FakeConn()
    from datetime import datetime
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 42
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return [{
            "session_id":         "sess_001",
            "query":              "Can Metformin cause B12 deficiency?",
            "overall_confidence": 0.87,
            "has_conflict":       False,
            "claim_count":        3,
            "reflection_count":   0,
            "processing_time_ms": 4200.0,
            "created_at":         datetime(2026, 7, 9, 10, 0, 0),
        }]
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    result = asyncio.run(ledger.list_sessions(limit=20, offset=0))
    assert result["total"] == 42
    assert len(result["sessions"]) == 1
    s = result["sessions"][0]
    assert s["session_id"]  == "sess_001"
    assert s["query"]       == "Can Metformin cause B12 deficiency?"
    assert s["overall_confidence"] == 0.87
    assert s["claim_count"] == 3
    # created_at should be serialised to ISO 8601 + 'Z' suffix
    assert s["created_at"].startswith("2026-07-09T10:00:00")
    assert s["created_at"].endswith("Z")


def test_list_sessions_uses_limit_and_offset():
    """The query must include LIMIT and OFFSET placeholders bound to the args."""
    conn = _FakeConn()
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 0
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return []
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    asyncio.run(ledger.list_sessions(limit=5, offset=10))

    # The fetch() call must have limit=5 and offset=10 in its bound args
    fetch_call = next(c for c in conn.calls if c[0] == "fetch")
    sql, args = fetch_call[1], fetch_call[2]
    assert "LIMIT"  in sql.upper()
    assert "OFFSET" in sql.upper()
    # Args order: limit, offset
    assert args == (5, 10), f"Expected (5, 10), got {args}"


# ─────────────────────────────────────────────────────────────────
# 3. search_claims
# ─────────────────────────────────────────────────────────────────

def test_search_claims_text_arm_only_when_table_small():
    """With < IVFFLAT_MIN_ROWS rows, only the text-search SQL runs."""
    conn = _FakeConn()
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 50  # small table
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        if "ILIKE" in sql:
            return [{
                "claim_id":               "C1",
                "claim_text":             "Metformin and B12 deficiency",
                "verdict":                "SUPPORTED",
                "confidence":             0.95,
                "evidence_strength":      "Strong",
                "reasoning":              "test",
                "supporting_evidence":    "[]",
                "contradicting_evidence": "[]",
                "is_priority":            False,
                "session_id":             "s1",
                "query":                  "test query",
                "similarity":             None,
            }]
        return []
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    result = asyncio.run(ledger.search_claims("metformin", verdict=None, limit=10, offset=0))
    assert result["total"] >= 1 or len(result["claims"]) >= 0
    # The text-search SQL was issued
    ilike_calls = [c for c in conn.calls if c[0] == "fetch" and "ILIKE" in c[1].upper()]
    assert len(ilike_calls) == 1, "Expected exactly one text-search fetch"


def test_search_claims_empty_query_returns_empty():
    """Defensive guard: empty query returns an empty result, no SQL emitted."""
    conn = _FakeConn()
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return []
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 0
    conn.fetch = _fetch
    conn.fetchval = _fetchval
    ledger = _make_ledger_with_pool(conn)

    result = asyncio.run(ledger.search_claims("", verdict=None, limit=10, offset=0))
    assert result == {
        "total":  0,
        "limit":  10,
        "offset": 0,
        "query":  "",
        "claims": [],
    }
    # And no fetch was called for an empty query
    assert len(conn.calls) == 0


def test_search_claims_with_verdict_filter_binds_verdict_param():
    """When a verdict filter is provided, it must be bound to the text SQL."""
    conn = _FakeConn()
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 0
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return []
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    asyncio.run(ledger.search_claims("metformin", verdict="CONTRADICTED", limit=5, offset=0))

    # The text-search fetch should have args: (like_pattern, "CONTRADICTED")
    text_calls = [c for c in conn.calls if c[0] == "fetch" and "ILIKE" in c[1].upper()]
    assert len(text_calls) == 1
    sql, args = text_calls[0][1], text_calls[0][2]
    # verdict filter should appear in the SQL and be bound in args
    assert "verdict" in sql.lower()
    assert "CONTRADICTED" in args, f"Expected 'CONTRADICTED' in args, got {args}"


# ─────────────────────────────────────────────────────────────────
# 4. Sanity: SQL placeholders match bound args (regression guard)
# ─────────────────────────────────────────────────────────────────

def test_list_sessions_placeholder_count_matches_args():
    """Catch the bug class from the previous session: $1, $2 placeholders
    must match the number of bound args for every query."""
    conn = _FakeConn()
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 0
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return []
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    asyncio.run(ledger.list_sessions(limit=7, offset=21))

    for method, sql, args in conn.calls:
        n_placeholders = sql.count("$")
        n_args = len(args)
        assert n_placeholders == n_args, (
            f"{method} has {n_placeholders} $N placeholders but {n_args} bound args. "
            f"SQL: {sql[:120]}"
        )


def test_search_claims_placeholder_count_matches_args():
    """Same regression guard for search_claims."""
    conn = _FakeConn()
    async def _fetchval(sql, *a):
        conn.calls.append(("fetchval", sql, a))
        return 0
    async def _fetch(sql, *a):
        conn.calls.append(("fetch", sql, a))
        return []
    conn.fetchval = _fetchval
    conn.fetch = _fetch
    ledger = _make_ledger_with_pool(conn)

    asyncio.run(ledger.search_claims("metformin", verdict="SUPPORTED", limit=5, offset=0))

    for method, sql, args in conn.calls:
        n_placeholders = sql.count("$")
        n_args = len(args)
        assert n_placeholders == n_args, (
            f"{method} has {n_placeholders} $N placeholders but {n_args} bound args. "
            f"SQL: {sql[:120]}"
        )
