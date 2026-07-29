"""
Tests for the Evidence Conflict Resolver (Task 3).

The resolver is a method on VerificationAgent:
    agent._resolve_conflicts(verdicts) -> ConflictResolution

It examines the full set of ClaimVerdict dicts from one pipeline run
and decides whether the response contains a real conflict (SUPPORTED
and CONTRADICTED verdicts coexisting) and how strong the evidence
is on each side.

Decision rules (from verification_agent.py):

  1. No CONTRADICTED verdicts:
        - has_conflict = False
        - If any SUPPORTED:
            strength = "Strong"  if total_support_authority > 1.5
                     = "Moderate" otherwise
        - Else (only NOT_SUPPORTED / INSUFFICIENT_EVIDENCE):
            strength = "Weak"
            final_verdict = "INSUFFICIENT EVIDENCE — no claims could be verified"

  2. CONTRADICTED present AND support_authority > contradict_authority * 2.0:
        strength = "Moderate", "EVIDENCE SUPPORTS WITH NOTABLE DISSENT"

  3. CONTRADICTED present AND contradict_authority > support_authority * 2.0:
        strength = "Moderate", "EVIDENCE LARGELY CONTRADICTS"

  4. CONTRADICTED present, roughly balanced:
        strength = "Weak", "EVIDENCE INCONCLUSIVE — EXPERT REVIEW RECOMMENDED"

Authority is the SUM of authority_score across the supporting /
contradicting evidence chunks attached to each verdict.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from backend.agents.verification_agent import VerificationAgent


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

class _StubNLI:
    """Stub NLIVerifier — the resolver doesn't call NLI, so any object
    that has the attribute is fine."""
    def score_pairs(self, pairs, batch_size=8):
        return []


def _make_agent() -> VerificationAgent:
    return VerificationAgent(nli_verifier=_StubNLI())


def _verdict(
    claim_id: str,
    verdict: str,
    supporting: List[Dict[str, Any]] = None,
    contradicting: List[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "claim_id":                claim_id,
        "claim_text":              f"claim {claim_id}",
        "verdict":                 verdict,
        "confidence":              0.8,
        "nli_score":               0.7,
        "authority_weighted_score": 0.7,
        "evidence_strength":       "Moderate",
        "supporting_evidence":     supporting or [],
        "contradicting_evidence":  contradicting or [],
        "reasoning":               "test",
    }


def _ev(authority: float, pmid: str = "1") -> Dict[str, Any]:
    return {
        "chunk_id":         f"CHUNK_{pmid}",
        "text":             "evidence text",
        "source":           "pubmed",
        "source_name":      "PubMed",
        "source_type":      "paper",
        "publication_type": "rct",
        "authority_score":  authority,
        "pmid":             pmid,
        "url":              f"https://pubmed.ncbi.nlm.nih.gov/{pmid}",
        "title":            "Test",
        "year":             2020,
    }


# ─────────────────────────────────────────────────────────────────
# 1. No conflict — only SUPPORTED verdicts
# ─────────────────────────────────────────────────────────────────

def test_no_conflict_when_only_supported():
    agent = _make_agent()
    verdicts = [
        _verdict("C001", "SUPPORTED",   supporting=[_ev(0.90), _ev(0.90)]),
        _verdict("C002", "SUPPORTED",   supporting=[_ev(0.90)]),
    ]
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["has_conflict"] is False
    assert resolution["supporting_count"] == 2
    assert resolution["contradicting_count"] == 0
    assert "CONSISTENT" in resolution["final_verdict"].upper()


def test_no_conflict_strong_when_high_authority():
    agent = _make_agent()
    verdicts = [
        _verdict("C001", "SUPPORTED", supporting=[_ev(0.95), _ev(0.95)]),
    ]
    # total support authority = 1.9 > 1.5 → Strong
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["has_conflict"] is False
    assert resolution["evidence_strength"] == "Strong"


def test_no_conflict_moderate_when_low_authority():
    agent = _make_agent()
    verdicts = [
        _verdict("C001", "SUPPORTED", supporting=[_ev(0.70)]),  # total 0.70 < 1.5
    ]
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["has_conflict"] is False
    assert resolution["evidence_strength"] == "Moderate"


# ─────────────────────────────────────────────────────────────────
# 2. No conflict — only INSUFFICIENT / NOT_SUPPORTED verdicts
# ─────────────────────────────────────────────────────────────────

def test_insufficient_only_means_no_verifiable_claims():
    agent = _make_agent()
    verdicts = [
        _verdict("C001", "INSUFFICIENT_EVIDENCE"),
        _verdict("C002", "NOT_SUPPORTED"),
    ]
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["has_conflict"] is False
    assert resolution["supporting_count"] == 0
    assert resolution["evidence_strength"] == "Weak"
    assert "INSUFFICIENT EVIDENCE" in resolution["final_verdict"].upper()


# ─────────────────────────────────────────────────────────────────
# 3. Conflict — supporting outweighs contradicting (>2x ratio)
# ─────────────────────────────────────────────────────────────────

def test_conflict_support_overwhelms_contradict_by_2x():
    agent = _make_agent()
    verdicts = [
        # total support authority = 0.95 + 0.95 = 1.90
        _verdict("C001", "SUPPORTED",   supporting=[_ev(0.95), _ev(0.95)]),
        # total contradict authority = 0.50
        _verdict("C002", "CONTRADICTED", contradicting=[_ev(0.50)]),
    ]
    # 1.90 / 0.50 = 3.8 > 2.0 → "EVIDENCE SUPPORTS WITH NOTABLE DISSENT"
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["has_conflict"] is True
    assert resolution["supporting_count"]   == 1
    assert resolution["contradicting_count"] == 1
    assert "NOTABLE DISSENT" in resolution["final_verdict"].upper() or "SUPPORTS" in resolution["final_verdict"].upper()
    assert resolution["evidence_strength"] == "Moderate"


# ─────────────────────────────────────────────────────────────────
# 4. Conflict — contradicting outweighs supporting (>2x ratio)
# ─────────────────────────────────────────────────────────────────

def test_conflict_contradict_overwhelms_support_by_2x():
    agent = _make_agent()
    verdicts = [
        # total support authority = 0.50
        _verdict("C001", "SUPPORTED",   supporting=[_ev(0.50)]),
        # total contradict authority = 0.95 + 0.95 = 1.90
        _verdict("C002", "CONTRADICTED", contradicting=[_ev(0.95), _ev(0.95)]),
    ]
    # contradict / support = 1.90 / 0.50 = 3.8 > 2.0 → "EVIDENCE LARGELY CONTRADICTS"
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["has_conflict"] is True
    assert "CONTRADICTS" in resolution["final_verdict"].upper()
    assert resolution["evidence_strength"] == "Moderate"


# ─────────────────────────────────────────────────────────────────
# 5. Conflict — balanced (within 2x of each other)
# ─────────────────────────────────────────────────────────────────

def test_conflict_balanced_is_inconclusive():
    agent = _make_agent()
    verdicts = [
        # total support authority = 1.0
        _verdict("C001", "SUPPORTED",   supporting=[_ev(0.50), _ev(0.50)]),
        # total contradict authority = 0.90
        _verdict("C002", "CONTRADICTED", contradicting=[_ev(0.90)]),
    ]
    # 1.0 vs 0.90 — within 2x of each other → INCONCLUSIVE
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["has_conflict"] is True
    assert "INCONCLUSIVE" in resolution["final_verdict"].upper()
    assert resolution["evidence_strength"] == "Weak"


def test_conflict_exactly_2x_boundary_still_leans_support():
    """The rule is strictly >, so 2.0x exactly should be balanced (not lean)."""
    agent = _make_agent()
    verdicts = [
        # support = 1.0
        _verdict("C001", "SUPPORTED",   supporting=[_ev(0.50), _ev(0.50)]),
        # contradict = 0.50  (support = 2x contradict exactly)
        _verdict("C002", "CONTRADICTED", contradicting=[_ev(0.50)]),
    ]
    # support_authority (1.0) > contradict_authority (0.50) * 2.0 (1.0) → False
    # contradict_authority (0.50) > support_authority (1.0) * 2.0 (2.0) → False
    # → INCONCLUSIVE
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["has_conflict"] is True
    assert "INCONCLUSIVE" in resolution["final_verdict"].upper()


# ─────────────────────────────────────────────────────────────────
# 6. Multiple CONTRADICTED verdicts count properly
# ─────────────────────────────────────────────────────────────────

def test_conflict_counts_multiple_contradicted():
    agent = _make_agent()
    verdicts = [
        _verdict("C001", "SUPPORTED",   supporting=[_ev(0.90)]),
        _verdict("C002", "CONTRADICTED", contradicting=[_ev(0.90)]),
        _verdict("C003", "CONTRADICTED", contradicting=[_ev(0.90)]),
    ]
    resolution = agent._resolve_conflicts(verdicts)
    assert resolution["supporting_count"]   == 1
    assert resolution["contradicting_count"] == 2
    assert resolution["has_conflict"] is True
