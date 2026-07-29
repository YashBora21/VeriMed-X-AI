"""
Tests for the evidence-strength classifier (Task 3).

The classifier is the module-level function `_compute_evidence_strength`
in backend/agents/verification_agent.py. It maps a list of supporting
EvidenceChunk dicts + a confidence score to a "Strong" | "Moderate" |
"Weak" label. The label is shown to users in the verdict badge.

Classification rules (from verification_agent.py):
  Strong:   >= 2 Tier-1 sources AND confidence >= 0.80
  Moderate: >= 1 Tier-1  OR  >= 2 Tier-2 sources
            (any confidence)  OR  confidence in [0.55, 0.80)
  Weak:     everything else

Tier cutoffs: Tier-1 = authority_score >= 0.88, Tier-2 = [0.75, 0.88).
"""
from __future__ import annotations

from typing import Any, Dict, List

import pytest

from backend.agents.verification_agent import _compute_evidence_strength


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _chunk(authority_score: float, pmid: str = "12345") -> Dict[str, Any]:
    """A minimal EvidenceChunk dict — only authority_score is meaningful
    for the strength classifier, but we fill the rest for realism."""
    return {
        "chunk_id":         f"CHUNK_{pmid}",
        "text":             "Some evidence text.",
        "source":           "pubmed",
        "source_name":      "PubMed",
        "source_type":      "paper",
        "publication_type": "rct",
        "authority_score":  authority_score,
        "pmid":             pmid,
        "url":              f"https://pubmed.ncbi.nlm.nih.gov/{pmid}",
        "title":            "Test paper",
        "year":             2020,
    }


# ─────────────────────────────────────────────────────────────────
# 1. Strong: 2+ Tier-1 sources AND high confidence
# ─────────────────────────────────────────────────────────────────

def test_strong_two_tier1_with_high_confidence():
    chunks = [_chunk(0.95, "1"), _chunk(0.92, "2")]
    assert _compute_evidence_strength(chunks, confidence=0.85) == "Strong"


def test_strong_three_tier1_with_high_confidence():
    chunks = [_chunk(0.90, "1"), _chunk(0.92, "2"), _chunk(0.95, "3")]
    assert _compute_evidence_strength(chunks, confidence=0.90) == "Strong"


# ─────────────────────────────────────────────────────────────────
# 2. Strong requires BOTH 2+ Tier-1 AND high confidence
# ─────────────────────────────────────────────────────────────────

def test_not_strong_when_tier1_count_below_two():
    """Only 1 Tier-1 source — cannot be Strong, falls back to Moderate."""
    chunks = [_chunk(0.95, "1")]
    # 1 Tier-1, confidence 0.85 → Moderate (one Tier-1)
    assert _compute_evidence_strength(chunks, confidence=0.85) == "Moderate"


def test_not_strong_when_confidence_below_threshold():
    """2+ Tier-1 sources but confidence < 0.80 → not Strong."""
    chunks = [_chunk(0.95, "1"), _chunk(0.92, "2")]
    # 2 Tier-1, confidence 0.70 → Moderate (confidence in [0.55, 0.80))
    assert _compute_evidence_strength(chunks, confidence=0.70) == "Moderate"


# ─────────────────────────────────────────────────────────────────
# 3. Moderate: 1 Tier-1 OR 2+ Tier-2 OR confidence in band
# ─────────────────────────────────────────────────────────────────

def test_moderate_one_tier1_any_confidence():
    """1 Tier-1 source is sufficient for Moderate, regardless of confidence."""
    chunks = [_chunk(0.90, "1")]
    assert _compute_evidence_strength(chunks, confidence=0.40) == "Moderate"


def test_moderate_two_tier2_any_confidence():
    """2 Tier-2 sources (no Tier-1) at any confidence is Moderate."""
    chunks = [_chunk(0.80, "1"), _chunk(0.80, "2")]
    assert _compute_evidence_strength(chunks, confidence=0.40) == "Moderate"


def test_moderate_by_confidence_in_band():
    """0 Tier-1, 1 Tier-2, but confidence >= 0.55 → still Moderate."""
    chunks = [_chunk(0.80, "1")]
    assert _compute_evidence_strength(chunks, confidence=0.55) == "Moderate"


# ─────────────────────────────────────────────────────────────────
# 4. Weak: empty / single low-authority / low confidence
# ─────────────────────────────────────────────────────────────────

def test_weak_no_supporting_chunks():
    """No supporting chunks at all → Weak."""
    assert _compute_evidence_strength([], confidence=0.99) == "Weak"


def test_weak_single_low_authority_chunk_with_low_confidence():
    """1 chunk, low authority, low confidence → Weak."""
    chunks = [_chunk(0.50, "1")]  # below Tier-2 cutoff (0.75)
    assert _compute_evidence_strength(chunks, confidence=0.40) == "Weak"


# ─────────────────────────────────────────────────────────────────
# 5. Boundary conditions
# ─────────────────────────────────────────────────────────────────

def test_tier1_cutoff_boundary_inclusive():
    """authority_score == TIER1_CUTOFF (0.88) IS Tier-1."""
    chunks = [_chunk(0.88, "1"), _chunk(0.88, "2")]
    # 2 Tier-1 (boundary inclusive) + confidence 0.85 → Strong
    assert _compute_evidence_strength(chunks, confidence=0.85) == "Strong"


def test_tier2_cutoff_boundary_inclusive():
    """authority_score == 0.75 is the lower bound of Tier-2."""
    chunks = [_chunk(0.75, "1"), _chunk(0.75, "2")]
    # 2 Tier-2 (boundary inclusive) → Moderate
    assert _compute_evidence_strength(chunks, confidence=0.30) == "Moderate"


def test_confidence_boundary_moderate_to_weak():
    """confidence just below 0.55 → may still be Moderate if Tier-1/2 are present,
    but if no Tier-1/2 sources, it drops to Weak."""
    chunks = [_chunk(0.50, "1")]  # only 1 sub-Tier-2 chunk
    # confidence 0.54 < 0.55, no Tier-1, only 1 Tier-2-ish chunk → Weak
    assert _compute_evidence_strength(chunks, confidence=0.54) == "Weak"


def test_confidence_above_moderate_threshold_promotes():
    """A single low-authority chunk with confidence in the moderate band
    is still classified as Moderate."""
    chunks = [_chunk(0.50, "1")]  # only 1 chunk, sub-Tier-2
    # confidence 0.65 ≥ 0.55 → Moderate via the confidence-band rule
    assert _compute_evidence_strength(chunks, confidence=0.65) == "Moderate"
