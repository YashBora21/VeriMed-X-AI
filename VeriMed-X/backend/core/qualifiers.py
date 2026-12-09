"""
Medical qualifier extraction and context-aware cache reuse matching.

Qualifiers:
- population: e.g., pediatric, elderly, pregnant, renal_impairment, t2dm, general
- dose: e.g., extracted mg/g/IU dosage string or None
- comparator: e.g., placebo, sulfonylurea, insulin, none
- outcome: e.g., b12_deficiency, neuropathy, hypoglycemia, mortality, hba1c, general
- polarity: "positive" | "negative" (negation detection)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_DOSE_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:mg|g|mcg|ug|iu|ml)(?:/day|/d)?)\b", re.IGNORECASE)
_NEGATION_RE = re.compile(
    r"\b(no|not|never|neither|nor|without|does not|do not|did not|cannot|can't|contraindicated|avoid)\b",
    re.IGNORECASE,
)


def extract_qualifiers(claim_text: str) -> Dict[str, Optional[str]]:
    """Extract normalized medical qualifiers from a claim sentence."""
    text = claim_text.lower()

    # Polarity
    polarity = "negative" if _NEGATION_RE.search(text) else "positive"

    # Population
    population = "general"
    for pop, pat in [
        ("pediatric", r"\b(pediatric|children|child|adolescent)\b"),
        ("elderly", r"\b(elderly|older adults|geriatric)\b"),
        ("pregnant", r"\b(pregnant|pregnancy|gestational)\b"),
        ("renal_impairment", r"\b(renal|kidney|ckd|egfr)\b"),
        ("t2dm", r"\b(type[- ]?2 diabetes|t2dm|diabetic)\b"),
    ]:
        if re.search(pat, text):
            population = pop
            break

    # Dose
    dose_match = _DOSE_RE.search(text)
    dose = re.sub(r"\s+", "", dose_match.group(1).lower()) if dose_match else None

    # Comparator
    comparator = None
    for comp, pat in [
        ("placebo", r"\bplacebo\b"),
        ("sulfonylurea", r"\bsulfonylurea\b"),
        ("insulin", r"\binsulin\b"),
        ("sglt2", r"\bsglt2\b"),
    ]:
        if re.search(pat, text):
            comparator = comp
            break

    # Outcome
    outcome = "general"
    for out, pat in [
        ("b12_deficiency", r"\b(b12|vitamin b12|cobalamin)\b"),
        ("neuropathy", r"\bneuropath"),
        ("hypoglycemia", r"\bhypoglycemi"),
        ("lactic_acidosis", r"\blactic acidosis\b"),
        ("hba1c", r"\bhba1c\b"),
    ]:
        if re.search(pat, text):
            outcome = out
            break

    return {
        "population": population,
        "dose": dose,
        "comparator": comparator,
        "outcome": outcome,
        "polarity": polarity,
    }


def qualifiers_match(q1: Optional[Dict[str, Any]], q2: Optional[Dict[str, Any]]) -> bool:
    """
    Return True only when two qualifier dicts are compatible for verdict reuse.
    Polarity must match; any specified (non-None) dose/comparator/population/outcome must match.
    """
    if not q1 or not q2:
        return False
    if q1.get("polarity") != q2.get("polarity"):
        return False
    for key in ("population", "dose", "comparator", "outcome"):
        v1 = q1.get(key)
        v2 = q2.get(key)
        if v1 != v2:
            return False
    return True
