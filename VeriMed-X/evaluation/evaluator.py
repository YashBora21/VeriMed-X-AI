"""
VeriMed-X Phase D Evaluator
===========================
Compares four conditions on a claim-verification benchmark:
1. plain_rag               — unverified baseline (assumes retrieved = SUPPORTED)
2. rag_with_verification   — fresh NLI verification on every claim
3. similarity_only_reuse   — reuses cached verdict on cosine similarity >= threshold
4. qualifier_checked_reuse — reuses cached verdict only when similarity AND medical qualifiers match

Reports accuracy and invalid-reuse rate for each condition.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.core.qualifiers import extract_qualifiers, qualifiers_match


@dataclass
class ConditionResult:
    condition: str
    total_claims: int
    correct: int
    accuracy: float
    cache_hits: int
    invalid_reuses: int
    invalid_reuse_rate: float


def evaluate_conditions(
    records: List[Dict[str, Any]],
    verify_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    sim_threshold: float = 0.92,
) -> List[ConditionResult]:
    """
    Run the 4-condition comparison on `records`.

    Each record expects:
      - claim_text: str
      - gold_verdict: str (SUPPORTED | CONTRADICTED | INSUFFICIENT_EVIDENCE)
      - nli_verdict: str (optional precomputed NLI verdict; used if verify_fn is None)
      - cached_hit: optional dict {verdict, similarity, qualifiers, is_stale}
    """
    if verify_fn is None:
        verify_fn = lambda r: r.get("nli_verdict", "INSUFFICIENT_EVIDENCE")

    conditions = [
        "plain_rag",
        "rag_with_verification",
        "similarity_only_reuse",
        "qualifier_checked_reuse",
    ]
    results: List[ConditionResult] = []
    n = len(records)

    for cond in conditions:
        correct = 0
        cache_hits = 0
        invalid_reuses = 0

        for rec in records:
            gold = rec["gold_verdict"]
            hit = rec.get("cached_hit")
            reused = False

            if cond == "plain_rag":
                pred = "SUPPORTED"
            elif cond == "rag_with_verification":
                pred = verify_fn(rec)
            elif cond == "similarity_only_reuse":
                if hit and hit.get("similarity", 0.0) >= sim_threshold and not hit.get("is_stale", False):
                    pred = hit["verdict"]
                    reused = True
                else:
                    pred = verify_fn(rec)
            elif cond == "qualifier_checked_reuse":
                if (
                    hit
                    and hit.get("similarity", 0.0) >= sim_threshold
                    and not hit.get("is_stale", False)
                    and qualifiers_match(
                        extract_qualifiers(rec["claim_text"]),
                        hit.get("qualifiers"),
                    )
                ):
                    pred = hit["verdict"]
                    reused = True
                else:
                    pred = verify_fn(rec)
            else:
                raise ValueError(f"Unknown condition: {cond}")

            if reused:
                cache_hits += 1
                if pred != gold:
                    invalid_reuses += 1
            if pred == gold:
                correct += 1

        results.append(
            ConditionResult(
                condition=cond,
                total_claims=n,
                correct=correct,
                accuracy=round(correct / n, 4) if n else 0.0,
                cache_hits=cache_hits,
                invalid_reuses=invalid_reuses,
                invalid_reuse_rate=round(invalid_reuses / cache_hits, 4) if cache_hits else 0.0,
            )
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeriMed-X 4-condition evaluation.")
    parser.add_argument("--input", type=str, required=True, help="Path to JSONL/JSON benchmark file.")
    parser.add_argument("--threshold", type=float, default=0.92, help="Similarity reuse threshold.")
    args = parser.parse_args()

    path = Path(args.input)
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]

    results = evaluate_conditions(records, sim_threshold=args.threshold)
    print(json.dumps([asdict(r) for r in results], indent=2))


if __name__ == "__main__":
    main()
