"""
VeriMed-X end-to-end evaluation harness
=======================================
Runs the REAL compiled LangGraph pipeline (Groq LLMs + FAISS/BM25 + DeBERTa NLI)
on evaluation/benchmark_v0.json and writes per-query results plus aggregate
metrics.

Usage (from VeriMed-X/):
    .venv/Scripts/python -m evaluation.run_e2e [--limit N] [--out evaluation/results]

The graph is driven with `ainvoke` (the verification node is async).

Also reports a "max-chunk" verdict per claim, derived from the per-chunk
support/contradiction lists (chunk thresholds 0.55). Before the B4 fix this
was a counterfactual; after it, it should match the shipped verdict except
where authority dominance or the NOT_SUPPORTED/INSUFFICIENT split differs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from backend.config.settings import VeriMedXConfig  # noqa: E402
from backend.core.graph import get_verimedx_app  # noqa: E402
from backend.core.state import make_initial_state  # noqa: E402

logger = logging.getLogger("run_e2e")


def max_chunk_verdict(v: dict) -> str:
    sup = bool(v.get("supporting_evidence"))
    con = bool(v.get("contradicting_evidence"))
    if v["verdict"] == "INSUFFICIENT_EVIDENCE" and not sup and not con:
        return "INSUFFICIENT_EVIDENCE"
    if sup and con:
        return "INCONCLUSIVE"
    if sup:
        return "SUPPORTED"
    if con:
        return "CONTRADICTED"
    return "NOT_SUPPORTED"


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


async def run_one(app, item: dict) -> dict:
    state = make_initial_state(item["query"], f"e2e_{item['id']}")
    t0 = time.perf_counter()
    result = await app.ainvoke(state, config={"recursion_limit": 50})
    latency = time.perf_counter() - t0

    verdicts = result.get("verdicts", [])
    chunks = result.get("evidence_chunks", [])
    claims = []
    for v in verdicts:
        claims.append({
            "claim_id": v["claim_id"],
            "claim_text": v["claim_text"],
            "verdict": v["verdict"],
            "verdict_max_chunk": max_chunk_verdict(v),
            "confidence": v["confidence"],
            "nli_score_weighted_mean": v["nli_score"],
            "evidence_strength": v["evidence_strength"],
            "is_priority": v.get("is_priority", False),
            "n_supporting": len(v.get("supporting_evidence", [])),
            "n_contradicting": len(v.get("contradicting_evidence", [])),
            "supporting_sources": [
                f"{c['source_name']}:{c.get('pmid') or c.get('title') or ''}"[:80]
                for c in v.get("supporting_evidence", [])[:3]
            ],
            "contradicting_sources": [
                f"{c['source_name']}:{c.get('pmid') or c.get('title') or ''}"[:80]
                for c in v.get("contradicting_evidence", [])[:3]
            ],
        })
    return {
        **item,
        "ok": True,
        "latency_s": round(latency, 2),
        "draft_answer": result.get("draft_answer", ""),
        "n_evidence_chunks": len(chunks),
        "evidence_sources": dict(Counter(c["source_name"] for c in chunks)),
        "retrieval_status": result.get("retrieval_status"),
        "reflection_count": result.get("reflection_count", 0),
        "overall_confidence": result.get("overall_confidence", 0.0),
        "has_conflict": result.get("has_conflict", False),
        "conflict_resolution": result.get("conflict_resolution"),
        "grounding_report": result.get("grounding_report", {}),
        "claims": claims,
    }


def aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("ok")]
    claims = [c for r in ok for c in r["claims"]]
    n = len(claims)
    shipped = Counter(c["verdict"] for c in claims)
    maxc = Counter(c["verdict_max_chunk"] for c in claims)
    prio = [c for c in claims if c["is_priority"]]
    prio_miss = [c for c in prio if c["verdict"] in ("NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE")]
    lat = [r["latency_s"] for r in ok]
    grounding = [r["grounding_report"].get("grounding_score") for r in ok
                 if isinstance(r.get("grounding_report"), dict)
                 and r["grounding_report"].get("grounding_score") is not None]

    def q_hit(r):
        vs = [c["verdict"] for c in r["claims"]]
        if r["expected"] == "supported":
            return "SUPPORTED" in vs
        if r["expected"] == "contradicted":
            return "CONTRADICTED" in vs or r.get("has_conflict")
        if r["expected"] == "insufficient":
            return all(v in ("INSUFFICIENT_EVIDENCE", "NOT_SUPPORTED") for v in vs) if vs else True
        return False

    def q_hit_max(r):
        vs = [c["verdict_max_chunk"] for c in r["claims"]]
        if r["expected"] == "supported":
            return "SUPPORTED" in vs
        if r["expected"] == "contradicted":
            return "CONTRADICTED" in vs or "INCONCLUSIVE" in vs
        if r["expected"] == "insufficient":
            return all(v in ("INSUFFICIENT_EVIDENCE", "NOT_SUPPORTED") for v in vs) if vs else True
        return False

    return {
        "queries_total": len(rows),
        "queries_ok": len(ok),
        "queries_failed": len(rows) - len(ok),
        "claims_total": n,
        "claims_per_query_mean": round(n / len(ok), 2) if ok else 0,
        "verdicts_as_shipped": dict(shipped),
        "faithfulness_as_shipped_pct": pct(shipped.get("SUPPORTED", 0), n),
        "verdicts_max_chunk_counterfactual": dict(maxc),
        "faithfulness_max_chunk_pct": pct(maxc.get("SUPPORTED", 0), n),
        "priority_claims": len(prio),
        "priority_unsupported_as_shipped": len(prio_miss),
        "queries_with_conflict": sum(1 for r in ok if r.get("has_conflict")),
        "queries_reflected": sum(1 for r in ok if r.get("reflection_count", 0) > 0),
        "reflection_passes_mean": round(statistics.mean([r["reflection_count"] for r in ok]), 2) if ok else 0,
        "expectation_hit_as_shipped": f"{sum(q_hit(r) for r in ok)}/{len(ok)}",
        "expectation_hit_max_chunk": f"{sum(q_hit_max(r) for r in ok)}/{len(ok)}",
        "grounding_score_mean": round(statistics.mean(grounding), 3) if grounding else None,
        "latency_p50_s": round(percentile(lat, 0.5), 2),
        "latency_p95_s": round(percentile(lat, 0.95), 2),
        "latency_max_s": round(max(lat), 2) if lat else 0,
        "evidence_source_mix": dict(sum((Counter(r["evidence_sources"]) for r in ok), Counter())),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="evaluation/benchmark_v0.json")
    ap.add_argument("--out", default="evaluation/results")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between queries (Groq rate limits)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "sentence_transformers", "faiss"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    items = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]

    cfg = VeriMedXConfig(
        groq_api_key=os.environ["GROQ_API_KEY"],
        index_dir=os.getenv("INDEX_DIR", "data/indices"),
        device=os.getenv("DEVICE", "cpu"),
        research_model=os.environ["RESEARCH_MODEL"],
        synthesizer_model=os.environ["SYNTH_MODEL"],
        claim_extractor_model=os.environ["CLAIM_MODEL"],
    )
    t0 = time.perf_counter()
    app = get_verimedx_app(cfg)
    startup_s = round(time.perf_counter() - t0, 1)
    logger.info("Pipeline built in %.1fs", startup_s)

    rows = []
    for i, item in enumerate(items):
        for attempt in (1, 2):
            try:
                row = await run_one(app, item)
                break
            except Exception as exc:  # record and continue
                logger.exception("Query %s failed (attempt %d)", item["id"], attempt)
                row = {**item, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
                if attempt == 1:
                    await asyncio.sleep(30)
        rows.append(row)
        logger.info("[%s] ok=%s latency=%s claims=%s", item["id"], row.get("ok"),
                    row.get("latency_s"), [c["verdict"] for c in row.get("claims", [])])
        if i < len(items) - 1:
            await asyncio.sleep(args.pause)

    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "models": {"research": cfg.research_model, "synth": cfg.synthesizer_model,
                   "claim": cfg.claim_extractor_model,
                   "nli": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"},
        "index_dir": cfg.index_dir,
        "claim_ledger": "disabled (no DB)",
        "startup_s": startup_s,
        "metrics": aggregate(rows),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    (out / f"e2e_{stamp}.json").write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out / f'e2e_{stamp}.json'}")


if __name__ == "__main__":
    asyncio.run(main())
