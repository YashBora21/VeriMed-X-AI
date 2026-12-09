"""
VeriMed-X verifier benchmark (FR10)
===================================
Scores retrieval + claim verification against the hand-labelled gold set
evaluation/claims_gold_v1.json. No LLM is involved (each gold claim is its
own retrieval query), so runs are deterministic and cost no Groq quota.

Usage (from VeriMed-X/):
    .venv/Scripts/python -m evaluation.eval_verifier
    .venv/Scripts/python -m evaluation.eval_verifier --configs full,pruned,pruned_int8

Configs:
    full         every claim scored against all top-12 retrieved chunks
    pruned       cited/most-similar chunks only (NLI_MAX_CHUNKS_PER_CLAIM=5, default)
    pruned_int8  pruned + dynamic int8 quantised DeBERTa

Metrics (gold classes SUPPORTED / CONTRADICTED / INSUFFICIENT):
    accuracy, macro-F1, per-class precision/recall/F1, confusion matrix
    contradiction_detection_rate   recall on CONTRADICTED
    false_contradiction_rate       SUPPORTED claims predicted CONTRADICTED
    dangerous_accept_rate          CONTRADICTED/INSUFFICIENT claims predicted SUPPORTED
    safety_critical_miss_rate      same, restricted to safety-critical claims
    retrieval_hit@12               gold source among retrieved chunks (S + C claims)
    NLI latency per claim (mean / p95)

Prediction mapping: NOT_SUPPORTED and INSUFFICIENT_EVIDENCE -> INSUFFICIENT;
EVIDENCE_INCONCLUSIVE is kept as its own label (an abstention; counted wrong).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from backend.agents.research_agent import ResearchAgent, build_hybrid_retriever
from backend.agents.verification_agent import NLIVerifier, VerificationAgent

CLASSES = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
MAP = {
    "SUPPORTED": "SUPPORTED",
    "CONTRADICTED": "CONTRADICTED",
    "NOT_SUPPORTED": "INSUFFICIENT",
    "INSUFFICIENT_EVIDENCE": "INSUFFICIENT",
    "EVIDENCE_INCONCLUSIVE": "INCONCLUSIVE",
}
CONFIGS = {
    "full":        {"max_chunks": 0, "quantize": False},
    "pruned":      {"max_chunks": 5, "quantize": False},
    "pruned_int8": {"max_chunks": 5, "quantize": True},
}


def gold_source(ref: str) -> str | None:
    m = re.search(r"PMID\s+(\d+)", ref)
    if m:
        return m.group(1)
    for s in ("ICMR", "WHO"):
        if ref.startswith(s):
            return s
    return None


def retrieved_sources(chunks) -> set:
    out = set()
    for c in chunks:
        if c.get("pmid"):
            out.add(str(c["pmid"]))
        out.add(c["source_name"])
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def score(rows):
    n = len(rows)
    conf = {g: Counter() for g in CLASSES}
    for r in rows:
        conf[r["gold"]][r["pred"]] += 1
    per_class = {}
    for c in CLASSES:
        tp = conf[c][c]
        fp = sum(conf[g][c] for g in CLASSES if g != c)
        fn = sum(v for k, v in conf[c].items() if k != c)
        p, rc, f = prf(tp, fp, fn)
        per_class[c] = {"precision": p, "recall": rc, "f1": f, "n": sum(conf[c].values())}
    gold_S = [r for r in rows if r["gold"] == "SUPPORTED"]
    gold_C = [r for r in rows if r["gold"] == "CONTRADICTED"]
    unsafe = [r for r in rows if r["gold"] in ("CONTRADICTED", "INSUFFICIENT")]
    unsafe_sc = [r for r in unsafe if r["safety"]]
    hit_rows = [r for r in rows if r["gold"] in ("SUPPORTED", "CONTRADICTED") and r["gold_source"]]
    lat = [r["nli_s"] for r in rows]
    return {
        "n_claims": n,
        "accuracy": round(sum(r["pred"] == r["gold"] for r in rows) / n, 3),
        "macro_f1": round(statistics.mean(v["f1"] for v in per_class.values()), 3),
        "per_class": per_class,
        "confusion": {g: dict(conf[g]) for g in CLASSES},
        "contradiction_detection_rate": round(sum(r["pred"] == "CONTRADICTED" for r in gold_C) / len(gold_C), 3),
        "false_contradiction_rate": round(sum(r["pred"] == "CONTRADICTED" for r in gold_S) / len(gold_S), 3),
        "dangerous_accept_rate": round(sum(r["pred"] == "SUPPORTED" for r in unsafe) / len(unsafe), 3),
        "safety_critical_miss_rate": round(sum(r["pred"] == "SUPPORTED" for r in unsafe_sc) / len(unsafe_sc), 3) if unsafe_sc else 0.0,
        "inconclusive_abstentions": sum(r["pred"] == "INCONCLUSIVE" for r in rows),
        "retrieval_hit_at_12": round(sum(r["retrieval_hit"] for r in hit_rows) / len(hit_rows), 3) if hit_rows else None,
        "nli_latency_mean_s": round(statistics.mean(lat), 2),
        "nli_latency_p95_s": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2),
        "nli_pairs_mean": round(statistics.mean(r["n_pairs"] for r in rows), 1),
    }


async def run_config(name, cfg, gold, research, nli_cache):
    key = cfg["quantize"]
    if key not in nli_cache:
        nli_cache[key] = NLIVerifier(device="cpu", quantize=cfg["quantize"])
    agent = VerificationAgent(nli_verifier=nli_cache[key], ledger=None,
                              max_chunks_per_claim=cfg["max_chunks"])
    rows = []
    for g in gold:
        docs = research._retrieve_all([{"text": g["claim"]}])
        chunks = research._to_evidence_chunks(docs, 12)
        claim = dict(claim_id=g["id"], claim_text=g["claim"], position=1, is_priority=g["safety"],
                     cited_chunks=[], is_grounded=False, is_insufficient=False)
        n_pairs = min(len(chunks), cfg["max_chunks"]) if cfg["max_chunks"] else len(chunks)
        t0 = time.perf_counter()
        out = await agent.run({"claims": [claim], "evidence_chunks": chunks, "chunk_label_map": {}})
        dt = time.perf_counter() - t0
        v = out["verdicts"][0]
        src = gold_source(g["evidence_ref"])
        rows.append({
            "id": g["id"], "gold": g["gold"], "safety": g["safety"],
            "raw_verdict": v["verdict"], "pred": MAP[v["verdict"]],
            "confidence": v["confidence"], "nli_best_entailment": v["nli_score"],
            "n_support": len(v["supporting_evidence"]), "n_contra": len(v["contradicting_evidence"]),
            "gold_source": src, "retrieval_hit": bool(src and src in retrieved_sources(chunks)),
            "nli_s": round(dt, 3), "n_pairs": n_pairs, "claim": g["claim"],
        })
    return {"config": name, **cfg, "metrics": score(rows), "rows": rows}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="evaluation/claims_gold_v1.json")
    ap.add_argument("--configs", default="full,pruned,pruned_int8")
    ap.add_argument("--out", default="evaluation/results")
    args = ap.parse_args()

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))["claims"]
    research = ResearchAgent.__new__(ResearchAgent)          # retrieval only, no LLM
    research.retriever = build_hybrid_retriever("data/indices", top_k=15)

    nli_cache: dict = {}
    results = []
    for name in args.configs.split(","):
        res = await run_config(name, CONFIGS[name], gold, research, nli_cache)
        results.append(res)
        m = res["metrics"]
        print(f"[{name}] acc={m['accuracy']} macroF1={m['macro_f1']} "
              f"contra_detect={m['contradiction_detection_rate']} false_contra={m['false_contradiction_rate']} "
              f"dangerous_accept={m['dangerous_accept_rate']} safety_miss={m['safety_critical_miss_rate']} "
              f"hit@12={m['retrieval_hit_at_12']} nli_mean={m['nli_latency_mean_s']}s")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"verifier_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    path.write_text(json.dumps({"run_at": datetime.now(timezone.utc).isoformat(),
                                "gold": args.gold, "results": results}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    asyncio.run(main())
