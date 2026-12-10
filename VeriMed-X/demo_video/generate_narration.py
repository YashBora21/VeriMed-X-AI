import asyncio
import os
import subprocess
import edge_tts

VOICE = "en-US-AndrewMultilingualNeural"
OUT_DIR = "assets/audio_human"
os.makedirs(OUT_DIR, exist_ok=True)

SEGMENTS = {
    "01_dashboard": (
        "Welcome to VeriMed-X. Here on the Dashboard, you get an immediate overview of our clinical verification system. "
        "Standard language models can sound fluent while hallucinating dosages or contraindications. "
        "VeriMed-X solves that by backing every answer with a 292-chunk medical corpus—combining PubMed abstracts, "
        "the 2018 ICMR Type 2 Diabetes guidelines, and the 2020 WHO HEARTS-D guidelines—indexed with both FAISS and BM25."
    ),
    "02_query_input": (
        "Let's jump into the Medical Query tab to see how a real question flows through the system. "
        "We'll type in: 'Can Metformin cause Vitamin B12 deficiency?' and hit submit. "
        "That calls our FastAPI backend at /api/query, which runs a four-agent LangGraph pipeline: "
        "the Research Agent retrieves authority-ranked guidelines with live PubMed fallback, "
        "the Synthesizer drafts a grounded answer, the Claim Extractor splits it into atomic claims, "
        "and the Verification Agent checks each claim with a DeBERTa NLI model."
    ),
    "03_query_results": (
        "Here's the live response. At the top, you see the synthesized clinical answer with inline citations. "
        "Scrolling down into the extracted claims, each atomic statement gets its own verification card—showing whether it's "
        "SUPPORTED, CONTRADICTED, or EVIDENCE_INCONCLUSIVE, along with its NLI support score, priority flag for dosages or monitoring, "
        "and the exact PubMed and ICMR 2018 evidence excerpts it was checked against."
    ),
    "04_claim_explorer": (
        "Next, let's open the Claim Explorer tab. This view exposes our PostgreSQL and pgvector claim ledger. "
        "Priority claims are always freshly verified, while non-priority claims can reuse a cached verdict—but only if "
        "all five medical qualifiers match: population, dose, comparator, outcome, and polarity. "
        "If a follow-up query flips the polarity, the qualifier check catches it and forces fresh NLI verification."
    ),
    "05_evaluation": (
        "Moving over to the Evaluation tab, evaluators can inspect how the verification pipeline performs on our 50-claim benchmark "
        "and end-to-end harness. Everything is backed by 100 passing unit tests and reproducible scripts, "
        "and the entire stack—PostgreSQL with pgvector, FastAPI, and this React frontend—runs together via Docker Compose."
    ),
    "06_history_closing": (
        "Finally, the Session History tab keeps a complete, auditable trail of past clinical queries and their verified claims. "
        "That's VeriMed-X: hybrid medical retrieval paired with claim-level NLI verification and qualifier-aware caching. "
        "Thanks for watching."
    ),
}

async def main():
    for name, text in SEGMENTS.items():
        out_path = os.path.join(OUT_DIR, f"{name}.mp3")
        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            comm = edge_tts.Communicate(text, VOICE, rate="+2%")
            await comm.save(out_path)
        # Get exact duration via ffprobe
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", out_path],
            capture_output=True, text=True
        )
        dur = float(res.stdout.strip()) if res.stdout.strip() else 0.0
        print(f"{name}.mp3: {dur:.2f}s")

asyncio.run(main())
