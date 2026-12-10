# VeriMed-X Demonstration Video Script (5-Minute Cut)

**Target length:** 5:00 (~675 words at ~135 wpm)  
**Format:** Screen recording + voiceover

---

## 1. Problem Statement (0:00 – 0:45)

**[Visual: Title slide or a standard LLM giving a confident, uncited medical answer]**

When you ask a standard language model a clinical question, you get a fluent, confident answer. That fluency hides two problems: the model can hallucinate a dosage or contraindication, and standard RAG systems never check whether the generated claims actually match the retrieved evidence.

In healthcare, an unverified claim about drug interactions or monitoring is a safety risk. We built VeriMed-X so every medical claim in an answer is extracted, checked against authoritative sources with an NLI model, and scored before the user sees it.

---

## 2. What We Implemented (0:45 – 1:35)

**[Visual: Quick overview of `backend/`, `frontend/`, `data/`, `evaluation/`]**

VeriMed-X has four core pieces:

1. **A 292-chunk medical corpus** combining PubMed abstracts, the 2018 ICMR Type 2 Diabetes guidelines (125 chunks), and the 2020 WHO HEARTS-D guidelines (73 chunks), indexed with FAISS and BM25.
2. **A four-agent LangGraph pipeline** separating retrieval, synthesis, claim extraction, and NLI verification.
3. **A live PubMed fallback** via NCBI E-utilities that fetches, filters out retracted papers, and indexes new abstracts when local evidence is thin.
4. **A PostgreSQL + pgvector claim ledger** that checks medical qualifiers—population, dose, comparator, outcome, and polarity—before reusing any cached verdict.

---

## 3. Architecture Explanation (1:35 – 2:45)

**[Visual: Architecture diagram: Query -> Research -> Synthesizer -> Claim Extractor -> Verifier -> Claim Ledger]**

Here is how a query flows through the pipeline:

- **Research Agent:** Expands the question into sub-queries and runs hybrid FAISS plus BM25 retrieval. WHO and ICMR guidelines rank higher than general abstracts. If local coverage is insufficient, it falls back to live PubMed search.
- **Synthesizer Agent:** Drafts an answer using only the retrieved chunks and attaches inline citations.
- **Claim Extractor Agent:** Splits the draft into atomic claims and flags dosages, contraindications, and monitoring as priority claims.
- **Verification Agent:** Checks each claim against its cited and most similar chunks (up to 5, making it 2.4x faster) using a DeBERTa NLI model, after stripping citation prefixes like *"According to ICMR"*. Priority claims are always freshly verified. Non-priority claims can reuse a cached pgvector verdict only if the medical qualifiers match and the record is not stale. When neither supporting nor contradicting evidence dominates 2:1, the verdict is marked `EVIDENCE_INCONCLUSIVE`.

---

## 4. Live UI & Implementation Walkthrough (2:45 – 4:35)

**[Visual: React frontend in browser + FastAPI backend]**

Let's run *"Can Metformin cause Vitamin B12 deficiency?"* in the UI.

1. **Query & Verdicts:** Submitting calls FastAPI `/api/query`, which runs the LangGraph pipeline. The UI displays the synthesized answer alongside each extracted claim, its verdict (`SUPPORTED`, `CONTRADICTED`, `EVIDENCE_INCONCLUSIVE`, or `INSUFFICIENT_EVIDENCE`), its NLI support score, priority flag, and the exact PubMed and ICMR 2018 evidence excerpts.
2. **Qualifier-Checked Cache:** In the claim ledger view, if a follow-up query flips the polarity—*"Metformin does not cause Vitamin B12 deficiency"*—the qualifier check catches the mismatch and forces fresh NLI verification instead of returning a false cache hit.
3. **Evaluation & Deployment:** In the terminal, all 100 unit tests pass, we have an evaluation harness (`run_e2e.py` and `eval_verifier.py` on 50 labelled claims), and `docker-compose.yml` brings up PostgreSQL with pgvector, FastAPI, and the React frontend together.

---

## 5. Closing (4:35 – 5:00)

**[Visual: Summary slide: 292 chunks, 4 agents, 100/100 tests passing]**

VeriMed-X pairs hybrid medical retrieval with claim-level NLI verification and qualifier-aware caching, keeping every clinical answer traceable to specific guidelines and studies. Thank you for watching.
