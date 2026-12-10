# VeriMed-X — Detailed Project Overview & Architecture

## 1. What VeriMed-X Is

VeriMed-X is a full-stack medical claim verification system. Instead of returning an unchecked LLM answer, it extracts every atomic factual claim from the generated response, verifies each claim against authoritative medical literature using a Natural Language Inference (NLI) model, and stores the verified results in a PostgreSQL + `pgvector` claim ledger.

---

## 2. How It Works (End-to-End Pipeline)

Every query submitted to `POST /api/v1/query` runs through a four-agent **LangGraph** state machine (`backend/core/graph.py`):

1. **Research Agent (`backend/agents/research_agent.py`)**
   - Expands the user's clinical question into targeted sub-queries using `openai/gpt-oss-20b` on Groq.
   - Runs hybrid retrieval (**FAISS** dense vector search + **BM25** lexical search) over the local **292-chunk** corpus:
     - PubMed abstracts (`94` chunks)
     - ICMR 2018 Type 2 Diabetes Guidelines (`125` chunks)
     - WHO HEARTS-D 2020 Guidelines (`73` chunks)
   - Ranks results by fused **relevance × authority score** (WHO/ICMR guidelines carry higher authority than general abstracts).
   - If local coverage is insufficient and `ENABLE_LIVE_FETCH=true`, falls back to **live PubMed** (`backend/retrieval/pubmed_live.py`) via NCBI E-utilities, filtering out retracted papers and empty abstracts.

2. **Synthesizer Agent (`backend/agents/synthesizer_agent.py`)**
   - Uses `openai/gpt-oss-120b` on Groq to draft a clinical answer strictly from the retrieved chunks, attaching inline `[CHUNK_XXX]` citations.
   - Computes a grounding score and strips any hallucinated citations.

3. **Claim Extractor Agent (`backend/agents/claim_extractor.py`)**
   - Uses `qwen/qwen3.8-27b` on Groq to decompose the draft answer into independent **atomic claims**.
   - Flags high-stakes claims (dosages, contraindications, drug interactions, monitoring) as **priority claims** (`is_priority=True`).

4. **Verification Agent (`backend/agents/verification_agent.py`)**
   - Strips citation prefixes (e.g., *"According to ICMR, ..."*) before NLI so the model evaluates the medical assertion itself.
   - Checks each claim against its cited + most similar chunks (up to 5 chunks per claim, 2.4x faster than full-corpus scoring) using **`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`**.
   - **Context-Aware Cache (`backend/core/qualifiers.py` + `backend/db/claim_ledger.py`):**
     - Priority claims are **always** freshly verified.
     - Non-priority claims can reuse a cached `pgvector` verdict only if cosine similarity is high, the record is not marked `is_stale`, and all extracted **medical qualifiers** (`population`, `dose`, `comparator`, `outcome`, `polarity`) match.
   - **Conflict Resolution:** Aggregates authority-weighted supporting vs. contradicting evidence. If neither side dominates 2:1, the verdict is marked `EVIDENCE_INCONCLUSIVE`.
   - **Reflection Loop:** If overall confidence is below threshold (`0.65`) or insufficient-evidence ratio is too high (`0.60`), the graph loops back to the Research Agent for a broader pass (up to 2 reflections).

---

## 3. Tech Stack & Why Each Component Was Chosen

| Layer | Technology | Why It Was Used |
| :--- | :--- | :--- |
| **Orchestration** | **LangGraph** | Models cyclic workflows cleanly (research → synthesize → extract → verify → reflection loop) with a typed shared state (`VeriMedXState`). |
| **LLM Inference** | **Groq** (`gpt-oss-20b`, `gpt-oss-120b`, `qwen3.8-27b`) | Sub-second token generation for query expansion, synthesis, and JSON claim extraction without local GPU VRAM overhead. |
| **NLI Verification** | **DeBERTa-v3-base** (`mnli-fever-anli`) | Dedicated 3-way entailment/neutral/contradiction classifier; avoids using the same LLM to grade its own output. |
| **Hybrid Retrieval** | **FAISS + BM25** (`all-MiniLM-L6-v2`) | Combines semantic similarity (FAISS) with exact medical term matching (BM25) for drug names, dosages, and acronyms. |
| **Database & Cache** | **PostgreSQL 16 + pgvector** | Stores query sessions, source authority logs, `papers` metadata, and 384-dim claim embeddings in one ACID database—no separate vector DB needed at this scale. |
| **Backend API** | **FastAPI + asyncpg** | Async I/O for concurrent DB pooling and non-blocking pipeline execution, with Pydantic schema validation. |
| **Frontend UI** | **React + TypeScript + Vite + Tailwind** | Interactive dashboard with 5 views: Dashboard, Medical Query, Claim Explorer, Session History, and Evaluation. |
| **Containerization** | **Docker + docker-compose** | Reproducible `pgvector/pgvector:pg16` database (with `schema.sql` auto-init), backend, and frontend services. |

---

## 4. Evaluation, Testing & Deployment

- **Automated Tests:** `pytest -q` runs **101 unit tests** covering claim ledger queries, conflict resolution, evidence strength, dynamic PubMed retrieval, qualifier-checked cache reuse, verdict aggregation, and metrics endpoints.
- **Evaluation Harness (`evaluation/`):**
  - `evaluation/run_e2e.py`: 12-question end-to-end pipeline benchmark.
  - `evaluation/eval_verifier.py`: Verifier benchmark on `claims_gold_v1.json` (50 labelled claims).
  - `evaluation/evaluator.py`: 4-way comparison (`plain_rag`, `rag_with_verification`, `similarity_only_reuse`, `qualifier_checked_reuse`) measuring accuracy and invalid-reuse rate.
- **Startup:** Run `.\start.ps1` (Windows) or `docker compose up --build` to launch PostgreSQL, FastAPI (`:8000`), and the React UI (`:5173` / `:5174`).
