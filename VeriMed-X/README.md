# VeriMed-X
### Trustworthy Multi-Agent Medical Literature Verification with Claim-Level Evidence Grounding

> Every claim in the answer is independently verified against retrieved medical literature using NLI entailment scoring. No more citation-linked hallucinations.

---

## What It Does

VeriMed-X answers medical questions with **per-claim verification**:

```
Input:  "Can Metformin cause Vitamin B12 deficiency?"

Output:
  Claim C001: "Metformin may reduce serum vitamin B12 levels."
              ✅ SUPPORTED  |  Confidence: 91%  |  Strong evidence
              Source: PubMed (PMID 29704894, 2019)

  Claim C002: "All patients taking Metformin develop B12 deficiency."
              ❌ CONTRADICTED  |  Confidence: 82%  |  Moderate evidence
              Contradicted by: PubMed (PMID 19190207, 2010)

  Claim C003: "Annual B12 monitoring is recommended for long-term users."
              ✅ SUPPORTED  |  Confidence: 94%  |  Strong evidence
              Source: ICMR Guidelines (2023)
```

---

## Architecture

```
User Query
    │
    ▼
Research Agent          ← Hybrid FAISS + BM25 retrieval (PubMed, WHO, ICMR)
    │                     Authority scoring: Tier 1 (RCTs) → Tier 4 (reviews)
    ▼
Synthesizer Agent       ← Generates grounded draft answer
    │                     Every sentence must cite a retrieved source
    ▼
Claim Extractor         ← Decomposes answer into atomic claims
    │                     Preserves hedging ("may", "might") — never strips
    ▼
Verification Agent      ← DeBERTa-v3-base-mnli-fever-anli NLI inference
    │                     Authority-weighted entailment scoring per claim
    ▼
Evidence Conflict       ← Surfaces contradictions rather than hiding them
Resolver
    │
    ▼
Reflection Router       ← Re-runs if confidence < 0.65 (max 2 passes)
    │
    ▼
Verified Answer         ← Per-claim verdicts + confidence + source citations
```

**Tech stack:** LangGraph · FastAPI · PostgreSQL + pgvector · FAISS · DeBERTa · Groq · Streamlit

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set environment variables
```bash
cp .env.example .env
# Edit .env — add your GROQ_API_KEY and DATABASE_URL
```

### 3. Set up the database
```bash
createdb verimedx
psql -U postgres -d verimedx -f backend/db/schema.sql
```

### 4. Build the corpus index
```bash
# Put PubMed JSONs + WHO/ICMR PDFs in data/raw/
# The shipped v1.0 snapshot uses medically-accurate reference abstracts —
# see data/raw/NOTE_TO_EXAMINER.md before evaluating the corpus.
#
# To refresh the corpus with real PMID ↔ abstract pairs from NCBI:
#   python scripts/fetch_corpus.py --output-dir data/raw
#
# Then build the index:
bash scripts/build_corpus.sh
```

### 5. Start the backend
```bash
uvicorn backend.api.main:app --reload --port 8000
```

### 6. Start the frontend (new terminal)
```bash
streamlit run frontend/app.py
# or: React frontend — see docs/FRONTEND_BRIEF.md
```

Open: http://localhost:8501

---

## Project Structure

```
VeriMed-X/
├── backend/
│   ├── config/
│   │   └── settings.py          ← Centralised configuration
│   ├── core/
│   │   ├── state.py             ← LangGraph shared state schema
│   │   └── graph.py             ← Pipeline orchestration + reflection router
│   ├── agents/
│   │   ├── research_agent.py    ← Hybrid retrieval + authority scoring
│   │   ├── synthesizer_agent.py ← Grounded draft answer generation
│   │   ├── claim_extractor.py   ← Atomic claim decomposition
│   │   └── verification_agent.py← DeBERTa NLI + conflict resolution
│   ├── db/
│   │   ├── schema.sql           ← PostgreSQL + pgvector schema
│   │   └── claim_ledger.py      ← Async DB client + semantic claim reuse
│   └── api/
│       ├── main.py              ← FastAPI app + lifespan
│       ├── routes.py            ← HTTP endpoints
│       ├── schemas.py           ← Pydantic request/response models
│       └── dependencies.py      ← Shared singletons (avoids circular import)
├── frontend/
│   └── app.py                   ← Streamlit UI (interim)
├── docs/
│   ├── FRONTEND_BRIEF.md        ← Full React frontend spec for team member
│   └── VeriMedX_Phase1.md       ← Frozen Phase 1 requirements
├── data/
│   ├── raw/                     ← Corpus files (not committed)
│   └── indices/                 ← Built FAISS+BM25 indices (not committed)
├── scripts/
│   ├── build_corpus.sh          ← One-time corpus ingestion script
│   ├── fetch_corpus.py          ← NCBI E-utilities fetcher (PMID-matched snapshots)
│   └── verify_corpus.py         ← Corpus validation utility
├── requirements.txt
└── .env.example
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/query` | Run full verification pipeline |
| `GET`  | `/api/v1/query/{id}` | Retrieve stored session |
| `GET`  | `/api/v1/metrics` | Evaluation dashboard stats |
| `GET`  | `/api/v1/health` | Service health check |

Interactive docs: http://localhost:8000/docs

---

## Evaluation Metrics

- **Claim-level faithfulness** (% of claims entailed by retrieved evidence)
- **Safety-critical miss rate** (unsupported dosage/contraindication claims)
- **Contradiction-detection rate** (genuine conflicts correctly flagged)
- **Grounding score** (% of synthesised sentences with valid citations)
- **End-to-end latency** (P50 target: < 12 s on CPU)

---

## Research Contribution

VeriMed-X extends *MedRAGChecker* (arXiv Jan 2026) from an offline evaluator into a deployed, India-grounded system. Key differentiators from commercial products (OpenEvidence, Vera Health):

1. **Claim-level entailment** — citation linking ≠ entailment verification
2. **Indian-context grounding** — ICMR/AIIMS/NLEM authority tier
3. **Evidence Conflict Resolver** — surfaces contradictions, not hides them
4. **User-visible confidence** — per-claim confidence scores in the UI

---

## Team

- **[Your Name]** — Backend, AI pipeline, database
- **[Teammate Name]** — React frontend (see `docs/FRONTEND_BRIEF.md`)

*B.E. Information Technology — PVG's COET, Pune — Batch 2023–2027*
