# VeriMed-X System Guide

**Audience:** teammates across frontend, backend, data, and clinical research  
**Code reviewed:** repository contents on 9 December 2026

> **How to read this guide:** Each major section starts with a plain-language summary, followed by implementation details. Behavior described as implemented is based on the source files; comments and older status documents are not treated as proof of runtime behavior.

## Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [End-to-end request flow](#3-end-to-end-request-flow)
4. [Component deep dives](#4-component-deep-dives)
5. [Data and storage](#5-data-and-storage)
6. [Running it](#6-running-it)
7. [Testing](#7-testing)
8. [Current status and known issues](#8-current-status-and-known-issues)
9. [Glossary and teammate FAQ](#9-glossary-and-teammate-faq)
10. [Appendix](#10-appendix)

---

## 1. Overview

### Plain-language summary

VeriMed-X takes a medical literature question, finds relevant passages, drafts an answer tied to those passages, splits that answer into checkable statements, and runs a separate language-inference model against the evidence. It is a research and review aid: the output exposes evidence and uncertainty rather than acting as a clinician.

### Technical detail

The system is a Python/FastAPI service with a LangGraph pipeline, local FAISS and BM25 retrieval, Groq-hosted language models, a local DeBERTa NLI model, PostgreSQL/pgvector persistence, and a React/TypeScript frontend.

**Problem addressed.** A fluent generated answer can contain claims unsupported by its sources. Ordinary retrieval-augmented generation fetches documents but does not necessarily test each answer claim against them.

**Idea.** Separate retrieval and drafting from verification. The verification agent classifies claim/evidence pairs as entailment, neutral, or contradiction, then aggregates evidence with authority weights. This provides an additional signal; it is not a guarantee of medical correctness.

**Users.** Intended users in this repository include clinicians and researchers reviewing literature, and project evaluators. The UI also supports teammates inspecting sessions, claims, sources, and aggregate metrics.

**In scope.** Medical literature retrieval from a local corpus, optional live PubMed lookup, evidence-linked draft answers, claim extraction, NLI verification, conflict summaries, reflection/retrieval retries, claim reuse, session storage, and operational review pages.

**Out of scope.** The code does not implement clinical diagnosis, prescribing, patient record integration, a validated clinical decision support workflow, multilingual processing, a knowledge graph, or a medically certified safety guarantee. It does not establish that the corpus is complete or current.

---

## 2. Architecture

### Plain-language summary

The browser sends a question to the API. The API runs a sequence of research, drafting, claim-splitting, and verification steps. Local files help search quickly, PostgreSQL stores results for review and selected reuse, and the API returns a structured result to the browser.

### Architecture diagram

```mermaid
flowchart LR
  U[Teammate / reviewer] -->|HTTP JSON| FE[React + Vite frontend]
  FE -->|/api/v1/*| API[FastAPI]
  API --> G[LangGraph state machine]
  G --> R[Research Agent]
  R --> IDX[(FAISS + BM25 files)]
  R --> NCBI[NCBI E-utilities optional]
  G --> S[Synthesizer]
  S --> LLM[Groq API]
  G --> C[Claim Extractor]
  C --> LLM
  G --> V[Verification Agent]
  V --> NLI[Local DeBERTa NLI]
  V <--> DB[(PostgreSQL + pgvector)]
  API --> DB
```

### Technical detail

#### Tech stack and reason

| Layer | Technology | Role / reason visible in code |
|---|---|---|
| Orchestration | LangGraph `StateGraph` | Typed shared state and conditional reflection edge. |
| Retrieval | FAISS + `all-MiniLM-L6-v2`; BM25 | Semantic matching plus exact lexical matching; RRF combines rankings. |
| Text generation | Groq via LangChain `ChatGroq` | Query expansion, evidence-grounded synthesis, and structured claim extraction. |
| Claim verification | Transformers + PyTorch DeBERTa MNLI/FEVER/ANLI model | Independent entailment/neutral/contradiction scoring. CPU is the default. |
| API | FastAPI, Pydantic, asyncpg | HTTP validation and asynchronous PostgreSQL access. |
| Storage | PostgreSQL + pgvector | Relational sessions, JSONB payloads, aggregate views, and semantic claim vectors. |
| UI | React, TypeScript, Vite, TanStack Query, Tailwind | Browser SPA with typed API client and query caching. |
| Corpus | JSON abstracts, guideline PDFs, serialized indices | Local reproducible retrieval corpus; optional live PubMed supplement. |

#### Folder and file map

| Path | Contents |
|---|---|
| `backend/agents/` | `research_agent.py`, `synthesizer_agent.py`, `claim_extractor.py`, `verification_agent.py` |
| `backend/api/` | `main.py` application startup; `routes.py` HTTP handlers; `schemas.py` request/response types; `dependencies.py` shared config and ledger |
| `backend/core/` | `state.py` shared schema; `graph.py` node wiring/router/output; `qualifiers.py` context extraction and comparison |
| `backend/config/` | `settings.py` `VeriMedXConfig` defaults |
| `backend/db/` | `schema.sql` tables/indexes/views; `claim_ledger.py` PostgreSQL operations |
| `backend/retrieval/` | `pubmed_live.py` NCBI search/fetch parsing |
| `data/raw/` | PubMed JSON inputs, WHO/ICMR guideline PDFs, registry, manifests and notes |
| `data/indices/` | `index.faiss`, `index.pkl`, `bm25_index.pkl` |
| `frontend/src/` | `App.tsx`, routes/layout, pages, hooks, API client, response types, shared components and mock response |
| `scripts/` | corpus fetch/refresh, index rebuild, migration, verification and smoke-test utilities |
| `tests/` | Offline unit tests for retrieval, graph routing, caching, conflicts, metrics and ledger behavior |
| `evaluation/` | Evaluation runners, gold data, and saved result artifacts |
| `docs/` | Project briefs and this system guide |

---

## 3. End-to-end request flow

### Plain-language summary

For the example question **“Can metformin cause vitamin B12 deficiency?”**, the system searches for related passages, writes a cited draft, extracts individual claims, checks each claim, and may repeat retrieval if the first result looks weak. On completion it saves the response and claim/source metadata, then returns the result.

### Sequence diagram

```mermaid
sequenceDiagram
  actor User
  participant UI as React UI
  participant API as FastAPI
  participant G as LangGraph
  participant R as Research
  participant S as Synthesizer
  participant X as Claim Extractor
  participant V as Verifier
  participant DB as PostgreSQL
  User->>UI: Enter medical question
  UI->>API: POST /api/v1/query
  API->>G: initialize state, invoke graph
  G->>R: query + reflection_count
  R->>DB: candidate claim/cache context as applicable
  R-->>G: evidence_chunks, retrieval_query/status
  G->>S: query + evidence_chunks
  S-->>G: draft_answer, chunk labels, grounding report
  G->>X: draft_answer + label map
  X-->>G: atomic claims
  G->>V: claims + evidence_chunks
  V->>DB: semantic claim lookup
  alt reusable eligible claim
    DB-->>V: prior verdict and metadata
  else cache miss / ineligible
    V->>V: batched DeBERTa NLI scoring
  end
  V-->>G: verdicts, confidence, conflict
  alt weak confidence or high insufficient ratio; passes remain; no conflict
    G->>G: increment reflection_count
    G->>R: repeat retrieval with broader query
    Note over G,V: Synthesis, extraction, and verification repeat
  else output
    G->>API: final_response
  end
  API->>DB: store_session transaction
  API-->>UI: structured JSON response
```

### State trace: representative shape

The values below illustrate the real state shape; IDs and retrieved text vary by corpus and run. Counts from older guide prose are not stable facts and are intentionally not asserted as a guaranteed result.

| Step / node | Reads | Writes | Example state/data |
|---|---|---|---|
| API initializes | request `query` | `query`, `session_id`, empty defaults via `make_initial_state` | `query="Can metformin cause vitamin B12 deficiency?"`, `reflection_count=0`, `evidence_chunks=[]` |
| `research` | `query`, `reflection_count`, `snapshot_date` | `evidence_chunks`, `retrieval_query`, `retrieval_status` | `retrieval_query="metformin vitamin B12 ..."`; chunk `{chunk_id, text, source:"pubmed", authority_score:0.92, pmid:...}` |
| `synthesizer` | `query`, `evidence_chunks` | `draft_answer`, `chunk_label_map`, `grounding_report` | Draft contains citations such as `[CHUNK_001]`; map translates label to retrieved chunk ID. |
| `claim_extractor` | `draft_answer`, `chunk_label_map` | `claims` | `[{claim_id:"C001", claim_text:"...", is_priority:false, cited_chunks:["CHUNK_001"]}]` |
| `verification` | `claims`, `evidence_chunks`; DB cache when available | `verdicts`, `overall_confidence`, `has_conflict`, `conflict_resolution`, `cache_hits`, `cache_misses` | Verdict has `SUPPORTED`/other class, confidence, raw NLI score, evidence strength and evidence metadata. |
| Router | confidence, insufficient verdict ratio, pass count, conflict | routes; reflection preparation writes incremented count | If conditions hold, `reflection_count` increments and retrieval repeats; otherwise format output. |
| `format_output` | state verdicts and reports | `final_response`, `processing_time_ms` | Response contains claims, conflict summary, confidence, reflection count, grounding report. |
| API persistence | final response, verdicts, chunks | database rows (transaction described in §5) | Session row + claim rows + source authority rows. |

#### Reflection loop

The router reflects when **either** `overall_confidence < 0.65` **or** the proportion of `INSUFFICIENT_EVIDENCE` verdicts is **greater than 0.60**, and `reflection_count < 2`, and `has_conflict` is false. Reflection increments the count; research is repeated with a broadened query. A genuine evidence conflict routes to output instead of assuming that more retrieval resolves disagreement. Empty verdict lists have insufficient ratio zero. These are defaults in `VeriMedXConfig`; the graph factory accepts configured values.

#### Cache-hit path

The verifier asks the ledger for a semantically similar prior claim (default cosine similarity threshold `0.92`). Reuse is conditional: priority claims are rechecked; stale or insufficient-evidence rows are not reused; extracted medical qualifiers must match. If eligible, the prior verdict can avoid NLI scoring for that claim. This is a **claim-level** reuse path, not a whole-response cache. The state field `from_cache` is documented as reserved; the code does not implement whole-answer cache serving.

---

## 4. Component deep dives

### Plain-language summary

Each component owns a small part of the job and passes structured data to the next. This makes it possible to see which evidence was retrieved, which claims were extracted, and how verification reached its result.

### Technical detail

#### 4.1 State schema and ownership map

`backend/core/state.py` defines `EvidenceChunk`, `AtomicClaim`, `ClaimVerdict`, `ConflictResolution`, and `VeriMedXState` as TypedDicts. `make_initial_state()` supplies empty defaults.

| Keys | Owner / writer | Main consumers |
|---|---|---|
| `query`, `session_id` | API input | All nodes / persistence |
| `evidence_chunks`, `retrieval_query`, `retrieval_status` | Research | Synthesizer, verifier, persistence |
| `snapshot_date` | API/evaluation input | Research filtering |
| `draft_answer`, `chunk_label_map`, `grounding_report` | Synthesizer | Extractor, output, response |
| `claims` | Claim extractor | Verifier, persistence |
| `verdicts`, `has_conflict`, `conflict_resolution`, `overall_confidence`, cache hit/miss lists | Verifier | Router, formatter, DB |
| `reflection_count`, `needs_reflection` | Graph/router | Research and response |
| `final_response`, `processing_time_ms` | Formatter/API | API response and session row |
| `error` | Reserved for error reporting; node/API handling may surface exceptions separately | API/client |
| `from_cache` | Reserved in schema | No whole-response cache path found |

#### 4.2 Research Agent

**Purpose.** Retrieve passages with provenance and authority metadata. **Input:** query, reflection count, optional snapshot date. **Output:** ranked evidence chunks plus query/status metadata.

**Ingestion and chunking.** `CorpusIngestionPipeline` reads PubMed JSON and guideline PDFs using `PyPDFLoader`; titles are prepended to abstracts. Character chunk size is 1,200 with 150-character overlap (comments elsewhere describe token sizes inconsistently; implementation uses `len`). Indices are saved as LangChain FAISS (`index.faiss`, `index.pkl`) and pickled BM25 (`bm25_index.pkl`).

**Authority score table** (`get_authority_score`; scores in [0.50, 0.95]):

| Source / publication type | Score |
|---|---:|
| PubMed systematic review / meta-analysis | 0.95 |
| PubMed RCT / clinical trial | 0.92 / 0.90 |
| PubMed cohort / observational / cross-sectional | 0.85 / 0.82 / 0.78 |
| PubMed case series / case report / generic paper | 0.72 / 0.65 / 0.80 |
| WHO guideline / report / technical report | 0.90 / 0.87 / 0.85 |
| ICMR guideline / report / advisory | 0.87 / 0.85 / 0.83 |
| AIIMS protocol/guideline; NLEM formulary | 0.85 / 0.88 |
| Review systematic / narrative / scoping; textbook chapter | 0.70 / 0.62 / 0.65 / 0.60 |
| Other fallback | 0.50 |

**Query expansion and retrieval.** A Groq model produces 4–6 targeted search queries (mechanism, clinical evidence, Indian context, adverse effects/monitoring as appropriate). Each query uses an ensemble of dense FAISS retrieval (MMR: `k=top_k`, `fetch_k=3×top_k`, `lambda_mult=0.70`) and BM25. Dense/sparse weights default to 0.60/0.40; RRF constant `k=60`. Results are fused across query variants, deduplicated, and re-ranked using fused relevance multiplied by `(0.5 + 0.5 × authority)`. Graph config defaults to `top_k_retrieval=12`.

**Fallback and failures.** A sufficiency check evaluates retrieved count and query entities. If insufficient and live fetch is enabled, NCBI E-utilities searches/fetches; retracted publications and empty abstracts are excluded. Network/parse failures are logged and represented through retrieval status/fallback behavior. If there is no usable evidence, synthesis has an explicit empty-evidence response path. The live-fetch enable flag is read in research code; its default must be confirmed from that module/runtime environment (see config appendix).

**Why this design.** Dense retrieval can match paraphrases while BM25 preserves exact drug names and terms. Authority is kept as metadata so ranking and downstream verification can use source type rather than treating every passage as equal.

#### 4.3 Synthesizer

**Purpose/input/output.** Formats evidence, asks Groq to draft a response grounded in chunks, and returns the draft, label map, and grounding report.

**Evidence formatting and citations.** Each passage is assigned a visible `[CHUNK_###]` label; metadata accompanies the text. The model is instructed to cite chunk labels. Citation validation extracts labels and removes labels not in the provided map. The report records grounding/coverage measures; this checks citation presence/validity, not entailment. The verifier performs a separate claim-evidence check.

**Failure handling.** Empty evidence returns a guarded insufficient-evidence response without relying on a fabricated source. Groq/parsing failures are logged/raised into API error handling; the precise output depends on the exception path.

**Why this design.** Human-readable chunk labels make source references easy to inspect while retaining a mapping to real evidence records.

#### 4.4 Claim Extractor

**Purpose/input/output.** Converts the draft into individually verifiable `AtomicClaim` records, preserving original wording and hedges. Fields include ID, text, position, priority flag, cited chunk labels, grounding indicator, and insufficient-evidence marker.

**Atomicity and priority.** The extraction prompt requests one factual assertion per claim and preserves qualifiers/hedging. Word-boundary priority patterns flag safety-sensitive dosage, contraindication, interaction, and monitoring statements. The exact patterns are defined in `backend/agents/claim_extractor.py`.

**Fallback.** If LLM output cannot be parsed as expected, a regex sentence splitter creates fallback claims; this is less reliable for abbreviations, multi-sentence claims, and complex clauses. Errors are logged.

**Why this design.** NLI works on claim/evidence pairs; claim-level decomposition also makes confidence and cache reuse inspectable.

#### 4.5 Verification Agent

**Purpose/input/output.** Scores each claim against evidence, reuses eligible prior claim verdicts, aggregates results, and detects conflicting evidence. Model weights: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (loaded by Transformers; device default CPU).

**Evidence selection and batching.** Candidate passages include cited evidence and semantically relevant evidence, capped at five chunks per claim; pairs are scored in batches by the NLI pipeline. The premise is evidence text and hypothesis is the claim (citation prefixes are stripped from claim text).

**Verdict thresholds.** NLI probabilities and authority-weighted scores are mapped to `SUPPORTED`, `NOT_SUPPORTED`, `CONTRADICTED`, `EVIDENCE_INCONCLUSIVE`, or `INSUFFICIENT_EVIDENCE`. The exact class cutoffs and aggregation constants are in `verification_agent.py`; they are reproduced in Appendix C from code-sensitive settings rather than implying an external clinical standard. `NOT_SUPPORTED` means evidence did not support the assertion; it is distinct from contradiction.

**Authority and evidence strength.** Authority scores weight support/contradiction aggregation. Evidence-strength tiers use source authority cutoffs 0.88 (Tier 1) and 0.75 (Tier 2): Strong requires at least two Tier-1 sources and confidence ≥0.80; Moderate is at least one Tier-1 or two Tier-2 sources or confidence in [0.55, 0.80); otherwise Weak. (This classifier evaluates supporting evidence.)

**Conflict resolver.** It aggregates authority of supporting and contradicting source evidence. A side must exceed the other by strictly more than 2× to dominate; balanced support and contradiction is inconclusive. No-support/no-contradiction cases are not a scientific conflict. Source counts are deduplicated by study/guideline identity where metadata permits.

**Claim cache rules.** `find_similar_claim()` uses normalized 384-d `all-MiniLM-L6-v2` embeddings and threshold 0.92. Priority claims bypass reuse; stale and prior `INSUFFICIENT_EVIDENCE` entries are not reused; qualifiers (population, dose, comparator, outcome, polarity) must match. Cache errors or absent DB pool fall through to live NLI. The table has an IVFFlat index, while code uses sequential scan below 300 rows.

**Overall confidence.** Confidence aggregates verifiable claim confidences; insufficient claims are excluded from the confidence mean, which is why the router separately checks insufficient-evidence ratio. Inspect implementation for the exact weighting if changing this logic.

**Why this design.** A separate NLI model provides a distinct evidence comparison signal and explicit uncertainty/conflict classes. Authority weighting and cache restrictions aim to avoid treating low-authority or context-mismatched results as equivalent.

#### 4.6 Graph and reflection router

**Purpose.** `backend/core/graph.py` wires `research → synthesizer → claim_extractor → verification → router`. Output route reaches formatter and ends; reflection route increments the count and returns to research.

**Exact conditions.** Reflect iff `(confidence < configured threshold OR insufficient verdict fraction > configured threshold) AND reflection_count < configured maximum AND NOT has_conflict`. Defaults: 0.65, 0.60, and 2 passes. At the cap, or when conflict exists, the graph outputs. No verdicts means ratio 0. Confidence equality to threshold does not trigger reflection; insufficient-ratio equality does not trigger reflection.

**Why this design.** A retry may help missing evidence, but the system avoids automatically retrying a result already marked as disagreement between sources.

#### 4.7 FastAPI

**Purpose.** Validates input, invokes the graph, persists completed sessions, and serves history/search/metrics/health endpoints.

**Thread pool.** The query handler offloads blocking graph/model work to a thread pool (`run_in_threadpool`); DB operations use asyncpg. This keeps synchronous model/retrieval code from blocking the event loop.

**Errors.** Request validation returns FastAPI validation errors. Handler failures are converted to HTTP errors and logged; DB startup/connection and model initialization failures can prevent usable startup. Health reports service/dependency readiness based on implementation checks; it is not a full correctness test.

##### Endpoint examples

Examples show response shape and omit long evidence bodies where indicated.

| Endpoint | Request | Response (shape) |
|---|---|---|
| `POST /api/v1/query` | `{"query":"Can metformin cause vitamin B12 deficiency?"}` | `{"query":"...","session_id":"...","draft_answer":"... [CHUNK_001]","claims":[{"claim_id":"C001","claim_text":"...","verdict":"SUPPORTED","confidence":0.81}],"overall_confidence":0.81,"reflection_count":0,...}` |
| `GET /api/v1/query/{session_id}` | `/api/v1/query/sess_abc` | `{"session_id":"sess_abc","query":"...","final_response":{...},"created_at":"..."}` (404 if absent) |
| `GET /api/v1/sessions` | Optional pagination/query params per `routes.py` | `{"sessions":[{"session_id":"...","query":"...","overall_confidence":0.81,...}],"total":1}` |
| `GET /api/v1/claims/search?q=metformin` | Query string; supports implemented text/semantic filtering params | `{"claims":[{"claim_id":"C001","claim_text":"...","verdict":"SUPPORTED","similarity":0.94,...}],"total":1}` |
| `GET /api/v1/metrics` | None | `{"total_sessions":1,"total_claims":17,"verdict_distribution":[...],"safety_miss":{...},"confidence_by_verdict":[...],"top_sources":[...]}` |
| `GET /api/v1/health` | None | `{"status":"ok","database":"ok",...}`; exact keys reflect runtime dependency checks. |

Examples are representative, not guaranteed static fixtures. See `backend/api/routes.py` and `backend/api/schemas.py` for required fields and parameter defaults.

#### 4.8 Config

`VeriMedXConfig` is a dataclass. It is not itself a comprehensive environment parser; startup code reads environment values and supplies them. Defaults and env names are listed in Appendix C. Groq key is required. Local `.env` is ignored by Git and must not be copied into docs.

#### 4.9 React frontend

**Pages.** `App.tsx` maps routes to Dashboard, Medical Query, Claim Explorer, Session History, Evaluation, Source Explorer, and System Monitor pages. `AppShell` and `Sidebar` provide shared navigation. Shared cards/badges render claims, sources, confidence, and authority tiers.

**Data path.** `frontend/src/api/client.ts` owns HTTP calls/base URL; `hooks/useApi.ts` wraps them in TanStack Query hooks; `types/api.ts` defines client-side types.

**Real versus mock.** Query, session history, claims, metrics, source, and health data use the API hooks/client where implemented. `frontend/src/mocks/queryResponse.json` is a fixture and should not be described as live backend data. Some page labels or visual summaries may be static; inspect each page before relying on it as an operational dashboard. This guide did not execute the frontend or audit every rendered field against API responses.

**Why this design.** Typed API boundaries help a frontend developer work without needing to know the Python internals; React Query handles loading/error/cache states.

---

## 5. Data and storage

### Plain-language summary

The source corpus and search indices are files on disk. PostgreSQL stores query sessions, verified claim records, and per-session source metadata. Claim vectors support cautious reuse of earlier claim verdicts; the system does not save every raw retrieved passage as a separate database row.

### Storage diagram

```mermaid
flowchart TB
  JSON[PubMed JSON + guideline PDFs] --> ING[Ingestion / chunking]
  ING --> FAISS[(data/indices/index.faiss + index.pkl)]
  ING --> BM25[(data/indices/bm25_index.pkl)]
  HF[Hugging Face model cache] --> EMB[MiniLM embeddings]
  HF --> NLI[DeBERTa weights]
  Q[Query + evidence + verdicts] --> TX{store_session transaction}
  TX --> S[(query_sessions)]
  TX --> C[(claim_ledger + claim_embedding)]
  TX --> L[(source_authority_log)]
  C --> REUSE[Semantic lookup / claim search]
  S --> READ[Session retrieval]
  C --> VIEW[Metrics views]
  L --> VIEW
```

### Technical detail

#### Inventory

| Stored item | Location | What code shows |
|---|---|---|
| Raw corpus | `data/raw/` | Three PubMed JSONs, WHO and ICMR PDFs, `guidelines_registry.json`, manifest and supporting files are present. |
| Guideline PDFs | `data/raw/who_diabetes_2020.pdf`, `data/raw/icmr_diabetes_management_2018.pdf` | Both files exist; PDF loader is implemented. |
| Dense index | `data/indices/index.faiss`, `index.pkl` | FAISS vectors plus LangChain metadata/docstore serialization. |
| Lexical index | `data/indices/bm25_index.pkl` | Pickled BM25 retriever. |
| PostgreSQL | configured DB / Docker volume `pgdata` | Four tables and three views below. |
| Embedding weights | Hugging Face cache at runtime | `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions. |
| NLI weights | Hugging Face cache at runtime | DeBERTa model configured by verification agent. |
| LLM weights | Hosted Groq service | No model weights are stored locally by this app. |

The index file sizes and corpus contents show that indices are present, but a reliable current chunk count was not established from a manifest/code check here. Do not rely on older prose claiming a fixed 292 chunks.

#### Database schema, indexes, and views

Types and keys below are from `backend/db/schema.sql`. PostgreSQL aliases such as `FLOAT`, `INT`, `TEXT[]`, and `JSONB` are kept as defined.

| Table | Columns (type; constraints) | Indexes |
|---|---|---|
| `query_sessions` | `session_id TEXT PK`; `query TEXT NOT NULL`; `final_response JSONB NOT NULL`; `overall_confidence FLOAT NOT NULL DEFAULT 0`; `reflection_count INT NOT NULL DEFAULT 0`; `has_conflict BOOLEAN NOT NULL DEFAULT FALSE`; `claim_count INT NOT NULL DEFAULT 0`; `processing_time_ms FLOAT`; `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()` | PK; `idx_sessions_confidence(overall_confidence)`; `idx_sessions_created(created_at DESC)` |
| `claim_ledger` | `id BIGSERIAL PK`; `claim_id TEXT NOT NULL`; `claim_text TEXT NOT NULL`; `claim_embedding VECTOR(384)`; `verdict TEXT NOT NULL CHECK`; `confidence FLOAT NOT NULL CHECK 0..1`; `nli_score FLOAT NOT NULL CHECK 0..1`; `authority_weighted_score FLOAT NOT NULL CHECK 0..1`; `evidence_strength TEXT NOT NULL CHECK Weak/Moderate/Strong`; `is_priority BOOLEAN NOT NULL DEFAULT FALSE`; `qualifiers JSONB NOT NULL DEFAULT {}`; `source_version TEXT`; `is_stale BOOLEAN NOT NULL DEFAULT FALSE`; `is_safety_miss BOOLEAN NOT NULL DEFAULT FALSE`; `cited_chunks TEXT[] NOT NULL DEFAULT {}`; `top_source_name TEXT`; `top_source_pmid TEXT`; `top_source_url TEXT`; `top_authority_score FLOAT`; `reasoning TEXT`; `supporting_evidence JSONB NOT NULL DEFAULT []`; `contradicting_evidence JSONB NOT NULL DEFAULT []`; `session_id TEXT NOT NULL FK`; `query TEXT NOT NULL`; `position INT NOT NULL DEFAULT 1`; `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()` | PK; `idx_ledger_session(session_id, claim_id)`; `idx_ledger_verdict(verdict)`; partial `idx_ledger_safety_miss(is_safety_miss) WHERE TRUE`; IVFFlat `idx_ledger_embedding(claim_embedding vector_cosine_ops), lists=100` |
| `source_authority_log` | `id BIGSERIAL PK`; `session_id TEXT NOT NULL FK`; `source_name TEXT NOT NULL`; `source_type TEXT NOT NULL`; `authority_score FLOAT NOT NULL`; `pmid TEXT`; `title TEXT`; `year INT`; `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()` | PK; `idx_source_log_session(session_id)`; `idx_source_log_source(source_name)` |
| `papers` | `id BIGSERIAL PK`; `pmid TEXT UNIQUE`; `doi TEXT`; `title TEXT NOT NULL`; `abstract TEXT NOT NULL`; `source TEXT NOT NULL DEFAULT pubmed`; `source_type TEXT NOT NULL DEFAULT paper`; `publication_type TEXT NOT NULL DEFAULT pubmed_abstract`; `authority_score FLOAT NOT NULL DEFAULT .65`; `year INT`; `journal TEXT`; `first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`; `origin TEXT NOT NULL CHECK bootstrap/live/registry`; `is_retracted BOOLEAN NOT NULL DEFAULT FALSE` | PK; unique PMID; `idx_papers_first_seen(first_seen_at)`; `idx_papers_origin(origin)` |

**Views:** `verdict_distribution` counts ledger verdicts and percentage; `safety_miss_rate` aggregates priority claims and misses; `confidence_by_verdict` reports mean/min/max/count excluding insufficient-evidence verdicts. There is no separate source aggregate view in schema; top sources are queried from `source_authority_log` by the ledger method.

#### Exact write path

The query endpoint runs the graph, then invokes `ClaimLedger.store_session(...)` for successful output. `store_session` opens one asyncpg connection and one transaction. In order, it inserts the parent `query_sessions` row, inserts claim rows (including encoded claim embeddings, qualifiers, verdict values, safety-miss flag, citations, source metadata and simplified evidence JSON), then inserts one `source_authority_log` row for each evidence chunk. The parent-first order satisfies the foreign keys. A failure rolls the transaction back, preventing a partially stored session. It does not insert into the `papers` table as part of this session transaction.

#### Read paths and endpoint mapping

| Method | Reads | Used by |
|---|---|---|
| `find_similar_claim()` | `claim_ledger` vectors/verdict metadata, excluding unusable cache candidates per query conditions | Verification agent before NLI |
| `get_session()` | `query_sessions` by ID | `GET /api/v1/query/{session_id}` |
| `list_sessions()` | session rows and count/pagination | `GET /api/v1/sessions` |
| `search_claims()` | text and optional vector similarity over `claim_ledger`; merges/deduplicates results | `GET /api/v1/claims/search` |
| `get_evaluation_stats()` | aggregate views plus source log aggregation | `GET /api/v1/metrics` |
| Health check | DB pool/readiness and app/model status checks as coded | `GET /api/v1/health` |
| `papers` table | Canonical paper metadata table exists; corpus scripts/migration may populate it | No claim that query retrieval reads this table; local FAISS/BM25 retrieval is the request path |

#### Embeddings and semantic reuse

Claim text is encoded using normalized MiniLM vectors (384 floats) and stored in `claim_embedding`. Similarity is `1 - cosine_distance`; a candidate qualifies at `>=0.92` by default. IVFFlat is created with 100 lists; code falls back to sequential scan below 300 rows. Similarity alone is insufficient for reuse: priority, staleness, insufficient verdict, and medical qualifier checks can reject the candidate. Claim search can combine text and semantic matches; cache reuse and exploratory search serve different purposes.

#### Data lifecycle

1. **Fetch:** corpus scripts retrieve PubMed records; guideline PDFs are maintained in `data/raw/`; optional live PubMed fetch runs when local evidence is insufficient and enabled.
2. **Ingest:** JSON abstracts and PDFs become text documents with source metadata.
3. **Index:** chunked text becomes FAISS and BM25 files; rebuilding is an explicit script operation.
4. **Query:** research searches those local indices and may augment from NCBI; generated claims are checked against retrieved evidence.
5. **Persist:** session, claim, and source metadata are written transactionally to PostgreSQL.
6. **Reuse:** eligible prior claims are found by embedding similarity plus qualifier and safety gates.

#### Not stored and rebuilding

The session-write path stores source metadata/evidence summaries, not the full raw corpus or every full retrieved chunk body as database records. Model weights are fetched/cached by the ML libraries, not saved by `store_session`. Groq model weights remain hosted remotely. Rebuild indices with the repository’s `scripts/rebuild_indices.py` or refresh workflow after checking its arguments; the older guide’s `python -m scripts.refresh_guidelines --force` command is not verified as a universal rebuild command. Rebuilding requires dependencies, source PDFs/JSON, and model access for embeddings.

---

## 6. Running it

### Plain-language summary

Start PostgreSQL with pgvector, configure credentials and model settings, install backend and frontend dependencies, then start the API and web app. The Windows helper launches the database and two development servers.

### Technical detail

**Requirements.** The repository requirements file specifies Python 3.10/3.11, CPU PyTorch 2.6, and Node tooling for the frontend. A Groq API key is needed for model calls. Live PubMed access is optional. Docker Compose defines PostgreSQL 16 with pgvector and the schema initialization mount.

**Build/start order (local Windows path):**

1. Create/configure `.env` with required Groq key and database settings. `.env.example` is referenced by `start.ps1`, but was not found in the repository file list; this is a documentation/setup inconsistency.
2. Install Python requirements into `.venv`; install frontend packages with `npm install` in `frontend/`.
3. Start the DB: `docker compose up -d db` (host port 5433 maps to container 5432).
4. Start the stack: `powershell -ExecutionPolicy Bypass -File .\start.ps1`. It launches Uvicorn on 8000 and Vite, normally 5173.

Compose can run all services with `docker compose up --build`; frontend container exposes port 3000. Check `frontend/vite.config.ts` for dev proxy and frontend environment behavior. The exact `.env` variable set is in Appendix C; `.env` values are intentionally not reproduced.

---

## 7. Testing

### Plain-language summary

The checked-in pytest suite focuses on individual behaviors with offline substitutes for expensive or external services. It is useful for logic regressions, but it does not prove that a fully configured browser, API, model, and database deployment works together.

### Technical detail

Tests cover retrieval ranking and sufficiency, authority and evidence-strength behavior, reflection routing, conflict resolution, qualifier-safe claim reuse, cache behavior, claim ledger operations, and metrics routes. `tests/conftest.py` provides fakes/mocks for external services. **There are no end-to-end or live PostgreSQL integration tests in the pytest suite** based on the test files and fixtures. Scripts such as `scripts/smoke_test.py` and evaluation runners exist, but are separate tools and were not executed for this guide. Do not quote test totals or pass status without running the suite; the older guide’s “101 passed” is not verified against the current repository.

---

## 8. Current status and known issues

### Plain-language summary

The main pipeline and storage structures are present in code. Some runtime and operational claims still need live verification, and several older documents describe a different frontend or make stronger claims than the source supports.

### Code-based status

| Area | Status | Evidence / limitation |
|---|---|---|
| LangGraph research → synthesis → extraction → verification pipeline | Done in code | Nodes and conditional edges are wired in `backend/core/graph.py`; live operation not tested during guide creation. |
| Reflection routing | Done in code | Exact thresholds and cap are configurable and implemented. |
| Local hybrid retrieval | Done in code | FAISS + BM25 loading, fusion, MMR, RRF, authority ranking implemented. |
| Guideline and PubMed corpus ingestion | Done in code | JSON/PDF loaders and scripts exist; current completeness/freshness not established. |
| Optional live PubMed fallback | Partial | Retrieval/parser path exists; actual external reachability and env default not verified. |
| Claim-level semantic reuse | Done in code | Embedding lookup and safety/qualifier rules exist; production behavior depends on DB connectivity and corpus. |
| PostgreSQL session and metrics schema | Done in code | Tables, indexes, views, transaction path exist; no live DB integration check here. |
| React frontend | Done in code | React/Vite routes and API hooks present; every page’s data fidelity not audited at runtime. |
| Automated API + DB end-to-end validation | Missing from pytest | Unit suite uses mocks; standalone smoke/eval scripts exist but were not run. |
| Full request response cache | Missing | `from_cache` is reserved; only claim-level reuse is implemented. |
| Reproducible setup template | Partial | `start.ps1` refers to `.env.example`, which is absent from the tracked file listing. |
| Documentation consistency | Partial | `requirements.txt` still lists Streamlit/requests, while frontend is React; older guides overstate counts and testing/runtime evidence. |
| Clinical deployment validation | Missing | No clinical governance or prospective validation evidence in this repository. |

### Issues / inconsistencies to resolve

- Old guide claims “101 passed,” 292 chunks, and live UI/endpoint success; none are treated here as verified facts.
- `README.md`/requirements and current React frontend may not describe the same intended run path; Streamlit is still listed as a dependency.
- Source comments differ on chunk sizing rationale; implementation uses 1,200 characters and 150 overlap.
- `papers` exists in DDL, but its role in the live retrieval path should not be confused with FAISS/BM25 retrieval.
- The setup helper references `.env.example`, not present in the enumerated repository files.
- Current API schema and routes should be checked before clients depend on illustrative response fields; this guide uses examples, not a captured production response.

---

## 9. Glossary and teammate FAQ

### Plain-language summary

This section gives frontend and research teammates a shared vocabulary for the pipeline and answers common implementation questions without assuming prior AI experience.

### Glossary

1. **API:** A defined way for one program to ask another program for data or work.
2. **Atomic claim:** One factual statement that can be checked on its own.
3. **BM25:** A search method that ranks documents by matching words and their frequency.
4. **Cache reuse:** Reusing a previous result when a new claim is sufficiently similar and context checks pass.
5. **Chunk:** A short passage created from a longer paper or guideline for retrieval.
6. **Citation label:** A token such as `[CHUNK_001]` that points to an evidence passage in one answer.
7. **Confidence:** A numeric score produced by the verification logic; not a clinical probability guarantee.
8. **DeBERTa:** The language model used here to judge relations between evidence and claims.
9. **Embedding:** A numeric representation of text that lets software compare meaning approximately.
10. **Entailment:** The evidence text supports the meaning of the claim.
11. **FAISS:** A library for quickly finding similar vectors/passages.
12. **Grounding report:** A report about whether draft citations refer to available evidence chunks.
13. **Hedge:** A word such as “may” or “suggests” that expresses uncertainty; extraction aims to preserve it.
14. **IVFFlat:** A pgvector index that narrows vector search to nearby partitions.
15. **MMR:** A retrieval method that balances relevance with variety in selected passages.
16. **Neutral NLI result:** The evidence neither supports nor contradicts the claim clearly.
17. **NLI:** Natural Language Inference, classifying whether one text supports, contradicts, or is neutral to another.
18. **pgvector:** A PostgreSQL extension for storing and searching vectors.
19. **Priority claim:** A statement flagged as safety-sensitive, such as dosage or contraindication.
20. **RAG:** Retrieval-Augmented Generation: finding source text before generating an answer.
21. **Reflection pass:** A retry of retrieval and the downstream pipeline after weak/insufficient results.
22. **RRF:** Reciprocal Rank Fusion, a way to combine multiple ranked search lists.
23. **Semantic similarity:** A numerical estimate of how close two pieces of text are in meaning.
24. **Source authority score:** A project-assigned weight for evidence type; it is a heuristic, not a guideline endorsement.
25. **Stale claim:** A saved verdict marked as no longer suitable for reuse.

### Teammate FAQ

1. **Why not ask one LLM to answer and verify itself?** The design uses a separate NLI model to add an independent evidence-comparison signal.
2. **Why both FAISS and BM25?** One finds meaning-level matches; the other is strong for exact terms, names, and numbers.
3. **Does `SUPPORTED` mean medically proven?** No. It means the model and evidence scoring judged the selected passages supportive; it requires human review.
4. **What does `NOT_SUPPORTED` mean?** The selected evidence did not sufficiently support the claim; it is not automatically proof of the opposite.
5. **Why preserve “may” or “can”?** Removing hedging changes the claim’s meaning and can make verification misleading.
6. **Why are priority claims not reused from cache?** The code forces fresh verification for claims flagged as safety-sensitive.
7. **What does the 0.92 threshold mean?** It is a vector similarity cutoff for candidate reuse, followed by additional safety and qualifier checks.
8. **Does reflection always happen after low confidence?** Only below the threshold, within the retry limit, and when there is no detected conflict.
9. **Are raw papers copied into PostgreSQL on each query?** No. Session storage records session/claim data and source metadata; the indexed corpus remains in files.
10. **Can I use the API with mock data?** The frontend contains a mock query fixture, but API hooks target the backend; fixture presence alone does not mean pages automatically run in mock mode.
11. **Where do API shapes live?** Backend request/response models are in `backend/api/schemas.py`; frontend mirrors types in `frontend/src/types/api.ts`.
12. **Can the app run without PostgreSQL?** Some graph construction paths tolerate a missing ledger and skip reuse, but API startup and persistence requirements must be checked in the chosen deployment.
13. **How do I add a guideline?** Register/place the document in the ingestion inputs and run the relevant ingestion/index rebuild workflow; confirm registry format and script flags first.
14. **What happens if Groq is unreachable?** Model calls can fail and the request may return an API error; no guaranteed offline generation fallback is documented by the code.
15. **Does the test suite cover the database and browser together?** No live database/browser end-to-end coverage was found in pytest.

---

## 10. Appendix

### Plain-language summary

This appendix is a quick lookup for API routes, schema objects, configuration knobs, and the source tree. The code remains authoritative if implementation changes.

### Appendix A — API reference

| Method and path | Purpose |
|---|---|
| `POST /api/v1/query` | Run pipeline and return verified response; accepts `QueryRequest`. |
| `GET /api/v1/query/{session_id}` | Retrieve a saved session. |
| `GET /api/v1/sessions` | List saved sessions with route-defined filters/pagination. |
| `GET /api/v1/claims/search` | Search claim ledger. |
| `GET /api/v1/metrics` | Return verdict, safety, confidence, and source summaries. |
| `GET /api/v1/health` | Return service readiness/health. |

Example request:

```json
{
  "query": "Can metformin cause vitamin B12 deficiency?"
}
```

Example abbreviated response:

```json
{
  "query": "Can metformin cause vitamin B12 deficiency?",
  "session_id": "sess_example",
  "draft_answer": "Evidence suggests ... [CHUNK_001]",
  "claims": [
    {"claim_id": "C001", "claim_text": "...", "verdict": "SUPPORTED", "confidence": 0.81}
  ],
  "overall_confidence": 0.81,
  "reflection_count": 0
}
```

### Appendix B — Full database schema reference

The complete executable DDL, including constraints, defaults, indexes, and view definitions, is [backend/db/schema.sql](../backend/db/schema.sql). The table inventory in §5 enumerates every column and index. Views: `verdict_distribution`, `safety_miss_rate`, `confidence_by_verdict`.

### Appendix C — Configuration reference

**Code defaults (`VeriMedXConfig`):**

| Setting | Default | Meaning |
|---|---|---|
| `groq_api_key` | Required | Hosted model authentication. |
| `index_dir` | `data/indices` | Local FAISS/BM25 index directory. |
| `device` | `cpu` | NLI execution device (`cpu` or configured CUDA). |
| `research_model` | `openai/gpt-oss-20b` | Query-expansion model. |
| `synthesizer_model` | `openai/gpt-oss-120b` | Draft-answer model. |
| `claim_extractor_model` | `openai/gpt-oss-20b` | Claim extraction model. |
| `top_k_retrieval` | `12` | Retrieval result count passed by graph config. |
| `reflection_confidence_threshold` | `0.65` | Reflect below this confidence. |
| `max_reflection_passes` | `2` | Maximum retries after initial pass. |
| `insufficient_evidence_ratio_threshold` | `0.60` | Reflect when insufficient fraction is greater. |

**Environment names read by startup/runtime code:** `GROQ_API_KEY`, `DATABASE_URL`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `NCBI_API_KEY`, `ENABLE_LIVE_FETCH`, `DEVICE`, `INDEX_DIR`, `RESEARCH_MODEL`, `SYNTHESIZER_MODEL`, `CLAIM_EXTRACTOR_MODEL`, `TOP_K_RETRIEVAL`, `REFLECTION_CONFIDENCE_THRESHOLD`, `MAX_REFLECTION_PASSES`, `INSUFFICIENT_EVIDENCE_RATIO_THRESHOLD`, and model/provider settings used by the respective modules. Defaults are supplied by startup/Compose and may differ from the dataclass defaults. This list must be cross-checked against `backend/api/main.py`, `backend/config/settings.py`, `backend/agents/research_agent.py`, and `docker-compose.yml` when deploying; no `.env.example` is present.

### Appendix D — File map

See the folder-by-folder map in §2. Key entry points: `backend/api/main.py`, `backend/api/routes.py`, `backend/core/graph.py`, `backend/agents/research_agent.py`, `backend/agents/verification_agent.py`, `backend/db/schema.sql`, and `frontend/src/App.tsx`.

---

**Document note:** This guide is a code-oriented description, not clinical advice or a certification report. Recheck thresholds, endpoint schemas, environment parsing, and corpus provenance after implementation changes.
