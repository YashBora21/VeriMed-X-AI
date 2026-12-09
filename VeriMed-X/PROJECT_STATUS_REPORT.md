# VeriMed-X — Project Status & Audit Report

**Audit Date:** 2026-12-09  
**Scope:** Read-only audit against `VeriMed-X/docs/VeriMedX_Phase1.md` (and `detailedinfo.md`)

---

## 1. Automated Checks & Build Results

| Check | Result | Details |
|---|---|---|
| `pytest -v` (full suite) | **PASS** | **41 passed, 0 failed, 0 skipped** in `0.51s` (`test_claim_ledger.py`, `test_conflict_resolver.py`, `test_evidence_strength.py`, `test_verification_cache.py`). All unit tests; no end-to-end graph or DB integration tests. |
| `python -m py_compile` (all `.py` files) | **PASS** | **30 `.py` files checked, 0 syntax errors.** |
| FAISS & BM25 indices (`data/indices/`) | **FAIL** | `data/indices/` directory **does not exist** (`FileNotFoundError`). Indices have not been built/persisted in the repo. |
| `from backend.core.graph import build_graph` | **FAIL** | `ModuleNotFoundError: No module named 'langchain.retrievers'` at `backend/agents/research_agent.py:36`. (Environment has a newer/incompatible `langchain` than `requirements.txt` which pins `langchain==0.2.6`). |
| `npm run build` (`VeriMed-X/frontend`) | **PASS** | `tsc -b && vite build` succeeded in `17.73s` (`dist/assets/index-B1DHQVNY.js` 728.03 kB, `index-CsBXw-y3.css` 24.06 kB). |

---

## 2. Spec vs. Reality Table (Phase 1 `VeriMedX_Phase1.md`)

### Functional Requirements (FR1–FR10)

| ID | Requirement | Status | Proof (File & Line) |
|---|---|---|---|
| **FR1** | Accept natural-language medical question as input | **Done** | `backend/api/routes.py:148-159` (`POST /query`), `frontend/src/pages/MedicalQuery.tsx:12` (`useRunQuery`). |
| **FR2** | Research Agent retrieves top-k papers/guidelines via hybrid (dense + BM25) search | **Partial** | `backend/agents/research_agent.py:36,460-710` implements `ResearchAgent` + `EnsembleRetriever`, but **fails to import** in current env (`langchain.retrievers` missing) and `data/indices/` is missing. |
| **FR3** | Synthesizer Agent produces draft long-form answer grounded in retrieved evidence | **Done** | `backend/core/graph.py:285` (`synthesizer` node wired). |
| **FR4** | Claim Extractor decomposes draft answer into atomic, independently-verifiable claims | **Done** | `backend/core/graph.py:286` (`claim_extractor` node wired). |
| **FR5** | Verification Agent runs NLI entailment per claim → Entailed / Contradicted / Neutral | **Done** | `backend/agents/verification_agent.py` + `backend/core/graph.py:287`. |
| **FR6** | Each claim tagged with confidence score, source type, and citation (PMID/source ID) | **Done** | `backend/core/state.py:60-76` (`ClaimVerdict`), `backend/db/schema.sql:87-91`. |
| **FR7** | Bounded reflection loop (max 2 passes) → stop & report "Insufficient Evidence" | **Done** | `backend/core/graph.py:83-95,188-233,288,296` (`_prepare_reflection_node`, `reflection_count < max_passes`). |
| **FR8** | Contradictory evidence shown explicitly, not collapsed into one verdict | **Done** | `backend/core/state.py:73-74` (`supporting_evidence`, `contradicting_evidence`). |
| **FR8a** | Evidence Conflict Resolver (counts, Weak/Moderate/Strong, `Evidence Inconclusive`) | **Done** | `backend/core/state.py:78-85` (`ConflictResolution`), verified by `tests/test_conflict_resolver.py` (9 tests) & `tests/test_evidence_strength.py` (13 tests). |
| **FR9** | Claim ledger persisted in PostgreSQL with semantic similarity search | **Partial** | `backend/db/schema.sql:51-129` (`claim_ledger` + `pgvector` IVFFlat), `backend/db/claim_ledger.py:207`, `backend/agents/verification_agent.py:257-313,733-761`. **However**, `store_session()` has a defensive check for `is_priority` (see §3), and no live DB is running/verified. |
| **FR10** | Evaluation dashboard reporting faithfulness/precision across a fixed benchmark query set | **Partial** | `backend/api/routes.py:265-270` (`GET /metrics`), `frontend/src/pages/Evaluation.tsx:6` (`useMetrics`), `backend/db/schema.sql:162-194` (SQL views). **Missing:** `evaluation/evaluator.py` and fixed MedMCQA benchmark runner—dashboard only aggregates logged DB sessions. |

### Non-Functional Requirements (NFRs)

| NFR | Status | Proof / Reality |
|---|---|---|
| **Safety** (unverified claims visually distinct) | **Done** | `ClaimVerdict.verdict` distinguishes `SUPPORTED`, `NOT_SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`; `is_safety_miss` tracked in `schema.sql:82`. |
| **Latency** (target P50 < 12s) | **Missing / Unverified** | `processing_time_ms` column exists (`schema.sql:34`), but pipeline cannot run end-to-end (missing `data/indices/` and `langchain.retrievers` import error), so latency is unmeasured. |
| **Explainability** (matched evidence span + NLI score) | **Done** | `ClaimVerdict` (`state.py:69-75`) includes `nli_score`, `confidence`, `reasoning`, `supporting_evidence`, `contradicting_evidence`. |
| **Reproducibility** (fixed, versioned corpus snapshot) | **Partial** | `data/raw/corpus_manifest.json` (`v1.3`, 27 records across 3 JSONs), but `data/indices/` is missing and `NOTE_TO_EXAMINER.md` warns of v1.0 PMID mismatches. |
| **Cost** (free/cheap tiers: Groq + self-hosted NLI) | **Done** | `.env:6,13-15` uses Groq models; NLI is local DeBERTa. |
| **Privacy** (no user-personalization memory) | **Done** | `schema.sql:23-107` stores only `session_id`, `query`, claims, evidence, and verdicts—no user identity tables. |

---

## 3. Specific Risk Points Checked

1. **`claim_ledger.py` `store_session()` reading `verdict["is_priority"]`:**
   - **Not a crash bug, but a silent-defaulting mismatch:** `ClaimVerdict` in `backend/core/state.py:60-76` does **not** define `is_priority` (it is only on `AtomicClaim` at `state.py:54`).
   - In `backend/db/claim_ledger.py:266-267`, `store_session()` guards against `KeyError` with `verdict["is_priority"] if "is_priority" in verdict else False` (and `verdict.get("is_priority", False)` at line 313).
   - **Impact:** Because `ClaimVerdict` lacks `is_priority`, `is_priority` and `is_safety_miss` will **always default to `False`** in PostgreSQL unless `VerificationAgent` explicitly copies `is_priority` onto each `ClaimVerdict` dict.

2. **Claim cache in `verification_agent.py`:**
   - **Verified:** In `backend/agents/verification_agent.py:264`, `_check_claim_cache_async()` checks `if claim.get("is_priority", False): return None` (priority claims always re-verify). On a non-priority cache hit, lines `752-755` convert the hit via `_hit_to_verdict()` and append to `cached_verdicts`, skipping the NLI step (`nli_score` is set to `hit.get("confidence", 0.0)` at line `901`). Covered by 9 passing unit tests in `tests/test_verification_cache.py`.

3. **What is actually in `data/raw/` right now:**
   - 3 PubMed JSON files totaling **27 records** (note: `corpus_manifest.json:58` and `NOTE_TO_EXAMINER.md:7` still claim "22 records"):
     - `pubmed_diabetes_general.json`: **10** records
     - `pubmed_drug_interactions.json`: **8** records
     - `pubmed_metformin_b12.json`: **9** records
   - **WHO / ICMR / NLEM content:** **None.** The only "WHO" hit in `data/raw/` is a Cochrane abstract mentioning the "WHO International Clinical Trials Registry Platform (ICTRP)". No WHO guidelines, no ICMR guidelines, no NLEM data, and no MedMCQA/MedNLI datasets.
   - **Real vs. synthetic:** `corpus_manifest.json` (`v1.3`) states the abstracts were fetched from NCBI E-utilities, while `NOTE_TO_EXAMINER.md` warns that the v1.0 snapshot had synthetic/mismatched PMIDs.

4. **`papers` table in `schema.sql` & live PubMed fallback in `research_agent.py`:**
   - **`papers` table:** **Does NOT exist** in `backend/db/schema.sql`. Only 3 tables exist: `query_sessions`, `claim_ledger`, and `source_authority_log` (plus 3 views).
   - **Live PubMed fallback:** **Does NOT exist** in `backend/agents/research_agent.py`. Retrieval is strictly local hybrid (FAISS + BM25) over ingested JSONs.

5. **React pages (`frontend/src/pages/`) — mock data vs. real API calls:**
   - **All 7 pages** (`ClaimExplorer.tsx`, `Dashboard.tsx`, `Evaluation.tsx`, `MedicalQuery.tsx`, `SessionHistory.tsx`, `SourceExplorer.tsx`, `SystemMonitor.tsx`) use real API hooks from `@/hooks/useApi` (`useRunQuery`, `useSession`, `useSessions`, `useMetrics`, `useHealth`, `useClaimSearch`).
   - `MedicalQuery.tsx:19` has `SAMPLE_QUERIES` (UI quick-fill buttons), which is normal UX, not mock responses.

6. **`.env` model names — valid Groq models?**
   - `.env:13` `RESEARCH_MODEL=groq/compound-mini` — valid Groq compound model ID.
   - `.env:14` `SYNTH_MODEL=llama-3.1-8b-instant` — valid Groq model ID.
   - `.env:15` `CLAIM_MODEL=openai/gpt-oss-20b` — valid Groq model ID.
   - *(Security note: `.env` contains live `GROQ_API_KEY` and `NCBI_API_KEY` committed in the workspace.)*

7. **`docker-compose.yml`, `Dockerfiles`, and `evaluation/evaluator.py`:**
   - **None of them exist.** No `docker-compose.yml`, no `Dockerfile`, and `evaluation/` directory is completely empty.

---

## 4. Overall Assessment & Next Tasks

- **Overall Completion:** **~55%**
- **What works in isolation:**
  - All 41 unit tests (`pytest -v`) pass.
  - All 30 Python files compile cleanly.
  - React frontend (`npm run build`) compiles and bundles cleanly.
  - Core logic for conflict resolution, evidence strength, and claim cache rules is implemented and unit-tested.
- **What does NOT work end-to-end:**
  - The LangGraph pipeline **cannot even be imported** (`ModuleNotFoundError: No module named 'langchain.retrievers'`).
  - `data/indices/` is missing, so hybrid retrieval cannot run.
  - No `evaluation/evaluator.py` or MedMCQA benchmark runner exists.
  - No Docker setup exists.

### Viva / Demo Risks
- **No WHO / ICMR / MedMCQA data** in `data/raw/` despite being central to the Phase 1 research gap and India-context claims.
- **`is_priority` / `is_safety_miss` always `False`** in PostgreSQL because `ClaimVerdict` lacks `is_priority`.
- **`Evaluation` page** only shows aggregate DB metrics, not FActScore-style benchmark results.
- **Live API keys** are sitting in `.env`.

### Top 5 Next Tasks (Ordered by Risk & Effort)
1. **Fix `langchain.retrievers` import & environment alignment** (`research_agent.py:36` vs `requirements.txt`) so `build_graph()` imports and runs.
2. **Build `data/indices/`** (FAISS + BM25) from `data/raw/` so retrieval actually works.
3. **Propagate `is_priority` onto `ClaimVerdict`** in `state.py` / `verification_agent.py` so `claim_ledger.py` records real `is_priority` and `is_safety_miss` values.
4. **Implement `evaluation/evaluator.py`** with a fixed benchmark query set (including an India-context slice) to satisfy FR10.
5. **Add `Dockerfile` and `docker-compose.yml`** (Backend + Postgres/pgvector + Frontend) for reproducible deployment.
