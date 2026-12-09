# VeriMed-X — Project Status Report

**Audit date:** 2026-12-09 (audit, then fixes and evaluation the same day)
**Audited:** fresh clone of `github.com/YashBora21/VeriMed-X-AI` (HEAD `76bef3e "intial"`), plus the author's `data.zip` (corpus, indices, `.env`)
**Spec:** `docs/VeriMedX_Phase1.md` (identical to `detailedinfo.md`)

> Sections 1–7 below are the **original read-only audit** (state of the repo before any fix). **Section 8 lists the fixes since applied and the measured results.** Nothing is committed yet.

---

## 0. TL;DR (after fixes)

- **Overall: about 70% complete** (was ~45%). The pipeline now runs end-to-end on the real corpus: 12/12 benchmark questions answered, no crashes.
- **Verification works.** Before: 0% of claims SUPPORTED, 1/12 questions behaved as expected. Now: **53.5% SUPPORTED, 11/12 as expected, 2 CONTRADICTED out of 129 claims** (was 27, mostly false).
- **Verifier accuracy is now measured against labels.** On 50 hand-labelled claims (`evaluation/claims_gold_v1.json`) it scores **accuracy 0.84, macro-F1 0.87, contradiction detection 93%, false contradictions 0%, safety-critical misses 0%.**
- **Latency P50 208 s → 25 s, P95 302 s → 51 s.** That is still 2× over the 12 s target (the 3 Groq calls take ~10–15 s alone).
- **Still not tested:** Postgres / claim ledger (the `.env` DB password didn't work locally), Docker. The gold labels are author-curated against the corpus, **not clinician-reviewed**.

---

## 1. Run & report

Environment: Windows 11, **Python 3.11.18** venv (`.venv/`, created with `uv`), Node 24.20.
The machine only had Python 3.14, and the pinned versions (`torch==2.6.0`, `numpy==1.26.4`, `pydantic==2.7.4`) have no 3.14 wheels. **`requirements.txt` doesn't say which Python version it needs.** It works on 3.10/3.11; `Dockerfile.backend` uses 3.10.

| # | Check | Result | Detail |
|---|---|---|---|
| 1.1 | `pip install -r requirements.txt` | **PASS** (Py 3.11) | 121 packages. Fails on Python 3.13+/3.14. |
| 1.2 | `pytest` (full suite) | **PASS: 49 passed, 0 failed, 0 skipped** (8.6 s) | `test_claim_ledger` 10, `test_conflict_resolver` 9, `test_dynamic_retrieval` 5, `test_evidence_strength` 13, `test_qualifier_reuse` 3, `test_verification_cache` 9. All unit-level with stubbed heavy libs (`tests/conftest.py`). **No test builds or invokes the graph, hits the API, or touches a real DB.** |
| 1.3 | `python -m py_compile` on every `.py` | **PASS: 39 files, 0 errors** | Syntax only. It can't catch the `NameError` in 1.5. |
| 1.4 | FAISS + BM25 load from `data/indices/` | **FAIL** | `data/` isn't in the repo (gitignored). `build_hybrid_retriever('data/indices')` fails with `RuntimeError: could not open data\indices\index.faiss`. Nobody can rebuild them either, because `data/raw/` is also missing. |
| 1.5 | `from backend.core.graph import build_graph` | **Import PASS, build FAIL** | The import succeeds, but it downloads `all-MiniLM-L6-v2` as a side effect (`dependencies.py` creates `ClaimLedger()` at import time). Building fails: `ResearchAgent.__init__` throws **`NameError: name 'os' is not defined`** (`research_agent.py:532`; `os` is never imported, see lines 24–41, 460–461). Every call path into `build_graph()` crashes, so the server can't start. (The old report's `langchain.retrievers` error was an env mismatch. With the pinned `langchain==0.2.6`, that import works.) |
| 1.6 | Verification Agent with real DeBERTa (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) | **Runs. Verdicts wrong.** | Model loads in 21 s (first run downloads it) and verifies 2 claims × 2 chunks in 3.6 s on CPU. Raw NLI is correct: the claim "Metformin may reduce vitamin B12 levels" gets entailment **0.989** against a matching abstract and contradiction **0.822** against a contradicting one. The agent still returns **`NOT_SUPPORTED` 0.48** with no conflict flagged. With 1 matching + 11 off-topic chunks (the default top_k=12) it returns **`INSUFFICIENT_EVIDENCE` 0.085**, while listing 1 supporting source. See Bug B4. |
| 1.7 | LangGraph sync `invoke()` on an async node (pinned `langgraph==0.1.19`) | **FAIL** | Minimal reproduction: `TypeError: No synchronous function provided to "a". Either initialize with a synchronous function or invoke via the async API`. `routes.py:180-182` calls `pipeline.invoke` and `verification_agent.py:676` is `async def run`. Every `/query` request would fail at the verification node. |
| 1.8 | `npm ci && npm run build` (React) | **PASS** | `tsc -b && vite build` in 8.5 s. One warning: the JS bundle is 728 kB (over the 500 kB advisory). `recharts@2` is deprecated. |
| 1.9 | Full end-to-end query | **Not possible** | Blocked by 1.4, 1.5, 1.7, and missing `GROQ_API_KEY`, `.env`, and Postgres. Docker Desktop wasn't running, so `docker compose` wasn't tried (see §3.7 for why it would fail anyway). |

---

## 2. Spec vs. reality

### Functional requirements

| ID | Requirement | Status | Proof |
|---|---|---|---|
| FR1 | Accept NL medical question | **Done** (in code) | `backend/api/routes.py:148-159` `POST /api/v1/query`; `frontend/src/pages/MedicalQuery.tsx:46` `useRunQuery()` |
| FR2 | Hybrid dense + BM25 top-k retrieval | **Partial** | Code exists: `research_agent.py:392-460` (`FAISS.load_local` + pickled `BM25Retriever` into `EnsembleRetriever`), LLM query expansion `:563`, authority scoring `:100-130`. **Can't run:** no indices, no corpus, and `NameError: os` at `:532`. |
| FR3 | Synthesizer draft grounded in evidence | **Done (unverified at runtime)** | `synthesizer_agent.py:371` `run()`, with chunk-label citations and a grounding report. Never executed (no Groq key or evidence). |
| FR4 | Atomic claim extraction | **Done (unverified at runtime)** | `claim_extractor.py:430` `run()`; keyword safety net for `is_priority` at `:94`, `:346-360`. |
| FR5 | Per-claim NLI → Entailed / Contradicted / Neutral | **Partial: runs, but verdicts are wrong** | `verification_agent.py:136-188` (NLI correct, verified with real model). The aggregation at `:480-526` divides by *all* chunks' authority, so verdicts collapse to INSUFFICIENT/NOT_SUPPORTED (§1.6, Bug B4). |
| FR6 | Confidence + source type + PMID per claim | **Done** | `state.py:66-79` `ClaimVerdict`; `graph.py:104-117` `_simplify_evidence` (source_name, source_type, authority, pmid, url, year). |
| FR7 | Reflection loop, max 2 passes, then "Insufficient Evidence" | **Partial** | Loop and cap work: `graph.py:83-95`, `:174-233`, `:293-299`; `settings.py` `max_reflection_passes=2`. **Missing:** after the cap, the router just routes to output (`graph.py:224`). Nothing sets an explicit "Insufficient Evidence" terminal state on the response. A low-confidence answer goes out after 2 passes looking like any other answer. |
| FR8 | Contradictions shown explicitly | **Partial** | Per-claim `supporting_evidence` / `contradicting_evidence` lists exist (`state.py:74-75`) and the UI renders them. But a claim with strong support *and* strong contradiction isn't flagged as in conflict. In §1.6 it came out `NOT_SUPPORTED` with `has_conflict=False`. |
| FR8a | Conflict Resolver: support/contra **study** counts, Weak/Moderate/Strong, `Evidence Inconclusive` | **Partial** | `verification_agent.py:563-645`. **It counts claims, not studies.** `has_conflict = len(contradicted_verdicts) > 0` (resolver line ~586) counts CONTRADICTED *claims* across the answer, not supporting-vs-contradicting sources for one claim. Strength label: `_compute_evidence_strength` `:191`. Unit tests pass (`test_conflict_resolver.py`, `test_evidence_strength.py`), but only on hand-built verdicts. |
| FR9 | Claim ledger with spec schema + semantic reuse | **Partial** | Table `schema.sql:51-111`, pgvector embedding `:132`, `find_similar_claim` `claim_ledger.py:348-431`, cache pre-step `verification_agent.py:757-778`. **Gaps:** (a) schema won't install (B3); (b) cache is never wired in the running server (B5); (c) spec fields `contradicting_claims`, per-claim `source_type` / `authority_score` aren't columns (only `top_source_*`, `top_authority_score` `:92-96`); (d) `qualifiers` / `is_stale` are never written or read (B6). |
| FR10 | Evaluation dashboard: faithfulness/precision on fixed benchmark | **Partial, closer to Missing** | `/metrics` (`routes.py:265`) and `Evaluation.tsx` only total up whatever sessions are in the DB (views `schema.sql:167-194`). `evaluation/evaluator.py` exists but only compares 4 *cache-reuse* conditions on a records file you supply. No benchmark file is in the repo. No MedMCQA slice. No FActScore-style faithfulness, precision@k, contradiction-detection rate, or P50/P95 latency. It doesn't run the pipeline. |

### Non-functional requirements

| NFR | Status | Proof / reality |
|---|---|---|
| Safety: unverified ≠ verified visually | **Done (UI)** | `frontend/src/constants/colors.ts:10-42` gives distinct styles per verdict; `VerdictBadge.tsx`. Undermined by B4: almost everything comes out "unverified". |
| Latency P50 < 12 s | **Missing / unmeasured** | Never run end-to-end. Measured pieces: NLI load 21 s at startup, about 1.8 s per claim against 2 chunks on CPU. At 12 chunks × ~5 claims, plus 3 LLM calls and up to 2 reflection passes, **12 s P50 on CPU is unlikely**. No latency benchmark exists. |
| Explainability: evidence span + NLI score per verdict | **Partial** | `ClaimVerdict.nli_score` exists internally, but **`format_output` drops it** (`graph.py:132-143`), as does `ClaimVerdictResponse` (`schemas.py:78`). Evidence text is stripped on purpose (`graph.py:104-117`), so **the matched evidence span is never shown**. The API returns only a reasoning string and source metadata. |
| Reproducibility: fixed versioned corpus snapshot | **Partial** | `snapshot_date` filter (`research_agent.py:484`), `fetch_corpus.py`, manifest concept. **But the corpus isn't in the repo**, so a clone can't reproduce anything. Live PubMed fetch is off by default (`ENABLE_LIVE_FETCH=false`, `:532`), which is fine for this NFR. |
| Cost: free tiers + self-hosted NLI | **Done** | Groq via `langchain_groq`; DeBERTa local. |
| Privacy: no user identity | **Done** | `schema.sql` has no user tables. Note: `claim_ledger.query` / `query_sessions.query` store raw query text. That's allowed by the spec but worth saying in the viva. |

---

## 3. Known risk points

### 3.1 `store_session()` and `verdict["is_priority"]`: **not a bug**
`ClaimVerdict` **does** define `is_priority` (`state.py:78`). All four places that build verdicts set it (`verification_agent.py:464, 558, 738, 933`). `claim_ledger.py:265-267` also guards with `if "is_priority" in verdict`. Nothing crashes and priority isn't lost. The old report's claim that it "always defaults to False" is wrong.
Small findings nearby:
- `is_safety_miss` only counts `NOT_SUPPORTED` / `INSUFFICIENT_EVIDENCE` (`:268`). A **priority claim that is CONTRADICTED** (a wrong dosage, for example) isn't counted as a safety miss. That's debatable for the safety metric.
- `cited_chunks` isn't on `ClaimVerdict`, so the ledger always stores `[]` (`claim_ledger.py:315`).

### 3.2 Claim cache: does a hit skip NLI, and do priority claims always re-verify? **Yes in the code, but the cache never runs in the real server**
- Priority bypass: `verification_agent.py:263-265` returns `None` for any `is_priority` claim. ✔
- A hit skips NLI: hits go to `cached_verdicts` (`:774-778`); only `nli_remaining` builds NLI pairs (`:791-801`). ✔ Covered by `test_verification_cache.py` with a fake ledger.
- **But (Bug B5):** `main.py` builds the graph at step 3 (`:113`) *before* it connects the DB at step 4 (`:118`). `build_graph` grabs the ledger via `_safe_ledger()` (`graph.py:58-71`, `:257`), which returns `None` because the pool doesn't exist yet. **So the running server always has `ledger=None` and never checks the cache.** The feature only works in unit tests.
- **Also (Bug B6):** cache rules 4 (stale) and 5 (qualifier match) at `:296-313` can never fire. `find_similar_claim` doesn't `SELECT` `is_stale` or `qualifiers` and doesn't filter `WHERE is_stale = FALSE` (`claim_ledger.py:388-414`). `store_session` never writes `qualifiers` (`:283-319`). The "qualifier-checked reuse" pitched in `evaluator.py` isn't wired to the DB.
- On a cache hit, `nli_score` is set to the cached *confidence* (`:924`), so the score isn't a real NLI result.

### 3.3 What is in `data/raw/`: **nothing in the repo**
`data/` is gitignored (`.gitignore:17-18`) and absent from the clone. So:
- **Records per file: 0. WHO / ICMR / NLEM content: none. MedMCQA / MedNLI: none.**
- Neither the README nor the build script can be followed: `README.md` points to `data/raw/NOTE_TO_EXAMINER.md`, which doesn't exist, and `research_agent.py:885-901` hard-codes `data/raw/icmr_diabetes_management_2023.pdf` and `who_diabetes_2023.pdf`, which don't exist.
- **Real vs synthetic:** `scripts/fetch_corpus.py:10-14` says the v1.0 corpus "was assembled from medically-accurate reference abstracts written to represent canonical papers", with PMIDs "not individually cross-verified". In other words, at least v1.0 was **synthetic text with PMIDs attached**. The previous report (written on the author's machine) listed 27 PubMed records in 3 files and **no WHO/ICMR/NLEM**. That can't be checked from the repo.
- `who_test.pdf` (repo root) is **a 770-byte HTML page saved as `.pdf`**, a failed download. It isn't a WHO document.

### 3.4 `papers` table and live PubMed fallback: **both exist**
- `papers` table: `schema.sql:209-231` (pmid UNIQUE, origin bootstrap/live/registry, `is_retracted`). Only written by `scripts/migrate_papers.py`. **Live-fetched papers are never saved to it** (`research_agent.py:758-778` only appends to in-memory state).
- Live PubMed: `backend/retrieval/pubmed_live.py` (ESearch + EFetch, rate limiting, skips retracted papers) is called from `research_agent.py:739-780` when local evidence is thin. **Off by default.** Minor bug: `AUTHORITY_SCORES.get(p["publication_type"], 0.65)` at `:769` looks up a string in a dict keyed by `(source, type)` tuples, so live papers **always get 0.65** authority. It should call `get_authority_score("pubmed", ...)`.

### 3.5 React pages: **all 7 use the real API, none use mocks**
`ClaimExplorer` (`useClaimSearch`), `Dashboard` (`useMetrics`, `useHealth`), `Evaluation` (`useMetrics`), `MedicalQuery` (`useRunQuery`, `useSession`, `useHealth`), `SessionHistory` (`useSessions`), `SourceExplorer` (`useMetrics`), `SystemMonitor` (`useHealth`, `useSessions`). All go through `src/api/client.ts` and axios to `/api/v1`.
Caveats:
- `src/mocks/queryResponse.json` is unused dead code; nothing imports it.
- **`SystemMonitor.tsx:28-37` fakes per-service health.** DeBERTa, FAISS and Groq all show "ok" whenever `pipeline_loaded` is true. Nothing checks them individually.
- `SourceExplorer.tsx:41-43`: with no data, "mean authority" falls back to the **hard-coded tier minimum**. It shows numbers that weren't measured.
- With the backend down (the current state), every page shows errors or empty states.

### 3.6 `.env` model names: **no `.env` or `.env.example` in the repo**
The README says `cp .env.example .env`, but that file isn't there. The model names in the code:
- `llama-3.1-70b-versatile` (defaults in `settings.py:42-44`, `main.py:106-108`, all agent constructors, `graph.py:379`): **decommissioned by Groq (Jan 2025). It won't work.**
- `gemma2-9b-it` (`graph.py:333` docstring, `settings.py:31`): **decommissioned.**
- `openai/gpt-oss-20b`, `openai/gpt-oss-120b` (`main.py:93-95`, `research_agent.py:821`, `smoke_test.py`): valid Groq models.
- **Bug B7:** `main.py:92-98` checks the *gpt-oss* defaults against Groq's live model list. Then `:106-108` builds the config with *llama-3.1-70b-versatile* defaults. If `RESEARCH_MODEL` / `SYNTH_MODEL` / `CLAIM_MODEL` aren't set, the check passes and the pipeline uses a dead model.
- The old report says the author's local `.env` holds **live `GROQ_API_KEY` and `NCBI_API_KEY`**. It's gitignored (good), but rotate those keys if that file was ever shared.

### 3.7 Docker and evaluator: **files exist, but Docker wouldn't work**
- `docker-compose.yml`, `Dockerfile.backend`, `frontend/Dockerfile`, `evaluation/evaluator.py` all exist.
- `Dockerfile.backend:14` has `COPY data ./data`. **On a fresh clone the build fails** because `data/` doesn't exist.
- The `db` service mounts `schema.sql` as an init script. **It fails on `CREATE EXTENSION pgvector`** (B3); the `pgvector/pgvector` image names the extension `vector`.
- `frontend/Dockerfile` serves `dist/` from plain nginx with **no `/api` proxy** and no `VITE_API_URL` at build time. The containerised UI calls `http://<host>:3000/api/v1/...`, and nginx returns 404 for those. The Vite proxy (`vite.config.ts:17`) only works in dev.
- `backend` needs a `.env` file (`env_file`), which doesn't exist (see 3.6).
- `evaluator.py`: see FR10. It measures cache reuse, not faithfulness, and has no dataset.

---

## 4. What works end-to-end vs. in isolation

**End-to-end: nothing.** No query has gone from UI or API to a verified answer from this repo.

**Works in isolation (seen running in this audit):**
- Python dependency install (on Python 3.10/3.11 only)
- 49 unit tests: conflict resolver, evidence-strength labels, cache rules (fake ledger), ledger SQL shape (fake asyncpg), PubMed XML parsing, snapshot filter
- DeBERTa NLI scoring: correct probabilities on real pairs
- VerificationAgent `run()` with direct `asyncio.run()` (but see B4 for verdict quality)
- LangGraph graph module import
- React production build

**Written but never run (needs Groq, corpus, or DB):** query expansion, hybrid retrieval, synthesizer, claim extractor, reflection loop, ledger persistence, `/sessions`, `/claims/search`, `/metrics`, live PubMed fetch, Streamlit `frontend/app.py`.

---

## 5. Bugs found

| ID | Severity | File:line | Bug |
|---|---|---|---|
| B1 | **Critical** | `backend/agents/research_agent.py:532` (imports `:24-41`) | `os` is never imported. `ResearchAgent.__init__` throws `NameError`, so `build_graph()` fails and the API can't start. Reproduced. |
| B2 | **Critical** | `backend/api/routes.py:180-182` and `backend/agents/verification_agent.py:676` | Sync `pipeline.invoke()` on a graph with an `async` node. Under `langgraph==0.1.19` this throws `TypeError: No synchronous function provided`. Every `/query` would 500. Reproduced with a minimal graph. (`scripts/smoke_test.py:46` uses `ainvoke`, but with an incomplete state.) |
| B3 | **Critical** | `backend/db/schema.sql:13` | `CREATE EXTENSION IF NOT EXISTS pgvector;` uses the wrong name; pgvector's extension is `vector`. The schema won't install (also breaks docker-compose init). Not run here (Docker daemon off), based on pgvector's documented extension name. |
| B4 | **Critical (correctness)** | `backend/agents/verification_agent.py:480-526` | `w_entailment` / `w_contradiction` are weighted means over **all** retrieved chunks. More retrieved chunks means lower scores. Reproduced: a 0.99-entailed claim gives `NOT_SUPPORTED` 0.48 with 2 chunks and `INSUFFICIENT_EVIDENCE` 0.085 with 12. A claim with strong support *and* strong contradiction also isn't flagged as a conflict. **This undermines the project's main result.** |
| B5 | High | `backend/api/main.py:113` vs `:118`; `backend/core/graph.py:257` | The graph is built before the DB pool connects, so the verification agent gets `ledger=None`. Semantic claim reuse (FR9) never runs in the server. |
| B6 | High | `backend/db/claim_ledger.py:388-414`, `:283-319` | `find_similar_claim` doesn't select or filter `is_stale` / `qualifiers`, and `store_session` never writes `qualifiers`. Cache rules 4–5 (`verification_agent.py:296-313`) are dead code. Stale verdicts can be reused. |
| B7 | High | `backend/api/main.py:92-98` vs `:106-108`; `backend/config/settings.py:42-44` | The startup check validates gpt-oss defaults, while the config uses decommissioned `llama-3.1-70b-versatile`. With no env overrides, every LLM call fails. |
| B8 | High | `Dockerfile.backend:14`; `frontend/Dockerfile` | `COPY data` fails on a clean clone; the nginx image has no `/api` proxy. `docker compose up` doesn't give a working system. |
| B9 | Medium | `backend/core/graph.py:132-143`; `backend/api/schemas.py:78` | `nli_score` and evidence text are dropped from the response, so the Explainability NFR isn't met. |
| B10 | Medium | `backend/core/graph.py:224` (router to output) | When the reflection cap is reached, nothing marks the response "Insufficient Evidence" (FR7). |
| B11 | Medium | `verification_agent.py` resolver (`:563-645`) | FR8a counts are claim-level, not study-level. |
| B12 | Medium | `requirements.txt` | No Python version stated; fails on 3.13/3.14. `faiss-cpu` is unpinned. |
| B13 | Low | `backend/agents/research_agent.py:769` | Wrong dict lookup, so live PubMed papers always get authority 0.65. |
| B14 | Low | `backend/db/claim_ledger.py:268` | Priority claims that are CONTRADICTED aren't counted as safety misses. |
| B15 | Low | `backend/api/dependencies.py:20` / `claim_ledger.py:82,132` | Importing the module loads, and may download, the MiniLM model, even when the DB is disabled and in tools that only import. |
| B16 | Low | `backend/agents/verification_agent.py:762-765` | Pre-flagged insufficient claims are added to neither `cache_hits` nor `cache_misses`, so the observability counts don't add up. |
| B17 | Low | `backend/db/claim_ledger.py:386-414` | The "IVFFlat" and "sequential scan" branches run identical SQL; the switch does nothing. |

---

## 6. Mock / placeholder content that could embarrass you in a viva

1. **README sample output** (`README.md:13-27`): "SUPPORTED 91%", "ICMR Guidelines (2023)", specific PMIDs. **Made up.** The system has never produced this, there's no ICMR data, and B4 makes SUPPORTED at 91% close to impossible.
2. **"India-grounded" / ICMR / NLEM / MedMCQA claims** (Phase 1 §2, README "Indian-context grounding"). **No India-specific data exists in the repo.** This is the project's headline research gap.
3. **v1.0 corpus = "reference abstracts written to represent canonical papers"** with unverified PMIDs (`fetch_corpus.py:10-14`). If any demo still uses it, the citations may not match their abstracts.
4. **`who_test.pdf`**: an HTML error page named as a WHO PDF.
5. **README team section**: still `[Your Name]` / `[Teammate Name]`; refers to `.env.example`, which doesn't exist.
6. **`SystemMonitor` service health**: shows DeBERTa, FAISS and Groq as "ok" without checking them.
7. **`SourceExplorer` mean authority**: shows hard-coded tier minimums when there's no data.
8. **Evaluation page**: shows ledger totals as "evaluation". There's no benchmark, faithfulness score or latency percentile behind it.
9. **Objective 2 in the spec** ("BioBERT fine-tuned on MedNLI") contradicts §9 and §11 (DeBERTa, BioBERT deferred). Expect an examiner to ask which one is true. The code uses DeBERTa.
10. **`.hermes/plans/…` and the old status report** say features are "done" when they only work in unit tests.

---

## 7. Top 5 next tasks (ordered by risk ÷ effort)

1. **Unblock the runtime (≈1 hour).** Add `import os` (B1). Switch `routes.py` to `await pipeline.ainvoke(state)`, or make the verification node sync (B2). Fix `CREATE EXTENSION vector` (B3). Make every model default the same valid Groq model (B7). Connect the DB *before* building the graph (B5). Add **one integration test** that builds the graph with stub LLMs and a tiny index and calls `invoke`/`ainvoke`. That test would have caught B1 and B2.
2. **Fix the verdict aggregation (B4) (half a day).** Score each claim on its best or top-k chunks (for example, max entailment and max contradiction across chunks, authority-weighted). Flag "Evidence Inconclusive" when one claim has both strong support and strong contradiction (FR8/FR8a). Re-run the §1.6 checks as regression tests.
3. **Ship a real, versioned corpus (1–2 days).** Run `fetch_corpus.py` for real PMIDs. Add at least one real WHO and one real ICMR guideline PDF. Check a small `data/` snapshot (or a download script with checksums) into the repo. Build `data/indices/`. Delete `who_test.pdf`. Without this, "India-grounded" can't be defended.
4. **Build FR10 for real (2–3 days).** A fixed benchmark file (~50–100 hand-reviewed questions, including a MedMCQA India slice) and a runner that calls the pipeline. Report claim faithfulness, contradiction-detection rate, safety-critical miss rate, precision@k, and P50/P95 latency. Point `Evaluation.tsx` at its output.
5. **Make the demo reproducible (≈half a day).** Add `.env.example` with valid models, state Python 3.10/3.11 in the README and `requirements.txt`, remove `COPY data` (or mount a volume), add an nginx `/api` proxy, and wire `is_stale`/`qualifiers` through the ledger (B6). Return `nli_score` and the matched evidence span in the API (B9).

---

*Commands used (from `VeriMed-X/`):*
`python -m uv venv --python 3.11 .venv` · `uv pip install -r requirements.txt` · `.venv/Scripts/python -m pytest` · `py_compile` loop over `backend evaluation scripts tests frontend` · `npm ci && npm run build` (in `frontend/`) · ad-hoc scripts for the graph build, index load, async-node invoke, and DeBERTa verification shown in §1.

---

## 8. Fixes applied and measured results (2026-12-09)

### 8.1 What was changed

| Bug | Fix | Where |
|---|---|---|
| B1 | `import os` | `research_agent.py` |
| B2 | API uses `await pipeline.ainvoke(state)`; thread pool removed | `routes.py` |
| B3 | `CREATE EXTENSION vector`; verdict CHECK allows `EVIDENCE_INCONCLUSIVE` | `schema.sql` |
| B4 | **New aggregation.** Authority-weighted mean over supporting/contradicting chunks only. Support ≥ 2× contradiction authority → SUPPORTED; reverse → CONTRADICTED; otherwise **EVIDENCE_INCONCLUSIVE** (FR8a). | `verification_agent.py` `_verify_single_claim` |
| B5 | DB connects before the graph is built, so the ledger is wired | `main.py` |
| B7 | All model defaults are valid Groq models (gpt-oss-20b / 120b) | `settings.py`, `main.py`, `graph.py` |
| B9 | API returns `nli_score`, `is_priority`, and a 300-char evidence **excerpt**; UI shows them | `graph.py`, `schemas.py`, frontend `ClaimCard` |
| B11 | Conflict resolver also reports **distinct supporting/contradicting sources** | `verification_agent.py` `_resolve_conflicts` |
| B12 | Python 3.10/3.11 noted; `httpx<0.28` pinned (groq 0.9 crashes on httpx 0.28+) | `requirements.txt` |
| B13 | Live PubMed authority uses `get_authority_score` | `research_agent.py` |
| new | Guideline PDF paths matched the shipped files (`icmr_…_2018.pdf`, `who_…_2020.pdf`) | `research_agent.py` |

**New bugs found during evaluation, and fixed:**

| ID | Problem | Fix |
|---|---|---|
| B18 | **Retrieval ranked by authority, not relevance.** WHO/ICMR chunks pushed relevant papers out; the warfarin question never saw the warfarin meta-analysis. | Reciprocal-rank fusion across sub-queries; rank = relevance × (0.5 + 0.5·authority). PubMed share of evidence 9% → 55%. |
| B19 | **"Evidence gap" sentences verified as medical claims.** "X is not described in the retrieved evidence" came back CONTRADICTED (16 of 27 contradictions). | `_is_evidence_gap()` marks them INSUFFICIENT before NLI. |
| B20 | **Off-topic chunks contradict.** DeBERTa gives contradiction ≈1.0 to unrelated pairs (a digoxin chunk vs an allopurinol claim). | A chunk only counts against a claim if it shares ≥ 30% of the claim's content words; contradiction threshold 0.80. |
| B21 | **Attribution phrasing hides support.** "The WHO guideline lists eGFR<30 as a contraindication" scored entailment 0.08 against the exact WHO passage (1.00 without the lead-in). | `nli_hypothesis()` strips source lead-ins/trailers before NLI (clinical qualifiers kept; tested). |
| B22 | **Priority flag fired on almost everything** (substring keywords, broad LLM rule): 52/81 claims. | Word-boundary safety pattern (dose, contraindication, interaction, toxicity); narrowed prompt rule. |
| B23 | **NLI too slow:** every claim × all 12 chunks. | Each claim is scored only against its cited chunks plus the most similar ones (max 5, `NLI_MAX_CHUNKS_PER_CLAIM`); length-sorted batching; NLI off the event loop. |

Tests: **49 → 100 passing**, including a compiled-graph `ainvoke` test (would have caught B1/B2), the B4 reproduction, and regression tests for B18–B23. `npm run build` passes.

### 8.2 End-to-end benchmark (12 questions, real pipeline, real Groq + DeBERTa, no DB)

`python -m evaluation.run_e2e` → `evaluation/results/*.json`. Same 12 questions (`evaluation/benchmark_v0.json`) in every run.

| Metric | Before fixes | + verdict fix (B1–B7) | + gap & threshold (B19) | **All fixes** |
|---|---|---|---|---|
| Queries OK | 12/12* | 12/12 | 12/12 | **12/12** |
| Claims | 81 | 129 | 141 | 129 |
| SUPPORTED | 0 (0%) | 40 (31%) | 48 (34%) | **69 (53.5%)** |
| CONTRADICTED | 0 | 27 | 22 | **2** |
| EVIDENCE_INCONCLUSIVE | – | 6 | 10 | 7 |
| Questions behaving as expected | 1/12 | 8/12 | 10/12 | **11/12** |
| Priority claims / unsupported | 52 / 52 | 25 / 2 | 39 / 6 | 33 / 4 |
| Queries forced into reflection | 12/12 | 5/12 | 3/12 | 3/12 |
| Latency P50 / P95 | 208 s / 302 s | 56 s / 133 s | 66 s / 294 s† | **25 s / 51 s** |
| Evidence mix PubMed : WHO : ICMR | 37 : 107 : 48 | 14 : 109 : 41 | 88 : 27 : 41 | 86 : 28 : 42 |

\* The "before" run used shims for B1/B2 so it could run at all; the shipped code crashed. † Run overlapped with the verifier benchmark on the same CPU.
Files: `before_fix.json`, `after_verdict_fix.json`, `after_gap_threshold_fix.json`, `after_all_fixes.json`.

**What's left in the final run:**
- Q05 (diagnostic cut-offs) produced the 2 CONTRADICTED. Both were correct claims ending "…according to the ICMR Guidelines". Trailing-attribution stripping was added *after* this run. Measured directly, those claims now score entailment 0.96. A WHO chunk on HbA1c *treatment targets* (<7.0%) still contradicts at 0.96, so they now come out **INCONCLUSIVE**, not CONTRADICTED. DeBERTa confuses "target" and "diagnostic cut-off" numbers; this is a model limitation worth saying in the viva.
- About 37% of claims are INSUFFICIENT. Most are legitimately outside the 41-paper corpus (e.g. symptoms of digoxin toxicity: the abstract doesn't list them).

### 8.3 Verifier accuracy on labelled claims (FR10)

`python -m evaluation.eval_verifier` → `evaluation/results/verifier_*.json`. 50 claims in `evaluation/claims_gold_v1.json`: 23 SUPPORTED, 15 CONTRADICTED, 12 INSUFFICIENT. Each has the corpus quote it was labelled from; INSUFFICIENT topics were checked absent by keyword search over all 292 chunks. Each claim runs through real hybrid retrieval + DeBERTa, with no LLM involved (deterministic, free).

| Config | Accuracy | Macro-F1 | Contradiction detection | False contradiction | Dangerous accept | Safety-critical miss | Retrieval hit@12 | NLI time / claim |
|---|---|---|---|---|---|---|---|---|
| All 12 chunks | 0.82 | 0.87 | 0.87 | 0.00 | 0.07 | 0.08 | 0.95 | 4.3 s |
| **Pruned (default, 5 chunks)** | **0.84** | **0.87** | **0.93** | **0.00** | **0.04** | **0.00** | 0.95 | **1.8 s** |
| Pruned + int8 quantised | 0.24 | 0.13 | 0.00 | 0.00 | 0.00 | 0.00 | 0.95 | 2.7 s |

- *Dangerous accept* = a CONTRADICTED or INSUFFICIENT claim verified as SUPPORTED. The one remaining case is I12 (ivermectin/scabies), entailed 0.91 by an unrelated WHO foot-care passage.
- **int8 quantisation destroys DeBERTa's outputs.** Every claim comes out neutral. It is off by default (`NLI_QUANTIZE=false`); don't enable it.
- Remaining misses: 4 true claims → INSUFFICIENT (NLI recall on numeric/table text), 3 → INCONCLUSIVE.
- **Caveat for the viva:** labels are author-curated, not clinician-reviewed, and n=50. Get a clinician to sign off before calling this "clinical accuracy".

### 8.4 Still open

| Item | Status |
|---|---|
| Latency P50 < 12 s | **25 s.** About 10–15 s is the three Groq calls, ~5–10 s NLI. Next steps: a GPU for NLI, or skip the query-expansion LLM call. |
| B6 ledger stale/qualifier reuse, B14–B17 | Not fixed. **Postgres / claim ledger never tested** (local DB rejects the `.env` password). |
| B8 Docker (`COPY data`, no nginx `/api` proxy) | Not fixed. |
| B10 explicit "Insufficient Evidence" terminal state after 2 reflections | Not fixed. |
| `Evaluation.tsx` | Still shows DB totals. Should read `evaluation/results/*.json`. |
| Gold set | Expand to ~100 claims including India-specific (ICMR) items; clinician review. |
| `.env` | Holds live GROQ and NCBI keys. Rotate them if `data.zip` was shared. |
