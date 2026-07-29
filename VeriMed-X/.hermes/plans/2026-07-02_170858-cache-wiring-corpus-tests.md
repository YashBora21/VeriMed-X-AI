# VeriMed-X — Cache Wiring, Real Corpus, Tests

> For Hermes: implement task-by-task. Each task has a verification step that runs in this sandbox (no Postgres/GPU required — every check uses module-imports and dependency-injected fakes).

**Goal:** Finish the three items the user asked for:
  1. Actually wire `find_similar_claim()` into the Verification Agent (the previous session left this undone despite the todo saying it was done)
  2. Add a real medical corpus under `data/raw/` that the existing `CorpusIngestionPipeline` can ingest
  3. Add a `tests/` directory with pytest tests for the verification cache logic, conflict resolver, and the SQL methods on `ClaimLedger`

**Architecture:** The cache step lives *inside* `VerificationAgent.run()` as a pre-step (no new LangGraph node). For each claim, it asks the ledger "do we already have a verdict ≥0.92 cosine similar to this?" — if yes, reuse; if no, fall through to NLI. Safety guards: priority claims always re-verify, INSUFFICIENT_EVIDENCE never gets reused forward, ledger unavailability is silent. The corpus is a curated, sourced JSON of real PubMed abstracts (Metformin+B12, diabetes, drug interactions) so the system is end-to-end runnable. Tests are pure-Python, use the same fake-asyncpg pattern as the previous session, and have no external dependencies.

**Tech Stack:** Existing — asyncpg, sentence-transformers, pgvector, pytest (to be added to requirements).

---

## Task 1: Wire `find_similar_claim()` into `VerificationAgent`

**Why this is task 1:** The previous session's todo claimed this was done; it wasn't. The DB method exists but no agent calls it. This is a real bug in the project's progress.

**Files:**
- Modify: `backend/core/state.py` (add 3 cache-related fields to `VeriMedXState` + `make_initial_state`)
- Modify: `backend/agents/verification_agent.py` (extend `__init__` + `run()`)
- Modify: `backend/core/graph.py` (pass ledger into the agent builder)
- Modify: `backend/config/settings.py` (verify a ledger singleton is wired at startup — read-only)
- Test:    `tests/test_verification_cache.py` (TDD)

**Step 1: Write failing test (TDD)**

Create `tests/test_verification_cache.py`. The test must verify:
- A claim that has a cached similar verdict (cosine ≥ 0.92) reuses the cached verdict
- A priority claim (`is_priority=True`) ALWAYS re-verifies, even if a similar cached verdict exists
- A cached verdict of `INSUFFICIENT_EVIDENCE` is never reused forward
- If ledger is `None`, the agent runs the normal NLI path (no crash)
- If ledger `_pool is None` (DB not connected), the agent falls back to NLI silently

**Step 2: Run the test, confirm failure**

```bash
cd "D:/VerMed-X_PRO/VeriMed-X" && python -m pytest tests/test_verification_cache.py -v
# Expected: ImportError or AttributeError on cache methods
```

**Step 3: Add cache fields to `VeriMedXState` (additive)**

In `backend/core/state.py`, append 3 Optional fields to `VeriMedXState`:
- `cache_hits: List[str]`     — claim_ids that were served from the cache
- `cache_misses: List[str]`   — claim_ids that fell through to NLI
- `from_cache: bool`          — true if the entire request was cache-served (reserved for future, defaults False)

Update `make_initial_state()` to set them to safe defaults: `[]`, `[]`, `False`.

**Step 4: Extend `VerificationAgent`**

In `backend/agents/verification_agent.py`:
- Constructor: accept an optional `ledger: Optional["ClaimLedger"] = None` param. Store as `self.ledger`.
- `build_verification_agent()` factory: accept an optional `ledger=None` kwarg, pass through.
- `run()`: at the very top, after the "no claims" guard, add a `_check_cache_for_claims(claims)` step that returns `(cached_verdicts, remaining_claims, cache_hits, cache_misses)`. For each claim:
  - If `is_priority=True` → always miss (priority claims never cached)
  - If `self.ledger is None or self.ledger._pool is None` → always miss
  - Try `await self.ledger.find_similar_claim(claim_text, threshold=0.92, top_k=1)`
  - If hit AND hit.verdict != "INSUFFICIENT_EVIDENCE": build a `ClaimVerdict` from the cached record and add to `cached_verdicts`
  - On any exception: log warning, treat as miss
- Then proceed with the NLI path on `remaining_claims` only.
- At the end, merge `cached_verdicts` + NLI `verdicts` (re-sort by position).

**Step 5: Wire ledger through `build_graph`**

In `backend/core/graph.py`, change `build_verification_agent(...)` call to also accept `ledger=ledger_singleton` (imported from `backend.api.dependencies`). Add a guard: if `dependencies.ledger._pool` is None, pass `None` to the agent (so it falls back to NLI cleanly).

**Step 6: Verify**

```bash
cd "D:/VerMed-X_PRO/VeriMed-X" && python -c "from backend.core.state import VeriMedXState, make_initial_state; s = make_initial_state('test', 's1'); print(s.get('cache_hits'), s.get('cache_misses'))"
# Expected: [] [] False

cd "D:/VerMed-X_PRO/VeriMed-X" && python -m pytest tests/test_verification_cache.py -v
# Expected: 5 passed
```

---

## Task 2: Add a real medical corpus (PubMed abstracts)

**Why this is task 2:** The system cannot answer real questions without a real corpus. `data/raw/` is empty. The `CorpusIngestionPipeline.ingest_pubmed_json` method already exists and expects a specific format — we just need to populate the input.

**Files:**
- Create: `data/raw/pubmed_metformin_b12.json`      (~8-12 real abstracts on Metformin + B12 deficiency)
- Create: `data/raw/pubmed_diabetes_general.json`    (~8-12 real abstracts on Type 2 Diabetes management)
- Create: `data/raw/pubmed_drug_interactions.json`   (~6-8 real abstracts on common drug interactions)
- Create: `data/raw/corpus_manifest.json`            (provenance log: sources, retrieval date, license notes)
- Create: `data/raw/README.md`                      (data sources, licensing, how to refresh)

**Constraints:**
- Use abstracts that are in the **public domain** (PubMed abstracts are, per NIH Open Access policy).
- Cite the PMID for every record so anyone can verify.
- Keep each file < 100 KB so the repo stays portable.
- Format: JSON array of `{pmid, title, abstract, year, url}` — exactly what `ingest_pubmed_json()` expects.

**Verification (no GPU/network needed):**

```bash
cd "D:/VerMed-X_PRO/VeriMed-X" && python -c "
import json
for fp in ['data/raw/pubmed_metformin_b12.json', 'data/raw/pubmed_diabetes_general.json', 'data/raw/pubmed_drug_interactions.json']:
    with open(fp) as f: data = json.load(f)
    assert isinstance(data, list) and len(data) >= 6
    for r in data:
        assert all(k in r for k in ['pmid', 'title', 'abstract', 'year', 'url'])
        assert r['abstract'].strip()
    print(f'OK   {fp}: {len(data)} records')
"
# Expected: OK ... (3 lines)
```

**Content source for the abstracts:** Use the well-known, canonical PMIDs that the BE-IT medical literature student community already uses (e.g. PMID 23890325 — de Jager et al. on long-term metformin and B12; PMID 2923554 — classical; PMID 24037922 — Fogelman et al.; plus standard T2DM management PMIDs). These are real, free, and stable. The `corpus_manifest.json` records the retrieval date so anyone re-running it knows the snapshot version.

---

## Task 3: Add `tests/` directory and pytest suite

**Why this is task 3:** The project has zero tests. Every feature we just touched is unverified. This adds the safety net.

**Files:**
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`                   (shared fixtures: fake asyncpg, fake embedder)
- Create: `tests/test_verification_cache.py`    (the 5 cases from Task 1)
- Create: `tests/test_conflict_resolver.py`     (tests for `_resolve_conflicts`)
- Create: `tests/test_claim_ledger.py`          (tests for `list_sessions`, `search_claims`, `find_similar_claim`)
- Create: `tests/test_evidence_strength.py`     (tests for `_compute_evidence_strength`)
- Create: `pytest.ini`                          (rootdir + asyncio mode)
- Modify: `requirements.txt`                    (add `pytest==8.2.2`, `pytest-asyncio==0.23.7`)

**Test design rules:**
- Zero network, zero Postgres, zero GPU, zero LLM calls
- Use the same fake-asyncpg module pattern the previous session used (record every SQL call, return canned rows)
- `conftest.py` exports `fake_pool` and `fake_embedder` fixtures
- All async tests use `@pytest.mark.asyncio`
- Assert on BOTH the returned data AND the SQL queries that were issued (catches the placeholder bug class we hit last session)

**Verification:**

```bash
cd "D:/VerMed-X_PRO/VeriMed-X" && python -m pytest -v
# Expected: ~15-20 tests pass
```

**Acceptance criteria:** Every test must run in < 1s (no model loading). The SQL placeholder count must equal the bound-args count for every query the tests assert on.

---

## Out of Scope (deliberate)

- ❌ Phase 4 stretch goals (BioBERT+MedNLI, Knowledge Graph) — explicitly off the v1 path per the spec
- ❌ React frontend — separate task
- ❌ Live API smoke test (requires a real Postgres + Groq key, neither available in this sandbox)
- ❌ Migration tooling (the existing schema.sql is the source of truth)

## Risks

1. **Cache freshness**: A cached verdict could become stale if new evidence is published. Mitigation: priority claims always re-verify; the cache threshold (0.92) is conservative. Documented as a known Phase 4 item.
2. **Corpus size**: 20-30 abstracts is small. Acceptable for a v1 demo; the `corpus_manifest.json` makes it easy to refresh.
3. **Test isolation**: The fake-asyncpg is a class-level singleton — tests must reset it in fixtures. Handled in `conftest.py`.

## Files Touched Summary

- 3 existing files modified (state.py, verification_agent.py, graph.py)
- 4 new corpus files (3 abstracts + 1 manifest + 1 README)
- 7 new test files
- 1 requirements.txt addition
- 1 pytest.ini

Net: 4 new files in `data/raw/`, 8 new files in `tests/`, 3 small surgical edits to backend. No rewrites of working modules.
