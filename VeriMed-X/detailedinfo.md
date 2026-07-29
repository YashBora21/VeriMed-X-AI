# VeriMed-X
### Trustworthy Multi-Agent Medical Literature Verification with Claim-Level Evidence Grounding

**Status:** Phase 1 — Frozen (v2, final)
**Author:** Yash Bora | B.E. IT, PVG's COET, Pune (Batch 2023–2027)

---

## 1. Problem Statement

Existing medical AI systems (OpenEvidence, Vera Health, Glass Health) provide citation-linked answers to clinical questions, but linking a source does not guarantee that every individual claim in the generated answer is actually entailed by that source — leaving silent, confidently-stated, unverified claims (dosages, contraindications, drug interactions) in clinically-used outputs.

## 2. Research Gap

- Commercial medical AI products perform **citation linking**, not **claim-level entailment verification**. A citation proves a source was retrieved; it does not prove the specific claim is supported by that source.
- Prior research (MedRAGChecker, Jan 2026, arXiv:2601.06519) introduced claim-level NLI + knowledge-graph verification, but as an **offline evaluation/diagnostic framework** — not a deployed, user-facing system.
- A Feb 2026 medRxiv study (Representation Before Retrieval) found naive RAG can *increase* unsupported-claim rates from 5.0% to 43.6% (8.7×) versus baseline — proving citation-grounding alone is insufficient and can actively mislead.
- No existing system reports faithfulness/precision metrics against an **India-origin medical knowledge base** (MedMCQA: AIIMS/NEET-PG derived).

**VeriMed-X's contribution:** extends offline claim-verification research into a deployed, India-grounded system with user-facing confidence scoring and explicit handling of contradictory evidence — none of which appear together in any cited prior work or commercial product.

## 3. Objectives

1. Build a 4-agent pipeline (Research → Synthesizer → Claim Extractor → Verification) that answers medical literature questions with per-claim entailment verdicts.
2. Achieve claim-level verification using a BioBERT model fine-tuned on MedNLI.
3. Surface contradictory evidence explicitly rather than forcing a single fluent answer.
4. Evaluate faithfulness/precision against a fixed benchmark, including an India-context slice derived from MedMCQA.
5. Deploy as a live, queryable system (not an offline evaluation script).

## 4. Scope (MVP — Frozen)

**In scope:**
- Input: a single clinical/medical question (e.g., "Can Metformin cause Vitamin B12 deficiency?")
- Output: the answer decomposed into discrete claims, each labeled SUPPORTED / NOT SUPPORTED / CONTRADICTED, with confidence score and traceable evidence (paper/PMID, source type).
- "Evidence Inconclusive" as a valid, explicit output state when sources disagree.

**Explicitly out of scope (do not build):**
- ❌ Hospital management system
- ❌ Disease prediction
- ❌ Patient-specific diagnosis
- ❌ Prescription generation
- ❌ General-purpose medical chatbot

## 5. Functional Requirements

| ID | Requirement |
|---|---|
| FR1 | Accept a natural-language medical question as input |
| FR2 | Research Agent retrieves top-k relevant papers/guidelines via hybrid (dense + BM25) search |
| FR3 | Synthesizer Agent produces a draft long-form answer grounded in retrieved evidence |
| FR4 | Claim Extractor decomposes the draft answer into atomic, independently-verifiable claims |
| FR5 | Verification Agent runs NLI entailment per claim against evidence → Entailed / Contradicted / Neutral |
| FR6 | Each claim is tagged with confidence score, source type (paper vs. guideline), and citation (PMID/source ID) |
| FR7 | Bounded reflection loop (max 2 passes): re-run retrieval/verification once if confidence is low, then stop and report "Insufficient Evidence" rather than force convergence |
| FR8 | Contradictory evidence across sources is shown explicitly, not collapsed into one verdict |
| FR8a | **Evidence Conflict Resolver:** when sources disagree, output a structured breakdown — count of supporting vs. contradicting studies, an evidence-strength label (Weak/Moderate/Strong), and a final verdict of `Evidence Inconclusive` where warranted, rather than silently picking one side |
| FR9 | Verified claims persisted in a **claim ledger** with schema: `claim_id, claim_text, evidence, source, source_type, authority_score, nli_score, confidence, verdict, contradicting_claims, timestamp` — enabling claim reuse via semantic similarity search (not exact-string match) so re-phrased questions hit cached verdicts |
| FR10 | Evaluation dashboard reporting faithfulness/precision across a fixed benchmark query set |

## 6. Non-Functional Requirements

- **Safety:** unverified claims must never be visually indistinguishable from verified ones.
- **Latency:** target P50 < 12s (verification adds a pass beyond the Sports RAG baseline of 7.8s P50).
- **Explainability:** every verdict shows the matched evidence span and NLI score — no black-box labels.
- **Reproducibility:** fixed, versioned corpus snapshot; no live uncontrolled crawling.
- **Cost:** runs on free/cheap tiers (Groq/Gemini for generation, self-hosted BioBERT for verification) — no unsustainable recurring spend.
- **Privacy:** no user-personalization memory; claim ledger stores claims/evidence/verdicts only, not user identity or query history tied to a person.

## 7. Data Sources

| Source | Contains | Authority Tier |
|---|---|---|
| PubMed | Research papers, abstracts, clinical studies | Tier 1 — primary evidence |
| WHO | Guidelines, disease reports | Tier 2 — authoritative guideline |
| ICMR (Indian Council of Medical Research) | Indian clinical guidelines and recommendations | Tier 3 — authoritative guideline, India-context |
| Review articles | Secondary synthesis of primary literature | Tier 4 — supporting context |
| MedMCQA | 194K+ medical MCQs from AIIMS/NEET-PG, 21 subjects, 2.4K topics | Evaluation benchmark, India-context query set |
| MedNLI | 14,049 clinician-annotated entailment/contradiction/neutral pairs (MIMIC-III derived) | Used for verifier evaluation; not used to fine-tune in v1 (see §9) |

**Implementation note:** all sources are ingested into **one unified hybrid index**, not four separate retrieval pipelines. Every chunk carries metadata `{source_type, authority_score}` (e.g. WHO guideline → 0.98, single observational paper → lower). The Verification Agent uses `authority_score` as a weighting/display feature when scoring and surfacing evidence — this keeps the tiering as a metadata/ranking concern, not a 4x ingestion-engineering cost.

## 8. Agent Architecture (4 Agents + Bounded Reflection Loop)

```
                         User
                          |
                   Research Agent
              (Hybrid Retrieval: Dense + BM25)
                          |
                    Top-k Evidence
              (tagged: paper | guideline)
                          |
                   Synthesizer Agent
                          |
                     Draft Answer
                          |
                  Claim Extractor Agent
                          |
              Claim 1 | Claim 2 | Claim 3 ...
                          |
                 Verification Agent
       (DeBERTa-v3-MNLI: Entailed / Contradicted / Neutral)
                          |
              confidence < threshold?
               /                    \
             YES                     NO
              |                       |
   Reflection Loop (max 2 passes)   Final Verified Answer
   re-run Research + Verification     (with per-claim verdicts,
              |                        confidence, citations)
       still < threshold?
              |
   Output: "Insufficient Evidence"
   (explicit, valid terminal state)
```

Reflection is implemented as a **bounded control-loop inside the orchestrator**, not a 5th independently-prompted agent — keeping the system at a clean 4-agent architecture while still demonstrating self-correction.

## 9. Tech Stack (proposed — finalized in Phase 2)

- **Orchestration:** LangGraph (state machine, supports the conditional reflection loop)
- **LLMs:** Groq/Gemini for Research + Synthesizer agents (reusing Sports RAG setup)
- **Retrieval:** FAISS (dense) + BM25 (sparse) hybrid, reciprocal rank fusion — reused/extended from Sports RAG
- **NLI Verifier (v1):** off-the-shelf `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (pretrained across MNLI + FEVER + ANLI — closer to fact-verification than vanilla MNLI). No fine-tuning in v1: avoids GPU/dataset-cleaning/hyperparameter risk for a mechanism that is not the project's core innovation. BioBERT + MedNLI fine-tuning is deferred to Phase 4 as a research extension (see §11).
- **Database:** PostgreSQL (claim ledger), vector store for evidence embeddings
- **Backend:** FastAPI
- **Frontend:** Streamlit (MVP) → React (if time allows)
- **Deployment:** Docker, Hugging Face Spaces (consistent with Sports RAG deployment)

## 10. Evaluation Metrics

- **Claim-level faithfulness/precision** (FActScore-style: % of generated claims entailed by evidence)
- **Contradiction-detection rate** (does the system correctly flag genuinely conflicting evidence as "Evidence Inconclusive"?)
- **Safety-critical miss rate** (unsupported claims specifically about dosage/contraindication/interaction — the highest-stakes error category)
- **Retrieval quality** (precision@k on the MedMCQA-derived query subset)
- **Latency** (P50/P95 end-to-end)
- Benchmarked against a fixed, versioned, manually-reviewed query set — avoiding the under-annotation problem documented in RAGTruth-Enhance (original RAGTruth labels missed ~1.68× of real hallucination cases).

## 11. Phase 4 — Stretch Goals (explicitly NOT on the v1 critical path)

These are real, valuable extensions — deliberately deferred so they don't put MVP completion at risk. Both are designed to be **additive layers on top of data v1 already produces**, not new core pipeline components.

- **BioBERT + MedNLI fine-tuning:** once the off-the-shelf DeBERTa-v3 verifier is working end-to-end and evaluated, fine-tune BioBERT on MedNLI and A/B compare against the v1 verifier. This becomes a clean "research extension" section in the final report — before/after numbers, not a v1 dependency.
- **Medical Knowledge Graph:** rather than a 5th live agent doing graph extraction in the request path, derive the graph **from the claim ledger** (which already stores claim, evidence, confidence, contradicting_claims) via an offline/on-demand job — e.g. `Drug —causes→ Effect —supported_by→ Study (confidence: 0.94)` using NetworkX (+ visualization), upgrading to Neo4j only if time allows. Same demo impact, zero critical-path risk.

## 12. Freeze Discipline

Phase 1 is now frozen at v2. No further requirement changes before Phase 2 begins — scope changes after this point go into the Phase 4 stretch-goal list above, not into the v1 plan.

---

*End of Phase 1. Proceeding to Phase 2: LangGraph workflow design, state schema, agent prompts, memory/claim-ledger schema, verification pipeline detail, and production folder structure.*




