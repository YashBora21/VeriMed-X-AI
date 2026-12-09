"""
VeriMed-X — Research Agent
===========================
LangGraph Node: research_node

Responsibility:
  Given a medical question, retrieve the top-k most relevant evidence
  chunks from the hybrid FAISS + BM25 index, scored and ranked by
  source authority.

Pipeline inside this agent:
  1. Query expansion  — LLM generates 4–6 targeted sub-queries
  2. Hybrid retrieval — FAISS (dense) + BM25 (sparse) via RRF fusion
  3. Fusion + dedup   — reciprocal-rank fusion across sub-queries
  4. Authority scoring — attach tier-based confidence weight per chunk
  5. Ranking          — fused relevance × (0.5 + 0.5·authority), top-k

Design decisions documented inline. Read the comments — they are
written for your viva and your research paper Methods section.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import uuid
from pathlib import Path
from typing import List, Optional

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.retrievers import EnsembleRetriever
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.core.state import EvidenceChunk, VeriMedXState

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# 1. AUTHORITY SCORE TABLE
# ─────────────────────────────────────────────────────────────────
#
# Maps (source_key, publication_type) → authority_score (0.0–1.0).
#
# Why this matters: a WHO guideline recommending a dosage carries
# more evidentiary weight than a single observational study. This
# score is later used by the Verification Agent to weight NLI
# verdicts — a claim SUPPORTED by a Tier-1 RCT gets a higher
# final confidence than one supported only by a Tier-4 review.
#
# Score rationale follows Evidence-Based Medicine hierarchy:
# Systematic reviews > RCTs > Cohort > Expert guidelines > Reviews
#
AUTHORITY_SCORES: dict[tuple[str, str], float] = {
    # ── Tier 1: Primary peer-reviewed evidence ─────────────────────
    ("pubmed", "systematic_review"):     0.95,
    ("pubmed", "meta_analysis"):         0.95,
    ("pubmed", "rct"):                   0.92,
    ("pubmed", "clinical_trial"):        0.90,
    ("pubmed", "cohort_study"):          0.85,
    ("pubmed", "observational"):         0.82,
    ("pubmed", "cross_sectional"):       0.78,
    ("pubmed", "case_series"):           0.72,
    ("pubmed", "case_report"):           0.65,
    ("pubmed", "paper"):                 0.80,   # fallback for unclassified PubMed

    # ── Tier 2: Global authoritative clinical guidelines ────────────
    ("who", "guideline"):                0.90,
    ("who", "report"):                   0.87,
    ("who", "technical_report"):         0.85,

    # ── Tier 3: India-specific authoritative guidelines ─────────────
    # Key differentiator vs. all commercial competitors (OpenEvidence,
    # Vera Health): none of them surface Indian guideline authority.
    ("icmr", "guideline"):               0.87,
    ("icmr", "report"):                  0.85,
    ("icmr", "advisory"):                0.83,
    ("aiims", "protocol"):               0.85,
    ("aiims", "guideline"):              0.85,
    ("nlem", "formulary"):               0.88,   # National List of Essential Medicines

    # ── Tier 4: Secondary / review literature ───────────────────────
    ("review", "systematic_review"):     0.70,
    ("review", "narrative_review"):      0.62,
    ("review", "scoping_review"):        0.65,
    ("textbook", "chapter"):             0.60,

    # ── Fallback ────────────────────────────────────────────────────
    ("other", "other"):                  0.50,
}


# Reciprocal-rank-fusion constant (standard value from Cormack et al., 2009).
RRF_K = 60


def get_authority_score(source: str, pub_type: str) -> float:
    """
    Look up the authority score for a (source, publication_type) pair.
    Falls back to the source's generic "paper" score, then to 0.50.

    Args:
        source:   Internal source key, e.g. "pubmed", "who", "icmr"
        pub_type: Publication type from document metadata

    Returns:
        float in [0.50, 0.95]
    """
    s = source.lower().strip()
    p = pub_type.lower().strip().replace(" ", "_").replace("-", "_")

    return (
        AUTHORITY_SCORES.get((s, p))
        or AUTHORITY_SCORES.get((s, "paper"))
        or AUTHORITY_SCORES.get((s, "guideline"))
        or 0.50
    )


# ─────────────────────────────────────────────────────────────────
# 2. SYSTEM PROMPT — Query Expansion LLM Call
# ─────────────────────────────────────────────────────────────────
#
# The Research Agent does NOT answer the question. Its only job is
# to generate search queries. This is a crucial design decision:
# separating retrieval intent from answer generation prevents the
# LLM from hallucinating answers at the retrieval stage.
#
RESEARCH_SYSTEM_PROMPT = """\
You are a medical research query specialist operating inside VeriMed-X, \
a hallucination-audited medical literature synthesis system.

YOUR ONLY TASK: Given a medical question, generate 4–6 precise search \
queries to retrieve the best-matching evidence from a hybrid index of \
PubMed papers, WHO guidelines, ICMR guidelines, and review articles.

QUERY DESIGN RULES:
1. Use generic drug/compound names only — NEVER brand names.
   ✓ "metformin"   ✗ "Glucophage"
   ✓ "atorvastatin"  ✗ "Lipitor"

2. Cover at least these angles:
   • Mechanism of action (biochemical pathway level)
   • Clinical evidence (RCT / cohort / observational studies)
   • Indian-specific context (ICMR, AIIMS, NEET-PG, India population data)
   • Monitoring / dosage / adverse effects (if the question involves these)

3. Keep each query 5–10 words. Dense, keyword-heavy. This is for a \
   search engine, not for a chatbot.

4. Do NOT include your own medical knowledge in the queries. You are \
   generating retrieval instructions, not medical answers.

5. On reflection passes (when told reflection_count > 0), broaden scope: \
   add "systematic review", "meta-analysis", and population-specific terms.

OUTPUT FORMAT: Return ONLY valid JSON. No preamble. No explanation. \
No markdown code fences. The output will be machine-parsed.

{
  "queries": [
    {
      "text": "metformin serum vitamin B12 deficiency mechanism",
      "focus": "mechanism",
      "preferred_source": "pubmed"
    },
    {
      "text": "biguanide intrinsic factor ileal absorption cobalamin",
      "focus": "mechanism",
      "preferred_source": "pubmed"
    },
    {
      "text": "long-term metformin B12 deficiency risk type 2 diabetes RCT",
      "focus": "clinical_evidence",
      "preferred_source": "pubmed"
    },
    {
      "text": "ICMR guidelines metformin B12 monitoring India diabetes",
      "focus": "indian_guidelines",
      "preferred_source": "icmr"
    },
    {
      "text": "metformin neuropathy peripheral B12 supplementation",
      "focus": "adverse_effects",
      "preferred_source": "pubmed"
    }
  ]
}
"""


# ─────────────────────────────────────────────────────────────────
# 3. CORPUS INGESTION PIPELINE
# ─────────────────────────────────────────────────────────────────
#
# Run this ONCE to build the indices. The resulting FAISS index and
# BM25 pickle are then loaded at app startup by build_hybrid_retriever().
#
# Chunk size rationale:
# - 512 tokens ≈ 380 words — large enough to contain a full claim
#   plus supporting context, small enough for NLI (DeBERTa max 512).
# - 64-token overlap prevents important sentences from being split
#   across chunk boundaries.
#

class CorpusIngestionPipeline:
    """
    Ingests PubMed JSONs, WHO PDFs, and ICMR PDFs into a unified
    FAISS + BM25 index. All documents share the same metadata schema
    so retrieval results are homogeneous.

    Usage:
        pipeline = CorpusIngestionPipeline(embeddings)
        docs  = pipeline.ingest_pubmed_json("data/raw/pubmed_diabetes.json", "cohort_study")
        docs += pipeline.ingest_guideline_pdf("data/raw/icmr_diabetes.pdf", "icmr", "ICMR")
        faiss_store, bm25 = pipeline.build_indices(docs, "data/indices")
    """

    CHUNK_SIZE    = 1200
    CHUNK_OVERLAP = 150

    def __init__(self, embeddings: HuggingFaceEmbeddings) -> None:
        self.embeddings = embeddings
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.CHUNK_SIZE,
            chunk_overlap=self.CHUNK_OVERLAP,
            # Medical text: prefer splitting at paragraph > sentence > word
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    # ── Source-specific loaders ──────────────────────────────────

    def ingest_pubmed_json(
        self,
        filepath: str,
        pub_type: str = "paper",
    ) -> List[Document]:
        """
        Load PubMed records from a JSON file.

        Expected record format (each element in the JSON array):
        {
            "pmid":     "12345678",
            "title":    "Effect of Metformin on Vitamin B12...",
            "abstract": "Background: Metformin is widely used...",
            "year":     2019,
            "url":      "https://pubmed.ncbi.nlm.nih.gov/12345678"
        }

        The abstract is the primary evidence text. Title is prepended
        so the chunk carries the paper's subject even if the abstract
        is split across multiple chunks.
        """
        with open(filepath, encoding="utf-8") as f:
            records: list[dict] = json.load(f)

        documents: List[Document] = []
        for record in records:
            title    = record.get("title", "")
            abstract = record.get("abstract", "")
            # Prepend title to every chunk for retrieval context
            full_text = f"{title}\n\n{abstract}".strip()
            if not full_text:
                continue

            chunks = self.splitter.split_text(full_text)
            for chunk in chunks:
                documents.append(Document(
                    page_content=chunk,
                    metadata={
                        "source":           "pubmed",
                        "source_name":      "PubMed",
                        "source_type":      "paper",
                        "publication_type": pub_type,
                        "authority_score":  get_authority_score("pubmed", pub_type),
                        "pmid":             record.get("pmid"),
                        "title":            title,
                        "year":             record.get("year"),
                        "url":              record.get("url"),
                    },
                ))

        logger.info("Ingested %d chunks from PubMed JSON: %s", len(documents), filepath)
        return documents

    def ingest_guideline_pdf(
        self,
        filepath: str,
        source: str,          # "who" | "icmr" | "aiims" | "nlem"
        source_name: str,     # "WHO" | "ICMR" | "AIIMS" | "NLEM"
        pub_type: str = "guideline",
        url: Optional[str] = None,
        title: Optional[str] = None,
        year: Optional[int] = None,
    ) -> List[Document]:
        """
        Load a guideline PDF and split it into chunks.
        Requires: pip install pypdf langchain-community
        """
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(filepath)
        pages  = loader.load()

        # Join all pages into one text, then re-split by sentence boundaries
        # (PyPDF splits by page which breaks paragraphs mid-sentence)
        full_text = "\n\n".join(p.page_content for p in pages)
        chunks    = self.splitter.split_text(full_text)

        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "source":           source,
                    "source_name":      source_name,
                    "source_type":      "guideline",
                    "publication_type": pub_type,
                    "authority_score":  get_authority_score(source, pub_type),
                    "title":            title,
                    "year":             year,
                    "url":              url,
                    "pmid":             None,
                },
            )
            for chunk in chunks
        ]

        logger.info(
            "Ingested %d chunks from %s PDF: %s", len(documents), source_name, filepath
        )
        return documents

    # ── Index builders ───────────────────────────────────────────

    def build_indices(
        self,
        documents: List[Document],
        output_dir: str = "data/indices",
    ) -> tuple[FAISS, BM25Retriever]:
        """
        Build and persist FAISS (dense) and BM25 (sparse) indices.

        Both are saved to output_dir and loaded at app startup by
        build_hybrid_retriever(). Run this script once when the corpus
        changes; do NOT run it at request time.

        FAISS is saved in LangChain's native format (index.faiss + index.pkl).
        BM25 is pickled because LangChain has no native BM25 persistence.
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        logger.info("Building FAISS index for %d documents...", len(documents))
        faiss_store = FAISS.from_documents(documents, self.embeddings)
        faiss_store.save_local(output_dir)

        logger.info("Building BM25 index...")
        bm25 = BM25Retriever.from_documents(documents)
        bm25_path = Path(output_dir) / "bm25_index.pkl"
        with open(bm25_path, "wb") as f:
            pickle.dump(bm25, f)

        logger.info("Indices saved to %s", output_dir)
        return faiss_store, bm25


# ─────────────────────────────────────────────────────────────────
# 4. HYBRID RETRIEVER FACTORY
# ─────────────────────────────────────────────────────────────────
#
# Why hybrid (dense + sparse)?
#
# Dense (FAISS + embeddings):
#   Captures semantic similarity — "B12 shortage" matches
#   "cobalamin deficiency" even though no keywords overlap.
#   Weakness: misses exact drug names/PMIDs if they are out-of-vocab.
#
# Sparse (BM25):
#   Captures exact keyword matches — "PMID 12345678", "metformin",
#   drug brand names. Weakness: no semantic understanding.
#
# RRF Fusion (Reciprocal Rank Fusion):
#   final_score = Σ_i  weight_i / (rank_i + k)   where k=60
#   Combines both ranking lists without needing calibrated scores.
#   Dense weight 0.60 > BM25 weight 0.40 because medical questions
#   benefit more from semantic understanding than keyword matching.
#

def build_hybrid_retriever(
    index_dir: str = "data/indices",
    dense_weight: float = 0.60,
    sparse_weight: float = 0.40,
    top_k: int = 15,
) -> EnsembleRetriever:
    """
    Load pre-built indices and return a hybrid EnsembleRetriever.

    Call once at application startup and reuse across requests.
    Thread-safe: FAISS and BM25 retrievers are read-only at query time.

    Args:
        index_dir:     Path where build_indices() saved the index files.
        dense_weight:  Weight for FAISS dense retriever in RRF fusion.
        sparse_weight: Weight for BM25 sparse retriever in RRF fusion.
        top_k:         Number of results to return from each retriever
                       before fusion (final output will be ≤ top_k unique).

    Returns:
        EnsembleRetriever ready to call .invoke(query).
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        # Why all-MiniLM-L6-v2?
        # - 22M params, runs on CPU in < 100ms per query
        # - Strong on sentence-level semantic similarity (exactly our use case)
        # - 384-dim embeddings → manageable FAISS index size
        # - Consistent with pgvector claim-embedding dimensions in DB schema
        encode_kwargs={"normalize_embeddings": True},
    )

    # ── Dense retriever ─────────────────────────────────────────
    faiss_store = FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,  # safe: we built this index ourselves
    )
    dense_retriever = faiss_store.as_retriever(
        search_type="mmr",
        # MMR (Maximal Marginal Relevance):
        # Returns diverse results by penalising chunks too similar to
        # already-selected chunks. Prevents returning 5 nearly-identical
        # abstracts from the same paper.
        search_kwargs={
            "k":           top_k,
            "fetch_k":     top_k * 3,   # candidate pool before MMR filtering
            "lambda_mult": 0.70,        # 0.7 = favour relevance; 0.3 = diversity
        },
    )

    # ── Sparse retriever ────────────────────────────────────────
    bm25_path = Path(index_dir) / "bm25_index.pkl"
    with open(bm25_path, "rb") as f:
        bm25_retriever: BM25Retriever = pickle.load(f)
    bm25_retriever.k = top_k

    # ── Hybrid fusion ───────────────────────────────────────────
    return EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[dense_weight, sparse_weight],
    )


# ─────────────────────────────────────────────────────────────────
# 5. RESEARCH AGENT
# ─────────────────────────────────────────────────────────────────

import threading
from datetime import datetime, timezone


def is_sufficient(
    chunks: List[EvidenceChunk],
    entities: List[str],
    min_chunks: int = 3,
    similarity_threshold: float = 0.0,
) -> bool:
    """Return True if local retrieval has enough relevant chunks."""
    if len(chunks) < min_chunks:
        return False
    if similarity_threshold > 0.0:
        qualifying = [c for c in chunks if c.get("authority_score", 0.0) >= similarity_threshold]
        if len(qualifying) < min_chunks:
            return False
    if entities:
        combined = " ".join(c.get("text", "").lower() for c in chunks)
        if not any(e.lower() in combined for e in entities if e):
            return False
    return True


def filter_by_snapshot(docs: List[Any], snapshot_date: Optional[str]) -> List[Any]:
    """Filter out documents whose first_seen_at is after snapshot_date."""
    if not snapshot_date:
        return docs
    kept = []
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        first_seen = meta.get("first_seen_at")
        if first_seen and str(first_seen)[:10] > snapshot_date[:10]:
            continue
        kept.append(doc)
    return kept


class ResearchAgent:
    """
    Implements the Research node of the VeriMed-X LangGraph pipeline.

    This agent does NOT generate any medical content. It:
    1. Expands the user query into targeted sub-queries via LLM
    2. Runs hybrid retrieval for each sub-query
    3. Deduplicates and authority-scores the results
    4. Returns the top-k EvidenceChunks to the shared state

    Instantiate once at startup; call .as_node() to get the LangGraph
    node function to register with the graph.
    """

    def __init__(
        self,
        retriever: EnsembleRetriever,
        groq_api_key: str,
        llm_model: str = "openai/gpt-oss-20b",
        top_k: int = 12,
        reflection_top_k: int = 16,   # broader retrieval on reflection passes
        enable_live_fetch: Optional[bool] = None,
        live_fetch_max_results: Optional[int] = None,
        live_fetch_timeout_s: Optional[float] = None,
        min_chunks: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> None:
        self.retriever     = retriever
        self.top_k         = top_k
        self.reflection_top_k = reflection_top_k
        self._retriever_lock = threading.Lock()
        self.enable_live_fetch = (
            enable_live_fetch
            if enable_live_fetch is not None
            else os.getenv("ENABLE_LIVE_FETCH", "false").lower() == "true"
        )
        self.live_fetch_max_results = (
            live_fetch_max_results
            if live_fetch_max_results is not None
            else int(os.getenv("LIVE_FETCH_MAX_RESULTS", "5"))
        )
        self.live_fetch_timeout_s = (
            live_fetch_timeout_s
            if live_fetch_timeout_s is not None
            else float(os.getenv("LIVE_FETCH_TIMEOUT_S", "8.0"))
        )
        self.min_chunks = (
            min_chunks
            if min_chunks is not None
            else int(os.getenv("MIN_CHUNKS", "3"))
        )
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else float(os.getenv("SIMILARITY_THRESHOLD", "0.0"))
        )
        self.llm = ChatGroq(
            model=llm_model,
            api_key=groq_api_key,
            temperature=0.0,   # deterministic: same query → same sub-queries
            max_tokens=1024,
        )

    # ── Private helpers ──────────────────────────────────────────

    def _generate_sub_queries(
        self,
        query: str,
        reflection_count: int,
    ) -> List[dict]:
        """
        Call the LLM to expand `query` into targeted sub-queries.
        Returns a list of dicts: {text, focus, preferred_source}.

        On reflection passes (count > 0) we explicitly instruct the LLM
        to broaden scope, targeting systematic reviews and meta-analyses —
        the sources most likely to resolve low-confidence verdicts.
        """
        user_content = f"Medical question: {query}"
        if reflection_count > 0:
            user_content += (
                f"\n\nNOTE: This is reflection pass {reflection_count}. "
                "Broaden scope: include 'systematic review', 'meta-analysis', "
                "and population-level terms. Previous retrieval was insufficient."
            )

        messages = [
            SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]

        try:
            response = self.llm.invoke(messages)
            raw = response.content.strip()

            # Strip markdown code fences if the model wraps its JSON
            if raw.startswith("```"):
                parts = raw.split("```")
                raw = parts[1].lstrip("json").strip() if len(parts) > 1 else raw

            if raw.startswith("```"):
                raw = raw.split("```", 2)[1]
                if raw.lstrip().startswith("json"):
                    raw = raw.lstrip()[4:]
                raw = raw.strip()
            parsed = json.loads(raw)
            sub_queries = parsed.get("queries", [])

            if not sub_queries:
                raise ValueError("LLM returned empty queries list")

            logger.info(
                "Query expansion produced %d sub-queries for: '%s'",
                len(sub_queries), query[:80],
            )
            return sub_queries

        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            # Graceful degradation: fall back to raw query
            logger.warning("Query expansion failed (%s), using raw query.", exc)
            return [{"text": query, "focus": "general", "preferred_source": "pubmed"}]

    def _retrieve_all(self, sub_queries: List[dict]) -> List[Document]:
        """
        Run hybrid retrieval for every sub-query and FUSE the rankings.

        Each sub-query's EnsembleRetriever result is already relevance-
        ordered (dense + BM25 RRF). Across sub-queries we apply reciprocal
        rank fusion again: a chunk scores sum(1 / (RRF_K + rank)) over the
        sub-queries that returned it, so chunks relevant to several facets
        of the question rise to the top.

        Returns deduplicated Documents in fused-relevance order. Each is a
        COPY with metadata["_fused_score"] set (the originals belong to
        the FAISS docstore and must not be mutated).
        """
        fused: dict[str, list] = {}   # md5 → [doc, score]
        for sq in sub_queries:
            try:
                docs = self.retriever.invoke(sq["text"])
            except Exception as exc:
                logger.warning("Retrieval failed for sub-query '%s': %s", sq["text"], exc)
                continue
            for rank, doc in enumerate(docs):
                key = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
                entry = fused.setdefault(key, [doc, 0.0])
                entry[1] += 1.0 / (RRF_K + rank + 1)

        ranked = sorted(fused.values(), key=lambda e: e[1], reverse=True)
        return [
            Document(page_content=d.page_content, metadata={**d.metadata, "_fused_score": sc})
            for d, sc in ranked
        ]

    def _deduplicate(self, docs: List[Document]) -> List[Document]:
        """
        Remove duplicate chunks.
        Uses MD5 of page_content as the deduplication key.
        Two chunks are considered identical if their text is the same,
        even if they came from different sub-queries.
        """
        seen: set[str] = set()
        unique: List[Document] = []
        for doc in docs:
            key = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        return unique

    def _to_evidence_chunks(
        self,
        docs: List[Document],
        effective_top_k: int,
    ) -> List[EvidenceChunk]:
        """
        Convert Documents → EvidenceChunks, compute authority scores,
        rank by fused relevance × authority boost, and return top-k.

        The authority_score on each EvidenceChunk is the primary signal
        the Verification Agent uses to weight NLI verdicts. Getting this
        right at the retrieval stage prevents the Verifier from treating
        a Tier-4 blog post and a Tier-1 RCT equally.
        """
        chunks: List[EvidenceChunk] = []
        for doc in docs:
            meta       = doc.metadata
            source     = meta.get("source", "other")
            pub_type   = meta.get("publication_type", "paper")

            chunk = EvidenceChunk(
                chunk_id          = str(uuid.uuid4()),
                text              = doc.page_content,
                source            = source,
                source_name       = meta.get("source_name", source.upper()),
                source_type       = meta.get("source_type", "paper"),
                publication_type  = pub_type,
                authority_score   = get_authority_score(source, pub_type),
                pmid              = meta.get("pmid"),
                url               = meta.get("url"),
                title             = meta.get("title"),
                year              = meta.get("year"),
            )
            chunks.append(chunk)

        # Rank by RELEVANCE first, with authority as a mild boost.
        #
        # The previous sort was authority DESC, then length DESC. That
        # discarded the retriever's relevance order entirely: every WHO /
        # ICMR guideline chunk (authority 0.90–0.98) outranked every
        # PubMed chunk (0.80), so a warfarin or digoxin question was
        # answered from diabetes guidelines and the matching papers never
        # reached the verifier. Authority still matters, but it is applied
        # to verdict weighting in the Verification Agent, not used here to
        # override relevance.
        #   score = fused_relevance × (0.5 + 0.5 × authority)
        def _rank_score(c: EvidenceChunk, rel: float) -> float:
            return rel * (0.5 + 0.5 * c["authority_score"])

        scored = [
            (_rank_score(c, d.metadata.get("_fused_score", 0.0)), c)
            for c, d in zip(chunks, docs)
        ]
        scored.sort(key=lambda t: (t[0], t[1]["authority_score"]), reverse=True)
        return [c for _, c in scored[:effective_top_k]]

    # ── LangGraph node ───────────────────────────────────────────

    def run(self, state: VeriMedXState) -> dict:
        """
        LangGraph node entry point.

        Receives the full state, returns ONLY the keys this agent owns:
        - evidence_chunks
        - retrieval_query

        LangGraph merges this partial dict back into the shared state
        before passing it to the next node (Synthesizer).

        The reflection_count in state tells us whether this is a
        first-pass or a re-run triggered by low verification confidence.
        On re-runs we use a larger top_k and broader sub-queries.
        """
        query            = state["query"]
        reflection_count = state.get("reflection_count", 0)
        snapshot_date    = state.get("snapshot_date")
        effective_top_k  = self.reflection_top_k if reflection_count > 0 else self.top_k
        now_iso          = datetime.now(timezone.utc).isoformat()
        retrieval_status = "local_only"

        logger.info(
            "[ResearchAgent] Starting (reflection_count=%d, top_k=%d) for query: '%s'",
            reflection_count, effective_top_k, query[:80],
        )

        # Step 1: Query expansion
        sub_queries = self._generate_sub_queries(query, reflection_count)

        # Step 2: Hybrid retrieval across all sub-queries
        with self._retriever_lock:
            raw_docs = self._retrieve_all(sub_queries)
        raw_docs = filter_by_snapshot(raw_docs, snapshot_date)
        logger.info("[ResearchAgent] Retrieved %d raw documents.", len(raw_docs))

        # Step 3: Deduplicate
        unique_docs = self._deduplicate(raw_docs)
        logger.info("[ResearchAgent] %d unique chunks after deduplication.", len(unique_docs))

        # Step 4 & 5: Authority scoring + ranking + top-k
        evidence_chunks = self._to_evidence_chunks(unique_docs, effective_top_k)
        for c in evidence_chunks:
            c.setdefault("origin", "bootstrap")
            c["retrieved_at"] = now_iso

        # Step 5b: Live PubMed fallback when local evidence is insufficient
        entities = [sq["text"] for sq in sub_queries[:2]]
        if (
            self.enable_live_fetch
            and not snapshot_date
            and not is_sufficient(
                evidence_chunks,
                entities=[],
                min_chunks=self.min_chunks,
                similarity_threshold=self.similarity_threshold,
            )
        ):
            try:
                from backend.retrieval.pubmed_live import search_and_fetch_pubmed

                live_papers = search_and_fetch_pubmed(
                    query=query,
                    max_results=self.live_fetch_max_results,
                    timeout_s=self.live_fetch_timeout_s,
                )
                if live_papers:
                    retrieval_status = "live_fetched"
                    for p in live_papers:
                        evidence_chunks.append(
                            EvidenceChunk(
                                chunk_id=f"live_{p['pmid']}",
                                text=f"{p['title']}. {p['abstract']}",
                                source="pubmed",
                                source_name="PubMed",
                                source_type="paper",
                                publication_type=p["publication_type"],
                                authority_score=get_authority_score("pubmed", p["publication_type"]),
                                pmid=p["pmid"],
                                url=p["url"],
                                title=p["title"],
                                year=p["year"],
                                origin="live",
                                retrieved_at=now_iso,
                            )
                        )
            except Exception as exc:
                logger.warning("[ResearchAgent] Live PubMed fetch failed: %s", exc)
                retrieval_status = "live_failed"

        if not evidence_chunks and retrieval_status != "live_failed":
            retrieval_status = "no_evidence"

        retrieval_log = " | ".join(sq["text"] for sq in sub_queries)

        logger.info(
            "[ResearchAgent] Returning %d evidence chunks (status=%s). Top source: %s (score=%.2f)",
            len(evidence_chunks),
            retrieval_status,
            evidence_chunks[0]["source_name"] if evidence_chunks else "none",
            evidence_chunks[0]["authority_score"] if evidence_chunks else 0.0,
        )

        return {
            "evidence_chunks": evidence_chunks,
            "retrieval_query": retrieval_log,
            "retrieval_status": retrieval_status,
        }

    def as_node(self):
        """
        Return a plain function suitable for graph.add_node().

        Usage in graph.py:
            from backend.agents.research_agent import build_research_agent
            agent = build_research_agent()
            graph.add_node("research", agent.as_node())
        """
        return self.run


# ─────────────────────────────────────────────────────────────────
# 6. FACTORY — Wire Everything Together
# ─────────────────────────────────────────────────────────────────

def build_research_agent(
    index_dir:    str   = "data/indices",
    groq_api_key: str   = "",
    top_k:        int   = 12,
    llm_model:    str   = "openai/gpt-oss-20b",
) -> ResearchAgent:
    """
    Build and return a fully-wired ResearchAgent.

    Called once at application startup in backend/api/main.py:

        from backend.agents.research_agent import build_research_agent
        research_agent = build_research_agent(
            index_dir    = settings.INDEX_DIR,
            groq_api_key = settings.GROQ_API_KEY,
        )
        graph.add_node("research", research_agent.as_node())

    The retriever is constructed here (not inside ResearchAgent.__init__)
    to keep the agent class testable without a real index on disk.
    In tests, inject a mock EnsembleRetriever directly.
    """
    retriever = build_hybrid_retriever(index_dir=index_dir, top_k=top_k + 3)
    return ResearchAgent(
        retriever    = retriever,
        groq_api_key = groq_api_key,
        top_k        = top_k,
        llm_model    = llm_model,
    )


# ─────────────────────────────────────────────────────────────────
# 7. ONE-TIME CORPUS BUILD SCRIPT
# ─────────────────────────────────────────────────────────────────
# Run this from the project root to build your search indices:
#   python -m backend.agents.research_agent
#
# Prerequisites:
#   data/raw/pubmed_diabetes.json   (PubMed records as JSON array)
#   data/raw/pubmed_biguanide.json
#   data/raw/icmr_diabetes_management_2018.pdf
#   data/raw/who_diabetes_2020.pdf
#

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )
    pipeline = CorpusIngestionPipeline(embeddings)

    all_docs: List[Document] = []

    # ── PubMed papers ───────────────────────────────────────────
    json_files = sorted(
        p for p in Path("data/raw").glob("*.json")
        if p.name != "corpus_manifest.json"
    )
    if not json_files:
        logger.warning("No JSON corpus files found in data/raw/*.json")
    for path in json_files:
        all_docs.extend(pipeline.ingest_pubmed_json(str(path), "paper"))

    # ── Guidelines ──────────────────────────────────────────────
    guideline_sources = [
        {
            "filepath":    "data/raw/icmr_diabetes_management_2018.pdf",
            "source":      "icmr",
            "source_name": "ICMR",
            "pub_type":    "guideline",
            "url":         "https://www.icmr.gov.in/",
            "year":        2018,
        },
        {
            "filepath":    "data/raw/who_diabetes_2020.pdf",
            "source":      "who",
            "source_name": "WHO",
            "pub_type":    "guideline",
            "url":         "https://www.who.int/",
            "year":        2020,
        },
    ]
    for g in guideline_sources:
        if Path(g["filepath"]).exists():
            all_docs.extend(
                pipeline.ingest_guideline_pdf(
                    filepath    = g["filepath"],
                    source      = g["source"],
                    source_name = g["source_name"],
                    pub_type    = g["pub_type"],
                    url         = g["url"],
                    year        = g["year"],
                )
            )
        else:
            logger.warning("Missing guideline file: %s (skipping)", g["filepath"])

    if not all_docs:
        logger.error(
            "No documents ingested. Place corpus files in data/raw/ and re-run."
        )
        sys.exit(1)

    pipeline.build_indices(all_docs, output_dir="data/indices")
    logger.info("Corpus build complete. %d total chunks indexed.", len(all_docs))
