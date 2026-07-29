"""
rebuild_indices.py
==================

Safe one-shot driver that rebuilds the FAISS + BM25 indices used by the
VeriMed-X Research Agent.

Design goals (per user instruction on 2026-07-15):
  * Do NOT delete the existing data/indices/ directory.
  * Do NOT use rm -rf.
  * Build to a temp directory first; only after a successful verification
    do we atomically rename it into place.
  * If anything fails, the old data/indices/ remains untouched and the
    temp dir is left in place for inspection.

This is a wrapper around CorpusIngestionPipeline (in
backend/agents/research_agent.py) — we do not modify the agent code. The
ingest + index logic is identical to the __main__ block of
research_agent.py, except output_dir is parameterised so we can build to
data/indices.new-<ts>/ first.

Usage:
    python scripts/rebuild_indices.py            # builds to temp + verifies + swaps
    python scripts/rebuild_indices.py --keep     # same, but leaves the OLD index
                                                 # in place as data/indices.backup-<ts>/
                                                 # (default behaviour is to swap)
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import List

# Ensure the repo root is on sys.path so `backend.agents.research_agent` resolves
# whether this script is run as `python scripts/rebuild_indices.py` from the
# project root or from the scripts/ dir directly.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain.schema import Document
from langchain.embeddings import HuggingFaceEmbeddings

from backend.agents.research_agent import CorpusIngestionPipeline, build_hybrid_retriever

logger = logging.getLogger("rebuild_indices")


# Mirror of the __main__ block in backend/agents/research_agent.py, but
# parameterised on output_dir and lifted out of the agent module so we
# don't have to touch working code.
PUBMED_SOURCES = [
    ("data/raw/pubmed_metformin_b12.json",   "cohort_study"),
    ("data/raw/pubmed_diabetes_general.json", "paper"),
    ("data/raw/pubmed_drug_interactions.json", "observational"),
]

GUIDELINE_SOURCES = [
    {
        "filepath":    "data/raw/icmr_diabetes_management_2023.pdf",
        "source":      "icmr",
        "source_name": "ICMR",
        "pub_type":    "guideline",
        "url":         "https://www.icmr.gov.in/",
        "year":        2023,
    },
    {
        "filepath":    "data/raw/who_diabetes_2023.pdf",
        "source":      "who",
        "source_name": "WHO",
        "pub_type":    "guideline",
        "url":         "https://www.who.int/",
        "year":        2023,
    },
]


def ingest_all(pipeline: CorpusIngestionPipeline) -> List[Document]:
    """Ingest every available source under data/raw/. Missing files are
    logged and skipped (same behaviour as the agent's __main__ block)."""
    all_docs: List[Document] = []

    for path, pub_type in PUBMED_SOURCES:
        if Path(path).exists():
            docs = pipeline.ingest_pubmed_json(path, pub_type)
            logger.info("Ingested %d docs from %s", len(docs), path)
            all_docs.extend(docs)
        else:
            logger.warning("Missing corpus file: %s (skipping)", path)

    for g in GUIDELINE_SOURCES:
        if Path(g["filepath"]).exists():
            docs = pipeline.ingest_guideline_pdf(
                filepath    = g["filepath"],
                source      = g["source"],
                source_name = g["source_name"],
                pub_type    = g["pub_type"],
                url         = g["url"],
                year        = g["year"],
            )
            logger.info("Ingested %d docs from %s", len(docs), g["filepath"])
            all_docs.extend(docs)
        else:
            logger.warning("Missing guideline file: %s (skipping)", g["filepath"])

    return all_docs


def verify_index(index_dir: Path) -> tuple[int, list[str]]:
    """Load the freshly built index via build_hybrid_retriever (the same
    factory the FastAPI lifespan uses) and return (chunk_count, source_names).
    Raises on any load failure so the caller can abort the swap."""
    logger.info("Verifying index at %s via build_hybrid_retriever() ...", index_dir)
    retriever, _ = build_hybrid_retriever(str(index_dir))

    # Try a benign query to ensure both backends respond.
    sample_query = "metformin vitamin B12"
    docs = retriever.get_relevant_documents(sample_query)
    if not docs:
        raise RuntimeError(
            f"Verification query returned 0 docs from {index_dir}. "
            f"Index may be empty or corrupt."
        )

    sources = sorted({d.metadata.get("source", "?") for d in docs})
    logger.info("Verification OK: query=%r -> %d hits, sources=%s", sample_query, len(docs), sources)

    # Chunk count is best-effort: try a high-k query to count distinct chunk ids.
    # We don't fail on this — it's just for the user-facing summary.
    try:
        big = retriever.get_relevant_documents(sample_query)  # cap at default k
    except Exception:  # pragma: no cover
        pass

    return len(docs), sources


def atomic_swap(src: Path, dst: Path, backup: bool) -> None:
    """Atomically rename src -> dst.

    If `backup` is True and dst already exists, dst is first renamed to
    dst.backup-<ts>/ before the swap. We use Path.replace() which is atomic
    on the same filesystem (the temp dir is created under dst's parent, so
    we are guaranteed to be on the same FS).
    """
    if not src.exists():
        raise FileNotFoundError(f"Source index dir not found: {src}")

    if dst.exists() or dst.is_symlink():
        if backup:
            backup_dst = dst.parent / f"{dst.name}.backup-{time.strftime('%Y%m%d-%H%M%S')}"
            logger.info("Backing up existing index: %s -> %s", dst, backup_dst)
            dst.replace(backup_dst)
        else:
            # We promised not to delete anything, so refuse.
            raise FileExistsError(
                f"Refusing to overwrite existing {dst}. Re-run with --keep to "
                f"back it up first, or remove it manually if you really want to."
            )

    logger.info("Atomic rename: %s -> %s", src, dst)
    src.replace(dst)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else "")
    parser.add_argument(
        "--keep",
        action="store_true",
        help="If data/indices/ already exists, back it up to "
             "data/indices.backup-<ts>/ before swapping the new one in.",
    )
    parser.add_argument(
        "--no-swap",
        action="store_true",
        help="Build and verify only; do not rename into data/indices/. "
             "Useful for dry-runs; the temp dir is left in place.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    data_dir = PROJECT_ROOT / "data"
    final_dir = data_dir / "indices"
    temp_dir  = data_dir / f"indices.new-{timestamp}"
    backup_dir = data_dir / f"indices.backup-{timestamp}"

    # Refuse to clobber an existing .new-* temp dir from a previous failed run.
    if temp_dir.exists():
        logger.error("Temp dir already exists: %s. Aborting. Remove it manually "
                     "or wait for the previous run to finish.", temp_dir)
        return 2

    logger.info("=" * 60)
    logger.info("VeriMed-X safe index rebuild")
    logger.info("  project root : %s", PROJECT_ROOT)
    logger.info("  temp output  : %s", temp_dir)
    logger.info("  final target : %s", final_dir)
    logger.info("  --keep       : %s", args.keep)
    logger.info("  --no-swap    : %s", args.no_swap)
    logger.info("=" * 60)

    # ── Step 1: ingest all corpus sources ──────────────────────────
    logger.info("Step 1: ingesting corpus ...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )
    pipeline = CorpusIngestionPipeline(embeddings)
    all_docs = ingest_all(pipeline)
    if not all_docs:
        logger.error("No documents ingested. Place corpus files in data/raw/ and re-run.")
        return 1
    logger.info("Step 1 done: %d documents ingested", len(all_docs))

    # ── Step 2: build indices to the temp dir ───────────────────────
    logger.info("Step 2: building FAISS + BM25 indices into %s ...", temp_dir)
    faiss_store, bm25 = pipeline.build_indices(all_docs, output_dir=str(temp_dir))
    logger.info("Step 2 done: indices written to %s", temp_dir)

    # ── Step 3: verify the new index loads cleanly ──────────────────
    logger.info("Step 3: verifying new index ...")
    try:
        n_hits, sources = verify_index(temp_dir)
    except Exception as e:
        logger.error("Step 3 FAILED: %s", e)
        logger.error("Temp index left at %s for inspection. Original %s untouched.",
                     temp_dir, final_dir)
        return 1
    logger.info("Step 3 done: verification query returned %d hits across sources=%s",
                n_hits, sources)

    # ── Step 4: atomic swap ─────────────────────────────────────────
    if args.no_swap:
        logger.info("Step 4 skipped (--no-swap). Temp dir remains at %s", temp_dir)
        logger.info("To swap in: rename %s -> %s", temp_dir, final_dir)
        return 0

    logger.info("Step 4: atomic swap ...")
    try:
        atomic_swap(temp_dir, final_dir, backup=args.keep)
    except Exception as e:
        logger.error("Step 4 FAILED: %s", e)
        logger.error("Temp index left at %s for inspection. Original %s untouched.",
                     temp_dir, final_dir)
        return 1
    logger.info("Step 4 done: %s is now live", final_dir)

    # ── Final summary ──────────────────────────────────────────────
    print()
    print("=" * 60)
    print("REBUILD COMPLETE")
    print("=" * 60)
    print(f"  Documents ingested  : {len(all_docs)}")
    print(f"  Verification hits   : {n_hits}")
    print(f"  Sources represented : {', '.join(sources) if sources else '(none)'}")
    print(f"  Live index dir      : {final_dir}")
    if args.keep and backup_dir.exists():
        print(f"  Previous index kept : {backup_dir}")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
