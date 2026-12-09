"""
Refresh authoritative guidelines (ICMR, WHO, etc.) from data/raw/guidelines_registry.json.
Downloads PDFs, compares SHA-256 hashes, updates the registry, and rebuilds data/indices/ if any changed.
"""
import argparse
import hashlib
import json
import logging
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from backend.agents.research_agent import CorpusIngestionPipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

REGISTRY_PATH = Path("data/raw/guidelines_registry.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-ingest even if SHA-256 unchanged")
    args = parser.parse_args()

    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    changed = False

    for entry in registry.get("guidelines", []):
        local_path = Path(entry["local_path"])
        local_path.parent.mkdir(parents=True, exist_ok=True)
        url = entry["url"]
        logger.info("Checking %s (%s)...", entry["id"], url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "VeriMed-X/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                logger.warning("Skipping %s: response is not a PDF (got %r)", url, data[:16])
                continue
            new_hash = hashlib.sha256(data).hexdigest()
            if new_hash != entry.get("sha256") or not local_path.exists():
                local_path.write_bytes(data)
                entry["sha256"] = new_hash
                changed = True
                logger.info("Updated %s (sha256=%s...)", local_path, new_hash[:12])
            else:
                logger.info("Unchanged %s", local_path)
            entry["last_checked"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", url, exc)

    REGISTRY_PATH.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")

    if not changed and not args.force:
        logger.info("No guideline changes detected. Skipping index rebuild.")
        return

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    pipeline = CorpusIngestionPipeline(embeddings)
    all_docs = []

    for p in sorted(Path("data/raw").glob("*.json")):
        if p.name not in ("corpus_manifest.json", "guidelines_registry.json"):
            all_docs.extend(pipeline.ingest_pubmed_json(str(p), "paper"))

    for entry in registry.get("guidelines", []):
        lp = Path(entry["local_path"])
        if lp.exists():
            all_docs.extend(
                pipeline.ingest_guideline_pdf(
                    str(lp),
                    source=entry["source"],
                    source_name=entry["source_name"],
                    title=entry["title"],
                    year=entry["year"],
                )
            )

    pipeline.build_indices(all_docs, "data/indices")
    logger.info("Rebuilt data/indices with %d total chunks.", len(all_docs))


if __name__ == "__main__":
    main()
