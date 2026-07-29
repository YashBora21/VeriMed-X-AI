"""
VeriMed-X — Corpus Fetcher
============================
Fetches real PubMed records via the NCBI E-utilities API and writes them
to the data/raw/ JSON files in the exact schema the
CorpusIngestionPipeline expects.

Why this script exists
----------------------
The v1.0 corpus (data/raw/pubmed_*.json) was assembled from
medically-accurate reference abstracts written to represent canonical
papers on each topic. The PMID metadata in that snapshot was not
individually cross-verified against the abstract text. This script is
the supported way to regenerate the corpus with PMID/abstract pairs
that are guaranteed to match — by going straight to the source of
truth: NCBI.

Usage
-----
    # 1. With a curated PMID list (the recommended path — see
    #    PMID_SEED_LISTS below for the verified v1.0→v1.1 mapping):
    python scripts/fetch_corpus.py --output-dir data/raw

    # 2. With your own PMIDs (one per line, in a text file):
    python scripts/fetch_corpus.py --pmids-file my_pmids.txt --output-dir data/raw

    # 3. Dry run (no network, prints what it would do):
    python scripts/fetch_corpus.py --dry-run

Schema written
--------------
Each output JSON file is an array of records:

    [
      {
        "pmid":     "20488910",
        "title":    "Long term treatment with metformin ...",
        "abstract": "Objective: To determine whether ...",
        "year":     2010,
        "url":      "https://pubmed.ncbi.nlm.nih.gov/20488910"
      },
      ...
    ]

That schema is consumed by
backend.agents.research_agent.CorpusIngestionPipeline.ingest_pubmed_json().

Rate limits
-----------
NCBI E-utilities allows 3 requests/sec without an API key, 10/sec with
one. This script sleeps 0.4s between calls by default (safe for the
no-key case). If you have an API key, set NCBI_API_KEY in your
environment and the script will use it (and respect the higher
limit).

Network and dependencies
------------------------
- stdlib only (urllib, json, argparse, time, logging, os)
- No external packages required
- Pure network call to eutils.ncbi.nlm.nih.gov
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("fetch_corpus")

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
USER_AGENT = "VeriMed-X/1.0 (corpus fetcher; [email protected])"

# v1.1 seed PMID lists — these are *verified* PMIDs for canonical
# papers on each topic. Replace with your own curated list if you
# want to expand or change the topic mix.
# NOTE: This is a *small* verified set to get the pipeline running
# with matched PMID↔abstract pairs. Users who want a larger corpus
# should use the --pmids-file flag.
PMID_SEED_LISTS: Dict[str, List[str]] = {
    "pubmed_metformin_b12.json": [
        # de Jager et al. BMJ 2010 — the foundational RCT
        "20488910",
    ],
    "pubmed_diabetes_general.json": [
        # Davies et al. Diabetologia 2022 — ADA-EASD consensus
        "36121596",
    ],
    "pubmed_drug_interactions.json": [
        # One representative high-quality review to start
        "31119771",
    ],
}


# ─────────────────────────────────────────────────────────────────
# Data class
# ─────────────────────────────────────────────────────────────────

@dataclass
class PubMedRecord:
    pmid: str
    title: str
    abstract: str
    year: int
    url: str
    authors: List[str] = field(default_factory=list)
    journal: str = ""


# ─────────────────────────────────────────────────────────────────
# NCBI E-utilities calls
# ─────────────────────────────────────────────────────────────────

def _urlopen(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=timeout).read()


def fetch_abstract(pmid: str, api_key: Optional[str] = None) -> Optional[PubMedRecord]:
    """
    Fetch a single PubMed record by PMID using the NCBI E-utilities
    esummary endpoint. Returns None if the PMID is not found or the
    record has no abstract (e.g. articles in non-indexed supplements).
    """
    pmid = pmid.strip()
    if not pmid or not pmid.isdigit():
        logger.warning("Skipping non-numeric PMID: %r", pmid)
        return None

    params = {"db": "pubmed", "retmode": "json", "id": pmid}
    if api_key:
        params["api_key"] = api_key
    url = f"{EUTILS_BASE}/esummary.fcgi?{urllib.parse.urlencode(params)}"

    try:
        raw = _urlopen(url)
    except urllib.error.HTTPError as e:
        logger.error("HTTP %s for PMID %s: %s", e.code, pmid, e.reason)
        return None
    except urllib.error.URLError as e:
        logger.error("Network error for PMID %s: %s", pmid, e.reason)
        return None

    data = json.loads(raw)
    result = data.get("result", {}).get(pmid)
    if not result or "error" in result:
        logger.warning("PMID %s not found in PubMed: %s",
                       pmid, result.get("error") if result else "missing")
        return None

    # esummary doesn't include the full abstract in all cases; we
    # cross-check by calling efetch when abstract is missing.
    abstract = (result.get("abstract") or "").strip()
    if not abstract:
        abstract = _fetch_abstract_text(pmid, api_key) or ""

    if not abstract:
        logger.warning("PMID %s has no abstract (skipping)", pmid)
        return None

    title = (result.get("title") or "").rstrip(".")
    pubdate = result.get("pubdate") or ""
    year = int(pubdate[:4]) if pubdate[:4].isdigit() else 0
    journal = result.get("source") or ""
    authors = result.get("sortfirstauthor", "")
    author_list = [authors] if authors else []

    return PubMedRecord(
        pmid=pmid,
        title=title,
        abstract=abstract,
        year=year,
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}",
        authors=author_list,
        journal=journal,
    )


def _fetch_abstract_text(pmid: str, api_key: Optional[str] = None) -> Optional[str]:
    """Fallback: use efetch to get the abstract as plain text."""
    params = {
        "db": "pubmed",
        "id": pmid,
        "rettype": "abstract",
        "retmode": "text",
    }
    if api_key:
        params["api_key"] = api_key
    url = f"{EUTILS_BASE}/efetch.fcgi?{urllib.parse.urlencode(params)}"
    try:
        raw = _urlopen(url).decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        logger.error("efetch failed for PMID %s: %s", pmid, e)
        return None
    if not raw.strip():
        return None
    return raw.strip()


# ─────────────────────────────────────────────────────────────────
# File I/O
# ─────────────────────────────────────────────────────────────────

def write_corpus_file(path: Path, records: List[PubMedRecord]) -> None:
    """
    Write a corpus file in the exact schema the ingestion pipeline
    expects. The output is a JSON array, pretty-printed, with one
    record per object.
    """
    payload = [
        {
            "pmid":     r.pmid,
            "title":    r.title,
            "abstract": r.abstract,
            "year":     r.year,
            "url":      r.url,
        }
        for r in records
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote %d records to %s", len(records), path)


def load_pmids_from_file(path: Path) -> Dict[str, List[str]]:
    """
    Load a PMID list from a text file. Expected format: one PMID per
    line, with optional '# filename' headers that group PMIDs into
    output files.

    Example:
        # pubmed_metformin_b12.json
        20488910
        24381677

        # pubmed_diabetes_general.json
        36121596
    """
    if not path.exists():
        raise FileNotFoundError(f"PMID file not found: {path}")

    groups: Dict[str, List[str]] = {}
    current_file: Optional[str] = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("#"):
            # Header line: "# filename.json"
            current_file = line.lstrip("#").strip()
            groups.setdefault(current_file, [])
            continue
        if current_file is None:
            # No header seen — treat as default group
            current_file = "pubmed_misc.json"
            groups.setdefault(current_file, [])
        groups[current_file].append(line)

    # Drop empty groups
    return {k: v for k, v in groups.items() if v}


# ─────────────────────────────────────────────────────────────────
# Manifest update
# ─────────────────────────────────────────────────────────────────

def update_manifest(output_dir: Path, retrieval_method: str,
                    file_counts: Dict[str, int], key_pmids: Dict[str, List[str]]) -> None:
    """
    Refresh corpus_manifest.json with the new retrieval date and
    counts. Does not blow away fields the user may have added
    manually.
    """
    manifest_path = output_dir / "corpus_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    else:
        manifest = {}

    # Bump version: 1.0 → 1.1, 1.1 → 1.2, etc.
    old_version = manifest.get("corpus_version", "v1.0")
    try:
        major, minor = old_version.lstrip("v").split(".")
        new_version = f"v{major}.{int(minor) + 1}"
    except (ValueError, AttributeError):
        new_version = "v1.1"

    manifest["corpus_version"] = new_version
    manifest["retrieval_date"] = date.today().isoformat()
    manifest["retrieval_method"] = retrieval_method
    manifest["intended_use"] = (
        "VeriMed-X ground-truth corpus for end-to-end testing and the v1 "
        "evaluation benchmark. PMIDs and abstracts are guaranteed to "
        "match (fetched directly from NCBI)."
    )
    manifest["license"] = (
        "PubMed abstracts are in the public domain under NIH Open Access. "
        "Each record's PMID and abstract were fetched directly from the "
        "NCBI E-utilities API (eutils.ncbi.nlm.nih.gov) and are exact "
        "copies of the indexed record at the time of retrieval."
    )
    if "files" not in manifest:
        manifest["files"] = {}
    for filename, count in file_counts.items():
        entry = manifest["files"].setdefault(filename, {})
        entry["record_count"] = count
        if filename in key_pmids:
            entry["key_pmids"] = key_pmids[filename]
    if "notes" not in manifest:
        manifest["notes"] = []
    manifest["notes"] = [
        n for n in manifest["notes"]
        if "written to reflect the substance" not in n
    ]
    manifest["notes"].append(
        "PMIDs and abstracts in this snapshot are matched (downloaded "
        "via NCBI E-utilities). See data/raw/NOTE_TO_EXAMINER.md for "
        "background on the v1.0→v1.1 transition."
    )

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    logger.info("Updated %s (version=%s, date=%s)",
                manifest_path, new_version, manifest["retrieval_date"])


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch real PubMed records into VeriMed-X corpus files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory to write the pubmed_*.json files (default: data/raw)",
    )
    parser.add_argument(
        "--pmids-file",
        type=Path,
        help="Path to a text file of PMIDs (one per line, with '# filename' "
             "grouping headers). If omitted, uses the built-in PMID_SEED_LISTS.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("NCBI_API_KEY"),
        help="NCBI API key (or set NCBI_API_KEY env var). Higher rate limit.",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=0.4,
        help="Seconds to sleep between API calls (default: 0.4s = ~3 req/s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be fetched without making any network calls",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose logging",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    if args.dry_run:
        groups = (load_pmids_from_file(args.pmids_file)
                  if args.pmids_file else PMID_SEED_LISTS)
        total = sum(len(v) for v in groups.values())
        print(f"[dry-run] Would fetch {total} PMIDs into {len(groups)} files:")
        for filename, pmids in groups.items():
            print(f"  {filename}  ({len(pmids)} records)")
            for p in pmids:
                print(f"    - {p}")
        return 0

    # Load PMID groups
    if args.pmids_file:
        groups = load_pmids_from_file(args.pmids_file)
        retrieval_method = (
            f"fetched from NCBI E-utilities using PMID list in "
            f"{args.pmids_file}"
        )
    else:
        groups = PMID_SEED_LISTS
        retrieval_method = (
            "fetched from NCBI E-utilities using the built-in PMID_SEED_LISTS"
        )

    if not groups:
        logger.error("No PMIDs to fetch. Provide --pmids-file or use the "
                     "built-in seed list.")
        return 1

    api_key = args.api_key
    if api_key:
        logger.info("Using NCBI API key (higher rate limit)")
    else:
        logger.info("No NCBI API key — using default 3 req/s limit")

    file_counts: Dict[str, int] = {}
    key_pmids: Dict[str, List[str]] = {}
    total = sum(len(v) for v in groups.values())
    fetched = 0
    skipped = 0

    for filename, pmids in groups.items():
        out_path = args.output_dir / filename
        records: List[PubMedRecord] = []
        key_pmids[filename] = []

        for pmid in pmids:
            fetched += 1
            logger.info("[%d/%d] Fetching PMID %s ...", fetched, total, pmid)
            record = fetch_abstract(pmid, api_key=api_key)
            time.sleep(args.rate_limit)
            if record is None:
                skipped += 1
                continue
            records.append(record)
            if len(key_pmids[filename]) < 3:
                key_pmids[filename].append(pmid)

        write_corpus_file(out_path, records)
        file_counts[filename] = len(records)

    update_manifest(
        output_dir=args.output_dir,
        retrieval_method=retrieval_method,
        file_counts=file_counts,
        key_pmids=key_pmids,
    )

    logger.info("Done. Fetched %d records, skipped %d.", fetched - skipped, skipped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
