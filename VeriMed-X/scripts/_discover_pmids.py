"""
VeriMed-X — One-off helper to discover ~10 real PMIDs per topic via NCBI esearch
and write them in the format scripts/fetch_corpus.py --pmids-file expects.

Not part of the agent/pipeline code paths. Generated as scaffolding for the
corpus rebuild and can be deleted afterwards.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
USER_AGENT  = "VeriMed-X/1.0 (corpus discovery; [email protected])"
API_KEY     = "e921f4d9c12e5719d4f21ab1d7c360ed3f08"
RETMAX      = 10  # capped per user request

# MeSH-driven, hasabstract filter, English. All three return clinically-relevant
# primary literature + reviews.
TOPICS: dict[str, str] = {
    "pubmed_metformin_b12.json": (
        '("metformin"[MeSH Terms] OR "metformin"[All Fields]) '
        'AND ("vitamin b 12"[MeSH Terms] OR "vitamin b12"[All Fields]) '
        'AND hasabstract[text] '
        'AND english[Language]'
    ),
    "pubmed_diabetes_general.json": (
        '("diabetes mellitus, type 2"[MeSH Terms]) '
        'AND "hypoglycemic agents"[MeSH Terms] '
        'AND hasabstract[text] '
        'AND english[Language] '
        'AND ("2018"[PDAT] : "3000"[PDAT])'
    ),
    "pubmed_drug_interactions.json": (
        '("drug interactions"[MeSH Terms]) '
        'AND english[Language] '
        'AND hasabstract[text] '
        'AND ("review"[Publication Type] OR "meta-analysis"[Publication Type])'
    ),
}


def esearch(term: str, retmax: int) -> list[str]:
    params = {
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "retmax": str(retmax),
        "sort": "relevance",
    }
    if API_KEY:
        params["api_key"] = API_KEY
    url = f"{EUTILS_BASE}/esearch.fcgi?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    data = json.loads(urllib.request.urlopen(req, timeout=30).read())
    return data.get("esearchresult", {}).get("idlist", [])


def main() -> int:
    out_path = Path("data/raw/_discovered_pmids.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    discovered: dict[str, list[str]] = {}
    for filename, term in TOPICS.items():
        ids = esearch(term, retmax=RETMAX)
        discovered[filename] = ids
        print(f"{filename}: {len(ids)} PMIDs  -> {ids}")
        lines.append(f"# {filename}")
        lines.extend(ids)
        lines.append("")  # blank line between groups
        time.sleep(0.4)  # respect rate limit

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
