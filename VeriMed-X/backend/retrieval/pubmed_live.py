"""
Live PubMed retrieval via NCBI E-utilities (ESearch + EFetch).

- Uses NCBI_API_KEY from environment when available.
- Global rate limiter (10 req/s with key, 3 req/s without) across worker threads.
- 8 s default timeout with 1 retry on transient failure.
- Maps PubMed PublicationTypeList to VeriMed-X publication_type keys.
- Skips empty abstracts and excludes Retracted Publication records.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0


def _respect_rate_limit(has_api_key: bool) -> None:
    """Enforce NCBI E-utilities rate limit across threads."""
    global _LAST_CALL_TS
    min_interval = 0.11 if has_api_key else 0.35
    with _RATE_LOCK:
        now = time.monotonic()
        wait = min_interval - (now - _LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.monotonic()


def map_publication_type(pub_types: List[str]) -> str:
    """Map PubMed PublicationTypeList strings to VeriMed-X publication_type."""
    normalized = [p.strip().lower() for p in pub_types if p]
    if any("meta-analysis" in p for p in normalized):
        return "meta_analysis"
    if any("systematic review" in p for p in normalized):
        return "systematic_review"
    if any("randomized controlled trial" in p for p in normalized):
        return "rct"
    if any("practice guideline" in p or "guideline" in p for p in normalized):
        return "guideline"
    if any("cohort" in p or "observational study" in p for p in normalized):
        return "cohort"
    if any("review" in p for p in normalized):
        return "review"
    return "pubmed_abstract"


def is_retracted_publication(pub_types: List[str]) -> bool:
    """Return True if PublicationTypeList marks the article as retracted."""
    return any("retracted publication" in p.strip().lower() for p in pub_types if p)


def _request_with_retry(
    client: httpx.Client,
    url: str,
    params: Dict[str, Any],
    has_api_key: bool,
    retries: int = 1,
) -> httpx.Response:
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        _respect_rate_limit(has_api_key)
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp
        except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.3)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def parse_efetch_xml(xml_text: str) -> List[Dict[str, Any]]:
    """Parse PubMed EFetch XML into structured paper dicts, skipping empty abstracts and retractions."""
    root = ET.fromstring(xml_text)
    papers: List[Dict[str, Any]] = []

    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//MedlineCitation/PMID")
        pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else ""
        if not pmid:
            continue

        pub_types = [
            pt.text.strip()
            for pt in article.findall(".//PublicationTypeList/PublicationType")
            if pt.text and pt.text.strip()
        ]
        if is_retracted_publication(pub_types):
            logger.info("Excluding retracted PubMed article PMID=%s", pmid)
            continue

        abstract_parts = [
            "".join(ab.itertext()).strip()
            for ab in article.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join(p for p in abstract_parts if p).strip()
        if not abstract:
            continue

        title_el = article.find(".//Article/ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""
        if not title:
            continue

        journal_el = article.find(".//Article/Journal/Title")
        journal = journal_el.text.strip() if journal_el is not None and journal_el.text else None

        year_el = article.find(".//Article/Journal/JournalIssue/PubDate/Year")
        if year_el is None:
            year_el = article.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
        year: Optional[int] = None
        if year_el is not None and year_el.text:
            digits = "".join(ch for ch in year_el.text[:4] if ch.isdigit())
            if len(digits) == 4:
                year = int(digits)

        doi: Optional[str] = None
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "doi" and aid.text:
                doi = aid.text.strip()
                break

        papers.append(
            {
                "pmid": pmid,
                "doi": doi,
                "title": title,
                "abstract": abstract,
                "journal": journal,
                "year": year,
                "publication_type": map_publication_type(pub_types),
                "is_retracted": False,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        )

    return papers


def search_and_fetch_pubmed(
    query: str,
    max_results: int = 5,
    timeout_s: float = 8.0,
    api_key: Optional[str] = None,
    client: Optional[httpx.Client] = None,
) -> List[Dict[str, Any]]:
    """
    Search PubMed for `query` and fetch abstracts.
    Raises httpx exceptions on network/timeout failure so callers can report `live_failed`.
    """
    key = api_key if api_key is not None else (os.getenv("NCBI_API_KEY") or "").strip() or None
    has_key = bool(key)

    esearch_params: Dict[str, Any] = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    }
    if key:
        esearch_params["api_key"] = key

    own_client = client is None
    http = client or httpx.Client(timeout=timeout_s)
    try:
        es_resp = _request_with_retry(http, ESEARCH_URL, esearch_params, has_key, retries=1)
        id_list = es_resp.json().get("esearchresult", {}).get("idlist", [])
        if not id_list:
            return []

        efetch_params: Dict[str, Any] = {
            "db": "pubmed",
            "id": ",".join(id_list),
            "retmode": "xml",
        }
        if key:
            efetch_params["api_key"] = key

        ef_resp = _request_with_retry(http, EFETCH_URL, efetch_params, has_key, retries=1)
        return parse_efetch_xml(ef_resp.text)
    finally:
        if own_client:
            http.close()
