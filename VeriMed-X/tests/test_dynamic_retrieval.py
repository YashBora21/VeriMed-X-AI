"""Offline unit tests for Phase C dynamic PubMed retrieval."""

from __future__ import annotations

from types import SimpleNamespace
import httpx
import pytest

from backend.agents.research_agent import filter_by_snapshot, is_sufficient
from backend.retrieval.pubmed_live import (
    is_retracted_publication,
    map_publication_type,
    parse_efetch_xml,
    search_and_fetch_pubmed,
)

SAMPLE_EFETCH_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>11111</PMID>
      <Article>
        <Journal>
          <JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue>
          <Title>Diabetes Care</Title>
        </Journal>
        <ArticleTitle>Metformin and B12 RCT</ArticleTitle>
        <Abstract><AbstractText>Randomized trial showing B12 reduction.</AbstractText></Abstract>
        <PublicationTypeList>
          <PublicationType>Randomized Controlled Trial</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">10.1000/test1</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>22222</PMID>
      <Article>
        <ArticleTitle>Retracted Study</ArticleTitle>
        <Abstract><AbstractText>Should be excluded.</AbstractText></Abstract>
        <PublicationTypeList>
          <PublicationType>Retracted Publication</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>33333</PMID>
      <Article>
        <ArticleTitle>No Abstract Study</ArticleTitle>
        <PublicationTypeList>
          <PublicationType>Journal Article</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_publication_type_mapping():
    assert map_publication_type(["Randomized Controlled Trial"]) == "rct"
    assert map_publication_type(["Meta-Analysis"]) == "meta_analysis"
    assert map_publication_type(["Systematic Review"]) == "systematic_review"
    assert map_publication_type(["Practice Guideline"]) == "guideline"
    assert map_publication_type(["Journal Article"]) == "pubmed_abstract"


def test_parse_efetch_excludes_retracted_and_empty_abstracts():
    papers = parse_efetch_xml(SAMPLE_EFETCH_XML)
    assert len(papers) == 1
    p = papers[0]
    assert p["pmid"] == "11111"
    assert p["doi"] == "10.1000/test1"
    assert p["publication_type"] == "rct"
    assert p["year"] == 2023
    assert is_retracted_publication(["Retracted Publication"]) is True


def test_search_and_fetch_timeout_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(httpx.ReadTimeout):
            search_and_fetch_pubmed("metformin", client=client)


def test_is_sufficient_checks_count_and_entities():
    chunks = [
        {"text": "Metformin reduces vitamin B12 levels.", "authority_score": 0.8},
        {"text": "Long-term metformin therapy requires monitoring.", "authority_score": 0.8},
        {"text": "B12 deficiency is associated with neuropathy.", "authority_score": 0.8},
    ]
    assert is_sufficient(chunks, ["metformin"], min_chunks=3) is True
    assert is_sufficient(chunks[:2], ["metformin"], min_chunks=3) is False
    assert is_sufficient(chunks, ["insulin"], min_chunks=3) is False


def test_filter_by_snapshot():
    docs = [
        SimpleNamespace(metadata={"first_seen_at": "2025-01-01T00:00:00Z"}),
        SimpleNamespace(metadata={"first_seen_at": "2026-06-01T00:00:00Z"}),
    ]
    filtered = filter_by_snapshot(docs, "2025-12-31")
    assert len(filtered) == 1
    assert filtered[0].metadata["first_seen_at"] == "2025-01-01T00:00:00Z"
