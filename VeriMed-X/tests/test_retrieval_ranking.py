"""
Regression test: retrieval ranking must follow relevance, not authority alone.

Before the fix, _to_evidence_chunks sorted by authority_score, so every
guideline chunk (0.90–0.98) outranked every PubMed chunk (0.80) and a
warfarin question was answered from diabetes guidelines.
"""
from __future__ import annotations

from langchain_core.documents import Document

from backend.agents.research_agent import ResearchAgent


class _FakeRetriever:
    def __init__(self, results):
        self.results = results  # sub-query text -> list[Document]

    def invoke(self, text):
        return self.results[text]


def _doc(text, source, pub_type, source_name):
    return Document(page_content=text, metadata={
        "source": source, "publication_type": pub_type, "source_name": source_name,
        "source_type": "guideline" if source in ("who", "icmr") else "paper",
    })


def _agent(results):
    agent = ResearchAgent.__new__(ResearchAgent)   # skip __init__ (no LLM client needed)
    agent.retriever = _FakeRetriever(results)
    return agent


def test_relevant_pubmed_outranks_irrelevant_guidelines():
    warfarin = _doc("Warfarin drug interactions increase bleeding.", "pubmed", "paper", "PubMed")
    guidelines = [_doc(f"Diabetes guideline section {i} " + "x" * 400, "who", "guideline", "WHO")
                  for i in range(15)]
    # Both sub-queries rank the warfarin paper first; guidelines trail.
    results = {"q1": [warfarin] + guidelines, "q2": [warfarin] + guidelines[::-1]}
    agent = _agent(results)

    docs = agent._retrieve_all([{"text": "q1"}, {"text": "q2"}])
    chunks = agent._to_evidence_chunks(docs, effective_top_k=5)

    assert chunks[0]["source_name"] == "PubMed"
    assert "Warfarin" in chunks[0]["text"]


def test_fusion_dedupes_and_rewards_multi_query_hits():
    a = _doc("A appears in both sub-queries", "pubmed", "paper", "PubMed")
    b = _doc("B appears once, ranked first", "pubmed", "paper", "PubMed")
    c = _doc("C appears once", "pubmed", "paper", "PubMed")
    agent = _agent({"q1": [b, a], "q2": [c, a]})

    docs = agent._retrieve_all([{"text": "q1"}, {"text": "q2"}])

    assert [d.page_content[0] for d in docs][0] == "A"    # 2 hits beat 1 top hit
    assert len(docs) == 3                                  # deduplicated
    assert "_fused_score" not in a.metadata                # docstore originals untouched


def test_authority_breaks_near_ties():
    paper = _doc("same relevance paper", "pubmed", "paper", "PubMed")
    who = _doc("same relevance guideline", "who", "guideline", "WHO")
    agent = _agent({"q1": [paper], "q2": [who]})   # identical fused scores

    docs = agent._retrieve_all([{"text": "q1"}, {"text": "q2"}])
    chunks = agent._to_evidence_chunks(docs, effective_top_k=2)

    assert chunks[0]["source_name"] == "WHO"
