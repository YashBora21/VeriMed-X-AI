"""
Regression tests for per-claim verdict aggregation (bug B4).

The old aggregation averaged entailment over ALL retrieved chunks, so a
claim entailed at 0.99 by one source out of 12 scored ~0.08 and came out
INSUFFICIENT_EVIDENCE. The verdict is now decided from the chunks that
take a side (entailment or contradiction >= 0.55), weighted by authority.
"""
from __future__ import annotations

import asyncio

from backend.agents.verification_agent import VerificationAgent


class _ScriptedNLI:
    """Returns pre-set NLI scores per chunk text, in pair order."""

    def __init__(self, by_text):
        self.by_text = by_text

    def score_pairs(self, pairs, batch_size=8):
        return [self.by_text[premise] for premise, _ in pairs]


NEUTRAL = {"entailment": 0.02, "neutral": 0.96, "contradiction": 0.02}
ENTAIL = {"entailment": 0.99, "neutral": 0.009, "contradiction": 0.001}
CONTRA = {"entailment": 0.002, "neutral": 0.176, "contradiction": 0.822}
WEAK = {"entailment": 0.45, "neutral": 0.50, "contradiction": 0.05}


def _chunk(i: int, text: str, authority: float = 0.85, source: str = "PubMed") -> dict:
    return dict(
        chunk_id=f"c{i}", text=text, source="pubmed", source_name=source,
        source_type="paper", publication_type="cohort_study",
        authority_score=authority, pmid=str(1000 + i), url=None,
        title=f"Paper {i}", year=2020, origin="bootstrap", retrieved_at=None,
    )


def _claim(cid: str = "C001", text: str = "Metformin may reduce vitamin B12 levels.") -> dict:
    return dict(claim_id=cid, claim_text=text, position=1, is_priority=False,
                cited_chunks=[], is_grounded=True, is_insufficient=False)


def _run(chunks_and_scores, claims=None):
    chunks = [c for c, _ in chunks_and_scores]
    agent = VerificationAgent(nli_verifier=_ScriptedNLI({c["text"]: s for c, s in chunks_and_scores}))
    out = asyncio.run(agent.run({"claims": claims or [_claim()], "evidence_chunks": chunks}))
    return out


def test_one_strong_source_among_twelve_is_supported():
    """Exact B4 reproduction: 1 entailing chunk + 11 neutral ones."""
    pairs = [(_chunk(0, "entails"), ENTAIL)] + [(_chunk(i, f"neutral {i}"), NEUTRAL) for i in range(1, 12)]
    v = _run(pairs)["verdicts"][0]
    assert v["verdict"] == "SUPPORTED"
    assert v["confidence"] >= 0.95
    assert v["nli_score"] >= 0.95          # best-chunk raw entailment
    assert len(v["supporting_evidence"]) == 1


def test_balanced_support_and_contradiction_is_inconclusive():
    pairs = [(_chunk(0, "entails", 0.85), ENTAIL), (_chunk(1, "Metformin does not reduce vitamin B12 levels", 0.90, "WHO"), CONTRA)]
    out = _run(pairs)
    v = out["verdicts"][0]
    assert v["verdict"] == "EVIDENCE_INCONCLUSIVE"
    assert len(v["supporting_evidence"]) == 1 and len(v["contradicting_evidence"]) == 1
    cr = out["conflict_resolution"]
    assert out["has_conflict"] is True
    assert cr["inconclusive_count"] == 1
    assert cr["supporting_sources"] == 1 and cr["contradicting_sources"] == 1


def test_support_dominating_by_authority_wins():
    pairs = [
        (_chunk(0, "e0", 0.95), ENTAIL), (_chunk(1, "e1", 0.92), ENTAIL), (_chunk(2, "e2", 0.90), ENTAIL),
        (_chunk(3, "Metformin has no effect on vitamin B12 levels", 0.65), CONTRA),
    ]
    v = _run(pairs)["verdicts"][0]
    assert v["verdict"] == "SUPPORTED"
    # Confidence is discounted by the dissenting share of authority.
    assert 0.6 < v["confidence"] < 0.99


def test_contradiction_only_is_contradicted():
    pairs = [(_chunk(0, "Metformin does not reduce vitamin B12 levels"), CONTRA)] + [(_chunk(i, f"n{i}"), NEUTRAL) for i in range(1, 8)]
    v = _run(pairs)["verdicts"][0]
    assert v["verdict"] == "CONTRADICTED"
    assert v["confidence"] > 0.8


def test_weak_partial_entailment_is_not_supported():
    pairs = [(_chunk(0, "weak"), WEAK), (_chunk(1, "n1"), NEUTRAL)]
    v = _run(pairs)["verdicts"][0]
    assert v["verdict"] == "NOT_SUPPORTED"


def test_all_neutral_is_insufficient():
    pairs = [(_chunk(i, f"n{i}"), NEUTRAL) for i in range(6)]
    v = _run(pairs)["verdicts"][0]
    assert v["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_resolver_counts_distinct_sources_not_chunks():
    """Two chunks from the same paper count as one study (FR8a)."""
    same_paper_a = _chunk(0, "a")
    same_paper_b = dict(_chunk(1, "b"), pmid=same_paper_a["pmid"])
    pairs = [(same_paper_a, ENTAIL), (same_paper_b, ENTAIL), (_chunk(2, "c"), ENTAIL)]
    cr = _run(pairs)["conflict_resolution"]
    assert cr["supporting_sources"] == 2
    assert cr["contradicting_sources"] == 0


# ── NLI pair pruning (latency) ─────────────────────────────────────────
from backend.agents.verification_agent import select_candidate_chunks  # noqa: E402


def test_candidates_keep_cited_and_most_similar_even_if_last():
    filler = [_chunk(i, f"Unrelated guideline text about hypertension screening {i}") for i in range(10)]
    cited = _chunk(20, "Insulin initiation criteria in type 2 diabetes")
    relevant = _chunk(21, "Metformin therapy reduces serum vitamin B12 levels over time")
    chunks = filler + [cited, relevant]
    claim = dict(_claim(text="Metformin reduces vitamin B12 levels."), cited_chunks=["CHUNK_011"])
    label_map = {"CHUNK_011": cited["chunk_id"]}

    cands = select_candidate_chunks(claim, chunks, label_map, max_chunks=3)

    ids = [c["chunk_id"] for c in cands]
    assert cited["chunk_id"] in ids          # cited always kept
    assert relevant["chunk_id"] in ids       # lexically closest kept despite being last
    assert len(cands) == 3


def test_candidates_disabled_or_small_sets_return_all():
    chunks = [_chunk(i, f"t{i}") for i in range(4)]
    assert len(select_candidate_chunks(_claim(), chunks, {}, max_chunks=5)) == 4
    assert len(select_candidate_chunks(_claim(), chunks * 3, {}, max_chunks=0)) == 12


def test_pruned_run_still_finds_late_supporting_chunk():
    """B4 scenario with pruning on: the one entailing chunk is the 12th."""
    pairs = [(_chunk(i, f"neutral text about blood pressure {i}"), NEUTRAL) for i in range(11)]
    pairs.append((_chunk(11, "Metformin may reduce vitamin B12 levels in long-term users"), ENTAIL))
    v = _run(pairs)["verdicts"][0]
    assert v["verdict"] == "SUPPORTED"


# ── Off-topic contradiction guard and attribution stripping ────────────
import pytest  # noqa: E402
from backend.agents.verification_agent import nli_hypothesis  # noqa: E402


def test_off_topic_contradiction_is_ignored():
    """DeBERTa gave C=1.00 for a digoxin chunk vs an allopurinol claim."""
    pairs = [(_chunk(0, "Digoxin is a cardiac glycoside used in congestive heart failure"), CONTRA)]
    v = _run(pairs, claims=[_claim(text="Allopurinol is the first-line drug for preventing gout flares.")])["verdicts"][0]
    assert v["verdict"] != "CONTRADICTED"


def test_on_topic_contradiction_still_counts():
    pairs = [(_chunk(0, "Metformin rarely produces hypoglycaemia when used as monotherapy"), CONTRA)]
    v = _run(pairs, claims=[_claim(text="Metformin frequently causes hypoglycaemia as monotherapy.")])["verdicts"][0]
    assert v["verdict"] == "CONTRADICTED"


@pytest.mark.parametrize("claim,expected", [
    ("The WHO guideline lists chronic kidney disease with eGFR < 30 as a contraindication to metformin use.",
     "Chronic kidney disease with eGFR < 30 is a contraindication to metformin use."),
    ("According to ICMR, the drug must be stopped when eGFR is below 30.",
     "The drug must be stopped when eGFR is below 30."),
    ("ICMR explicitly states that metformin is contraindicated in renal insufficiency.",
     "Metformin is contraindicated in renal insufficiency."),
    ("In the ICMR 2018 guidelines, metformin is first line.", "Metformin is first line."),
    # clinical qualifiers and plain claims are untouched
    ("In patients with CKD, metformin dose should be halved.",
     "In patients with CKD, metformin dose should be halved."),
    ("Metformin is contraindicated in CKD.", "Metformin is contraindicated in CKD."),
    ("The WHO guideline recommends referral for eGFR < 30.",
     "The WHO guideline recommends referral for eGFR < 30."),
])
def test_nli_hypothesis_strips_only_attribution(claim, expected):
    assert nli_hypothesis(claim) == expected


@pytest.mark.parametrize("claim,expected", [
    ("An HbA1c value of >= 6.5% is diagnostic of diabetes according to the ICMR Guidelines for Management of Type 2 Diabetes.",
     "An HbA1c value of >= 6.5% is diagnostic of diabetes."),
    ("Metformin is first line, as per WHO 2020.", "Metformin is first line."),
    ("The maximum dose is 2500 mg per day.", "The maximum dose is 2500 mg per day."),
])
def test_nli_hypothesis_strips_trailing_attribution(claim, expected):
    assert nli_hypothesis(claim) == expected
