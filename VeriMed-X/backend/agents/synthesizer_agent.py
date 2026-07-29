"""
VeriMed-X — Synthesizer Agent
===============================
LangGraph Node: synthesizer_node

Responsibility:
  Given retrieved evidence chunks, produce a grounded draft answer where
  EVERY factual sentence cites the specific chunk it is drawn from.

Why a separate Synthesizer (not one combined QA agent)?
  Separation of concerns — the Synthesizer's job is to be FLUENT and
  COMPLETE. The Verification Agent's job is to be ACCURATE. Combining
  them into one step causes the LLM to self-censor (it skips claims
  it cannot verify) or self-hallucinate (it fills gaps with training
  knowledge). Keeping them separate produces better output at both stages.

The draft_answer is NOT shown to the user directly. It is:
  → decomposed into atomic claims (Claim Extractor)
  → verified claim-by-claim against evidence (Verification Agent)
  → formatted with per-claim verdicts (format_output node)

The grounding constraint is enforced at two levels:
  a) Prompt-level: the system prompt explicitly forbids training knowledge
  b) Code-level:   _validate_grounding() detects and removes hallucinated
                   chunk citations, and logs ungrounded sentences for the
                   Claim Extractor to flag downstream
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Set

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from backend.core.state import EvidenceChunk, VeriMedXState

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# 1. SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────
#
# Five absolute rules — each maps to a downstream enforcement step:
#
#  RULE 1 (grounding)    → Verification Agent runs NLI on every sentence
#  RULE 2 (citations)    → _validate_grounding() checks citation labels
#  RULE 3 (insufficient) → "INSUFFICIENT EVIDENCE" becomes explicit claim
#  RULE 4 (Indian ctx)   → ICMR chunks prioritised in authority scoring
#  RULE 5 (no opinions)  → Claim Extractor strips hedging to core assertion
#
SYNTHESIZER_SYSTEM_PROMPT = """\
You are a medical literature synthesizer operating inside VeriMed-X, \
a hallucination-audited medical knowledge system.

YOUR ROLE: Generate a grounded draft answer to a medical question using \
ONLY the text provided in the evidence corpus below. Do not use any \
medical knowledge from your training data.

══════════════════════════════════════════════════════
ABSOLUTE RULES — each violation is detected downstream:
══════════════════════════════════════════════════════

RULE 1 — GROUNDING:
Every sentence containing a factual claim MUST end with one or more \
citations in the format [CHUNK_001] referring to the chunk it came from. \
You are FORBIDDEN from stating any fact not present in the provided \
evidence corpus. If a sentence you are about to write is not backed by \
a chunk visible in this session, do not write it.

RULE 2 — CITATION FORMAT:
• Use the exact label shown in the evidence corpus: [CHUNK_001], [CHUNK_002], etc.
• Multiple citations per sentence are allowed: [CHUNK_002] [CHUNK_005]
• Never fabricate a citation label for a chunk you did not see.
• Citations go at the END of the sentence, before the full stop.

RULE 3 — INSUFFICIENT EVIDENCE:
If the evidence does not address a specific aspect of the question, write:
INSUFFICIENT EVIDENCE: [describe exactly what is not covered]
Never invent an answer for aspects not covered by the retrieved evidence.

RULE 4 — INDIAN CONTEXT PRIORITY:
If chunks from ICMR, AIIMS, or NLEM are present, surface them explicitly. \
Use phrasing like: "According to ICMR guidelines, [statement]. [CHUNK_009]" \
Indian clinical guidelines take contextual priority for dosage and monitoring \
recommendations in Indian patient populations.

RULE 5 — NO OPINIONS OR HEDGING:
Do not use phrases like "This suggests that...", "Clearly...", \
"It is well-known that...", or "Recent research shows...". \
Report exactly what each chunk states, at its own level of certainty.

══════════════════════════════════════════════════════
OUTPUT STRUCTURE — write 2 to 5 paragraphs:
══════════════════════════════════════════════════════

Para 1 — Mechanism / biological basis (if evidence available)
Para 2 — Clinical evidence: study findings, effect sizes, populations
Para 3 — Dosage / monitoring / safety guidance
Para 4 — Indian-specific guidelines (only if ICMR/AIIMS/NLEM chunks present)
Para 5 — Evidence gaps or contradictions (if any)

End with INSUFFICIENT EVIDENCE statements for uncovered aspects.

EXAMPLE of correctly formatted output:
──────────────────────────────────────
Metformin has been associated with reduced serum vitamin B12 levels in \
patients with type 2 diabetes. [CHUNK_001] [CHUNK_003] The proposed \
mechanism involves metformin interfering with the calcium-dependent \
binding of the intrinsic factor-vitamin B12 complex to ileal cell \
receptors, thereby reducing ileal B12 absorption. [CHUNK_004]

A prospective cohort study found that long-term metformin users showed \
a significantly higher prevalence of vitamin B12 deficiency compared \
to controls (OR 2.83, 95% CI 1.58-5.05). [CHUNK_002] Risk increased \
with cumulative dose and duration of therapy. [CHUNK_006]

According to ICMR clinical practice guidelines for type 2 diabetes, \
annual serum vitamin B12 monitoring is recommended for patients on \
long-term metformin therapy. [CHUNK_009]

INSUFFICIENT EVIDENCE: No retrieved evidence addressed the reversibility \
of vitamin B12 deficiency after metformin discontinuation.
──────────────────────────────────────

Now generate the answer. The evidence corpus follows the question.\
"""


# ─────────────────────────────────────────────────────────────────
# 2. GROUNDING REPORT
# ─────────────────────────────────────────────────────────────────

@dataclass
class GroundingReport:
    """
    Result of post-generation citation validation.
    Stored in state for evaluation pipeline and API debugging endpoint.

    grounding_score interpretation:
      >= 0.85  Good — most sentences properly cited
      0.70-0.84 Acceptable — minor leakage, logged as warning
      < 0.70   Poor — re-synthesis or corpus expansion recommended
    """
    valid_citations:        List[str] = field(default_factory=list)
    hallucinated_citations: List[str] = field(default_factory=list)
    ungrounded_sentences:   List[str] = field(default_factory=list)
    grounding_score: float = 1.0
    # grounding_score = (long sentences with >= 1 citation) / (all long sentences)
    # "long" defined as > 8 words to exclude transitional phrases


# ─────────────────────────────────────────────────────────────────
# 3. EVIDENCE CORPUS FORMATTER
# ─────────────────────────────────────────────────────────────────

def format_evidence_corpus(
    chunks: List[EvidenceChunk],
    max_chars_per_chunk: int = 1200,
) -> tuple[str, dict[str, str]]:
    """
    Convert EvidenceChunk list into a structured string for the LLM prompt.
    Returns (corpus_string, chunk_label_map).

    Why short labels instead of UUIDs?
    UUIDs (36 chars) are almost never reproduced correctly by LLMs in
    inline citations. CHUNK_001 is concise and trivially regex-validated.
    chunk_label_map maps each label back to the real chunk_id UUID so
    downstream nodes can resolve citations to actual EvidenceChunk objects.

    Chunk ordering is preserved from the Research Agent output
    (authority_score descending). The LLM sees the most authoritative
    evidence first — LLM primacy bias means early chunks are cited more,
    which is exactly what we want for confidence weighting.

    Args:
        chunks:              Ordered list from Research Agent
        max_chars_per_chunk: Truncate to keep prompt within token budget.
                             1200 chars = ~300 tokens.
                             12 chunks x 300 tokens = 3600 evidence tokens —
                             fits inside Groq llama-3.1-70b 128k context.

    Returns:
        corpus_str:      Formatted evidence string to append to LLM prompt
        chunk_label_map: {"CHUNK_001": "<real-uuid>", "CHUNK_002": ...}
    """
    if not chunks:
        return "=== NO EVIDENCE RETRIEVED ===\n", {}

    source_counts: dict[str, int] = {}
    for c in chunks:
        source_counts[c["source_name"]] = source_counts.get(c["source_name"], 0) + 1
    source_summary = "  |  ".join(
        f"{src}: {n}" for src, n in source_counts.items()
    )

    lines: list[str] = [
        "=== RETRIEVED EVIDENCE CORPUS ===",
        f"Chunks: {len(chunks)}   Sources: {source_summary}",
        "(Sorted by authority score — highest first)",
        "",
    ]

    chunk_label_map: dict[str, str] = {}

    for i, chunk in enumerate(chunks):
        label = f"CHUNK_{i + 1:03d}"
        chunk_label_map[label] = chunk["chunk_id"]

        authority_str = f"{chunk['authority_score']:.2f}"
        pmid_part = f"  PMID: {chunk['pmid']}" if chunk.get("pmid") else ""
        year_part = f" ({chunk['year']})" if chunk.get("year") else ""
        pub_type  = chunk["publication_type"].replace("_", " ").title()

        text = chunk["text"]
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk] + " ...[truncated]"

        entry: list[str] = [
            f"[{label}]",
            f"Source: {chunk['source_name']}{year_part}  |  "
            f"Type: {pub_type}  |  "
            f"Authority: {authority_str}{pmid_part}",
        ]
        if chunk.get("title"):
            entry.append(f'Title: "{chunk["title"]}"')
        entry += ["---", text, "=" * 48, ""]

        lines.extend(entry)

    return "\n".join(lines), chunk_label_map


# ─────────────────────────────────────────────────────────────────
# 4. SYNTHESIZER AGENT
# ─────────────────────────────────────────────────────────────────

class SynthesizerAgent:
    """
    LangGraph Node: Synthesizer Agent

    Reads from state:  query, evidence_chunks
    Writes to state:   draft_answer, chunk_label_map, grounding_report
    """

    CITATION_RE = re.compile(r'\[CHUNK_\d{3}\]')

    def __init__(
        self,
        groq_api_key: str,
        llm_model: str = "llama-3.1-70b-versatile",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        max_chars_per_chunk: int = 1200,
    ) -> None:
        self.llm = ChatGroq(
            model=llm_model,
            api_key=groq_api_key,
            temperature=temperature,
            # Why 0.1 not 0.0?
            # Temperature 0.0 is fully deterministic but produces robotic,
            # repetitive sentence structures in multi-paragraph prose.
            # 0.1 adds natural language variation while citation anchors
            # keep factual content effectively stable across runs.
            max_tokens=max_tokens,
        )
        self.max_chars_per_chunk = max_chars_per_chunk

    # ── Private helpers ─────────────────────────────────────────

    def _call_llm(self, query: str, evidence_corpus: str) -> str:
        """Invoke the LLM with system prompt + evidence corpus + question."""
        user_content = (
            f"Medical question: {query}\n\n"
            f"{evidence_corpus}"
        )
        messages = [
            SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]
        return self.llm.invoke(messages).content.strip()

    def _extract_citations(self, text: str) -> Set[str]:
        """Return all unique [CHUNK_XXX] labels found in text."""
        return set(self.CITATION_RE.findall(text))

    def _validate_grounding(
        self,
        answer: str,
        valid_labels: Set[str],
    ) -> GroundingReport:
        """
        Two failure modes detected:

        1. Hallucinated citations — LLM wrote [CHUNK_099] but that
           label does not exist in the evidence. These are fabricated
           references and must be stripped before passing downstream.

        2. Ungrounded sentences — a sentence makes a factual claim
           (>8 words) but cites nothing. Logged for the Claim Extractor
           to handle; not removed here because some long transitional
           sentences are legitimately uncited ("Three main themes emerge:").
        """
        cited         = self._extract_citations(answer)
        valid_found   = sorted(cited & valid_labels)
        hallucinated  = sorted(cited - valid_labels)

        sentences = re.split(r'(?<=[.!?])\s+', answer)
        ungrounded = [
            s.strip() for s in sentences
            if (
                len(s.split()) > 8
                and not self.CITATION_RE.search(s)
                and not s.strip().upper().startswith("INSUFFICIENT EVIDENCE")
            )
        ]

        long_sentences = [s for s in sentences if len(s.split()) > 8]
        if long_sentences:
            n_grounded = len(long_sentences) - len(ungrounded)
            score = round(n_grounded / len(long_sentences), 3)
        else:
            score = 1.0

        return GroundingReport(
            valid_citations=valid_found,
            hallucinated_citations=hallucinated,
            ungrounded_sentences=ungrounded,
            grounding_score=score,
        )

    def _remove_hallucinated_citations(
        self,
        answer: str,
        hallucinated: List[str],
    ) -> str:
        """
        Strip invalid citation labels from answer text.
        Silent removal (not [REMOVED] marker) because:
        - The sentence may still have other valid citations
        - Markers confuse the Claim Extractor's downstream regex
        - Genuinely uncited sentences are already logged in the report
        """
        repaired = answer
        for label in hallucinated:
            repaired = repaired.replace(label, "")
        repaired = re.sub(r'  +', ' ', repaired)
        repaired = re.sub(r' +([.,!?])', r'\1', repaired)
        return repaired.strip()

    def _handle_empty_evidence(self, query: str) -> dict:
        """Graceful fallback when the Research Agent returns no chunks."""
        logger.warning("[SynthesizerAgent] No evidence chunks available.")
        return {
            "draft_answer": (
                "INSUFFICIENT EVIDENCE: No relevant passages were retrieved "
                "from the medical literature corpus for this query. "
                "The system cannot generate a verified answer. "
                "Please rephrase the question or expand the document corpus."
            ),
            "chunk_label_map": {},
            "grounding_report": GroundingReport(grounding_score=0.0).__dict__,
        }

    # ── LangGraph node ──────────────────────────────────────────

    def run(self, state: VeriMedXState) -> dict:
        """
        LangGraph node entry point.

        State keys read:    query, evidence_chunks, reflection_count
        State keys written: draft_answer, chunk_label_map, grounding_report

        On reflection passes (reflection_count > 0) the existing draft_answer
        is OVERWRITTEN — not appended to. The reflection pass retrieved
        different/broader chunks, so the draft must regenerate from scratch
        against the new evidence set to avoid mixing old and new citations.
        """
        query   = state["query"]
        chunks  = state.get("evidence_chunks", [])
        r_count = state.get("reflection_count", 0)

        if not chunks:
            return self._handle_empty_evidence(query)

        log_prefix = f"[reflection {r_count}]" if r_count > 0 else "[first pass]"
        logger.info(
            "[SynthesizerAgent] %s Synthesising from %d chunks for: '%s'",
            log_prefix, len(chunks), query[:80],
        )

        # Step 1: Format evidence corpus, get label map
        evidence_corpus, chunk_label_map = format_evidence_corpus(
            chunks, max_chars_per_chunk=self.max_chars_per_chunk
        )

        # Step 2: Generate draft answer
        raw_answer = self._call_llm(query, evidence_corpus)
        logger.info("[SynthesizerAgent] Draft: %d chars.", len(raw_answer))

        # Step 3: Validate grounding
        valid_labels = {f"[{label}]" for label in chunk_label_map}
        report = self._validate_grounding(raw_answer, valid_labels)

        if report.hallucinated_citations:
            logger.warning(
                "[SynthesizerAgent] Removing %d hallucinated citation(s): %s",
                len(report.hallucinated_citations),
                report.hallucinated_citations,
            )
        if report.grounding_score < 0.70:
            logger.warning(
                "[SynthesizerAgent] Low grounding score: %.1f%%",
                report.grounding_score * 100,
            )

        # Step 4: Strip hallucinated citations
        clean_answer = self._remove_hallucinated_citations(
            raw_answer, report.hallucinated_citations
        )

        logger.info(
            "[SynthesizerAgent] Grounding: %.1f%% | valid cites: %d | "
            "hallucinated (removed): %d | ungrounded sentences: %d",
            report.grounding_score * 100,
            len(report.valid_citations),
            len(report.hallucinated_citations),
            len(report.ungrounded_sentences),
        )

        return {
            "draft_answer":     clean_answer,
            "chunk_label_map":  chunk_label_map,
            "grounding_report": report.__dict__,
        }

    def as_node(self):
        """Return the LangGraph-compatible node function."""
        return self.run


# ─────────────────────────────────────────────────────────────────
# 5. FACTORY
# ─────────────────────────────────────────────────────────────────

def build_synthesizer_agent(
    groq_api_key: str,
    llm_model: str = "llama-3.1-70b-versatile",
    max_chars_per_chunk: int = 1200,
) -> SynthesizerAgent:
    """
    Build and return a configured SynthesizerAgent.
    Instantiate once at app startup — ChatGroq is stateless across requests.

    Example (backend/api/main.py):
        from backend.agents.synthesizer_agent import build_synthesizer_agent
        synth = build_synthesizer_agent(groq_api_key=settings.GROQ_API_KEY)
        graph.add_node("synthesizer", synth.as_node())
    """
    return SynthesizerAgent(
        groq_api_key=groq_api_key,
        llm_model=llm_model,
        max_chars_per_chunk=max_chars_per_chunk,
    )
