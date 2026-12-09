"""
VeriMed-X — Claim Extractor Agent
====================================
LangGraph Node: claim_extractor_node

Responsibility:
  Decompose the Synthesizer's draft answer into a flat list of atomic,
  independently-verifiable factual claims — one assertion per claim.

Why this step exists:
  The Verification Agent (DeBERTa NLI) works best on short, focused
  hypothesis sentences. A paragraph like:

    "Metformin reduces B12 levels and long-term users have higher risk
     of deficiency. [CHUNK_001] [CHUNK_002] Annual monitoring is
     recommended by ICMR. [CHUNK_009]"

  contains THREE verifiable assertions. Verifying the paragraph as a
  whole produces one coarse verdict. Verifying each assertion individually
  produces three fine-grained verdicts with separate confidence scores —
  which is the core UX differentiator of VeriMed-X.

What "atomic" means here:
  One claim = one subject + one predicate + all directly attached
  quantitative and epistemic qualifiers. Never compound.

  Compound:  "Metformin reduces B12 AND increases homocysteine."
  Atomic:    Claim 1: "Metformin reduces B12 levels."
             Claim 2: "Metformin increases homocysteine levels."

  Hedged claims — preserve the hedge, split the compound:
  Input:     "Metformin might reduce B12 AND may increase homocysteine."
  Atomic:    Claim 1: "Metformin might reduce B12 levels."
             Claim 2: "Metformin may increase homocysteine levels."

  Why preserve hedging?
  "Metformin causes B12 deficiency" and "Metformin may cause B12
  deficiency" are not the same clinical statement. The claim_text
  is displayed to users — it must not overstate what the evidence
  says. The NLI confidence score captures numerical uncertainty;
  the claim text captures the evidence's own stated certainty level.

Enforcement strategy:
  a) System prompt with explicit rules + worked examples (soft constraint)
  b) JSON schema validation post-parse (hard constraint)
  c) Regex-based fallback extractor if LLM produces unparseable output
     (ensures the pipeline never stalls on bad LLM JSON)
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional, Set

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from backend.core.state import AtomicClaim, VeriMedXState

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# 1.  PRIORITY KEYWORD SETS
# ─────────────────────────────────────────────────────────────────
#
# Claims containing these terms carry direct patient-safety risk and
# receive extra verification weight in the Verification Agent.
# Kept as frozensets for O(1) lookup.

# Safety-critical categories per Phase 1 §10: dosage, contraindication,
# drug interaction (plus explicit toxicity/overdose warnings).
#
# Matched on WORD BOUNDARIES. The previous substring match flagged most
# claims: "iu" hit "calcium", "unit" hit "community", and generic words
# such as "deficiency", "daily", "check", "monitor" or "serious" hit
# almost every claim about metformin and B12 (15 of 20 in one answer).
PRIORITY_PATTERN: re.Pattern[str] = re.compile(
    r"""
    \b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|g|iu|units?|ml|mmol)\b   # dose quantity: "500 mg", "1000mcg"
    | \bdos(?:e|es|age|ages|ing)\b                          # dose / dosage / dosing
    | \b(?:once|twice|three\ times)\ (?:daily|a\ day|weekly)\b
    | \btitrat\w*  | \btaper\w*
    | \bcontraindicat\w*                                    # contraindicated / contraindication
    | \bdo\ not\ (?:use|take|give|prescribe)\b
    | \bshould\ (?:be\ )?avoid\w*  | \bblack[-\ ]box\b
    | \binteract\w*  | \bco-?administ\w*  | \bconcomitant\w*
    | \b(?:potentiat|inhibit)\w*\ (?:the\ )?(?:metabolism|clearance|effect)
    | \btoxicity\b  | \boverdose\w*  | \blethal\b  | \bfatal\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _is_priority(text: str) -> bool:
    """Return True if the claim is about dosage, contraindication,
    interaction or toxicity (whole-word match)."""
    return bool(PRIORITY_PATTERN.search(text))


# Statements ABOUT THE EVIDENCE (knowledge gaps), not about medicine.
#
# The Synthesizer writes "INSUFFICIENT EVIDENCE: ..." lines; the LLM
# extractor often rephrases them ("X is not described in the retrieved
# evidence", "the corpus lacks guidance on Y") but drops is_insufficient.
# Sent to NLI, such meta-statements are scored against guideline text and
# come back CONTRADICTED with high confidence (seen on 27 claims in the
# 2026-12-09 evaluation). This pattern is the code-side safety net.
EVIDENCE_GAP_PATTERN: re.Pattern[str] = re.compile(
    r"""
    \bretrieved\ (?:\w+\ ){0,3}(?:evidence|documents?|material|excerpts?|sources?|literature|chunks?|passages?|guidelines?|guidance)\b
    | \b(?:present|available|provided|found)\ in\ the\ (?:provided\ |retrieved\ )?(?:evidence|documents?|sources?|corpus)\b
    | \bthe\ documents?\ (?:do|does)\ not\b
    | \bevidence\ (?:set|base|provided|retrieved)\b
    | \b(?:the|this|in\ the)\ corpus\b
    | \bprovided\ (?:evidence|documents?|sources?|excerpts?)\b
    | \b(?:is|are)\ (?:absent|lacking|missing)\b
    | \b(?:is|are)\ not\ (?:described|provided|available|addressed|present|reported|mentioned|covered)\ (?:in|by)\b
    | \blacks?\ (?:supporting\ |any\ |specific\ )?(?:evidence|guidance|data|information)\b
    | \b(?:does|do)\ not\ (?:address|describe|provide|mention|report|cover|present|include)\ (?:\w+\ ){0,2}(?:data|evidence|information|guidance|studies|trials?|mechanism|details?|recommendations?)\b
    | \b(?:not\ explained|unexplained)\ by\b
    | \bno\ (?:\w+\ ){0,3}(?:studies|data|evidence|information|guidelines?|guidance)\ (?:\w+\ ){0,4}(?:are|is|was|were)\ (?:present|available|provided|found|retrieved|identified)\b
    | ^\s*insufficient\ evidence\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _is_evidence_gap(text: str) -> bool:
    """True if the claim describes missing evidence rather than a medical fact."""
    return bool(EVIDENCE_GAP_PATTERN.search(text))


# ─────────────────────────────────────────────────────────────────
# 2.  SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────
#
# Design principle: show, don't just tell.
# The prompt contains a worked example — a compound, hedged input
# sentence and its correct atomic decomposition. LLMs reliably
# generalise from one good example better than from long rule lists.

CLAIM_EXTRACTOR_SYSTEM_PROMPT = """\
You are a medical claim extraction specialist inside VeriMed-X.

INPUT: A medical text that may contain inline citations [CHUNK_001], \
[CHUNK_002], etc.

YOUR TASK: Extract every distinct factual assertion as a separate \
atomic claim. Return ONLY valid JSON — no preamble, no explanation.

══════════════════════════════════════════
RULE 1 — ATOMICITY:
One claim = one subject + one predicate + attached quantitative details.
If a sentence contains two assertions joined by "and", "but", "also", \
"additionally", "while", or "whereas" → split into two claims.
Each claim must be a grammatically complete sentence.

RULE 2 — PRESERVE ORIGINAL WORDING:
Keep all epistemic hedges exactly as they appear in the source sentence:
  "might", "may", "could", "possibly", "potentially",
  "is associated with", "has been linked to", "appears to"

These words carry direct medical meaning. Stripping them changes what \
the evidence actually says — "Metformin causes B12 deficiency" and \
"Metformin may cause B12 deficiency" are not the same clinical statement. \
The claim_text is displayed to users; it must accurately reflect the \
strength of the underlying evidence, not overstate it.

The NLI verifier handles hedged hypotheses correctly: the premise \
"Metformin reduces B12" entails the hypothesis "Metformin may reduce B12" \
at high confidence. You get the right verdict AND the right display text.

ONLY remove non-semantic sentence framing that adds no content:
  Remove: "Studies show that...", "It appears that...",
          "There is evidence that...", "Research suggests that...",
          "It has been demonstrated that..."
  Keep:   Everything after these openers, including any hedging within.

Example:
  Input:  "Studies show that metformin MIGHT reduce B12 in SOME patients, \
           AND MAY also increase homocysteine levels. [CHUNK_001]"
  Output:
    Claim A: "Metformin might reduce vitamin B12 levels in some patients."
    Claim B: "Metformin may increase homocysteine levels."
  (Hedges "might" and "may" are KEPT. "Studies show that" is removed.)

RULE 3 — CITATIONS:
For each claim, record which [CHUNK_XXX] labels appeared in the \
SAME SENTENCE as the claim's source text. Use ONLY labels visible \
in the input — never invent labels.

If the source sentence had no citations, set cited_chunks to [].

RULE 4 — PRIORITY FLAG:
Set is_priority = true ONLY if the claim states:
  • A dosage quantity or dosing schedule (mg, mcg, IU, "twice daily", etc.)
  • A contraindication or "do not use / avoid in" statement
  • A drug–drug or drug–nutrient interaction
  • A toxicity / overdose warning
General associations, mechanisms, monitoring advice and statements
about evidence gaps are NOT priority.

RULE 5 — INSUFFICIENT EVIDENCE LINES:
Lines beginning with "INSUFFICIENT EVIDENCE:" are NOT ignored.
Extract them as claims with is_insufficient = true.
claim_text should summarise the knowledge gap as a statement:
  Input:  "INSUFFICIENT EVIDENCE: No evidence on reversibility after \
           discontinuation."
  Output: "The reversibility of this effect after discontinuation \
           lacks supporting evidence."
  cited_chunks = [], is_priority = false, is_insufficient = true

══════════════════════════════════════════
OUTPUT FORMAT (return ONLY this JSON, nothing else):

{
  "claims": [
    {
      "claim_text":     "Metformin reduces serum vitamin B12 levels in patients with type 2 diabetes.",
      "cited_chunks":   ["CHUNK_001", "CHUNK_003"],
      "is_priority":    false,
      "is_insufficient": false
    },
    {
      "claim_text":     "Long-term metformin use is associated with a higher prevalence of vitamin B12 deficiency (OR 2.83, 95% CI 1.58-5.05).",
      "cited_chunks":   ["CHUNK_002"],
      "is_priority":    false,
      "is_insufficient": false
    },
    {
      "claim_text":     "Annual serum vitamin B12 monitoring is recommended for patients on long-term metformin therapy.",
      "cited_chunks":   ["CHUNK_009"],
      "is_priority":    true,
      "is_insufficient": false
    },
    {
      "claim_text":     "The reversibility of vitamin B12 deficiency after metformin discontinuation lacks supporting evidence.",
      "cited_chunks":   [],
      "is_priority":    false,
      "is_insufficient": true
    }
  ]
}
"""


# ─────────────────────────────────────────────────────────────────
# 3.  JSON PARSING UTILITIES
# ─────────────────────────────────────────────────────────────────

_CITATION_RE = re.compile(r'\[?(CHUNK_\d{3})\]?')
_FENCE_RE    = re.compile(r'```(?:json)?\s*(.*?)\s*```', re.DOTALL)


def _strip_fences(text: str) -> str:
    """Remove markdown code fences if the LLM wraps its JSON in them."""
    match = _FENCE_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def _safe_parse_json(raw: str) -> Optional[dict]:
    """
    Attempt to parse LLM output as JSON.
    Handles three common failure modes:
      1. JSON wrapped in ```json ... ``` fences
      2. Trailing commas (not valid JSON, but common LLM output)
      3. Completely unparseable output → returns None
    """
    cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
    cleaned = _strip_fences(cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt to fix trailing commas before closing brackets
        fixed = re.sub(r',\s*([}\]])', r'\1', cleaned)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            # Extract first {...} block if wrapped in prose
            m = re.search(r'\{.*\}', fixed, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    return None
            return None


# ─────────────────────────────────────────────────────────────────
# 4.  CLAIM EXTRACTOR AGENT
# ─────────────────────────────────────────────────────────────────

class ClaimExtractorAgent:
    """
    LangGraph Node: Claim Extractor Agent

    Reads from state:  draft_answer, chunk_label_map
    Writes to state:   claims
    """

    def __init__(
        self,
        groq_api_key: str,
        llm_model: str = "openai/gpt-oss-20b",
    ) -> None:
        self.llm = ChatGroq(
            model       = llm_model,
            api_key     = groq_api_key,
            temperature = 0.0,
            # Why 0.0?
            # Claim extraction is a deterministic transformation task:
            # the same draft_answer should always produce the same claims.
            # Unlike synthesis (which benefits from slight variation),
            # any randomness here would make evaluation metrics unstable
            # across runs — two runs of the evaluator would score different
            # claim sets from the same input.
            max_tokens   = 4096,
            model_kwargs = {"extra_body": {"reasoning_effort": "low"}},
        )

    # ── Private helpers ─────────────────────────────────────────

    def _call_llm(self, draft_answer: str) -> str:
        """Send the draft answer to the LLM for atomic claim decomposition."""
        messages = [
            SystemMessage(content=CLAIM_EXTRACTOR_SYSTEM_PROMPT),
            HumanMessage(content=f"Medical text:\n\n{draft_answer}"),
        ]
        return self.llm.invoke(messages).content.strip()

    def _validate_cited_chunks(
        self,
        raw_claims: list[dict],
        valid_labels: Set[str],
    ) -> list[dict]:
        """
        Sanitise the cited_chunks field in each raw claim dict.

        Two problems corrected:
        1. Hallucinated labels: ["CHUNK_099"] when only CHUNK_001..012 exist.
           Remove them — same logic as the Synthesizer's citation repair.
        2. Labels with or without brackets: the LLM sometimes returns
           "CHUNK_001" and sometimes "[CHUNK_001]". Normalise to no brackets.
        """
        cleaned = []
        for claim in raw_claims:
            raw_cited = claim.get("cited_chunks", [])
            # Normalise: strip brackets, keep only valid labels
            normalised = [
                _CITATION_RE.sub(r'\1', c)   # "CHUNK_001" or "[CHUNK_001]" → "CHUNK_001"
                for c in raw_cited
            ]
            valid_cited = [c for c in normalised if c in valid_labels]

            if len(valid_cited) < len(normalised):
                dropped = set(normalised) - set(valid_cited)
                logger.warning(
                    "[ClaimExtractor] Dropped hallucinated chunk labels: %s", dropped
                )

            cleaned.append({**claim, "cited_chunks": valid_cited})
        return cleaned

    def _build_atomic_claims(
        self,
        raw_claims: list[dict],
    ) -> List[AtomicClaim]:
        """
        Convert validated raw dicts from the LLM into typed AtomicClaim objects.
        Assigns sequential claim_id ("C001", "C002", ...) and sets
        is_grounded and is_priority based on the claim content.
        """
        claims: List[AtomicClaim] = []

        for i, raw in enumerate(raw_claims):
            claim_text   = raw.get("claim_text", "").strip()
            cited        = raw.get("cited_chunks", [])
            is_insuff    = bool(raw.get("is_insufficient", False))

            # Re-check is_priority using keyword matching as a safety net —
            # the LLM may miss priority flags, but keywords never lie.
            # Safety net: rephrased "INSUFFICIENT EVIDENCE" lines must not reach NLI.
            if not is_insuff and _is_evidence_gap(claim_text):
                is_insuff = True

            llm_priority  = bool(raw.get("is_priority", False))
            code_priority = _is_priority(claim_text)
            # "No evidence" statements are knowledge gaps, not safety claims.
            is_prio       = (llm_priority or code_priority) and not is_insuff

            if not claim_text:
                logger.debug("[ClaimExtractor] Skipping empty claim at position %d.", i + 1)
                continue

            claims.append(AtomicClaim(
                claim_id      = f"C{i + 1:03d}",
                claim_text    = claim_text,
                position      = i + 1,
                is_priority   = is_prio,
                cited_chunks  = cited,
                is_grounded   = len(cited) > 0,
                is_insufficient = is_insuff,
            ))

        return claims

    def _fallback_extraction(
        self,
        draft_answer: str,
        valid_labels: Set[str],
    ) -> List[AtomicClaim]:
        """
        Regex-based fallback for when the LLM produces unparseable JSON.

        Guarantees the pipeline never stalls — at worst, each sentence
        in the draft answer becomes one (un-atomized) claim. Verification
        still runs; results are just coarser.

        Triggered only on JSON parse failure. Logged prominently so it
        is obvious in evaluation runs that the LLM response was bad.
        """
        logger.warning(
            "[ClaimExtractor] LLM produced unparseable JSON. "
            "Falling back to regex sentence extraction."
        )

        CITATION_LABEL_RE = re.compile(r'\[CHUNK_\d{3}\]')
        sentences = re.split(r'(?<=[.!?])\s+', draft_answer.strip())
        claims: List[AtomicClaim] = []
        position = 1

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence.split()) < 5:        # skip very short fragments
                continue

            # Extract citation labels before cleaning
            cited_raw = re.findall(r'CHUNK_\d{3}', sentence)
            cited     = [c for c in cited_raw if c in valid_labels]

            # Remove citation labels from claim text
            clean_text = CITATION_LABEL_RE.sub("", sentence).strip()
            clean_text = re.sub(r'\s{2,}', ' ', clean_text)
            clean_text = re.sub(r' +([.,!?])', r'\1', clean_text)

            if not clean_text:
                continue

            is_insuff = (
                clean_text.upper().startswith("INSUFFICIENT EVIDENCE")
                or _is_evidence_gap(clean_text)
            )

            claims.append(AtomicClaim(
                claim_id       = f"C{position:03d}",
                claim_text     = clean_text,
                position       = position,
                is_priority    = _is_priority(clean_text) and not is_insuff,
                cited_chunks   = cited,
                is_grounded    = len(cited) > 0,
                is_insufficient = is_insuff,
            ))
            position += 1

        logger.info(
            "[ClaimExtractor] Fallback extracted %d claims.", len(claims)
        )
        return claims

    # ── LangGraph node ──────────────────────────────────────────

    def run(self, state: VeriMedXState) -> dict:
        """
        LangGraph node entry point.

        State keys read:    draft_answer, chunk_label_map
        State keys written: claims

        chunk_label_map is used to validate cited_chunks in the LLM
        output — labels not in the map are hallucinated references.

        If draft_answer starts with "INSUFFICIENT EVIDENCE:" (set by
        the Synthesizer when evidence was empty), we return a single
        is_insufficient claim without calling the LLM — no point
        decomposing a no-evidence answer.
        """
        draft_answer    = state.get("draft_answer", "").strip()
        chunk_label_map = state.get("chunk_label_map", {})
        valid_labels    = set(chunk_label_map.keys())  # {"CHUNK_001", "CHUNK_002", ...}

        # ── Early exit: empty or no-evidence draft ───────────────
        if not draft_answer:
            logger.warning("[ClaimExtractor] Empty draft_answer. Returning no claims.")
            return {"claims": []}

        if draft_answer.upper().startswith("INSUFFICIENT EVIDENCE"):
            logger.info("[ClaimExtractor] Draft is a no-evidence placeholder.")
            return {
                "claims": [AtomicClaim(
                    claim_id       = "C001",
                    claim_text     = draft_answer,
                    position       = 1,
                    is_priority    = False,
                    cited_chunks   = [],
                    is_grounded    = False,
                    is_insufficient = True,
                )]
            }

        logger.info(
            "[ClaimExtractor] Extracting claims from draft (%d chars, "
            "%d valid chunk labels available).",
            len(draft_answer), len(valid_labels),
        )

        # ── Step 1: LLM-based atomic decomposition ───────────────
        raw_llm_output = self._call_llm(draft_answer)

        # ── Step 2: Parse LLM JSON ───────────────────────────────
        parsed = _safe_parse_json(raw_llm_output)

        if parsed is None:
            # JSON parse failed — use regex fallback
            return {"claims": self._fallback_extraction(draft_answer, valid_labels)}

        raw_claims: list[dict] = parsed.get("claims", [])

        if not raw_claims:
            logger.warning(
                "[ClaimExtractor] LLM returned valid JSON but empty claims list. "
                "Falling back to regex extractor."
            )
            return {"claims": self._fallback_extraction(draft_answer, valid_labels)}

        # ── Step 3: Validate cited_chunks ────────────────────────
        sanitised = self._validate_cited_chunks(raw_claims, valid_labels)

        # ── Step 4: Build typed AtomicClaim objects ──────────────
        claims = self._build_atomic_claims(sanitised)

        # ── Summary log ──────────────────────────────────────────
        priority_count    = sum(1 for c in claims if c["is_priority"])
        grounded_count    = sum(1 for c in claims if c["is_grounded"])
        insufficient_count = sum(1 for c in claims if c["is_insufficient"])

        logger.info(
            "[ClaimExtractor] Extracted %d claims | "
            "priority: %d | grounded: %d | insufficient: %d",
            len(claims), priority_count, grounded_count, insufficient_count,
        )

        return {"claims": claims}

    def as_node(self):
        """Return the LangGraph-compatible node function."""
        return self.run


# ─────────────────────────────────────────────────────────────────
# 5.  FACTORY
# ─────────────────────────────────────────────────────────────────

def build_claim_extractor_agent(
    groq_api_key: str,
    llm_model: str = "openai/gpt-oss-20b",
) -> ClaimExtractorAgent:
    """
    Build and return a configured ClaimExtractorAgent.
    Instantiate once at app startup.

    Example (backend/core/graph.py):
        from backend.agents.claim_extractor import build_claim_extractor_agent
        extractor = build_claim_extractor_agent(groq_api_key=settings.GROQ_API_KEY)
        graph.add_node("claim_extractor", extractor.as_node())
    """
    return ClaimExtractorAgent(
        groq_api_key=groq_api_key,
        llm_model=llm_model,
    )
