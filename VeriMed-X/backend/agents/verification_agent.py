"""
VeriMed-X — Verification Agent
================================
LangGraph Node: verification_node

Responsibility:
  For each AtomicClaim produced by the Claim Extractor, run NLI
  (Natural Language Inference) entailment scoring against all retrieved
  evidence chunks, apply authority weighting, and produce a ClaimVerdict.
  After all claims are verified, run the Evidence Conflict Resolver and
  compute overall_confidence to drive the reflection router.

NLI Model:
  MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
  Chosen over vanilla MNLI models because:
  - FEVER training data = fact-verification task (closest to our use case)
  - ANLI training data = adversarially constructed NLI (more robust to
    paraphrased or hedged hypotheses, which medical claims often are)
  - base size (86M params) runs on CPU < 200ms per batch; no GPU required
  - Off-the-shelf: no fine-tuning risk for a solo BE project

Pipeline per claim:
  1. Build (premise, hypothesis) pairs: premise = chunk text,
     hypothesis = claim_text. One pair per evidence chunk.
  2. Run DeBERTa forward pass (batched across all claims × chunks).
  3. Softmax → P(entailment), P(neutral), P(contradiction) per pair.
  4. Authority-weight scores: higher-tier sources count more.
  5. Aggregate into a single ClaimVerdict.

Evidence Conflict Resolver:
  After all verdicts are produced, check whether any claim was
  CONTRADICTED. If so, compute a ConflictResolution summarising how
  many sources support vs. contradict, and output a human-readable
  "Evidence Inconclusive" message. This is the feature no commercial
  competitor (OpenEvidence, Vera Health) currently exposes.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.core.state import (
    AtomicClaim,
    ClaimVerdict,
    ConflictResolution,
    EvidenceChunk,
    VeriMedXState,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# 1.  CONSTANTS
# ─────────────────────────────────────────────────────────────────

NLI_MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

# Per-chunk thresholds — chunk is "supporting" or "contradicting" if
# its individual NLI probability exceeds these values.
CHUNK_ENTAILMENT_THRESHOLD    = 0.55
# Asymmetric on purpose. DeBERTa-MNLI over-predicts "contradiction" when a
# passage is on the same topic but states a different fact (e.g. a chunk on
# HbA1c *treatment targets* <7.0% scored 0.61 contradiction against the
# correct diagnostic cut-off "HbA1c >= 6.5%"). A false CONTRADICTED on a
# correct clinical claim is the more harmful error in the UI, so a chunk
# must be strongly contradictory to count against a claim.
CHUNK_CONTRADICTION_THRESHOLD = 0.80

# Verdict thresholds. Verdicts are decided from the chunks that pass
# the per-chunk thresholds above (see _verify_single_claim).
# VERDICT_SUPPORTED_MIN_ENTAILMENT / _CONTRADICTED_ are kept for
# backward compatibility of imports; they are no longer used.
VERDICT_SUPPORTED_MIN_ENTAILMENT    = 0.65
VERDICT_CONTRADICTED_MIN_CONTRADICT = 0.55
VERDICT_INSUFFICIENT_MAX            = 0.35  # best entailment below this, no side taken → INSUFFICIENT
CONFLICT_DOMINANCE_RATIO            = 2.0   # one side needs ≥ 2× the other's authority to win

# Minimum share of a claim's content words a chunk must contain before its
# NLI contradiction score can count against the claim (off-topic guard).
CONTRADICTION_MIN_OVERLAP = 0.30

# Pair pruning. Each claim is scored against the chunks it cites plus its
# top-N most lexically similar chunks, not every retrieved chunk. Cuts
# DeBERTa pairs ~3x (12 claims x 12 chunks = 144 -> ~60) with no change
# for claims whose evidence is cited. 0 = score against all chunks.
NLI_MAX_CHUNKS_PER_CLAIM = int(os.getenv("NLI_MAX_CHUNKS_PER_CLAIM", "5"))

# Evidence strength bands
STRENGTH_STRONG_MIN_CONFIDENCE   = 0.80
STRENGTH_MODERATE_MIN_CONFIDENCE = 0.55
STRONG_MIN_TIER1_SOURCES         = 2     # need ≥ 2 Tier-1 sources for Strong
MODERATE_MIN_TIER1_SOURCES       = 1     # OR ≥ 1 Tier-1 for Moderate
MODERATE_MIN_TIER2_SOURCES       = 2     # OR ≥ 2 Tier-2 for Moderate
TIER1_AUTHORITY_CUTOFF           = 0.88  # authority_score ≥ this → Tier 1
TIER2_AUTHORITY_CUTOFF           = 0.75  # authority_score ≥ this → Tier 2


# ─────────────────────────────────────────────────────────────────
# 2.  NLI VERIFIER  (DeBERTa wrapper)
# ─────────────────────────────────────────────────────────────────

class NLIVerifier:
    """
    Thin wrapper around DeBERTa-v3-base-mnli-fever-anli that exposes
    a single method: score_pairs().

    Instantiate once at application startup — model loading takes
    ~3–5 seconds and ~400 MB RAM. Reuse across all requests.

    Thread safety: DeBERTa inference with torch.no_grad() is
    read-only on the model weights, so this is safe to share across
    threads in a FastAPI async context.
    """

    def __init__(self, device: str = "cpu", quantize: bool = False) -> None:
        """
        Args:
            device: "cpu" (default) or "cuda" if a GPU is available.
                    For a BE project running on Hugging Face Spaces or
                    a free-tier cloud VM, "cpu" is the safe default.
                    DeBERTa-v3-base on CPU: ~30–60ms per batch of 8 pairs.
        """
        self.device = torch.device(device)
        logger.info("[NLIVerifier] Loading model '%s' on %s ...", NLI_MODEL_NAME, device)

        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
        self.model.eval()
        self.model.to(self.device)

        # Optional dynamic int8 quantization of Linear layers (CPU only).
        # ~1.5-2x faster on CPU; validate accuracy with
        # evaluation/eval_verifier.py before enabling (env NLI_QUANTIZE=true).
        self.quantized = bool(quantize and self.device.type == "cpu")
        if self.quantized:
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8,
            )
            logger.info("[NLIVerifier] Dynamic int8 quantization enabled.")

        # Read label order directly from model config rather than hardcoding
        # indices. DeBERTa-v3-base-mnli-fever-anli uses:
        #   {0: "entailment", 1: "neutral", 2: "contradiction"}
        # but we verify at init time in case a different checkpoint is swapped in.
        self.id2label: dict[int, str] = {
            k: v.lower() for k, v in self.model.config.id2label.items()
        }
        if "entailment" not in self.id2label.values():
            raise ValueError(
                f"[NLIVerifier] Unexpected label mapping: {self.id2label}. "
                "Expected 'entailment' to be one of the output labels."
            )

        logger.info(
            "[NLIVerifier] Model loaded. Label mapping: %s", self.id2label
        )

    def score_pairs(
        self,
        pairs: List[tuple[str, str]],  # (premise, hypothesis)
        batch_size: int = 8,
    ) -> List[dict[str, float]]:
        """
        Run NLI on a list of (premise, hypothesis) pairs in batches.

        Args:
            pairs:      List of (premise_text, hypothesis_text) tuples.
                        In our pipeline: premise = chunk.text,
                                         hypothesis = claim.claim_text.
            batch_size: Number of pairs per forward pass. 8 is a good
                        default for DeBERTa-base on CPU — fits in ~1 GB RAM
                        with 512-token sequences.

        Returns:
            List of score dicts, one per input pair, in the same order.
            Each dict: {"entailment": float, "neutral": float, "contradiction": float}
            Values sum to 1.0 (softmax output).
        """
        # Score pairs in length order so each batch pads to similar lengths
        # (less wasted compute), then restore the caller's order.
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        sorted_pairs = [pairs[i] for i in order]
        sorted_results: List[dict[str, float]] = []

        for batch_start in range(0, len(sorted_pairs), batch_size):
            batch = sorted_pairs[batch_start: batch_start + batch_size]
            premises    = [p for p, _ in batch]
            hypotheses  = [h for _, h in batch]

            encoded = self.tokenizer(
                premises,
                hypotheses,
                truncation   = True,
                max_length   = 512,  # DeBERTa max; longer inputs are truncated
                padding      = True,
                return_tensors = "pt",
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**encoded).logits          # shape: (batch, n_labels)
                probs  = torch.softmax(logits, dim=-1).cpu()   # → probabilities

            for row in probs:
                scores = {
                    label: float(row[idx])
                    for idx, label in self.id2label.items()
                }
                sorted_results.append(scores)

        all_results: List[dict[str, float]] = [None] * len(pairs)  # type: ignore[list-item]
        for pos, original_index in enumerate(order):
            all_results[original_index] = sorted_results[pos]
        return all_results


# ─────────────────────────────────────────────────────────────────
# 3.  UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────

def _compute_evidence_strength(
    supporting: List[EvidenceChunk],
    confidence: float,
) -> str:
    """
    Classify evidence strength based on the tier distribution of
    supporting chunks and the overall confidence score.

    Mapping:
      Strong:   ≥ 2 Tier-1 sources AND confidence >= 0.80
      Moderate: ≥ 1 Tier-1 OR ≥ 2 Tier-2 sources (any confidence)
                OR confidence in [0.55, 0.80)
      Weak:     everything else

    Important: the confidence-band rule only fires when there is
    *some* supporting evidence. With zero supporting chunks, even a
    high NLI score cannot promote to Moderate — the model could only
    be "confident" by hallucinating, which is exactly the case the
    Weak label is meant to surface.
    """
    tier1 = [c for c in supporting if c["authority_score"] >= TIER1_AUTHORITY_CUTOFF]
    tier2 = [c for c in supporting if TIER2_AUTHORITY_CUTOFF <= c["authority_score"] < TIER1_AUTHORITY_CUTOFF]

    if len(tier1) >= STRONG_MIN_TIER1_SOURCES and confidence >= STRENGTH_STRONG_MIN_CONFIDENCE:
        return "Strong"
    if (
        len(tier1) >= MODERATE_MIN_TIER1_SOURCES
        or len(tier2) >= MODERATE_MIN_TIER2_SOURCES
        or (supporting and STRENGTH_MODERATE_MIN_CONFIDENCE <= confidence < STRENGTH_STRONG_MIN_CONFIDENCE)
    ):
        return "Moderate"
    return "Weak"


# ─────────────────────────────────────────────────────────────────
# 3b. CLAIM-CACHE PRE-CHECK  (module-level, sync)
# ─────────────────────────────────────────────────────────────────
#
# The Verification Agent consults the Claim Ledger BEFORE running NLI.
# If a semantically-similar claim (cosine ≥ threshold) already has a
# verdict, we reuse it — saving ~200ms of NLI inference per claim.
#
# Safety rules (these are enforced inside this function so the agent
# can never accidentally bypass them):
#
#   1. Priority claims (dosage, contraindication, drug interaction)
#      ALWAYS re-verify — safety-critical.
#   2. Cached verdicts of INSUFFICIENT_EVIDENCE are NEVER reused —
#      they reflect an earlier "we don't know" answer, and re-running
#      the NLI with refreshed retrieval might surface new evidence.
#   3. If the ledger is not wired (None) or its pool is uninitialised
#      (DB unreachable), the function returns None — the agent falls
#      through to the normal NLI path silently.
#   4. Any exception (DB timeout, embedding failure) is logged and
#      treated as a cache miss. The pipeline must never crash because
#      the cache is unavailable.
#
# This is a SYNC wrapper around the async find_similar_claim() method.
# Sync is intentional: it lets the unit tests call it directly without
# pytest-asyncio. The async VerificationAgent.run() calls the inner
# coroutine via _check_claim_cache_async() to avoid the event-loop
# overhead per claim.

CACHE_DEFAULT_THRESHOLD = 0.92


async def _check_claim_cache_async(ledger: Any, claim: AtomicClaim, threshold: float):
    """Coroutine: query the ledger and return a hit-dict or None.

    Mirrors the safety rules above. Returns the same dict shape as
    ClaimLedger.find_similar_claim().
    """
    # Rule 1: priority claims never come from cache
    if claim.get("is_priority", False):
        return None

    # Rule 3: ledger not wired → miss
    if ledger is None:
        return None
    pool = getattr(ledger, "_pool", None)
    if pool is None:
        return None

    try:
        hit = await ledger.find_similar_claim(
            claim_text = claim["claim_text"],
            threshold  = threshold,
            top_k      = 1,
        )
    except Exception as exc:
        logger.warning(
            "[VerificationAgent] Cache lookup failed for claim %s: %s — "
            "falling through to NLI.",
            claim.get("claim_id", "?"), exc,
        )
        return None

    # Rule 2: INSUFFICIENT_EVIDENCE cached verdicts never propagate forward
    if hit is not None and hit.get("verdict") == "INSUFFICIENT_EVIDENCE":
        logger.info(
            "[VerificationAgent] Cache hit for claim %s is INSUFFICIENT_EVIDENCE "
            "— ignoring, will re-verify.",
            claim.get("claim_id", "?"),
        )
        return None

    # Rule 4: Stale verdicts invalidated by newer papers must be re-verified
    if hit is not None and hit.get("is_stale", False):
        logger.info(
            "[VerificationAgent] Cache hit for claim %s is marked stale — re-verifying.",
            claim.get("claim_id", "?"),
        )
        return None

    # Rule 5: Context-aware qualifier check when qualifiers are present
    if hit is not None and hit.get("qualifiers"):
        from backend.core.qualifiers import extract_qualifiers, qualifiers_match

        current_q = extract_qualifiers(claim["claim_text"])
        if not qualifiers_match(current_q, hit["qualifiers"]):
            logger.info(
                "[VerificationAgent] Qualifier mismatch for claim %s (%s vs %s) — re-verifying.",
                claim.get("claim_id", "?"), current_q, hit["qualifiers"],
            )
            return None

    return hit


def check_claim_cache(ledger: Any, claim: AtomicClaim, threshold: float = CACHE_DEFAULT_THRESHOLD) -> Optional[Dict[str, Any]]:
    """Synchronous wrapper around _check_claim_cache_async.

    Exposed at module level so unit tests can call it without pytest-asyncio.
    The async VerificationAgent.run() uses _check_claim_cache_async directly.
    """
    try:
        loop = asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        loop = None
        in_loop = False

    coro = _check_claim_cache_async(ledger, claim, threshold)

    if in_loop:
        # We're already inside an event loop (shouldn't happen in tests,
        # but guard anyway). Use asyncio.run_coroutine_threadsafe.
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            future = asyncio.run_coroutine_threadsafe(coro, loop)
            return future.result()
    return asyncio.run(coro)


_STOPWORDS = frozenset("""
a an the and or of in on for to with by is are was were be been being as at from
that this these those it its into than then such may might can could should would
patients patient people use used using also more less most other which who whom
""".split())


def _content_tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
            if t not in _STOPWORDS and (len(t) > 2 or t[0].isdigit())}


def _topic_overlap(claim_toks: set, chunk_text: str) -> float:
    """Share of the claim's content tokens that appear in the chunk."""
    if not claim_toks:
        return 0.0
    return len(claim_toks & _content_tokens(chunk_text)) / len(claim_toks)


# Attribution lead-ins ("According to ICMR, ...", "The WHO guideline states
# that ...", "WHO lists X as Y") are not checkable by NLI: the chunk text
# rarely names its own source, so DeBERTa scores them neutral (measured:
# entailment 0.08 with the lead-in vs 1.00 without, same chunk). Source
# attribution is checked separately via the chunk's metadata.
_SRC = r"(?:the\s+)?(?:[A-Z][\w\-]*(?:\s+[A-Z0-9][\w\-]*)*\s+)?(?:\d{4}\s+)?"
_DOC = r"(?:guidelines?|guidance|document|review|study|paper|authors?|evidence|literature|abstract|meta-analysis|recommendations?|criteria)"
_ATTR_PATTERNS = [
    # Only source phrases: "In patients with CKD, ..." or "Based on eGFR, ..."
    # are clinical qualifiers and must be kept.
    re.compile(r"^(?:according\s+to|per|as\s+per|as\s+stated\s+in)\s+[^,]{2,90},\s*", re.I),
    re.compile(r"^[Ii]n\s+(?:the\s+)?(?:[A-Z]{2,}[\w\-]*\s+)+(?:\d{4}\s+)?" + _DOC + r"[^,]{0,40},\s*"),
    re.compile(r"^" + _SRC + r"(?:" + _DOC + r"\s+)?(?:explicitly\s+|also\s+|further\s+)?"
               r"(?:states?|notes?|says|reports?|indicates?|describes?|confirms?|explains?|emphasi[sz]es|specifies|mentions|highlights|clarifies)"
               r"\s+(?:that\s+)?", re.I),
]
# Trailing form: "..., according to the ICMR Guidelines for ... ." (the
# source must start with a capital, so "... per day" is untouched).
_TRAILING_ATTR = re.compile(
    r",?\s+(?:according\s+to|as\s+per|per|as\s+(?:stated|recommended|defined)\s+(?:in|by))\s+(?:the\s+)?[A-Z][^.]{0,140}\.?$"
)
_LISTS_AS = re.compile(
    r"^" + _SRC + r"(?:" + _DOC + r"\s+)?(?:lists|identifies|classifies|considers|treats|describes|recognises|recognizes)\s+(.+?)\s+as\s+(an?\s+|the\s+)?(.+)$",
    re.I,
)


def nli_hypothesis(claim_text: str) -> str:
    """Claim text with any leading source attribution removed, for NLI."""
    text = claim_text.strip()
    m = _LISTS_AS.match(text)
    if m:
        subj, art, rest = m.group(1), m.group(2) or "", m.group(3)
        text = f"{subj} is {art}{rest}"
    else:
        for pat in _ATTR_PATTERNS:
            new = pat.sub("", text, count=1)
            if new != text:
                text = new
                break
    text = _TRAILING_ATTR.sub(".", text)
    text = text.strip().strip('"“”')
    return text[:1].upper() + text[1:] if text else claim_text


def select_candidate_chunks(
    claim: AtomicClaim,
    evidence_chunks: List[EvidenceChunk],
    chunk_label_map: Dict[str, str],
    max_chunks: int = NLI_MAX_CHUNKS_PER_CLAIM,
) -> List[EvidenceChunk]:
    """
    Chunks a claim is scored against: every chunk it cites, then the most
    lexically similar remaining chunks, up to max_chunks in total (cited
    chunks are always kept even if they exceed it). max_chunks <= 0 or a
    small evidence set returns all chunks unchanged.
    """
    if max_chunks <= 0 or len(evidence_chunks) <= max_chunks:
        return list(evidence_chunks)

    cited_ids = {chunk_label_map.get(lbl) for lbl in claim.get("cited_chunks", [])}
    cited  = [c for c in evidence_chunks if c["chunk_id"] in cited_ids]
    others = [c for c in evidence_chunks if c["chunk_id"] not in cited_ids]

    claim_toks = _content_tokens(claim["claim_text"])

    def _overlap(chunk: EvidenceChunk) -> float:
        toks = _content_tokens(chunk["text"])
        return len(claim_toks & toks) / math.sqrt(len(toks) + 1)

    others.sort(key=_overlap, reverse=True)
    n_extra = max(0, max_chunks - len(cited))
    return cited + others[:n_extra]


def _build_reasoning(
    verdict: str,
    confidence: float,
    strength: str,
    supporting: List[EvidenceChunk],
    contradicting: List[EvidenceChunk],
) -> str:
    """
    Build a one-to-two sentence human-readable reasoning string
    shown to the user alongside the verdict badge.

    Keeps it factual: source names, PMID where available, counts.
    """
    def _source_str(chunk: EvidenceChunk) -> str:
        base = chunk["source_name"]
        if chunk.get("pmid"):
            return f"{base} (PMID {chunk['pmid']})"
        if chunk.get("year"):
            return f"{base} ({chunk['year']})"
        return base

    if verdict == "SUPPORTED":
        top_sources = [_source_str(c) for c in supporting[:3]]
        return (
            f"Supported by {len(supporting)} evidence source(s) "
            f"(confidence {confidence:.0%}, strength: {strength}). "
            f"Primary: {', '.join(top_sources)}."
        )

    if verdict == "CONTRADICTED":
        contra_sources = [_source_str(c) for c in contradicting[:2]]
        supp_note = (
            f" {len(supporting)} source(s) partially support the claim."
            if supporting else ""
        )
        return (
            f"Contradicted by {len(contradicting)} source(s): "
            f"{', '.join(contra_sources)}.{supp_note}"
        )

    if verdict == "EVIDENCE_INCONCLUSIVE":
        supp_sources   = [_source_str(c) for c in supporting[:2]]
        contra_sources = [_source_str(c) for c in contradicting[:2]]
        return (
            f"Evidence inconclusive: {len(supporting)} source(s) support this claim "
            f"({', '.join(supp_sources)}) and {len(contradicting)} contradict it "
            f"({', '.join(contra_sources)}), with comparable source authority. "
            "Expert review recommended."
        )

    if verdict == "NOT_SUPPORTED":
        return (
            f"No retrieved evidence directly supports this claim "
            f"(entailment {confidence:.0%}). No contradicting evidence found either. "
            "The claim may be outside the scope of the retrieved corpus."
        )

    # INSUFFICIENT_EVIDENCE
    return (
        "No retrieved evidence chunk provided sufficient entailment or "
        "contradiction signal for this claim. "
        "Consider expanding the medical literature corpus."
    )


# ─────────────────────────────────────────────────────────────────
# 4.  VERIFICATION AGENT
# ─────────────────────────────────────────────────────────────────

class VerificationAgent:
    """
    LangGraph Node: Verification Agent

    Reads from state:  claims, evidence_chunks
    Writes to state:   verdicts, has_conflict, conflict_resolution,
                       overall_confidence
    """

    def __init__(
        self,
        nli_verifier: NLIVerifier,
        ledger:       Optional["ClaimLedger"] = None,
        max_chunks_per_claim: Optional[int] = None,
    ) -> None:
        self.nli    = nli_verifier
        # Pair pruning limit (see select_candidate_chunks); 0 = all chunks.
        self.max_chunks_per_claim = (
            NLI_MAX_CHUNKS_PER_CLAIM if max_chunks_per_claim is None else max_chunks_per_claim
        )
        # Optional claim ledger: when wired, the agent checks the cache
        # for each claim before running NLI. When None (or _pool is None,
        # i.e. DB unreachable), the agent silently runs the normal NLI path.
        self.ledger = ledger

    # ── Core verification ────────────────────────────────────────

    def _verify_single_claim(
        self,
        claim: AtomicClaim,
        evidence_chunks: List[EvidenceChunk],
        nli_scores: List[dict[str, float]],  # one dict per chunk, same order
    ) -> ClaimVerdict:
        """
        Compute a ClaimVerdict from per-chunk NLI scores.

        Authority weighting rationale:
          Rather than giving each chunk equal vote, we weight each
          chunk's NLI score by its authority_score. This means a WHO
          guideline chunk (authority 0.90) saying "entailment 0.80"
          contributes more than a case report (authority 0.65) saying
          "entailment 0.90". The final weighted score reflects not just
          what the evidence says, but how trustworthy the sources are.

        Args:
            claim:          The atomic claim to verify.
            evidence_chunks: All retrieved chunks (same order as nli_scores).
            nli_scores:     DeBERTa scores for (chunk_i.text, claim.claim_text).
        """
        # ── Skip NLI for pre-flagged insufficient claims ─────────
        if claim["is_insufficient"]:
            return ClaimVerdict(
                claim_id              = claim["claim_id"],
                claim_text            = claim["claim_text"],
                verdict               = "INSUFFICIENT_EVIDENCE",
                confidence            = 0.0,
                nli_score             = 0.0,
                authority_weighted_score = 0.0,
                evidence_strength     = "Weak",
                supporting_evidence   = [],
                contradicting_evidence = [],
                reasoning             = (
                    "This aspect was flagged during synthesis as having "
                    "no supporting evidence in the retrieved corpus."
                ),
                is_priority           = bool(claim.get("is_priority", False)),
            )

        # ── Pair each chunk with its NLI scores ─────────────────
        scored = list(zip(evidence_chunks, nli_scores))

        # ── Identify supporting and contradicting chunks ─────────
        supporting   = [
            chunk for chunk, s in scored
            if s["entailment"] >= CHUNK_ENTAILMENT_THRESHOLD
        ]
        # A chunk may only count AGAINST a claim if it is about the same
        # thing: DeBERTa gives contradiction ~1.0 to off-topic pairs (a
        # digoxin chunk vs an allopurinol claim, a foot-care chunk vs a
        # warfarin claim). Require the chunk to cover a minimum share of
        # the claim's content words.
        claim_toks = _content_tokens(claim["claim_text"])
        contradicting = [
            chunk for chunk, s in scored
            if s["contradiction"] >= CHUNK_CONTRADICTION_THRESHOLD
            and _topic_overlap(claim_toks, chunk["text"]) >= CONTRADICTION_MIN_OVERLAP
        ]

        # ── Per-chunk evidence → verdict ─────────────────────────
        #
        # A claim is judged on the chunks that actually take a side
        # (entailment or contradiction ≥ 0.55), weighted by authority.
        # Neutral chunks are ignored: retrieval always returns many
        # chunks that are about *other* claims in the same answer, and
        # averaging over them diluted every verdict toward 0 (with
        # top_k=12, a claim entailed at 0.99 by one source scored 0.085).
        #
        #   SUPPORTED              supporting only, or supporting authority
        #                          ≥ 2× contradicting authority
        #   CONTRADICTED           contradicting only, or contradicting
        #                          authority ≥ 2× supporting authority
        #   EVIDENCE_INCONCLUSIVE  both sides present, neither dominates (FR8a)
        #   NOT_SUPPORTED          no side taken, but best entailment ≥ 0.35
        #   INSUFFICIENT_EVIDENCE  no side taken, best entailment < 0.35
        #
        def _weighted(chunks: List[EvidenceChunk], key: str) -> float:
            ids = {id(c) for c in chunks}
            pairs = [(s[key], c["authority_score"]) for c, s in scored if id(c) in ids]
            tot = sum(a for _, a in pairs)
            return sum(p * a for p, a in pairs) / tot if tot else 0.0

        sup_auth = sum(c["authority_score"] for c in supporting)
        con_auth = sum(c["authority_score"] for c in contradicting)
        w_entailment    = _weighted(supporting, "entailment")
        w_contradiction = _weighted(contradicting, "contradiction")
        best_entailment     = max((s["entailment"] for _, s in scored), default=0.0)
        best_contradiction  = max((s["contradiction"] for _, s in scored), default=0.0)

        if supporting and contradicting:
            both = sup_auth + con_auth
            if sup_auth >= CONFLICT_DOMINANCE_RATIO * con_auth:
                verdict    = "SUPPORTED"
                confidence = w_entailment * sup_auth / both
            elif con_auth >= CONFLICT_DOMINANCE_RATIO * sup_auth:
                verdict    = "CONTRADICTED"
                confidence = w_contradiction * con_auth / both
            else:
                verdict    = "EVIDENCE_INCONCLUSIVE"
                confidence = max(w_entailment, w_contradiction)
        elif supporting:
            verdict    = "SUPPORTED"
            confidence = w_entailment
        elif contradicting:
            verdict    = "CONTRADICTED"
            confidence = w_contradiction
        elif best_entailment >= VERDICT_INSUFFICIENT_MAX:
            verdict    = "NOT_SUPPORTED"
            confidence = best_entailment
        else:
            verdict    = "INSUFFICIENT_EVIDENCE"
            confidence = max(best_entailment, best_contradiction)
        confidence = round(confidence, 3)

        # ── Authority-weighted support score (used in claim ledger) ─
        # Mean entailment of supporting chunks × share of retrieved
        # authority that supports the claim.
        total_authority = sum(c["authority_score"] for c in evidence_chunks) or 1.0
        auth_weighted_score = round(w_entailment * (sup_auth / total_authority), 3)

        # ── Evidence strength ────────────────────────────────────
        strength = _compute_evidence_strength(supporting, confidence)

        # ── Sort supporting/contradicting by authority desc ──────
        # (So the UI shows the most authoritative source first)
        supporting_sorted   = sorted(supporting,   key=lambda c: c["authority_score"], reverse=True)
        contradicting_sorted = sorted(contradicting, key=lambda c: c["authority_score"], reverse=True)

        reasoning = _build_reasoning(
            verdict, confidence, strength, supporting_sorted, contradicting_sorted
        )

        return ClaimVerdict(
            claim_id              = claim["claim_id"],
            claim_text            = claim["claim_text"],
            verdict               = verdict,
            confidence            = confidence,
            nli_score             = round(best_entailment, 3),   # raw best-chunk DeBERTa entailment
            authority_weighted_score = auth_weighted_score,
            evidence_strength     = strength,
            supporting_evidence   = supporting_sorted,
            contradicting_evidence = contradicting_sorted,
            reasoning             = reasoning,
            is_priority           = bool(claim.get("is_priority", False)),
        )

    # ── Evidence Conflict Resolver ───────────────────────────────

    def _resolve_conflicts(
        self,
        verdicts: List[ClaimVerdict],
    ) -> ConflictResolution:
        """
        Post-verification conflict analysis across ALL claims.

        A conflict exists when any claim is CONTRADICTED, or when any
        claim is EVIDENCE_INCONCLUSIVE (its own sources disagree).

        supporting_count / contradicting_count / inconclusive_count are
        CLAIM counts (used by the UI banner); supporting_sources /
        contradicting_sources are distinct STUDY/guideline counts (FR8a).

        The final_verdict is authority-weighted: if the supporting
        evidence pool carries much higher total authority than the
        contradicting pool, the balance tips accordingly.

        This is the feature that separates VeriMed-X from all
        current commercial competitors — every one of them collapses
        to a single fluent answer and hides the disagreement.
        """
        supported_verdicts    = [v for v in verdicts if v["verdict"] == "SUPPORTED"]
        contradicted_verdicts = [v for v in verdicts if v["verdict"] == "CONTRADICTED"]
        inconclusive_verdicts = [v for v in verdicts if v["verdict"] == "EVIDENCE_INCONCLUSIVE"]

        has_conflict = bool(contradicted_verdicts or inconclusive_verdicts)

        # Sum authority weight of all sources on each side. Inconclusive
        # claims contribute to both sides (their sources genuinely disagree).
        def _total_authority(verdict_list: List[ClaimVerdict], key: str) -> float:
            return sum(
                chunk["authority_score"]
                for v in verdict_list
                for chunk in v[key]         # type: ignore[literal-required]
            )

        support_authority    = _total_authority(supported_verdicts + inconclusive_verdicts,    "supporting_evidence")
        contradict_authority = _total_authority(contradicted_verdicts + inconclusive_verdicts, "contradicting_evidence")

        # FR8a: count distinct STUDIES / guidelines on each side, not claims.
        def _source_key(chunk: EvidenceChunk) -> tuple:
            return (chunk.get("source_name"), chunk.get("pmid") or chunk.get("title") or chunk.get("chunk_id"))

        supporting_sources    = {_source_key(c) for v in verdicts for c in v.get("supporting_evidence", [])}
        contradicting_sources = {_source_key(c) for v in verdicts for c in v.get("contradicting_evidence", [])}

        if not has_conflict:
            if supported_verdicts:
                strength       = "Strong" if support_authority > 1.5 else "Moderate"
                final_verdict  = "CONSISTENT — evidence supports the answer"
            else:
                strength       = "Weak"
                final_verdict  = "INSUFFICIENT EVIDENCE — no claims could be verified"

        elif support_authority > contradict_authority * 2.0:
            # Supporting evidence clearly outweighs contradicting
            strength      = "Moderate"
            final_verdict = (
                "EVIDENCE SUPPORTS WITH NOTABLE DISSENT — "
                f"{len(supported_verdicts)} claim(s) supported, "
                f"{len(contradicted_verdicts)} contradicted. "
                "Majority of evidence is in agreement."
            )

        elif contradict_authority > support_authority * 2.0:
            # Contradicting evidence clearly outweighs supporting
            strength      = "Moderate"
            final_verdict = (
                "EVIDENCE LARGELY CONTRADICTS — "
                f"{len(contradicted_verdicts)} claim(s) contradicted by "
                "higher-authority sources."
            )

        else:
            # Roughly balanced — genuine scientific uncertainty
            strength      = "Weak"
            final_verdict = (
                "EVIDENCE INCONCLUSIVE — EXPERT REVIEW RECOMMENDED. "
                f"{len(supported_verdicts)} claim(s) supported, "
                f"{len(contradicted_verdicts)} contradicted, "
                f"{len(inconclusive_verdicts)} with conflicting sources, "
                "with comparable source authority on both sides."
            )

        return ConflictResolution(
            has_conflict          = has_conflict,
            supporting_count      = len(supported_verdicts),
            contradicting_count   = len(contradicted_verdicts),
            inconclusive_count    = len(inconclusive_verdicts),
            supporting_sources    = len(supporting_sources),
            contradicting_sources = len(contradicting_sources),
            evidence_strength     = strength,
            final_verdict         = final_verdict,
        )

    # ── Overall confidence ───────────────────────────────────────

    def _compute_overall_confidence(
        self, verdicts: List[ClaimVerdict]
    ) -> float:
        """
        Compute mean confidence across verifiable verdicts.

        Excludes INSUFFICIENT_EVIDENCE verdicts (confidence=0.0)
        from the mean — a claim with no evidence should not drag
        down the confidence of claims that were properly verified.
        But if ALL claims are insufficient, overall_confidence = 0.0,
        which correctly triggers the reflection loop.

        This value is read by the reflection_router in graph.py:
            if overall_confidence < 0.65 and reflection_count < 2:
                route to "research" (re-run with broader queries)
            else:
                route to "format_output"
        """
        verifiable = [
            v for v in verdicts
            if v["verdict"] != "INSUFFICIENT_EVIDENCE"
        ]
        if not verifiable:
            return 0.0
        return round(
            sum(v["confidence"] for v in verifiable) / len(verifiable), 3
        )

    # ── LangGraph node ───────────────────────────────────────────

    async def run(self, state: VeriMedXState) -> dict:
        """
        LangGraph node entry point.

        State keys read:    claims, evidence_chunks
        State keys written: verdicts, has_conflict, conflict_resolution,
                            overall_confidence, cache_hits, cache_misses,
                            from_cache

        Pipeline:
          1. Edge cases (no claims / no evidence) → return early.
          2. CACHE PRE-STEP (new in v1.1):
             For each claim, ask the claim ledger if a verdict for a
             semantically-similar claim already exists. If yes AND it's
             safe to reuse (not priority, not INSUFFICIENT_EVIDENCE),
             pull the cached verdict and skip NLI for that claim.
          3. NLI step on the remaining claims (the cache-misses).
          4. Merge cached + NLI verdicts, re-sort by position.
          5. Conflict resolver + overall confidence.

        Batching strategy:
          Build ALL (claim, chunk) NLI pairs in one list and send to
          NLIVerifier in a single batched call. This is far more
          efficient than one call per (claim, chunk) pair because:
          - GPU/CPU context switching overhead is amortised
          - Padding is computed once across the whole batch
          - For 5 claims × 12 chunks = 60 pairs at batch_size=8:
            8 forward passes × ~50ms each = ~400ms total
        """
        claims          = state.get("claims", [])
        evidence_chunks = state.get("evidence_chunks", [])

        cache_hits:   List[str] = []
        cache_misses: List[str] = []
        from_cache:   bool      = False

        # ── Edge case: nothing to verify ─────────────────────────
        if not claims:
            logger.warning("[VerificationAgent] No claims to verify.")
            return {
                "verdicts":            [],
                "has_conflict":        False,
                "conflict_resolution": None,
                "overall_confidence":  0.0,
                "cache_hits":          cache_hits,
                "cache_misses":        cache_misses,
                "from_cache":          from_cache,
            }

        if not evidence_chunks:
            logger.warning(
                "[VerificationAgent] No evidence chunks in state — "
                "marking all claims as INSUFFICIENT_EVIDENCE."
            )
            verdicts = [
                ClaimVerdict(
                    claim_id=c["claim_id"], claim_text=c["claim_text"],
                    verdict="INSUFFICIENT_EVIDENCE", confidence=0.0,
                    nli_score=0.0, authority_weighted_score=0.0,
                    evidence_strength="Weak",
                    supporting_evidence=[], contradicting_evidence=[],
                    reasoning="No evidence was retrieved for this query.",
                    is_priority=bool(c.get("is_priority", False)),
                )
                for c in claims
            ]
            resolution = self._resolve_conflicts(verdicts)
            return {
                "verdicts":            verdicts,
                "has_conflict":        resolution["has_conflict"],
                "conflict_resolution": resolution,
                "overall_confidence":  0.0,
                "cache_hits":          cache_hits,
                "cache_misses":        [c["claim_id"] for c in claims],
                "from_cache":          False,
            }

        # ── Step 0: CACHE PRE-STEP ───────────────────────────────
        # For every claim, ask the ledger "have we already verified
        # something semantically equivalent?" If yes (and the safety
        # rules in check_claim_cache pass), reuse the cached verdict.
        # Otherwise, the claim falls through to the NLI path below.
        cached_verdicts: List[ClaimVerdict] = []
        nli_remaining:   List[AtomicClaim]  = []

        for claim in claims:
            # Pre-flagged insufficient claims NEVER go to the cache —
            # they have a deterministic, no-evidence outcome.
            if claim.get("is_insufficient", False):
                nli_remaining.append(claim)
                continue

            hit = await _check_claim_cache_async(
                self.ledger, claim, CACHE_DEFAULT_THRESHOLD,
            )
            if hit is None:
                nli_remaining.append(claim)
                cache_misses.append(claim["claim_id"])
            else:
                # Convert the cached hit-dict into a ClaimVerdict
                # (matching the shape produced by _verify_single_claim).
                cached_verdicts.append(self._hit_to_verdict(claim, hit))
                cache_hits.append(claim["claim_id"])

        if cache_hits:
            logger.info(
                "[VerificationAgent] Cache: %d hit(s), %d miss(es) — "
                "NLI batch reduced from %d to %d claim(s).",
                len(cache_hits), len(cache_misses),
                len(claims), len(nli_remaining),
            )

        # ── Step 1: Skip NLI for pre-flagged insufficient claims ─
        nli_claims  = [c for c in nli_remaining if not c.get("is_insufficient", False)]
        skip_claims = [c for c in nli_remaining if c.get("is_insufficient", False)]

        logger.info(
            "[VerificationAgent] Verifying %d claims against %d evidence "
            "chunks (%d pre-flagged as insufficient, skipping NLI).",
            len(nli_claims), len(evidence_chunks), len(skip_claims),
        )

        # ── Step 2: Build (premise, hypothesis) pairs ────────────
        # Each claim is paired with its candidate chunks (cited + most
        # similar, see select_candidate_chunks), flattened into one list
        # so NLIVerifier runs a single batched call.
        label_map = state.get("chunk_label_map", {}) or {}
        candidates: List[List[EvidenceChunk]] = [
            select_candidate_chunks(claim, evidence_chunks, label_map, self.max_chunks_per_claim)
            for claim in nli_claims
        ]
        all_pairs: List[tuple[str, str]] = [
            (chunk["text"], nli_hypothesis(claim["claim_text"]))
            for claim, cands in zip(nli_claims, candidates)
            for chunk in cands
        ]
        logger.info(
            "[VerificationAgent] NLI pairs: %d (vs %d unpruned).",
            len(all_pairs), len(nli_claims) * len(evidence_chunks),
        )

        nli_verdicts: List[ClaimVerdict] = []
        if all_pairs:
            # ── Step 3: Batch NLI inference ──────────────────────
            # CPU-bound: run off the event loop so the API stays responsive.
            all_scores = await asyncio.to_thread(self.nli.score_pairs, all_pairs, 8)

            # ── Step 4: Re-slice scores back per claim ───────────
            offset = 0
            for claim, cands in zip(nli_claims, candidates):
                claim_scores = all_scores[offset : offset + len(cands)]
                offset += len(cands)
                verdict = self._verify_single_claim(claim, cands, claim_scores)
                nli_verdicts.append(verdict)

        # ── Step 5: Add pre-flagged insufficient claims ──────────
        for claim in skip_claims:
            nli_verdicts.append(
                self._verify_single_claim(claim, evidence_chunks, [])
            )

        # ── Step 6: Merge cached + NLI verdicts ──────────────────
        verdicts: List[ClaimVerdict] = list(cached_verdicts) + nli_verdicts

        # Re-sort by original claim position to preserve answer order
        position_map = {c["claim_id"]: c["position"] for c in claims}
        verdicts.sort(key=lambda v: position_map.get(v["claim_id"], 999))

        # from_cache is True only when EVERY claim was cache-served
        # (the whole response was reusable, no NLI ran at all).
        from_cache = (len(cache_hits) == len(claims)) and (len(claims) > 0)

        # ── Step 7: Evidence Conflict Resolver ───────────────────
        resolution = self._resolve_conflicts(verdicts)

        # ── Step 8: Overall confidence ───────────────────────────
        overall_confidence = self._compute_overall_confidence(verdicts)

        # ── Summary log ──────────────────────────────────────────
        verdict_counts = {}
        for v in verdicts:
            verdict_counts[v["verdict"]] = verdict_counts.get(v["verdict"], 0) + 1
        logger.info(
            "[VerificationAgent] Done. Verdicts: %s | "
            "overall_confidence: %.3f | conflict: %s | "
            "cache: %d hit / %d miss",
            verdict_counts, overall_confidence, resolution["has_conflict"],
            len(cache_hits), len(cache_misses),
        )

        return {
            "verdicts":            verdicts,
            "has_conflict":        resolution["has_conflict"],
            "conflict_resolution": resolution,
            "overall_confidence":  overall_confidence,
            "cache_hits":          cache_hits,
            "cache_misses":        cache_misses,
            "from_cache":          from_cache,
        }

    @staticmethod
    def _hit_to_verdict(claim: AtomicClaim, hit: Dict[str, Any]) -> ClaimVerdict:
        """
        Convert a ledger cache-hit dict into a ClaimVerdict.

        The cached hit already carries verdict, confidence, evidence
        strength, reasoning, supporting/contradicting evidence (as
        dicts — see find_similar_claim's return shape). The claim_id
        and claim_text come from the *current* claim (not the cached
        one) so the response stays tied to the user's exact wording.

        Cached evidence is normalised: each entry is coerced to a
        dict with the fields the rest of the pipeline expects
        (authority_score defaults to 0.0 since the cache doesn't
        store full EvidenceChunks). This is safe because the
        Evidence Conflict Resolver and the formatter only access a
        fixed set of fields, and 0.0 authority just means cached
        evidence contributes neutrally to the authority-weighted
        conflict tally.
        """
        def _normalise(ev_list: List[Any]) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for ev in ev_list or []:
                if isinstance(ev, dict):
                    # Backfill any missing fields with safe defaults
                    out.append({
                        "chunk_id":         ev.get("chunk_id", ""),
                        "text":             ev.get("text", ""),
                        "source":           ev.get("source", "pubmed"),
                        "source_name":      ev.get("source_name", ev.get("top_source_name", "PubMed")),
                        "source_type":      ev.get("source_type", "paper"),
                        "publication_type": ev.get("publication_type", ""),
                        "authority_score":  float(ev.get("authority_score", 0.0)),
                        "pmid":             ev.get("pmid", ev.get("top_source_pmid")),
                        "url":              ev.get("url"),
                        "title":            ev.get("title"),
                        "year":             ev.get("year"),
                    })
                else:
                    out.append({
                        "chunk_id":         "",
                        "text":             "",
                        "source":           "pubmed",
                        "source_name":      "PubMed",
                        "source_type":      "paper",
                        "publication_type": "",
                        "authority_score":  0.0,
                        "pmid":             None,
                        "url":              None,
                        "title":            None,
                        "year":             None,
                    })
            return out

        return ClaimVerdict(
            claim_id                  = claim["claim_id"],
            claim_text                = claim["claim_text"],
            verdict                   = hit.get("verdict", "INSUFFICIENT_EVIDENCE"),
            confidence                = float(hit.get("confidence", 0.0)),
            nli_score                 = float(hit.get("confidence", 0.0)),  # cached NLI is baked into confidence
            authority_weighted_score  = float(hit.get("confidence", 0.0)),
            evidence_strength         = hit.get("evidence_strength", "Moderate"),
            supporting_evidence       = _normalise(hit.get("supporting_evidence", []) or []),
            contradicting_evidence    = _normalise(hit.get("contradicting_evidence", []) or []),
            reasoning                 = (
                f"[Served from claim ledger, similarity={hit.get('similarity', 0):.2f}] "
                + hit.get("reasoning", "")
            ),
            is_priority               = bool(claim.get("is_priority", False)),
        )

    def as_node(self):
        """Return the LangGraph-compatible node function."""
        return self.run


# ─────────────────────────────────────────────────────────────────
# 5.  FACTORY
# ─────────────────────────────────────────────────────────────────

def build_verification_agent(
    device: str = "cpu",
    ledger: Optional["ClaimLedger"] = None,
) -> VerificationAgent:
    """
    Build and return a fully wired VerificationAgent.

    Loads the DeBERTa NLI model once at app startup. Model loading
    takes ~3–5 s and ~400 MB RAM; subsequent inference is fast.

    Args:
        device: "cpu" (default) or "cuda". For Hugging Face Spaces
                and free-tier cloud VMs, "cpu" is the safe default.
                Switch to "cuda" if running on a GPU-equipped instance.
        ledger: Optional ClaimLedger instance. When provided, the agent
                checks the cache for each claim before running NLI.
                When None (or the ledger's pool is uninitialised), the
                agent silently runs the normal NLI path.

    Example (backend/core/graph.py):
        from backend.agents.verification_agent import build_verification_agent
        verifier = build_verification_agent(device="cpu", ledger=ledger_singleton)
        graph.add_node("verification", verifier.as_node())
    """
    quantize = os.getenv("NLI_QUANTIZE", "false").lower() == "true"
    nli = NLIVerifier(device=device, quantize=quantize)
    return VerificationAgent(nli_verifier=nli, ledger=ledger)
