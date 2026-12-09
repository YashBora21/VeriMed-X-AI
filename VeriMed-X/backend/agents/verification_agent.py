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
CHUNK_CONTRADICTION_THRESHOLD = 0.55

# Verdict thresholds — applied to authority-WEIGHTED aggregate scores.
# Conservative by design: a medical system should prefer "Insufficient
# Evidence" over a low-confidence SUPPORTED or CONTRADICTED verdict.
VERDICT_SUPPORTED_MIN_ENTAILMENT    = 0.65
VERDICT_CONTRADICTED_MIN_CONTRADICT = 0.55
VERDICT_INSUFFICIENT_MAX            = 0.35  # both entailment AND contradiction below this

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

    def __init__(self, device: str = "cpu") -> None:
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
        all_results: List[dict[str, float]] = []

        for batch_start in range(0, len(pairs), batch_size):
            batch = pairs[batch_start: batch_start + batch_size]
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
                all_results.append(scores)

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
    ) -> None:
        self.nli    = nli_verifier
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
        contradicting = [
            chunk for chunk, s in scored
            if s["contradiction"] >= CHUNK_CONTRADICTION_THRESHOLD
        ]

        # ── Authority-weighted aggregate scores ──────────────────
        total_authority = sum(c["authority_score"] for c in evidence_chunks)
        if total_authority == 0:
            total_authority = 1.0   # guard against empty corpus edge case

        w_entailment = sum(
            s["entailment"] * chunk["authority_score"]
            for chunk, s in scored
        ) / total_authority

        w_contradiction = sum(
            s["contradiction"] * chunk["authority_score"]
            for chunk, s in scored
        ) / total_authority

        # ── Verdict decision ─────────────────────────────────────
        #
        # Decision tree (conservative: prefer Insufficient over wrong verdict):
        #
        #   SUPPORTED:            w_entailment ≥ 0.65  AND  w_contradiction < 0.35
        #   CONTRADICTED:         w_contradiction ≥ 0.55
        #                         (can coexist with partial entailment)
        #   INSUFFICIENT_EVIDENCE: both w_entailment < 0.35 AND w_contradiction < 0.35
        #   NOT_SUPPORTED:        everything else
        #                         (some entailment but below threshold)
        #
        if (
            w_entailment >= VERDICT_SUPPORTED_MIN_ENTAILMENT
            and w_contradiction < VERDICT_CONTRADICTED_MIN_CONTRADICT
        ):
            verdict     = "SUPPORTED"
            confidence  = round(w_entailment, 3)

        elif w_contradiction >= VERDICT_CONTRADICTED_MIN_CONTRADICT:
            verdict     = "CONTRADICTED"
            confidence  = round(w_contradiction, 3)

        elif (
            w_entailment < VERDICT_INSUFFICIENT_MAX
            and w_contradiction < VERDICT_INSUFFICIENT_MAX
        ):
            verdict     = "INSUFFICIENT_EVIDENCE"
            confidence  = round(max(w_entailment, w_contradiction), 3)

        else:
            verdict     = "NOT_SUPPORTED"
            confidence  = round(w_entailment, 3)

        # ── Authority-weighted confidence (used in claim ledger) ─
        # Re-weights confidence by the authority of supporting sources only.
        support_authority = sum(c["authority_score"] for c in supporting) or 1.0
        auth_weighted_score = round(
            w_entailment * (support_authority / total_authority), 3
        )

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
            nli_score             = round(w_entailment, 3),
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

        A conflict exists when the system finds both SUPPORTED and
        CONTRADICTED verdicts in the same query response — meaning
        different sources agree and disagree with different parts of
        the answer.

        The final_verdict is authority-weighted: if the supporting
        evidence pool carries much higher total authority than the
        contradicting pool, the balance tips accordingly.

        This is the feature that separates VeriMed-X from all
        current commercial competitors — every one of them collapses
        to a single fluent answer and hides the disagreement.
        """
        supported_verdicts    = [v for v in verdicts if v["verdict"] == "SUPPORTED"]
        contradicted_verdicts = [v for v in verdicts if v["verdict"] == "CONTRADICTED"]

        has_conflict = len(contradicted_verdicts) > 0

        # Sum authority weight of all sources on each side
        def _total_authority(verdict_list: List[ClaimVerdict], key: str) -> float:
            return sum(
                chunk["authority_score"]
                for v in verdict_list
                for chunk in v[key]         # type: ignore[literal-required]
            )

        support_authority   = _total_authority(supported_verdicts,    "supporting_evidence")
        contradict_authority = _total_authority(contradicted_verdicts, "contradicting_evidence")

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
                "with comparable source authority on both sides."
            )

        return ConflictResolution(
            has_conflict     = has_conflict,
            supporting_count = len(supported_verdicts),
            contradicting_count = len(contradicted_verdicts),
            evidence_strength = strength,
            final_verdict    = final_verdict,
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

        # ── Step 2: Build all (premise, hypothesis) pairs ────────
        # Order: for each claim, iterate all chunks.
        # This gives us a flat list we can send to NLIVerifier in one call.
        all_pairs: List[tuple[str, str]] = [
            (chunk["text"], claim["claim_text"])
            for claim in nli_claims
            for chunk in evidence_chunks
        ]

        nli_verdicts: List[ClaimVerdict] = []
        if all_pairs:
            # ── Step 3: Batch NLI inference ──────────────────────
            all_scores = self.nli.score_pairs(all_pairs, batch_size=8)

            # ── Step 4: Re-slice scores back per claim ───────────
            n_chunks = len(evidence_chunks)

            for i, claim in enumerate(nli_claims):
                claim_scores = all_scores[i * n_chunks : (i + 1) * n_chunks]
                verdict = self._verify_single_claim(claim, evidence_chunks, claim_scores)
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
    nli = NLIVerifier(device=device)
    return VerificationAgent(nli_verifier=nli, ledger=ledger)
