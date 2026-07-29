"""
VeriMed-X — Streamlit Frontend
================================
frontend/app.py

Run locally:
    streamlit run frontend/app.py

Environment variables:
    API_URL    FastAPI backend base URL (default: http://localhost:8000/api/v1)
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Optional

import requests
import streamlit as st

# ─────────────────────────────────────────────────────────────────
# 1.  CONFIGURATION
# ─────────────────────────────────────────────────────────────────

API_URL     = os.getenv("API_URL", "http://localhost:8000/api/v1")
APP_VERSION = "1.0.0"

VERDICT_CONFIG: dict[str, dict] = {
    "SUPPORTED": {
        "label":  "SUPPORTED",
        "icon":   "✅",
        "color":  "#16a34a",   # green-700
        "bg":     "#f0fdf4",   # green-50
        "border": "#86efac",   # green-300
    },
    "NOT_SUPPORTED": {
        "label":  "NOT SUPPORTED",
        "icon":   "⚠️",
        "color":  "#c2410c",   # orange-700
        "bg":     "#fff7ed",
        "border": "#fdba74",
    },
    "CONTRADICTED": {
        "label":  "CONTRADICTED",
        "icon":   "❌",
        "color":  "#dc2626",   # red-600
        "bg":     "#fef2f2",
        "border": "#fca5a5",
    },
    "INSUFFICIENT_EVIDENCE": {
        "label":  "INSUFFICIENT EVIDENCE",
        "icon":   "❓",
        "color":  "#475569",   # slate-600
        "bg":     "#f8fafc",
        "border": "#cbd5e1",
    },
}

STRENGTH_ICON = {"Strong": "🟢", "Moderate": "🟡", "Weak": "🔴"}

SAMPLE_QUERIES = [
    "Can Metformin cause Vitamin B12 deficiency?",
    "What are the contraindications of Aspirin in dengue fever?",
    "Is Paracetamol safe during the first trimester of pregnancy?",
    "What monitoring is recommended for patients on long-term corticosteroids?",
    "Can ACE inhibitors be used in bilateral renal artery stenosis?",
]


# ─────────────────────────────────────────────────────────────────
# 2.  API CLIENT
# ─────────────────────────────────────────────────────────────────

def _get(endpoint: str, timeout: int = 8) -> Optional[dict]:
    """Silent GET — returns None on any error."""
    try:
        r = requests.get(f"{API_URL}{endpoint}", timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def run_query(query: str) -> dict:
    """
    POST /api/v1/query.
    Raises requests.HTTPError on non-2xx response.
    timeout=90 s — the pipeline can take 10-14 s on CPU;
    allow generous headroom for cold starts.
    """
    r = requests.post(
        f"{API_URL}/query",
        json={"query": query, "session_id": str(uuid.uuid4())},
        timeout=90,
    )
    r.raise_for_status()
    return r.json()


def get_health()  -> Optional[dict]: return _get("/health",  timeout=4)
def get_metrics() -> Optional[dict]: return _get("/metrics", timeout=10)


# ─────────────────────────────────────────────────────────────────
# 3.  CSS
# ─────────────────────────────────────────────────────────────────

def _inject_css() -> None:
    st.markdown("""
    <style>
        /* ── Global ── */
        .stApp { background: #f8fafc; }

        /* ── Hide default Streamlit chrome ── */
        #MainMenu, footer, header { visibility: hidden; }

        /* ── App header ── */
        .vm-header {
            background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
            color: white;
            padding: 24px 32px 20px;
            border-radius: 12px;
            margin-bottom: 24px;
        }
        .vm-header h1 { margin: 0; font-size: 28px; font-weight: 700; }
        .vm-header p  { margin: 4px 0 0; opacity: 0.85; font-size: 14px; }

        /* ── Claim card ── */
        .claim-card {
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }
        .claim-text {
            font-size: 15px;
            line-height: 1.6;
            color: #1e293b;
            margin: 10px 0 6px;
        }

        /* ── Verdict badge ── */
        .verdict-badge {
            display: inline-block;
            padding: 3px 12px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
            color: white;
        }

        /* ── Confidence bar ── */
        .conf-bar-wrap {
            background: #e2e8f0;
            border-radius: 4px;
            height: 6px;
            width: 100%;
            margin-top: 4px;
        }
        .conf-bar-fill {
            height: 6px;
            border-radius: 4px;
        }

        /* ── Conflict banner ── */
        .conflict-banner {
            background: #fffbeb;
            border: 1px solid #fcd34d;
            border-left: 4px solid #f59e0b;
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 18px;
        }

        /* ── Stats row ── */
        .stat-box {
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 14px 16px;
            text-align: center;
        }
        .stat-value { font-size: 26px; font-weight: 700; color: #1e293b; }
        .stat-label { font-size: 12px; color: #64748b; margin-top: 2px; }

        /* ── Source chip ── */
        .source-chip {
            display: inline-block;
            background: #f1f5f9;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 4px 10px;
            font-size: 12px;
            color: #475569;
            margin: 3px 3px 3px 0;
        }
        .source-chip a { color: #2563eb; text-decoration: none; }
        .source-chip a:hover { text-decoration: underline; }
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# 4.  UI HELPERS
# ─────────────────────────────────────────────────────────────────

def _confidence_color(score: float) -> str:
    if score >= 0.80: return "#16a34a"
    if score >= 0.60: return "#d97706"
    return "#dc2626"


def _verdict_badge_html(verdict: str) -> str:
    cfg = VERDICT_CONFIG.get(verdict, VERDICT_CONFIG["INSUFFICIENT_EVIDENCE"])
    return (
        f'<span class="verdict-badge" style="background:{cfg["color"]}">'
        f'{cfg["icon"]} {cfg["label"]}</span>'
    )


def _confidence_bar_html(score: float) -> str:
    color = _confidence_color(score)
    pct   = int(score * 100)
    return f"""
    <div class="conf-bar-wrap">
        <div class="conf-bar-fill" style="width:{pct}%; background:{color};"></div>
    </div>
    <span style="font-size:11px; color:{color}; font-weight:600;">{pct}%</span>
    """


def _authority_label(score: float) -> str:
    if score >= 0.90: return "Tier 1 · Primary Evidence"
    if score >= 0.85: return "Tier 2 · Authoritative Guideline"
    if score >= 0.70: return "Tier 3 · India-Specific Guideline"
    return "Tier 4 · Review / Secondary"


def _source_chip(src: dict, role: str) -> str:
    color  = "#16a34a" if role == "supporting" else "#dc2626"
    icon   = "↑" if role == "supporting" else "↓"
    name   = src.get("source_name", "Unknown")
    auth   = src.get("authority_score", 0.0)
    tier   = _authority_label(auth)

    pmid_link = ""
    if src.get("pmid"):
        pmid_link = f' · <a href="https://pubmed.ncbi.nlm.nih.gov/{src["pmid"]}" target="_blank">PMID {src["pmid"]}</a>'
    elif src.get("url"):
        pmid_link = f' · <a href="{src["url"]}" target="_blank">Link ↗</a>'

    year = f" ({src['year']})" if src.get("year") else ""

    return (
        f'<span class="source-chip">'
        f'<span style="color:{color}; font-weight:700;">{icon}</span> '
        f'{name}{year} · {tier}{pmid_link}'
        f'</span>'
    )


# ─────────────────────────────────────────────────────────────────
# 5.  PAGE COMPONENTS
# ─────────────────────────────────────────────────────────────────

def render_header() -> None:
    st.markdown("""
    <div class="vm-header">
        <h1>🔬 VeriMed-X</h1>
        <p>Trustworthy Multi-Agent Medical Literature Verification with Claim-Level Evidence Grounding</p>
    </div>
    """, unsafe_allow_html=True)


def render_query_section() -> Optional[str]:
    """Render the query input box and sample queries. Returns query string or None."""
    st.markdown("### Ask a medical question")
    st.caption(
        "VeriMed-X retrieves medical literature, synthesises an answer, "
        "then verifies every claim individually using NLI entailment scoring."
    )

    # Pre-fill from sample query click
    default = st.session_state.get("prefill_query", "")

    query = st.text_area(
        label       = "Medical question",
        value       = default,
        height      = 90,
        placeholder = "e.g. Can Metformin cause Vitamin B12 deficiency?",
        label_visibility = "collapsed",
    )

    col_btn, col_sample = st.columns([1, 3])
    with col_btn:
        submitted = st.button("🔍 Verify", type="primary", use_container_width=True)

    with col_sample:
        with st.expander("📋 Sample questions"):
            for sample in SAMPLE_QUERIES:
                if st.button(sample, key=f"sample_{hash(sample)}", use_container_width=True):
                    st.session_state.prefill_query = sample
                    st.rerun()

    if submitted and query.strip():
        return query.strip()
    if submitted and not query.strip():
        st.warning("Please enter a medical question.")
    return None


def render_overall_stats(response: dict) -> None:
    """Confidence meter + claim count + reflection badge + timing."""
    confidence = response.get("overall_confidence", 0.0)
    n_claims   = len(response.get("claims", []))
    reflections = response.get("reflection_count", 0)
    ms         = response.get("processing_time_ms", 0.0)
    has_conflict = (response.get("conflict_resolution") or {}).get("has_conflict", False)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        color = _confidence_color(confidence)
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-value" style="color:{color}">{confidence:.0%}</div>
            <div class="stat-label">Overall Confidence</div>
            {_confidence_bar_html(confidence)}
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-value">{n_claims}</div>
            <div class="stat-label">Claims Verified</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        reflect_color = "#d97706" if reflections > 0 else "#16a34a"
        reflect_label = f"{reflections} reflection pass{'es' if reflections != 1 else ''}" if reflections > 0 else "No reflection needed"
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-value" style="color:{reflect_color}">{reflections}</div>
            <div class="stat-label">{reflect_label}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        conflict_val   = "Yes" if has_conflict else "No"
        conflict_color = "#dc2626" if has_conflict else "#16a34a"
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-value" style="color:{conflict_color}">{conflict_val}</div>
            <div class="stat-label">Evidence Conflict · {ms:.0f} ms</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)


def render_conflict_banner(conflict: dict) -> None:
    """Amber banner shown when has_conflict is True."""
    st.markdown(f"""
    <div class="conflict-banner">
        <strong>⚠️ Evidence Conflict Detected</strong><br>
        <span style="font-size:13px; color:#92400e;">
            {conflict.get('supporting_count', 0)} claim(s) supported · 
            {conflict.get('contradicting_count', 0)} contradicted · 
            Evidence strength: {conflict.get('evidence_strength', '—')}
        </span><br>
        <span style="font-size:13px; color:#78350f; font-weight:600; margin-top:4px; display:block;">
            {conflict.get('final_verdict', '')}
        </span>
    </div>
    """, unsafe_allow_html=True)


def render_claim_card(claim: dict, idx: int) -> None:
    """Full claim card: verdict badge, text, confidence bar, sources."""
    cfg      = VERDICT_CONFIG.get(claim["verdict"], VERDICT_CONFIG["INSUFFICIENT_EVIDENCE"])
    strength = claim.get("evidence_strength", "Weak")
    priority_tag = (
        ' <span style="background:#fef3c7;color:#92400e;padding:2px 7px;'
        'border-radius:10px;font-size:10px;font-weight:700;">⚡ PRIORITY</span>'
        if claim.get("is_priority") else ""
    )

    st.markdown(f"""
    <div class="claim-card" style="border-left: 4px solid {cfg['color']};">
        <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
            <span style="font-size:12px; font-weight:700; color:#94a3b8;">{claim['claim_id']}</span>
            {_verdict_badge_html(claim['verdict'])}
            {priority_tag}
            <span style="margin-left:auto; font-size:12px; color:#64748b;">
                {STRENGTH_ICON.get(strength, '🔴')} {strength} evidence
            </span>
        </div>
        <p class="claim-text">{claim['claim_text']}</p>
        {_confidence_bar_html(claim.get('confidence', 0.0))}
    </div>
    """, unsafe_allow_html=True)

    # Sources + reasoning in expander
    with st.expander(f"📚 Reasoning & sources — {claim['claim_id']}"):
        st.markdown(f"**Reasoning:** {claim.get('reasoning', '—')}")

        supporting    = claim.get("supporting_evidence", [])
        contradicting = claim.get("contradicting_evidence", [])

        if supporting:
            chips = " ".join(_source_chip(s, "supporting") for s in supporting)
            st.markdown(
                f"**Supporting sources ({len(supporting)}):**<br>{chips}",
                unsafe_allow_html=True,
            )

        if contradicting:
            chips = " ".join(_source_chip(s, "contradicting") for s in contradicting)
            st.markdown(
                f"**Contradicting sources ({len(contradicting)}):**<br>{chips}",
                unsafe_allow_html=True,
            )

        if not supporting and not contradicting:
            st.caption("No source evidence recorded for this claim.")


def render_draft_answer(draft: str) -> None:
    """Show the raw synthesised draft answer in a collapsible section."""
    with st.expander("📄 View synthesised draft answer (before verification)"):
        st.markdown(
            f'<div style="background:#f8fafc; border:1px solid #e2e8f0; '
            f'border-radius:8px; padding:16px; font-size:14px; '
            f'line-height:1.7; color:#334155;">{draft}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Inline citations like [CHUNK_001] refer to retrieved evidence chunks. "
            "Each sentence was verified independently by the NLI pipeline."
        )


def render_grounding_report(report: Optional[dict]) -> None:
    """Collapsible synthesis quality metrics."""
    if not report:
        return
    score = report.get("grounding_score", 1.0)
    color = _confidence_color(score)
    with st.expander("🔬 Grounding quality report"):
        col1, col2, col3 = st.columns(3)
        col1.metric("Grounding score",          f"{score:.0%}")
        col2.metric("Valid citations",           len(report.get("valid_citations", [])))
        col3.metric("Hallucinated citations",    len(report.get("hallucinated_citations", [])))

        ungrounded = report.get("ungrounded_sentences", [])
        if ungrounded:
            st.warning(
                f"**{len(ungrounded)} sentence(s) had no citation** "
                "in the draft answer — verified downstream by NLI."
            )
        else:
            st.success("All sentences in the draft answer were cited.")


def render_verdict_summary(claims: list) -> None:
    """Compact verdict distribution bar above the claim list."""
    counts = {k: 0 for k in VERDICT_CONFIG}
    for c in claims:
        counts[c.get("verdict", "INSUFFICIENT_EVIDENCE")] += 1

    total = len(claims) or 1
    parts = []
    for verdict, cfg in VERDICT_CONFIG.items():
        n = counts[verdict]
        if n:
            pct = int(n / total * 100)
            parts.append(
                f'<span style="background:{cfg["color"]}; color:white; '
                f'padding:3px 10px; border-radius:3px; font-size:12px; '
                f'font-weight:600; margin-right:4px;">'
                f'{cfg["icon"]} {n} {cfg["label"]}</span>'
            )

    st.markdown(
        '<div style="margin-bottom:16px;">' + "".join(parts) + "</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────
# 6.  SIDEBAR
# ─────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### 🔬 VeriMed-X")
        st.caption(f"v{APP_VERSION}")
        st.divider()

        # ── Health status ────────────────────────────────────────
        health = get_health()
        if health:
            status_map = {
                "ok":       ("🟢", "System operational"),
                "degraded": ("🟡", "DB disconnected"),
                "error":    ("🔴", "Pipeline error"),
            }
            icon, label = status_map.get(health["status"], ("⚪", "Unknown"))
            st.markdown(f"**Status:** {icon} {label}")
            cols = st.columns(2)
            cols[0].caption(f"Pipeline: {'✅' if health['pipeline_loaded'] else '❌'}")
            cols[1].caption(f"Database: {'✅' if health['database_connected'] else '❌'}")
        else:
            st.markdown("**Status:** 🔴 API unreachable")
            st.caption(f"Backend: `{API_URL}`")
            st.caption("Start the FastAPI server and refresh.")

        st.divider()

        # ── Evaluation metrics ───────────────────────────────────
        metrics = get_metrics()
        if metrics:
            st.markdown("**📊 Evaluation stats**")
            cols = st.columns(2)
            cols[0].metric("Sessions",   metrics.get("total_sessions", 0))
            cols[1].metric("Claims",     metrics.get("total_claims", 0))

            safety = metrics.get("safety_miss", {})
            miss_rate = safety.get("miss_rate_pct")
            if miss_rate is not None:
                color = "red" if miss_rate > 10 else "green"
                st.markdown(
                    f"Safety miss rate: "
                    f'<span style="color:{color}; font-weight:700;">{miss_rate:.1f}%</span>',
                    unsafe_allow_html=True,
                )

            dist = metrics.get("verdict_distribution", [])
            if dist:
                st.markdown("**Verdict distribution:**")
                for row in dist:
                    cfg = VERDICT_CONFIG.get(row["verdict"], {})
                    icon = cfg.get("icon", "•")
                    st.caption(f"{icon} {row['verdict'].replace('_', ' ')}: {row['pct']}%")
        else:
            st.caption("Metrics unavailable (DB not connected).")

        st.divider()

        # ── How it works ─────────────────────────────────────────
        with st.expander("ℹ️ How VeriMed-X works"):
            st.markdown("""
1. **Research Agent** retrieves evidence from PubMed, WHO, ICMR using hybrid dense + BM25 retrieval.
2. **Synthesizer Agent** generates a grounded draft answer — every sentence must cite a source.
3. **Claim Extractor** decomposes the draft into atomic, independently-verifiable statements.
4. **Verification Agent** runs DeBERTa-v3 NLI entailment on each claim against all evidence, weighted by source authority.
5. **Evidence Conflict Resolver** surfaces disagreements across sources rather than hiding them.

Confidence scores reflect how well the evidence supports each claim — not how confident the AI is.
            """)


# ─────────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title    = "VeriMed-X",
        page_icon     = "🔬",
        layout        = "wide",
        initial_sidebar_state = "expanded",
    )

    _inject_css()
    render_sidebar()
    render_header()

    # ── Persistent state ─────────────────────────────────────────
    if "results"  not in st.session_state: st.session_state.results  = None
    if "error"    not in st.session_state: st.session_state.error    = None
    if "prefill_query" not in st.session_state: st.session_state.prefill_query = ""

    # ── Query input ──────────────────────────────────────────────
    query = render_query_section()

    # ── Run pipeline when query submitted ────────────────────────
    if query:
        st.session_state.error   = None
        st.session_state.results = None

        progress_messages = [
            "🔍 Research Agent retrieving evidence from PubMed, WHO, ICMR…",
            "✍️  Synthesizer Agent generating grounded draft answer…",
            "⚗️  Claim Extractor decomposing answer into atomic claims…",
            "🧬 Verification Agent running DeBERTa NLI entailment…",
            "🔎 Evidence Conflict Resolver checking for disagreements…",
        ]

        placeholder = st.empty()
        for msg in progress_messages:
            placeholder.info(msg)
            time.sleep(0.4)

        with st.spinner("Pipeline running — this takes 8-14 s on CPU…"):
            try:
                result = run_query(query)
                st.session_state.results = result
                placeholder.empty()
            except requests.exceptions.ConnectionError:
                placeholder.empty()
                st.session_state.error = (
                    f"Cannot reach the VeriMed-X API at `{API_URL}`. "
                    "Start the backend with: `uvicorn backend.api.main:app --port 8000`"
                )
            except requests.exceptions.Timeout:
                placeholder.empty()
                st.session_state.error = (
                    "Request timed out after 90 s. "
                    "The pipeline may be overloaded — try again in a moment."
                )
            except requests.exceptions.HTTPError as exc:
                placeholder.empty()
                st.session_state.error = f"API error {exc.response.status_code}: {exc.response.text[:200]}"
            except Exception as exc:
                placeholder.empty()
                st.session_state.error = f"Unexpected error: {exc}"

    # ── Error display ─────────────────────────────────────────────
    if st.session_state.error:
        st.error(st.session_state.error)

    # ── Results display ───────────────────────────────────────────
    response = st.session_state.results
    if not response:
        if not query and not st.session_state.error:
            st.markdown("""
            <div style="text-align:center; padding:48px 0; color:#94a3b8;">
                <div style="font-size:48px;">🔬</div>
                <div style="font-size:18px; margin-top:12px; font-weight:600; color:#64748b;">
                    Enter a medical question above to begin verification
                </div>
                <div style="font-size:14px; margin-top:8px;">
                    VeriMed-X verifies every claim in the answer against peer-reviewed literature
                </div>
            </div>
            """, unsafe_allow_html=True)
        return

    st.markdown("---")
    st.markdown(f"### Results for: *{response.get('query', '')}*")

    # ── Overall stats ────────────────────────────────────────────
    render_overall_stats(response)

    # ── Conflict banner ──────────────────────────────────────────
    cr = response.get("conflict_resolution")
    if cr and cr.get("has_conflict"):
        render_conflict_banner(cr)

    # ── Claims ───────────────────────────────────────────────────
    claims = response.get("claims", [])
    if claims:
        st.markdown(f"#### 📋 Verified claims ({len(claims)})")
        render_verdict_summary(claims)
        for i, claim in enumerate(claims):
            render_claim_card(claim, i)

    # ── Draft answer (collapsed by default) ─────────────────────
    draft = response.get("draft_answer", "")
    if draft:
        render_draft_answer(draft)

    # ── Grounding report (collapsed) ─────────────────────────────
    render_grounding_report(response.get("grounding_report"))

    # ── Session ID footer ─────────────────────────────────────────
    st.caption(
        f"Session ID: `{response.get('query_id', '—')}` · "
        f"Reflection passes: {response.get('reflection_count', 0)} · "
        f"Time: {response.get('processing_time_ms', 0):.0f} ms"
    )


if __name__ == "__main__":
    main()
