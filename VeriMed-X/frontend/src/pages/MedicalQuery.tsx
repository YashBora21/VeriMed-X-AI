// MedicalQuery — submit a clinical question, watch the 5-step pipeline,
// then explore per-claim verdicts.

import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { AlertTriangle, ChevronDown, ChevronUp, Loader2, Search as SearchIcon } from "lucide-react";
import { useRunQuery, useSession, useHealth } from "@/hooks/useApi";
import { ClaimCard } from "@/components/shared/ClaimCard";
import { VerdictBadge } from "@/components/shared/VerdictBadge";
import { ConfidenceBar } from "@/components/shared/ConfidenceBar";
import type { QueryResponse, Verdict } from "@/types/api";
import { cn, pct, formatMs } from "@/lib/utils";

const SAMPLE_QUERIES: string[] = [
  "Can Metformin cause Vitamin B12 deficiency?",
  "Is Aspirin safe in dengue fever?",
  "What is the first-line treatment for community-acquired pneumonia?",
  "Does ivermectin treat COVID-19?",
  "Is metformin contraindicated in chronic kidney disease?",
];

const PIPELINE_STEPS = [
  { icon: "01", label: "Research Agent retrieving evidence from PubMed, WHO, ICMR…" },
  { icon: "02", label: "Synthesizer Agent generating grounded draft answer…" },
  { icon: "03", label: "Claim Extractor decomposing answer into atomic claims…" },
  { icon: "04", label: "Verification Agent running NLI entailment checks…" },
  { icon: "05", label: "Evidence Conflict Resolver analysing disagreements…" },
] as const;

const STEP_INTERVAL_MS = 2500;

export function MedicalQueryPage() {
  const [params, setParams] = useSearchParams();
  const sessionId = params.get("session_id");
  const [query, setQuery] = useState("");
  const [activeStep, setActiveStep] = useState(0);
  const [showDraft, setShowDraft] = useState(false);
  const [showGrounding, setShowGrounding] = useState(false);

  const mutation = useRunQuery();
  const loading = mutation.isPending;
  useEffect(() => {
    if (!loading) { setActiveStep(0); return; }
    const id = setInterval(() => {
      setActiveStep((s) => Math.min(s + 1, PIPELINE_STEPS.length - 1));
    }, STEP_INTERVAL_MS);
    return () => clearInterval(id);
  }, [loading]);

  const { data: storedSession } = useSession(sessionId);
  const response: QueryResponse | undefined = mutation.data ?? storedSession ?? undefined;
  const error = mutation.error;

  useEffect(() => {
    if (mutation.data && sessionId !== mutation.data.query_id) {
      setParams({ session_id: mutation.data.query_id }, { replace: true });
    }
  }, [mutation.data]); // eslint-disable-line react-hooks/exhaustive-deps

  const summary = useVerdictSummary(response?.claims ?? []);

  return (
    <div className="space-y-10">
      {/* Query box */}
      <div className="card p-6 md:p-10">
        <div className="mb-4 flex items-center justify-between">
          <span className="eyebrow">Ask a medical question</span>
          <span className="v-chip">
            <span className="dot" />
            DeBERTa NLI
          </span>
        </div>
        <textarea
          id="query"
          rows={2}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="e.g. Can Metformin cause Vitamin B12 deficiency?"
          className="input min-h-[92px] resize-none text-[22px] font-medium tracking-tight md:text-[28px]"
        />
        <div className="mt-7 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={() => mutation.mutate({ query })}
              disabled={loading || query.trim().length < 5}
              className="btn-square"
            >
              {loading ? <Loader2 size={16} className="animate-spin" /> : <SearchIcon size={16} />}
              Verify
            </button>
            <select
              className="input-box h-[40px] max-w-sm"
              defaultValue=""
              onChange={(e) => { if (e.target.value) setQuery(e.target.value); }}
              aria-label="Sample queries"
            >
              <option value="" disabled>Sample questions…</option>
              {SAMPLE_QUERIES.map((q) => <option key={q} value={q}>{q}</option>)}
            </select>
          </div>
          <p className="mono text-[11px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
            ~8–14 s · DeBERTa-v3-base-mnli-fever-anli
          </p>
        </div>
      </div>

      {loading && <LoadingState step={activeStep} />}

      {error && (
        <div className="card p-6" style={{ borderColor: "var(--danger)" }}>
          <p className="mono text-[11px] uppercase tracking-[0.08em]" style={{ color: "var(--danger)" }}>
            Verification failed
          </p>
          <p className="mt-2 text-[15px] text-[var(--text-muted)]">{error.message}</p>
        </div>
      )}

      {response && !loading && (
        <div className="space-y-8">
          <StatsRow response={response} />

          {response.conflict_resolution?.has_conflict && (
            <ConflictBanner cr={response.conflict_resolution} />
          )}

          {response.claims.length > 0 && <VerdictSummaryBar summary={summary} />}

          <div>
            <h3 className="headline mb-5 text-[28px]">Claims ({response.claims.length})</h3>
            {response.claims.map((c, i) => (
              <ClaimCard key={c.claim_id} claim={c} index={i} />
            ))}
          </div>

          <Accordion title="Draft answer" open={showDraft} onToggle={() => setShowDraft((v) => !v)}>
            <p className="whitespace-pre-wrap text-[15px] leading-relaxed text-[var(--text-muted)]">
              {response.draft_answer}
            </p>
          </Accordion>

          {response.grounding_report && (
            <Accordion
              title="Grounding report"
              open={showGrounding}
              onToggle={() => setShowGrounding((v) => !v)}
            >
              <GroundingReport gr={response.grounding_report} />
            </Accordion>
          )}

          <HealthFooter response={response} />
        </div>
      )}
    </div>
  );
}

// ── Subcomponents ────────────────────────────────────────────────

function LoadingState({ step }: { step: number }) {
  return (
    <div className="card p-6 md:p-10">
      <div className="mb-6 flex items-center gap-3">
        <Loader2 className="animate-spin" size={18} style={{ color: "var(--accent)" }} />
        <h3 className="text-[15px] font-medium text-[var(--text-strong)]">Pipeline running…</h3>
      </div>
      <ol className="space-y-1.5">
        {PIPELINE_STEPS.map((s, i) => {
          const done = i < step;
          const active = i === step;
          return (
            <li
              key={i}
              className={cn(
                "flex items-center gap-4 px-4 py-3 text-[14px] transition-colors duration-300",
                done && "text-[var(--text-faint)] line-through",
                !done && !active && "text-[var(--text-faint)]/60",
              )}
              style={{
                background: active ? "var(--surface-2)" : "transparent",
                borderLeft: `2px solid ${active ? "var(--accent)" : "transparent"}`,
              }}
            >
              <span className="mono text-[11px] text-[var(--text-muted)]">{s.icon}</span>
              <span className="flex-1">{s.label}</span>
              {active && <Loader2 className="animate-spin" size={14} style={{ color: "var(--accent)" }} />}
              {done && <span className="mono text-[10px] uppercase" style={{ color: "var(--success)" }}>done</span>}
            </li>
          );
        })}
      </ol>
      <div className="mt-6 h-1 w-full overflow-hidden" style={{ background: "var(--track)", borderRadius: 2 }}>
        <div
          className="h-full transition-all duration-300"
          style={{
            width: `${((step + 1) / PIPELINE_STEPS.length) * 100}%`,
            background: "var(--accent)",
            borderRadius: 2,
          }}
        />
      </div>
    </div>
  );
}

function StatsRow({ response }: { response: QueryResponse }) {
  const stats = [
    { label: "Overall confidence", value: pct(response.overall_confidence) },
    { label: "Claims", value: String(response.claims.length) },
    { label: "Reflections", value: String(response.reflection_count) },
    {
      label: response.conflict_resolution?.has_conflict ? "Conflict" : "No conflict",
      value: response.conflict_resolution?.has_conflict ? "Detected" : "Clean",
    },
  ];
  return (
    <div
      className="grid grid-cols-2 gap-px border md:grid-cols-4"
      style={{ background: "var(--border)", borderColor: "var(--border)" }}
    >
      {stats.map((s) => (
        <div key={s.label} className="bg-[var(--surface)] p-5">
          <p className="eyebrow">{s.label}</p>
          <p className="mono mt-2 text-[24px] font-medium tracking-tight text-[var(--text-strong)]">
            {s.value}
          </p>
        </div>
      ))}
    </div>
  );
}

function ConflictBanner({ cr }: { cr: NonNullable<QueryResponse["conflict_resolution"]> }) {
  return (
    <div className="card p-6" style={{ borderLeft: "2px solid var(--warn)" }}>
      <p className="mono flex items-center gap-2 text-[11px] uppercase tracking-[0.08em]" style={{ color: "var(--warn)" }}>
        <AlertTriangle size={14} /> Evidence conflict detected
      </p>
      <p className="mt-2 text-[15px] text-[var(--text-muted)]">
        {cr.supporting_count} claim{cr.supporting_count === 1 ? "" : "s"} supported ·{" "}
        {cr.contradicting_count} contradicted
        {cr.inconclusive_count ? <> · {cr.inconclusive_count} inconclusive</> : null}
      </p>
      {(cr.supporting_sources != null || cr.contradicting_sources != null) && (
        <p className="mono mt-1 text-[11px] uppercase tracking-[0.06em] text-[var(--text-faint)]">
          Sources: {cr.supporting_sources ?? 0} supporting · {cr.contradicting_sources ?? 0} contradicting
        </p>
      )}
      <p className="mt-3 text-[15px] font-medium text-[var(--text-strong)]">{cr.final_verdict}</p>
    </div>
  );
}

function VerdictSummaryBar({ summary }: { summary: Record<Verdict, number> }) {
  const order: Verdict[] = ["SUPPORTED", "CONTRADICTED", "EVIDENCE_INCONCLUSIVE", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE"];
  return (
    <div className="card flex flex-wrap items-center gap-3 p-5">
      <span className="eyebrow mr-1">Verdicts</span>
      {order.map((v) =>
        summary[v] > 0 ? (
          <div key={v} className="flex items-center gap-2">
            <VerdictBadge verdict={v} size="sm" />
            <span className="mono text-[13px] font-medium text-[var(--text-strong)]">{summary[v]}</span>
          </div>
        ) : null,
      )}
    </div>
  );
}

function GroundingReport({ gr }: { gr: NonNullable<QueryResponse["grounding_report"]> }) {
  return (
    <div className="space-y-4 text-[13px]">
      <ConfidenceBar score={gr.grounding_score} />
      <div>
        <p className="eyebrow mb-2">Valid citations ({gr.valid_citations.length})</p>
        <div className="flex flex-wrap gap-2">
          {gr.valid_citations.map((c) => (
            <span key={c} className="v-chip is-pass">
              <span className="dot" />
              {c}
            </span>
          ))}
        </div>
      </div>
      {gr.hallucinated_citations.length > 0 && (
        <div>
          <p className="eyebrow mb-2">Hallucinated citations ({gr.hallucinated_citations.length})</p>
          <div className="flex flex-wrap gap-2">
            {gr.hallucinated_citations.map((c) => (
              <span key={c} className="v-chip is-fail">
                <span className="dot" />
                {c}
              </span>
            ))}
          </div>
        </div>
      )}
      {gr.ungrounded_sentences.length > 0 && (
        <div>
          <p className="eyebrow mb-2">Ungrounded sentences</p>
          <ul className="list-disc space-y-1 pl-5 text-[var(--text-muted)]">
            {gr.ungrounded_sentences.map((s, i) => <li key={i}>{s}</li>)}
          </ul>
        </div>
      )}
    </div>
  );
}

function Accordion({
  title, open, onToggle, children,
}: { title: string; open: boolean; onToggle: () => void; children: React.ReactNode }) {
  return (
    <div className="card">
      <button
        type="button"
        onClick={onToggle}
        className="flex w-full items-center justify-between px-5 py-4 text-left transition-colors hover:bg-[var(--surface-2)] md:px-6"
      >
        <span className="text-[15px] font-medium text-[var(--text-strong)]">{title}</span>
        {open ? (
          <ChevronUp size={16} className="text-[var(--text-muted)]" />
        ) : (
          <ChevronDown size={16} className="text-[var(--text-muted)]" />
        )}
      </button>
      {open && (
        <div
          className="border-t px-5 py-5 md:px-6"
          style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
        >
          {children}
        </div>
      )}
    </div>
  );
}

function HealthFooter({ response }: { response: QueryResponse }) {
  const { data: health } = useHealth();
  return (
    <div
      className="mono flex flex-wrap items-center gap-3 border-t pt-4 text-[11px] uppercase tracking-[0.06em] text-[var(--text-muted)]"
      style={{ borderColor: "var(--border)" }}
    >
      <span>Session: {response.query_id}</span>
      <span>·</span>
      <span>Processed in {formatMs(response.processing_time_ms)}</span>
      <span>·</span>
      <span>Backend: {health?.version ?? "…"}</span>
    </div>
  );
}

function useVerdictSummary(claims: QueryResponse["claims"]) {
  return useMemo(() => {
    const out: Record<Verdict, number> = {
      SUPPORTED: 0, CONTRADICTED: 0, EVIDENCE_INCONCLUSIVE: 0, NOT_SUPPORTED: 0, INSUFFICIENT_EVIDENCE: 0,
    };
    for (const c of claims) out[c.verdict] = (out[c.verdict] ?? 0) + 1;
    return out;
  }, [claims]);
}
