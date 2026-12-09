// MedicalQuery — the core feature. Submit a clinical question, watch the
// 5-step pipeline progress, then explore per-claim verdicts.
//
// 5-step progress is approximated client-side: we don't have streaming
// events from FastAPI, so we cycle through the steps with a 2.5 s tick
// each while the mutation is pending. When the mutation resolves we
// jump straight to the results.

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
  { icon: "🔍", label: "Research Agent retrieving evidence from PubMed, WHO, ICMR…" },
  { icon: "✍️", label: "Synthesizer Agent generating grounded draft answer…" },
  { icon: "⚗️", label: "Claim Extractor decomposing answer into atomic claims…" },
  { icon: "🧬", label: "Verification Agent running NLI entailment checks…" },
  { icon: "🔎", label: "Evidence Conflict Resolver analysing disagreements…" },
] as const;

const STEP_INTERVAL_MS = 2500;

export function MedicalQueryPage() {
  const [params, setParams] = useSearchParams();
  const sessionId = params.get("session_id");
  const [query, setQuery] = useState("");
  const [activeStep, setActiveStep] = useState(0);
  const [showDraft, setShowDraft]   = useState(false);
  const [showGrounding, setShowGrounding] = useState(false);

  // Loading state — when mutation is in flight, cycle through the 5 steps.
  const mutation = useRunQuery();
  const loading  = mutation.isPending;
  useEffect(() => {
    if (!loading) { setActiveStep(0); return; }
    const id = setInterval(() => {
      setActiveStep((s) => Math.min(s + 1, PIPELINE_STEPS.length - 1));
    }, STEP_INTERVAL_MS);
    return () => clearInterval(id);
  }, [loading]);

  // Re-open a past session if /query?session_id=...
  const { data: storedSession } = useSession(sessionId);
  const response: QueryResponse | undefined = mutation.data ?? storedSession ?? undefined;
  const error = mutation.error;

  // Reset URL session param after a fresh run finishes, so the URL
  // matches the just-completed result.
  useEffect(() => {
    if (mutation.data && sessionId !== mutation.data.query_id) {
      setParams({ session_id: mutation.data.query_id }, { replace: true });
    }
  }, [mutation.data]); // eslint-disable-line react-hooks/exhaustive-deps

  const summary = useVerdictSummary(response?.claims ?? []);

  return (
    <div className="space-y-6">
      {/* Query box */}
      <div className="card p-5">
        <label htmlFor="query" className="label mb-2">Ask a medical question</label>
        <textarea
          id="query"
          rows={3}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="e.g. Can Metformin cause Vitamin B12 deficiency?"
          className="input resize-none"
        />
        <div className="mt-3 flex flex-wrap items-center gap-3 justify-between">
          <div className="flex items-center gap-2 flex-wrap">
            <button
              onClick={() => mutation.mutate({ query })}
              disabled={loading || query.trim().length < 5}
              className="btn-primary"
            >
              {loading ? <Loader2 size={16} className="animate-spin" /> : <SearchIcon size={16} />}
              Verify
            </button>
            <select
              className="input max-w-xs py-1.5"
              defaultValue=""
              onChange={(e) => { if (e.target.value) setQuery(e.target.value); }}
              aria-label="Sample queries"
            >
              <option value="" disabled>Sample questions…</option>
              {SAMPLE_QUERIES.map((q) => <option key={q} value={q}>{q}</option>)}
            </select>
          </div>
          <p className="text-xs text-slate-500">
            Pipeline takes ~8-14 s · DeBERTa-v3-base-mnli-fever-anli verifier
          </p>
        </div>
      </div>

      {/* Loading state */}
      {loading && <LoadingState step={activeStep} />}

      {/* Error */}
      {error && (
        <div className="card border-red-200 bg-red-50 p-4 text-sm text-red-800">
          <p className="font-semibold">Verification failed</p>
          <p className="mt-1">{error.message}</p>
        </div>
      )}

      {/* Results */}
      {response && !loading && (
        <div className="space-y-5">
          <StatsRow response={response} />

          {response.conflict_resolution?.has_conflict && (
            <ConflictBanner cr={response.conflict_resolution} />
          )}

          {response.claims.length > 0 && (
            <VerdictSummaryBar summary={summary} />
          )}

          <div>
            <h3 className="text-sm font-semibold text-slate-700 mb-2">
              Claims ({response.claims.length})
            </h3>
            {response.claims.map((c, i) => (
              <ClaimCard key={c.claim_id} claim={c} index={i} />
            ))}
          </div>

          <Accordion
            title="Draft answer"
            open={showDraft}
            onToggle={() => setShowDraft((v) => !v)}
          >
            <p className="text-sm text-slate-700 leading-relaxed whitespace-pre-wrap">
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
    <div className="card p-6">
      <div className="flex items-center gap-2 mb-4">
        <Loader2 className="animate-spin text-blue-600" size={18} />
        <h3 className="text-sm font-semibold text-slate-800">Pipeline running…</h3>
      </div>
      <ol className="space-y-2.5">
        {PIPELINE_STEPS.map((s, i) => {
          const done   = i < step;
          const active = i === step;
          return (
            <li
              key={i}
              className={cn(
                "flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition",
                done   && "text-slate-500 line-through",
                active && "bg-blue-50 text-blue-900 font-semibold",
                !done && !active && "text-slate-300",
              )}
            >
              <span className="text-lg">{s.icon}</span>
              <span className="flex-1">{s.label}</span>
              {active && <Loader2 className="animate-spin text-blue-500" size={14} />}
              {done   && <span className="text-emerald-600 text-xs font-bold">✓</span>}
            </li>
          );
        })}
      </ol>
      <div className="mt-4 h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
        <div
          className="h-full bg-blue-500 transition-all duration-700"
          style={{ width: `${((step + 1) / PIPELINE_STEPS.length) * 100}%` }}
        />
      </div>
    </div>
  );
}

function StatsRow({ response }: { response: QueryResponse }) {
  const stats = [
    { label: "Overall confidence", value: pct(response.overall_confidence) },
    { label: "Claims",              value: String(response.claims.length) },
    { label: "Reflections",         value: String(response.reflection_count) },
    { label: response.conflict_resolution?.has_conflict ? "Conflict" : "No conflict",
      value: response.conflict_resolution?.has_conflict ? "⚠️ Detected" : "✓ Clean" },
  ];
  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
      {stats.map((s) => (
        <div key={s.label} className="card p-3">
          <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wide">{s.label}</p>
          <p className="text-lg font-bold text-slate-900 mt-0.5">{s.value}</p>
        </div>
      ))}
    </div>
  );
}

function ConflictBanner({ cr }: { cr: NonNullable<QueryResponse["conflict_resolution"]> }) {
  return (
    <div className="border border-amber-300 border-l-4 border-l-amber-500 rounded-lg p-4 bg-amber-50">
      <p className="font-semibold text-amber-800 flex items-center gap-2">
        <AlertTriangle size={16} /> Evidence Conflict Detected
      </p>
      <p className="text-sm text-amber-700 mt-1">
        {cr.supporting_count} claim{cr.supporting_count === 1 ? "" : "s"} supported ·{" "}
        {cr.contradicting_count} contradicted
        {cr.inconclusive_count ? <> · {cr.inconclusive_count} inconclusive</> : null}
      </p>
      {(cr.supporting_sources != null || cr.contradicting_sources != null) && (
        <p className="text-xs text-amber-700 mt-0.5">
          Sources: {cr.supporting_sources ?? 0} supporting · {cr.contradicting_sources ?? 0} contradicting
        </p>
      )}
      <p className="text-sm font-semibold text-amber-900 mt-1">{cr.final_verdict}</p>
    </div>
  );
}

function VerdictSummaryBar({ summary }: { summary: Record<Verdict, number> }) {
  const order: Verdict[] = ["SUPPORTED", "CONTRADICTED", "EVIDENCE_INCONCLUSIVE", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE"];
  return (
    <div className="card p-3 flex flex-wrap items-center gap-2">
      <span className="text-xs font-semibold text-slate-500 mr-1">Verdicts:</span>
      {order.map((v) =>
        summary[v] > 0 ? (
          <div key={v} className="flex items-center gap-1.5">
            <VerdictBadge verdict={v} size="sm" />
            <span className="text-sm font-semibold text-slate-700">{summary[v]}</span>
          </div>
        ) : null,
      )}
    </div>
  );
}

function GroundingReport({ gr }: { gr: NonNullable<QueryResponse["grounding_report"]> }) {
  return (
    <div className="space-y-3 text-sm">
      <ConfidenceBar score={gr.grounding_score} />
      <div>
        <p className="font-semibold text-slate-700 mb-1">Valid citations ({gr.valid_citations.length})</p>
        <div className="flex flex-wrap gap-1">
          {gr.valid_citations.map((c) => (
            <span key={c} className="rounded-md bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-xs text-emerald-800 font-mono">{c}</span>
          ))}
        </div>
      </div>
      {gr.hallucinated_citations.length > 0 && (
        <div>
          <p className="font-semibold text-slate-700 mb-1">Hallucinated citations ({gr.hallucinated_citations.length})</p>
          <div className="flex flex-wrap gap-1">
            {gr.hallucinated_citations.map((c) => (
              <span key={c} className="rounded-md bg-red-50 border border-red-200 px-2 py-0.5 text-xs text-red-800 font-mono">{c}</span>
            ))}
          </div>
        </div>
      )}
      {gr.ungrounded_sentences.length > 0 && (
        <div>
          <p className="font-semibold text-slate-700 mb-1">Ungrounded sentences</p>
          <ul className="list-disc pl-5 text-slate-600 space-y-1">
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
    <div className="card overflow-hidden">
      <button
        type="button"
        onClick={onToggle}
        className="w-full px-5 py-3 flex items-center justify-between text-left hover:bg-slate-50"
      >
        <span className="text-sm font-semibold text-slate-800">{title}</span>
        {open ? <ChevronUp size={16} className="text-slate-400" /> : <ChevronDown size={16} className="text-slate-400" />}
      </button>
      {open && <div className="border-t border-slate-100 px-5 py-4 bg-slate-50">{children}</div>}
    </div>
  );
}

function HealthFooter({ response }: { response: QueryResponse }) {
  const { data: health } = useHealth();
  return (
    <div className="text-[11px] text-slate-400 flex flex-wrap items-center gap-3">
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
