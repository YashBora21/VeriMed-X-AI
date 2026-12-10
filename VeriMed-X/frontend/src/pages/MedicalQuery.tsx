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
    <div className="space-y-12">
      {/* Query box */}
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-8 md:p-12">
        <label htmlFor="query" className="label mb-4">Ask a medical question</label>
        <textarea
          id="query"
          rows={2}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="e.g. Can Metformin cause Vitamin B12 deficiency?"
          className="input resize-none text-2xl md:text-3xl font-bold tracking-tight min-h-[96px]"
        />
        <div className="mt-8 flex flex-wrap items-center gap-4 justify-between">
          <div className="flex items-center gap-4 flex-wrap">
            <button
              onClick={() => mutation.mutate({ query })}
              disabled={loading || query.trim().length < 5}
              className="btn-primary"
            >
              {loading ? <Loader2 size={18} className="animate-spin" /> : <SearchIcon size={18} />}
              Verify
            </button>
            <select
              className="input-box max-w-sm h-14"
              defaultValue=""
              onChange={(e) => { if (e.target.value) setQuery(e.target.value); }}
              aria-label="Sample queries"
            >
              <option value="" disabled>Sample questions…</option>
              {SAMPLE_QUERIES.map((q) => <option key={q} value={q}>{q}</option>)}
            </select>
          </div>
          <p className="text-xs md:text-sm font-bold uppercase tracking-wider text-[#A1A1AA]">
            Pipeline takes ~8-14 s · DeBERTa-v3-base-mnli-fever-anli verifier
          </p>
        </div>
      </div>

      {/* Loading state */}
      {loading && <LoadingState step={activeStep} />}

      {/* Error */}
      {error && (
        <div className="border-2 border-[#ef4444] bg-[#09090B] p-8 text-[#FAFAFA]">
          <p className="text-sm font-bold uppercase tracking-widest text-[#ef4444]">Verification failed</p>
          <p className="mt-2 text-lg text-[#A1A1AA]">{error.message}</p>
        </div>
      )}

      {/* Results */}
      {response && !loading && (
        <div className="space-y-8">
          <StatsRow response={response} />

          {response.conflict_resolution?.has_conflict && (
            <ConflictBanner cr={response.conflict_resolution} />
          )}

          {response.claims.length > 0 && (
            <VerdictSummaryBar summary={summary} />
          )}

          <div>
            <h3 className="text-2xl md:text-3xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-6">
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
            <p className="text-lg text-[#A1A1AA] leading-tight whitespace-pre-wrap">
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
    <div className="border-2 border-[#3F3F46] bg-[#09090B] p-8 md:p-12">
      <div className="flex items-center gap-3 mb-6">
        <Loader2 className="animate-spin text-[#DFE104]" size={20} />
        <h3 className="text-lg font-bold uppercase tracking-wider text-[#FAFAFA]">Pipeline running…</h3>
      </div>
      <ol className="space-y-2">
        {PIPELINE_STEPS.map((s, i) => {
          const done   = i < step;
          const active = i === step;
          return (
            <li
              key={i}
              className={cn(
                "flex items-center gap-4 px-4 py-3 text-base border-2 transition-colors duration-300",
                done   && "border-[#3F3F46] text-[#A1A1AA] line-through",
                active && "border-[#DFE104] bg-[#DFE104] text-black font-bold",
                !done && !active && "border-[#27272A] text-[#A1A1AA]/40",
              )}
            >
              <span className="text-lg">{s.icon}</span>
              <span className="flex-1">{s.label}</span>
              {active && <Loader2 className="animate-spin text-black" size={16} />}
              {done   && <span className="text-[#DFE104] text-xs font-bold uppercase">✓</span>}
            </li>
          );
        })}
      </ol>
      <div className="mt-6 h-2 w-full bg-[#27272A] overflow-hidden">
        <div
          className="h-full bg-[#DFE104] transition-all duration-300"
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
    <div className="grid grid-cols-2 md:grid-cols-4 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
      {stats.map((s) => (
        <div key={s.label} className="bg-[#09090B] p-6 group hover:bg-[#DFE104] transition-colors duration-300">
          <p className="text-xs font-bold text-[#A1A1AA] group-hover:text-black uppercase tracking-widest transition-colors duration-300">
            {s.label}
          </p>
          <p className="text-2xl md:text-3xl font-bold tracking-tighter text-[#FAFAFA] group-hover:text-black mt-2 transition-colors duration-300">
            {s.value}
          </p>
        </div>
      ))}
    </div>
  );
}

function ConflictBanner({ cr }: { cr: NonNullable<QueryResponse["conflict_resolution"]> }) {
  return (
    <div className="border-2 border-[#DFE104] border-l-8 p-6 bg-[#09090B]">
      <p className="text-sm font-bold uppercase tracking-widest text-[#DFE104] flex items-center gap-2">
        <AlertTriangle size={16} /> Evidence Conflict Detected
      </p>
      <p className="text-lg text-[#A1A1AA] mt-2">
        {cr.supporting_count} claim{cr.supporting_count === 1 ? "" : "s"} supported ·{" "}
        {cr.contradicting_count} contradicted
        {cr.inconclusive_count ? <> · {cr.inconclusive_count} inconclusive</> : null}
      </p>
      {(cr.supporting_sources != null || cr.contradicting_sources != null) && (
        <p className="text-xs font-bold uppercase tracking-wider text-[#A1A1AA] mt-1">
          Sources: {cr.supporting_sources ?? 0} supporting · {cr.contradicting_sources ?? 0} contradicting
        </p>
      )}
      <p className="text-lg font-bold text-[#FAFAFA] mt-3">{cr.final_verdict}</p>
    </div>
  );
}

function VerdictSummaryBar({ summary }: { summary: Record<Verdict, number> }) {
  const order: Verdict[] = ["SUPPORTED", "CONTRADICTED", "EVIDENCE_INCONCLUSIVE", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE"];
  return (
    <div className="border-2 border-[#3F3F46] bg-[#09090B] p-6 flex flex-wrap items-center gap-3">
      <span className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] mr-2">Verdicts:</span>
      {order.map((v) =>
        summary[v] > 0 ? (
          <div key={v} className="flex items-center gap-2">
            <VerdictBadge verdict={v} size="sm" />
            <span className="text-base font-bold text-[#FAFAFA]">{summary[v]}</span>
          </div>
        ) : null,
      )}
    </div>
  );
}

function GroundingReport({ gr }: { gr: NonNullable<QueryResponse["grounding_report"]> }) {
  return (
    <div className="space-y-4 text-sm">
      <ConfidenceBar score={gr.grounding_score} />
      <div>
        <p className="text-xs font-bold uppercase tracking-widest text-[#FAFAFA] mb-2">Valid citations ({gr.valid_citations.length})</p>
        <div className="flex flex-wrap gap-2">
          {gr.valid_citations.map((c) => (
            <span key={c} className="border-2 border-[#22c55e] px-2.5 py-1 text-xs text-[#22c55e] font-bold">{c}</span>
          ))}
        </div>
      </div>
      {gr.hallucinated_citations.length > 0 && (
        <div>
          <p className="text-xs font-bold uppercase tracking-widest text-[#FAFAFA] mb-2">Hallucinated citations ({gr.hallucinated_citations.length})</p>
          <div className="flex flex-wrap gap-2">
            {gr.hallucinated_citations.map((c) => (
              <span key={c} className="border-2 border-[#ef4444] px-2.5 py-1 text-xs text-[#ef4444] font-bold">{c}</span>
            ))}
          </div>
        </div>
      )}
      {gr.ungrounded_sentences.length > 0 && (
        <div>
          <p className="text-xs font-bold uppercase tracking-widest text-[#FAFAFA] mb-2">Ungrounded sentences</p>
          <ul className="list-disc pl-5 text-[#A1A1AA] space-y-1">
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
    <div className="border-2 border-[#3F3F46] bg-[#09090B]">
      <button
        type="button"
        onClick={onToggle}
        className="w-full px-8 py-5 flex items-center justify-between text-left group transition-colors duration-300 hover:bg-[#DFE104]"
      >
        <span className="text-base md:text-lg font-bold uppercase tracking-tighter text-[#FAFAFA] group-hover:text-black">
          {title}
        </span>
        {open ? (
          <ChevronUp size={18} className="text-[#A1A1AA] group-hover:text-black" />
        ) : (
          <ChevronDown size={18} className="text-[#A1A1AA] group-hover:text-black" />
        )}
      </button>
      {open && <div className="border-t-2 border-[#3F3F46] px-8 py-6 bg-[#27272A]/30">{children}</div>}
    </div>
  );
}

function HealthFooter({ response }: { response: QueryResponse }) {
  const { data: health } = useHealth();
  return (
    <div className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] flex flex-wrap items-center gap-3 pt-4 border-t-2 border-[#3F3F46]">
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
