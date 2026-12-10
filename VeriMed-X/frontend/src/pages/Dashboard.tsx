// Dashboard — dark-tech landing surface: immersive hero, developer-grade
// event stream, bento feature grid and a border-connected metrics grid.

import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, ArrowUpRight, CircleDot } from "lucide-react";
import { useHealth, useMetrics, useSessions } from "@/hooks/useApi";
import { verdictChipClass, VERDICT_COLORS, type VerdictKey } from "@/constants/colors";
import type { SessionListItem } from "@/types/api";
import { cn, formatMs, pct } from "@/lib/utils";

const SAMPLE_EVENTS: SessionListItem[] = [
  { session_id: "trace-9f3a1c72e8", query: "Is aspirin safe in dengue fever?", overall_confidence: 0.86, has_conflict: true,  claim_count: 6, reflection_count: 1, processing_time_ms: 11420, created_at: new Date().toISOString() },
  { session_id: "trace-7b2d4a90c1", query: "Metformin and vitamin B12 deficiency", overall_confidence: 0.91, has_conflict: false, claim_count: 4, reflection_count: 0, processing_time_ms: 9820,  created_at: new Date().toISOString() },
  { session_id: "trace-1c8e6f33a4", query: "First-line CAP antibiotic therapy",   overall_confidence: 0.82, has_conflict: false, claim_count: 5, reflection_count: 0, processing_time_ms: 8760,  created_at: new Date().toISOString() },
  { session_id: "trace-5a0b9d7e22", query: "Ivermectin for COVID-19 treatment",   overall_confidence: 0.71, has_conflict: true,  claim_count: 7, reflection_count: 2, processing_time_ms: 13240, created_at: new Date().toISOString() },
  { session_id: "trace-3e6c2b8f10", query: "Metformin in chronic kidney disease", overall_confidence: 0.88, has_conflict: false, claim_count: 3, reflection_count: 0, processing_time_ms: 7410,  created_at: new Date().toISOString() },
];

const SPAN_TEMPLATES = [
  { key: "research.retrieve", offset: 0.0, share: 0.3, label: "Research Agent" },
  { key: "synth.generate",    offset: 0.3, share: 0.18, label: "Synthesizer" },
  { key: "claims.extract",    offset: 0.48, share: 0.12, label: "Claim Extractor" },
  { key: "nli.verify",        offset: 0.6, share: 0.28, label: "Verification" },
  { key: "conflict.resolve",  offset: 0.88, share: 0.12, label: "Conflict Resolver" },
];

const DIFF: Array<{ type: "add" | "mod" | "del" | "ctx"; text: string }> = [
  { type: "ctx", text: "verifier:" },
  { type: "add", text: "+   model: DeBERTa-v3-base-mnli-fever-anli" },
  { type: "mod", text: "~   threshold: 0.72 → 0.78" },
  { type: "ctx", text: "research:" },
  { type: "add", text: "+   authority_weight: true" },
  { type: "del", text: "-   fallback: none" },
];

function meanConfidence(metrics: ReturnType<typeof useMetrics>["data"]): number {
  if (!metrics) return 0;
  const total = metrics.confidence_by_verdict.reduce((acc, x) => acc + x.n, 0);
  if (total === 0) return 0;
  const weighted = metrics.confidence_by_verdict.reduce(
    (acc, x) => acc + x.mean_confidence * x.n,
    0,
  );
  return weighted / total;
}

function traceId(id: string): string {
  return id.replace(/[^a-zA-Z0-9]/g, "").slice(0, 12).toUpperCase();
}

export function DashboardPage() {
  const { data: metrics } = useMetrics();
  const { data: health } = useHealth();
  const { data: sessionsData } = useSessions(12, 0);

  const avgConf = meanConfidence(metrics);
  const missRate = metrics?.safety_miss.miss_rate_pct ?? null;

  const realEvents = useMemo(
    () => (sessionsData?.sessions ?? []).filter(Boolean),
    [sessionsData],
  );
  const events = realEvents.length > 0 ? realEvents : SAMPLE_EVENTS;
  const isSample = realEvents.length === 0;

  const [selected, setSelected] = useState(0);
  const [activeSpan, setActiveSpan] = useState(0);
  const current = events[Math.min(selected, events.length - 1)];

  const total = Math.max(1, current.processing_time_ms);
  const spans = SPAN_TEMPLATES.map((t) => ({
    ...t,
    start: total * t.offset,
    duration: total * t.share,
    status:
      t.key === "conflict.resolve" && current.has_conflict
        ? "warn"
        : t.key === "nli.verify" && current.overall_confidence < 0.75
          ? "warn"
          : "pass",
  }));

  const distribution = metrics?.verdict_distribution ?? [];
  const maxCount = Math.max(1, ...distribution.map((d) => d.count));

  return (
    <div className="flex-1">
      {/* ── HERO ─────────────────────────────────────────────── */}
      <section className="relative flex min-h-[calc(100svh-72px)] items-center overflow-hidden">
        <div
          className="absolute inset-0"
          aria-hidden="true"
          style={{
            background:
              "radial-gradient(120% 90% at 78% 8%, var(--glow) 0%, transparent 52%)," +
              "radial-gradient(90% 80% at 12% 92%, var(--glow-soft) 0%, transparent 60%)," +
              "linear-gradient(160deg, var(--surface-2) 0%, var(--bg) 58%)",
          }}
        />
        <div className="grid-lines" aria-hidden="true" />
        <div className="scrim" aria-hidden="true" />

        <div className="shell relative z-10 py-24">
          <div className="mb-6 flex flex-wrap items-center gap-2">
            <span className="v-chip is-accent">
              <span className="dot" />
              v1.0.0 · Multi-agent verification
            </span>
            <span className={cn("v-chip", health?.status === "ok" ? "is-pass" : "is-warn")}>
              <span className="dot" />
              {health?.status === "ok" ? "All systems" : (health?.status ?? "checking")}
            </span>
          </div>

          <h1 className="headline-fluid max-w-[752px] text-[var(--text-strong)]">
            Every medical claim, verified end to end.
          </h1>

          <p className="mt-6 max-w-[640px] text-[16px] leading-relaxed text-[var(--text)]">
            VeriMed-X decomposes each answer into atomic claims, retrieves evidence
            from PubMed, WHO and ICMR, then runs explicit NLI verification with a
            conflict-resolution layer — so trust is measured, not assumed.
          </p>

          <div className="mt-9 flex flex-wrap items-center gap-3">
            <Link to="/query" className="btn-square square-lg">
              Run a query
              <ArrowUpRight size={18} />
            </Link>
            <Link to="/claims" className="btn-ghost">
              Explore claims
              <ArrowRight size={15} />
            </Link>
          </div>

          <div className="mt-12 flex flex-wrap items-center gap-x-8 gap-y-3">
            {[
              { k: "Claims in ledger", v: (metrics?.total_claims ?? 0).toLocaleString() },
              { k: "Sessions", v: (metrics?.total_sessions ?? 0).toLocaleString() },
              { k: "Mean confidence", v: pct(avgConf, 1) },
            ].map((s) => (
              <div key={s.k} className="flex items-baseline gap-2">
                <span className="mono text-[20px] font-medium text-[var(--text-strong)]">
                  {s.v}
                </span>
                <span className="eyebrow">{s.k}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── EVENT STREAM ─────────────────────────────────────── */}
      <section className="border-t" style={{ borderColor: "var(--border)" }}>
        <div className="shell py-16 md:py-24">
          <SectionHeading
            code="01"
            title="Event stream"
            desc="A trace-level view of the verification pipeline — every span, start offset and duration, rendered for engineers."
            action={
              <Link to="/history" className="btn-ghost">
                Session history <ArrowRight size={14} />
              </Link>
            }
          />

          <div className="card mt-10">
            {/* trace header */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b p-5" style={{ borderColor: "var(--border)" }}>
              <div className="flex flex-wrap items-center gap-2">
                <span className="eyebrow">Trace</span>
                <span className="v-chip is-accent">
                  <span className="dot" />
                  {traceId(current.session_id)}
                </span>
                <span className="v-chip">
                  <CircleDot size={10} />
                  {formatMs(total)}
                </span>
                <span className={cn("v-chip", current.has_conflict ? "is-fail" : "is-pass")}>
                  <span className="dot" />
                  {current.has_conflict ? "Conflict" : "Clean"}
                </span>
                {isSample && <span className="v-chip is-warn"><span className="dot" />Sample</span>}
              </div>
              <span className="mono text-[11px] text-[var(--text-muted)]">
                {spans.length} spans · {current.claim_count} claims
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-[240px_1fr]">
              {/* left event list */}
              <div
                className="border-b md:border-b-0 md:border-r"
                style={{ borderColor: "var(--border)" }}
              >
                <div className="flex items-center justify-between px-4 py-3">
                  <span className="eyebrow">Events</span>
                  <span className="mono text-[11px] text-[var(--text-faint)]">{events.length}</span>
                </div>
                <div className="thin-scroll max-h-[300px] overflow-y-auto">
                  {events.map((e, i) => {
                    const active = i === Math.min(selected, events.length - 1);
                    return (
                      <button
                        key={e.session_id}
                        type="button"
                        onClick={() => { setSelected(i); setActiveSpan(0); }}
                        className={cn(
                          "flex w-full items-center gap-2 border-l-2 px-4 py-3 text-left transition-colors",
                          active
                            ? "text-[var(--text-strong)]"
                            : "text-[var(--text-muted)] hover:text-[var(--text)]",
                        )}
                        style={{
                          borderColor: active ? "var(--accent)" : "transparent",
                          background: active ? "var(--surface-2)" : "transparent",
                        }}
                      >
                        <span
                          className="h-1.5 w-1.5 shrink-0 rounded-full"
                          style={{
                            background: e.has_conflict ? "var(--warn)" : "var(--success)",
                          }}
                        />
                        <span className="mono flex-1 truncate text-[12px]">
                          {traceId(e.session_id).slice(0, 10)}
                        </span>
                        <span className="mono shrink-0 text-[10px] text-[var(--text-faint)]">
                          {formatMs(e.processing_time_ms)}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* right span table */}
              <div className="min-w-0">
                <div
                  className="grid grid-cols-[1.3fr_2fr_0.7fr] gap-4 border-b px-4 py-3"
                  style={{ borderColor: "var(--border)" }}
                >
                  <span className="eyebrow">Span</span>
                  <span className="eyebrow">Start</span>
                  <span className="eyebrow text-right">Duration</span>
                </div>
                {spans.map((s, i) => {
                  const active = i === activeSpan;
                  return (
                    <div
                      key={s.key}
                      onMouseEnter={() => setActiveSpan(i)}
                      className="grid cursor-default grid-cols-[1.3fr_2fr_0.7fr] items-center gap-4 border-b px-4 py-3 transition-colors last:border-b-0"
                      style={{
                        borderColor: "var(--border)",
                        background: active ? "var(--row-hover)" : "transparent",
                      }}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <span
                          className="h-1.5 w-1.5 shrink-0 rounded-full"
                          style={{
                            background:
                              s.status === "warn" ? "var(--warn)" : "var(--success)",
                          }}
                        />
                        <span className="mono truncate text-[12px] text-[var(--text)]">
                          {s.key}
                        </span>
                      </div>
                      <div className="timeline">
                        <div
                          className="absolute inset-x-0 top-1/2 h-px"
                          style={{ background: "var(--track)" }}
                        />
                        <div
                          className={cn("bar", active && "is-active")}
                          style={{
                            left: `${s.offset * 100}%`,
                            width: `${Math.max(s.share * 100, 3)}%`,
                          }}
                        />
                      </div>
                      <div className="mono text-right text-[12px] text-[var(--text-muted)]">
                        {formatMs(s.duration)}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ── BENTO GRID ───────────────────────────────────────── */}
      <section className="border-t" style={{ borderColor: "var(--border)" }}>
        <div className="shell py-16 md:py-24">
          <SectionHeading
            code="02"
            title="Signal, not noise"
            desc="Regression deltas, failure clustering and version replay — dense by design, monospaced for integrity."
          />

          <div className="mt-10 grid grid-cols-1 gap-4 lg:grid-cols-3">
            {/* Regression */}
            <article className="card p-5">
              <CardHead title="Regression" chip="PASS" chipClass="is-pass" />
              <div className="mt-4 space-y-px" style={{ background: "var(--border)" }}>
                {(distribution.length > 0 ? distribution : FALLBACK_DIST).map((d) => {
                  const state =
                    d.verdict === "SUPPORTED"
                      ? { label: "PASS", cls: "is-pass" }
                      : d.verdict === "CONTRADICTED"
                        ? { label: "FAIL", cls: "is-fail" }
                        : { label: "WARN", cls: "is-warn" };
                  return (
                    <div
                      key={d.verdict}
                      className="flex items-center justify-between gap-2 bg-[var(--surface)] py-2.5"
                    >
                      <span className="mono truncate text-[12px] uppercase text-[var(--text)]">
                        {d.verdict.replaceAll("_", " ")}
                      </span>
                      <div className="flex items-center gap-2">
                        <span className={cn("v-chip", state.cls)}>
                          <span className="dot" />
                          {state.label}
                        </span>
                        <span className="mono w-12 text-right text-[12px] text-[var(--text-muted)]">
                          {d.pct.toFixed(1)}%
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </article>

            {/* Failure clustering */}
            <article className="card p-5">
              <CardHead title="Failure clustering" chip="LIVE" chipClass="is-accent" />
              <div className="mt-4 space-y-3">
                {(distribution.length > 0 ? distribution : FALLBACK_DIST).map((d) => {
                  const cfg = VERDICT_COLORS[d.verdict as VerdictKey];
                  const width = Math.max((d.count / maxCount) * 100, 2);
                  return (
                    <div key={d.verdict}>
                      <div className="mb-1 flex items-center justify-between">
                        <span className="mono text-[11px] uppercase text-[var(--text-muted)]">
                          {d.verdict.replaceAll("_", " ")}
                        </span>
                        <span className="mono text-[11px] text-[var(--text)]">{d.count}</span>
                      </div>
                      <div
                        className="h-2 w-full overflow-hidden"
                        style={{ background: "var(--track)", borderRadius: 2 }}
                      >
                        <div
                          className="h-full"
                          style={{
                            width: `${width}%`,
                            background: cfg?.badge ?? "var(--accent)",
                            borderRadius: 2,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="mt-5 flex items-center gap-3 border-t pt-3" style={{ borderColor: "var(--border)" }}>
                <span className="eyebrow">Max</span>
                <span className="mono text-[12px] text-[var(--text)]">{maxCount} claims</span>
              </div>
            </article>

            {/* Version replay */}
            <article className="card p-5">
              <CardHead title="Version replay" chip="v2.1.0" chipClass="is-accent" />
              <div className="mt-4 space-y-0.5">
                {DIFF.map((line, i) => (
                  <div key={i} className={cn("diff-line", line.type)}>
                    {line.text}
                  </div>
                ))}
              </div>
            </article>
          </div>
        </div>
      </section>

      {/* ── METRICS GRID ─────────────────────────────────────── */}
      <section className="border-t" style={{ borderColor: "var(--border)" }}>
        <div className="shell py-16 md:py-24">
          <SectionHeading
            code="03"
            title="Ledger metrics"
            desc="Aggregate figures straight from the claim ledger and evaluation pipeline."
          />
          <div
            className="mt-10 grid grid-cols-2 gap-px border lg:grid-cols-4"
            style={{ background: "var(--border)", borderColor: "var(--border)" }}
          >
            <MetricCell value={(metrics?.total_claims ?? 0).toLocaleString()} unit="claims" sub="Verified atomic claims" />
            <MetricCell value={(metrics?.total_sessions ?? 0).toLocaleString()} unit="runs" sub="Pipeline executions" />
            <MetricCell value={pct(avgConf, 1)} unit="%" sub="Mean weighted confidence" />
            <MetricCell
              value={missRate == null ? "—" : pct(missRate, 1)}
              unit="%"
              sub="Safety miss rate"
              tone={missRate == null ? "neutral" : missRate > 10 ? "danger" : missRate > 5 ? "warn" : "success"}
            />
          </div>
        </div>
      </section>

      {/* ── CTA ──────────────────────────────────────────────── */}
      <section className="border-t" style={{ borderColor: "var(--border)" }}>
        <div className="shell py-16 md:py-24">
          <div className="card relative overflow-hidden p-8 md:p-14">
            <div className="glow-accent pointer-events-none absolute -right-20 -top-24 h-[360px] w-[360px]" aria-hidden="true" />
            <div className="relative">
              <span className="eyebrow">Trust through verification</span>
              <h2 className="headline mt-3 max-w-[620px] text-[clamp(2rem,5vw,3.5rem)]">
                Ask a clinical question. Get a verdict you can audit.
              </h2>
              <div className="mt-8 flex flex-wrap gap-3">
                <Link to="/query" className="btn-square square-lg">
                  Run a query <ArrowUpRight size={18} />
                </Link>
                <Link to="/system" className="btn-ghost">
                  System monitor <ArrowRight size={14} />
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

const FALLBACK_DIST = [
  { verdict: "SUPPORTED", count: 128, pct: 58.2 },
  { verdict: "NOT_SUPPORTED", count: 42, pct: 19.1 },
  { verdict: "EVIDENCE_INCONCLUSIVE", count: 28, pct: 12.7 },
  { verdict: "CONTRADICTED", count: 16, pct: 7.3 },
  { verdict: "INSUFFICIENT_EVIDENCE", count: 6, pct: 2.7 },
];

function SectionHeading({
  code, title, desc, action,
}: { code: string; title: string; desc: string; action?: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-6">
      <div className="max-w-[640px]">
        <span className="eyebrow">{code} / VeriMed-X</span>
        <h2 className="headline mt-3 text-[clamp(2rem,4.5vw,3.25rem)]">{title}</h2>
        <p className="mt-3 text-[15px] leading-relaxed text-[var(--text-muted)]">{desc}</p>
      </div>
      {action}
    </div>
  );
}

function CardHead({ title, chip, chipClass }: { title: string; chip: string; chipClass: string }) {
  return (
    <div className="flex items-center justify-between">
      <h3 className="text-[15px] font-medium text-[var(--text-strong)]">{title}</h3>
      <span className={cn("v-chip", chipClass)}>
        <span className="dot" />
        {chip}
      </span>
    </div>
  );
}

function MetricCell({
  value, unit, sub, tone = "neutral",
}: {
  value: string;
  unit: string;
  sub: string;
  tone?: "neutral" | "success" | "warn" | "danger";
}) {
  const color =
    tone === "success" ? "var(--success)"
    : tone === "warn" ? "var(--warn)"
    : tone === "danger" ? "var(--danger)"
    : "var(--text-strong)";
  return (
    <div className="bg-[var(--surface)] p-6 md:p-8">
      <div className="flex items-baseline gap-1.5">
        <span className="metric-value" style={{ color }}>{value}</span>
        <span className="metric-unit">{unit}</span>
      </div>
      <p className="mt-3 text-[13px] leading-snug text-[var(--text-muted)]">{sub}</p>
    </div>
  );
}
