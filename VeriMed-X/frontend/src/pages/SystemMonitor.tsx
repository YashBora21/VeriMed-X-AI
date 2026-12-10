// SystemMonitor — live health (auto-refresh) + version + service status.

import { useMemo } from "react";
import { Activity, CheckCircle2, Cpu, Database, Server, XCircle } from "lucide-react";
import { useHealth, useSessions } from "@/hooks/useApi";
import { cn, formatMs } from "@/lib/utils";

type ServiceStatus = "ok" | "degraded" | "down" | "unknown";

const SERVICE_DOT: Record<ServiceStatus, { color: string; label: string; chip: string }> = {
  ok:       { color: "var(--success)", label: "Online",   chip: "is-pass" },
  degraded: { color: "var(--warn)",    label: "Degraded", chip: "is-warn" },
  down:     { color: "var(--danger)",  label: "Offline",  chip: "is-fail" },
  unknown:  { color: "var(--text-muted)", label: "Unknown", chip: "is-warn" },
};

const STATUS_ICON = (s: ServiceStatus) =>
  s === "ok" ? <CheckCircle2 size={14} style={{ color: "var(--success)" }} /> :
  s === "down" ? <XCircle size={14} style={{ color: "var(--danger)" }} /> :
  <Activity size={14} style={{ color: "var(--warn)" }} />;

export function SystemMonitorPage() {
  const { data: health, isLoading: healthLoading, isError: healthError } = useHealth(15_000);
  const { data: sessions } = useSessions(5, 0);

  const services: Array<{ name: string; status: ServiceStatus; note: string; icon: React.ReactNode }> = useMemo(() => {
    if (!health) return [];
    return [
      { name: "LangGraph pipeline", status: health.pipeline_loaded ? "ok" : "down",
        note: health.pipeline_loaded ? "4-agent graph loaded" : "Pipeline not initialised", icon: <Cpu size={16} /> },
      { name: "DeBERTa NLI model", status: health.pipeline_loaded ? "ok" : "down",
        note: "DeBERTa-v3-base-mnli-fever-anli", icon: <Cpu size={16} /> },
      { name: "FAISS vector store", status: health.pipeline_loaded ? "ok" : "down",
        note: "all-MiniLM-L6-v2 embeddings", icon: <Database size={16} /> },
      { name: "PostgreSQL ledger", status: health.database_connected ? "ok" : "degraded",
        note: health.database_connected ? "pgvector + IVFFlat connected" : "Database not connected", icon: <Database size={16} /> },
      { name: "Groq LLM API", status: health.pipeline_loaded ? "ok" : "down",
        note: "Synthesizer LLM endpoint", icon: <Server size={16} /> },
    ];
  }, [health]);

  const overall: ServiceStatus =
    healthError ? "down" :
    health?.status === "ok" ? "ok" :
    health?.status === "degraded" ? "degraded" :
    health?.status === "error" ? "down" :
    "unknown";

  const recent = sessions?.sessions.slice(0, 5) ?? [];
  const avgLatency = recent.length
    ? recent.reduce((acc, s) => acc + s.processing_time_ms, 0) / recent.length
    : 0;
  const maxLatency = recent.reduce((m, s) => Math.max(m, s.processing_time_ms), 0);

  return (
    <div className="space-y-10">
      {/* Status banner */}
      <div className="card flex flex-wrap items-center justify-between gap-4 p-6">
        <div>
          <p className="eyebrow">System health</p>
          <p className="mt-2 flex items-center gap-3 text-[32px] font-medium tracking-tight text-[var(--text-strong)]">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: SERVICE_DOT[overall].color }} />
            {SERVICE_DOT[overall].label}
          </p>
        </div>
        <span className="v-chip is-accent">
          <span className="dot" />
          Auto-refresh 15s
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Service status */}
        <div className="card p-6">
          <h3 className="text-[15px] font-medium text-[var(--text-strong)]">Service status</h3>
          {healthLoading ? (
            <p className="mt-4 text-[13px] text-[var(--text-muted)]">Loading…</p>
          ) : (
            <ul className="mt-4">
              {services.map((s) => {
                const dot = SERVICE_DOT[s.status];
                return (
                  <li
                    key={s.name}
                    className="flex items-center gap-4 border-t py-4 first:border-t-0"
                    style={{ borderColor: "var(--border)" }}
                  >
                    <span
                      className="flex h-9 w-9 shrink-0 items-center justify-center border text-[var(--text-muted)]"
                      style={{ borderColor: "var(--border)" }}
                    >
                      {s.icon}
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="flex items-center gap-2 text-[14px] font-medium text-[var(--text)]">
                        {STATUS_ICON(s.status)} {s.name}
                      </p>
                      <p className="mono text-[11px] text-[var(--text-muted)]">{s.note}</p>
                    </div>
                    <span className={cn("v-chip shrink-0", dot.chip)}>
                      <span className="dot" />
                      {dot.label}
                    </span>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* Version info */}
        <div className="card p-6">
          <h3 className="text-[15px] font-medium text-[var(--text-strong)]">Version info</h3>
          <dl className="mt-4">
            <Row k="VeriMed-X" v={health?.version ?? "—"} />
            <Row k="LangGraph" v="0.1.19" />
            <Row k="Verifier" v="DeBERTa-v3-base-mnli-fever-anli" />
            <Row k="Embedder" v="all-MiniLM-L6-v2" />
            <Row k="PostgreSQL" v={health?.database_connected ? "connected" : "disconnected"} />
          </dl>
        </div>
      </div>

      {/* Latency */}
      <div className="card p-6">
        <h3 className="text-[15px] font-medium text-[var(--text-strong)]">
          Recent latency (last 5 sessions)
        </h3>
        {recent.length === 0 ? (
          <p className="mt-4 text-[13px] text-[var(--text-muted)]">
            No sessions yet — latency will appear after the first query.
          </p>
        ) : (
          <ul className="mt-5 space-y-4">
            {recent.map((s, i) => {
              const widthPct = maxLatency > 0 ? (s.processing_time_ms / maxLatency) * 100 : 0;
              return (
                <li key={s.session_id} className="flex items-center gap-4">
                  <span className="mono w-20 shrink-0 text-[11px] uppercase tracking-[0.05em] text-[var(--text-muted)]">
                    Session {i + 1}
                  </span>
                  <span className="mono w-20 shrink-0 text-[12px] text-[var(--text)]">
                    {formatMs(s.processing_time_ms)}
                  </span>
                  <div className="h-1.5 flex-1 overflow-hidden" style={{ background: "var(--track)", borderRadius: 2 }}>
                    <div className="h-full" style={{ width: `${widthPct}%`, background: "var(--accent)", borderRadius: 2 }} />
                  </div>
                </li>
              );
            })}
            <li
              className="mono mt-4 flex items-center gap-2 border-t pt-4 text-[11px] uppercase tracking-[0.05em] text-[var(--text-muted)]"
              style={{ borderColor: "var(--border)" }}
            >
              Average: <span style={{ color: "var(--accent-ink)" }}>{formatMs(avgLatency)}</span>
            </li>
          </ul>
        )}
      </div>
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex items-center justify-between gap-4 border-t py-4 first:border-t-0" style={{ borderColor: "var(--border)" }}>
      <dt className="mono text-[11px] uppercase tracking-[0.06em] text-[var(--text-muted)]">{k}</dt>
      <dd className="mono text-right text-[12px] text-[var(--text)]">{v}</dd>
    </div>
  );
}
