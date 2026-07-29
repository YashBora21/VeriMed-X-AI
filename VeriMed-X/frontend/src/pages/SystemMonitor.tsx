// SystemMonitor — live health (auto-refresh 30s) + version + service status.

import { useMemo } from "react";
import { Activity, CheckCircle2, Cpu, Database, Server, XCircle } from "lucide-react";
import { useHealth, useSessions } from "@/hooks/useApi";
import { formatMs } from "@/lib/utils";

type ServiceStatus = "ok" | "degraded" | "down" | "unknown";

const SERVICE_DOT: Record<ServiceStatus, { color: string; label: string }> = {
  ok:       { color: "#16a34a", label: "Online" },
  degraded: { color: "#d97706", label: "Degraded" },
  down:     { color: "#dc2626", label: "Offline" },
  unknown:  { color: "#94a3b8", label: "Unknown" },
};

const STATUS_ICON = (s: ServiceStatus) =>
  s === "ok" ? <CheckCircle2 size={14} className="text-emerald-600" /> :
  s === "down" ? <XCircle size={14} className="text-red-600" /> :
  <Activity size={14} className="text-amber-600" />;

export function SystemMonitorPage() {
  const { data: health, isLoading: healthLoading, isError: healthError } = useHealth(15_000);
  const { data: sessions }                          = useSessions(5, 0);

  const services: Array<{ name: string; status: ServiceStatus; note: string; icon: React.ReactNode }> = useMemo(() => {
    if (!health) return [];
    return [
      { name: "LangGraph pipeline", status: health.pipeline_loaded ? "ok" : "down",
        note: health.pipeline_loaded ? "4-agent graph loaded" : "Pipeline not initialised", icon: <Cpu size={16} /> },
      { name: "DeBERTa NLI model",  status: health.pipeline_loaded ? "ok" : "down",
        note: "DeBERTa-v3-base-mnli-fever-anli",                                 icon: <Cpu size={16} /> },
      { name: "FAISS vector store", status: health.pipeline_loaded ? "ok" : "down",
        note: "all-MiniLM-L6-v2 embeddings",                                     icon: <Database size={16} /> },
      { name: "PostgreSQL ledger",  status: health.database_connected ? "ok" : "degraded",
        note: health.database_connected ? "pgvector + IVFFlat connected" : "Database not connected", icon: <Database size={16} /> },
      { name: "Groq LLM API",       status: health.pipeline_loaded ? "ok" : "down",
        note: "Synthesizer LLM endpoint",                                        icon: <Server size={16} /> },
    ];
  }, [health]);

  const overall: ServiceStatus =
    healthError           ? "down" :
    health?.status === "ok"        ? "ok" :
    health?.status === "degraded"  ? "degraded" :
    health?.status === "error"     ? "down" :
                                     "unknown";

  const recent = sessions?.sessions.slice(0, 5) ?? [];
  const avgLatency = recent.length
    ? recent.reduce((acc, s) => acc + s.processing_time_ms, 0) / recent.length
    : 0;
  const maxLatency = recent.reduce((m, s) => Math.max(m, s.processing_time_ms), 0);

  return (
    <div className="space-y-6">
      {/* Top status banner */}
      <div className="card p-5 flex items-center justify-between flex-wrap gap-3">
        <div>
          <p className="text-xs font-semibold text-slate-500 uppercase tracking-wide">System health</p>
          <p className="text-2xl font-bold text-slate-900 mt-1 flex items-center gap-2">
            <span className="w-3 h-3 rounded-full" style={{ background: SERVICE_DOT[overall].color }} />
            {SERVICE_DOT[overall].label}
          </p>
        </div>
        <p className="text-xs text-slate-500">Auto-refresh every 15 s</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Service status */}
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Service status</h3>
          {healthLoading ? (
            <p className="text-sm text-slate-500">Loading…</p>
          ) : (
            <ul className="space-y-2.5">
              {services.map((s) => {
                const dot = SERVICE_DOT[s.status];
                return (
                  <li key={s.name} className="flex items-center gap-3">
                    <span className="w-7 h-7 rounded-lg bg-slate-100 flex items-center justify-center text-slate-500">
                      {s.icon}
                    </span>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-semibold text-slate-800 flex items-center gap-2">
                        {STATUS_ICON(s.status)} {s.name}
                      </p>
                      <p className="text-xs text-slate-500">{s.note}</p>
                    </div>
                    <span className="text-xs font-semibold" style={{ color: dot.color }}>● {dot.label}</span>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* Version info */}
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Version info</h3>
          <dl className="text-sm divide-y divide-slate-100">
            <Row k="VeriMed-X"          v={health?.version ?? "—"} />
            <Row k="LangGraph"          v="0.1.19" />
            <Row k="Verifier"           v="DeBERTa-v3-base-mnli-fever-anli" />
            <Row k="Embedder"           v="all-MiniLM-L6-v2" />
            <Row k="PostgreSQL"         v={health?.database_connected ? "connected" : "disconnected"} />
          </dl>
        </div>
      </div>

      {/* Latency */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-800 mb-3">Recent latency (last 5 sessions)</h3>
        {recent.length === 0 ? (
          <p className="text-sm text-slate-500 italic">No sessions yet — latency will appear after the first query.</p>
        ) : (
          <ul className="space-y-2.5">
            {recent.map((s, i) => {
              const widthPct = maxLatency > 0 ? (s.processing_time_ms / maxLatency) * 100 : 0;
              return (
                <li key={s.session_id} className="flex items-center gap-3 text-xs">
                  <span className="w-20 text-slate-500 shrink-0">Session {i + 1}</span>
                  <span className="w-24 text-slate-700 font-mono shrink-0">{formatMs(s.processing_time_ms)}</span>
                  <div className="flex-1 h-2 rounded-full bg-slate-100 overflow-hidden">
                    <div className="h-full rounded-full bg-blue-500" style={{ width: `${widthPct}%` }} />
                  </div>
                </li>
              );
            })}
            <li className="text-xs text-slate-500 pt-1 border-t border-slate-100">
              Average: <span className="font-mono font-semibold text-slate-700">{formatMs(avgLatency)}</span>
            </li>
          </ul>
        )}
      </div>
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="py-2 flex items-center justify-between">
      <dt className="text-xs font-semibold text-slate-500 uppercase tracking-wide">{k}</dt>
      <dd className="text-sm text-slate-800 font-mono">{v}</dd>
    </div>
  );
}
