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
    <div className="space-y-12">
      {/* Top status banner */}
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-8 flex items-center justify-between flex-wrap gap-4">
        <div>
          <p className="text-xs font-bold text-[#A1A1AA] uppercase tracking-widest">System health</p>
          <p className="text-4xl md:text-5xl font-bold uppercase tracking-tighter text-[#FAFAFA] mt-2 flex items-center gap-3">
            <span className="w-3.5 h-3.5 shrink-0" style={{ background: SERVICE_DOT[overall].color }} />
            {SERVICE_DOT[overall].label}
          </p>
        </div>
        <p className="text-xs font-bold uppercase tracking-widest text-[#DFE104]">Auto-refresh every 15 s</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
        {/* Service status */}
        <div className="bg-[#09090B] p-8">
          <h3 className="text-xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-6">Service status</h3>
          {healthLoading ? (
            <p className="text-sm font-bold uppercase tracking-widest text-[#A1A1AA]">Loading…</p>
          ) : (
            <ul className="divide-y-2 divide-[#3F3F46] border-t-2 border-[#3F3F46]">
              {services.map((s) => {
                const dot = SERVICE_DOT[s.status];
                return (
                  <li key={s.name} className="flex items-center gap-4 py-4">
                    <span className="w-10 h-10 border-2 border-[#3F3F46] flex items-center justify-center text-[#DFE104] shrink-0">
                      {s.icon}
                    </span>
                    <div className="flex-1 min-w-0">
                      <p className="text-base font-bold uppercase tracking-tight text-[#FAFAFA] flex items-center gap-2">
                        {STATUS_ICON(s.status)} {s.name}
                      </p>
                      <p className="text-sm text-[#A1A1AA]">{s.note}</p>
                    </div>
                    <span className="text-xs font-bold uppercase tracking-widest shrink-0" style={{ color: dot.color }}>
                      ● {dot.label}
                    </span>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* Version info */}
        <div className="bg-[#09090B] p-8">
          <h3 className="text-xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-6">Version info</h3>
          <dl className="text-sm divide-y-2 divide-[#3F3F46] border-t-2 border-[#3F3F46]">
            <Row k="VeriMed-X"          v={health?.version ?? "—"} />
            <Row k="LangGraph"          v="0.1.19" />
            <Row k="Verifier"           v="DeBERTa-v3-base-mnli-fever-anli" />
            <Row k="Embedder"           v="all-MiniLM-L6-v2" />
            <Row k="PostgreSQL"         v={health?.database_connected ? "connected" : "disconnected"} />
          </dl>
        </div>
      </div>

      {/* Latency */}
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-8">
        <h3 className="text-xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-6">
          Recent latency (last 5 sessions)
        </h3>
        {recent.length === 0 ? (
          <p className="text-sm font-bold uppercase tracking-wider text-[#A1A1AA]">
            No sessions yet — latency will appear after the first query.
          </p>
        ) : (
          <ul className="space-y-4">
            {recent.map((s, i) => {
              const widthPct = maxLatency > 0 ? (s.processing_time_ms / maxLatency) * 100 : 0;
              return (
                <li key={s.session_id} className="flex items-center gap-4 text-xs font-bold uppercase tracking-wider">
                  <span className="w-24 text-[#A1A1AA] shrink-0">Session {i + 1}</span>
                  <span className="w-24 text-[#FAFAFA] shrink-0">{formatMs(s.processing_time_ms)}</span>
                  <div className="flex-1 h-3 bg-[#27272A] overflow-hidden">
                    <div className="h-full bg-[#DFE104]" style={{ width: `${widthPct}%` }} />
                  </div>
                </li>
              );
            })}
            <li className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] pt-4 border-t-2 border-[#3F3F46]">
              Average: <span className="text-[#DFE104]">{formatMs(avgLatency)}</span>
            </li>
          </ul>
        )}
      </div>
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="py-4 flex items-center justify-between gap-4">
      <dt className="text-xs font-bold text-[#A1A1AA] uppercase tracking-widest">{k}</dt>
      <dd className="text-sm font-bold text-[#FAFAFA] text-right">{v}</dd>
    </div>
  );
}
