// Dashboard — landing page with quick stats and 2x3 module card grid.

import { Link } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Database,
  History,
  Search,
  Stethoscope,
  type LucideIcon,
} from "lucide-react";
import { useHealth, useMetrics } from "@/hooks/useApi";
import { pct } from "@/lib/utils";

const MODULES: Array<{
  to: string;
  title: string;
  desc: string;
  icon: LucideIcon;
  accent: string;
}> = [
  { to: "/query",      title: "Medical Query",   desc: "Ask and verify any medical question with per-claim NLI checks.",
    icon: Stethoscope, accent: "from-blue-500 to-blue-700" },
  { to: "/claims",     title: "Claim Explorer",  desc: "Search all verified claims across every session in the ledger.",
    icon: Search,       accent: "from-violet-500 to-violet-700" },
  { to: "/evaluation", title: "Evaluation",      desc: "Faithfulness, safety miss rate, and confidence by verdict.",
    icon: BarChart3,    accent: "from-emerald-500 to-emerald-700" },
  { to: "/history",    title: "Session History", desc: "Re-open any past query — conflicts, claims, and processing time.",
    icon: History,      accent: "from-amber-500 to-amber-700" },
  { to: "/sources",    title: "Source Explorer", desc: "PubMed, WHO, ICMR — authority tiers and retrieval frequencies.",
    icon: Database,     accent: "from-teal-500 to-teal-700" },
  { to: "/system",     title: "System Monitor",  desc: "Live pipeline, DeBERTa, FAISS, PostgreSQL, and Groq API health.",
    icon: Activity,     accent: "from-rose-500 to-rose-700" },
];

function meanConfidence(metrics: ReturnType<typeof useMetrics>["data"]): number {
  if (!metrics) return 0;
  const total = metrics.confidence_by_verdict.reduce((acc, x) => acc + x.n, 0);
  if (total === 0) return 0;
  const weighted = metrics.confidence_by_verdict.reduce(
    (acc, x) => acc + x.mean_confidence * x.n, 0,
  );
  return weighted / total;
}

export function DashboardPage() {
  const { data: metrics } = useMetrics();
  const { data: health }  = useHealth();
  const avgConf = meanConfidence(metrics);

  return (
    <div className="space-y-8">
      <div className="card p-6 bg-gradient-to-br from-brand-700 to-brand-500 text-white">
        <h2 className="text-2xl font-semibold tracking-tight">VeriMed-X</h2>
        <p className="text-sm text-slate-200 mt-1 max-w-2xl">
          Trustworthy multi-agent medical literature verification. Every claim is
          decomposed, retrieved, and verified against PubMed, WHO, and ICMR
          sources — with an explicit conflict resolution layer.
        </p>
        <div className="mt-4 inline-flex items-center gap-2 text-xs font-semibold">
          <span
            className="w-2 h-2 rounded-full"
            style={{ background: health?.status === "ok" ? "#4ade80" : "#facc15" }}
          />
          <span>System: {health?.status ?? "checking…"}</span>
        </div>
      </div>

      <section>
        <h3 className="text-sm font-semibold text-slate-500 uppercase tracking-wide mb-3">
          Quick stats
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <StatCard label="Total claims"        value={metrics?.total_claims  ?? 0} />
          <StatCard label="Total sessions"      value={metrics?.total_sessions ?? 0} />
          <StatCard label="Average confidence"  value={pct(avgConf, 1)} />
        </div>
      </section>

      <section>
        <h3 className="text-sm font-semibold text-slate-500 uppercase tracking-wide mb-3">
          Modules
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {MODULES.map((m) => {
            const Icon = m.icon;
            return (
              <Link
                key={m.to}
                to={m.to}
                className="card card-hover p-5 group flex flex-col"
              >
                <div className={`w-10 h-10 rounded-lg bg-gradient-to-br ${m.accent} text-white flex items-center justify-center mb-3`}>
                  <Icon size={20} />
                </div>
                <h4 className="text-base font-semibold text-slate-900">{m.title}</h4>
                <p className="text-sm text-slate-500 mt-1 flex-1">{m.desc}</p>
                <span className="mt-4 text-sm font-semibold text-blue-600 group-hover:underline">
                  Open →
                </span>
              </Link>
            );
          })}
        </div>
      </section>
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="card p-4">
      <p className="text-xs font-semibold text-slate-500 uppercase tracking-wide">{label}</p>
      <p className="text-2xl font-bold text-slate-900 mt-1">{value}</p>
    </div>
  );
}
