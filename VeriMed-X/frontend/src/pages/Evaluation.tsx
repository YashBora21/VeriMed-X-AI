// Evaluation — 4 KPI cards, donut (verdict distribution), bar chart
// (confidence by verdict), horizontal bar (top sources), safety miss.

import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertTriangle, ShieldCheck } from "lucide-react";
import { useMetrics } from "@/hooks/useApi";
import { VERDICT_COLORS, type VerdictKey } from "@/constants/colors";
import { pct } from "@/lib/utils";

export function EvaluationPage() {
  const { data, isLoading, isError, error } = useMetrics();

  if (isLoading) return <div className="card p-6 text-sm text-slate-500">Loading metrics…</div>;
  if (isError)   return <div className="card p-6 text-sm text-red-700">Failed: {(error as Error).message}</div>;
  if (!data)     return null;

  const totalClaims     = data.total_claims;
  const totalSessions   = data.total_sessions;
  const missRate        = data.safety_miss.miss_rate_pct;
  const meanConf        = data.confidence_by_verdict.length
    ? data.confidence_by_verdict.reduce((acc, x) => acc + x.mean_confidence * x.n, 0)
      / Math.max(1, data.confidence_by_verdict.reduce((acc, x) => acc + x.n, 0))
    : 0;

  const verdictDonut = data.verdict_distribution.map((v) => ({
    name:  v.verdict,
    value: v.count,
    pct:   v.pct,
    color: VERDICT_COLORS[v.verdict as VerdictKey]?.badge ?? "#94a3b8",
  }));

  const confByVerdict = data.confidence_by_verdict.map((x) => ({
    verdict: x.verdict,
    mean:    x.mean_confidence,
    color:   VERDICT_COLORS[x.verdict as VerdictKey]?.badge ?? "#94a3b8",
  }));

  return (
    <div className="space-y-6">
      {/* KPIs */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <Kpi label="Total claims"       value={totalClaims.toLocaleString()} />
        <Kpi label="Total sessions"     value={totalSessions.toLocaleString()} />
        <Kpi
          label="Safety miss rate"
          value={missRate == null ? "—" : pct(missRate, 1)}
          tone={missRate == null ? "neutral" : missRate > 10 ? "bad" : missRate > 5 ? "warn" : "good"}
        />
        <Kpi label="Mean confidence"    value={pct(meanConf, 1)} />
      </div>

      {/* Donut + Bar */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Verdict distribution</h3>
          {verdictDonut.every((d) => d.value === 0) ? (
            <EmptyChart msg="No claims yet — run a query to populate metrics." />
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={verdictDonut}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={60}
                    outerRadius={100}
                    paddingAngle={2}
                  >
                    {verdictDonut.map((d, i) => <Cell key={i} fill={d.color} />)}
                  </Pie>
                  <Tooltip formatter={(v: number, _n, p) => [`${v} (${(p.payload as { pct: number }).pct}%)`, (p.payload as { name: string }).name]} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
          <div className="mt-3 flex flex-wrap gap-3 text-xs">
            {verdictDonut.map((d) => (
              <div key={d.name} className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full" style={{ background: d.color }} />
                <span className="text-slate-600">{d.name}</span>
                <span className="text-slate-400">({d.value})</span>
              </div>
            ))}
          </div>
        </div>

        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Mean confidence by verdict</h3>
          {confByVerdict.length === 0 ? (
            <EmptyChart msg="No confidence data yet." />
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={confByVerdict} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="verdict" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v: number) => pct(v, 2)} />
                  <Bar dataKey="mean" radius={[6, 6, 0, 0]}>
                    {confByVerdict.map((d, i) => <Cell key={i} fill={d.color} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Top sources — horizontal bar */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-800 mb-3">Top retrieved sources</h3>
        {data.top_sources.length === 0 ? (
          <EmptyChart msg="No source data yet." />
        ) : (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data.top_sources}
                layout="vertical"
                margin={{ top: 10, right: 30, left: 80, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="source_name" tick={{ fontSize: 11 }} width={140} />
                <Tooltip
                  formatter={(v: number, _n, p) => {
                    const auth = (p.payload as { mean_authority: number }).mean_authority;
                    return [`${v} retrievals · ${pct(auth)} authority`, "Source"];
                  }}
                />
                <Bar dataKey="retrieval_count" fill="#2563eb" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Safety miss */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-800 mb-3 flex items-center gap-2">
          <ShieldCheck size={16} className="text-blue-600" /> Safety miss analysis
        </h3>
        <p className="text-sm text-slate-600">
          Priority claims (dosage, contraindication, interaction) that have no supporting evidence
          are counted as <span className="font-semibold">safety misses</span> — the system must
          flag them, not just classify as INSUFFICIENT.
        </p>
        <div className="mt-4 grid grid-cols-1 sm:grid-cols-3 gap-3">
          <Mini label="Priority claims"   value={data.safety_miss.total_priority_claims.toString()} />
          <Mini label="Safety misses"     value={data.safety_miss.safety_misses.toString()} />
          <Mini
            label="Miss rate"
            value={missRate == null ? "—" : pct(missRate, 1)}
            tone={missRate == null ? "neutral" : missRate > 10 ? "bad" : missRate > 5 ? "warn" : "good"}
          />
        </div>
        {missRate != null && missRate > 5 && (
          <div className="mt-4 flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-800">
            <AlertTriangle size={16} className="shrink-0 mt-0.5" />
            <p>
              Safety miss rate is above the 5% comfort threshold. Review the
              contradiction / no-evidence cases in the Session History page.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

function Kpi({ label, value, tone }: { label: string; value: string; tone?: "good" | "warn" | "bad" | "neutral" }) {
  const toneClass = {
    good: "text-emerald-700",
    warn: "text-amber-700",
    bad:  "text-red-700",
    neutral: "text-slate-900",
  }[tone ?? "neutral"];
  return (
    <div className="card p-4">
      <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wide">{label}</p>
      <p className={`text-2xl font-bold mt-1 ${toneClass}`}>{value}</p>
    </div>
  );
}

function Mini({ label, value, tone }: { label: string; value: string; tone?: "good" | "warn" | "bad" | "neutral" }) {
  const toneClass = {
    good: "text-emerald-700",
    warn: "text-amber-700",
    bad:  "text-red-700",
    neutral: "text-slate-700",
  }[tone ?? "neutral"];
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
      <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wide">{label}</p>
      <p className={`text-xl font-bold mt-0.5 ${toneClass}`}>{value}</p>
    </div>
  );
}

function EmptyChart({ msg }: { msg: string }) {
  return <div className="h-72 flex items-center justify-center text-sm text-slate-400 italic">{msg}</div>;
}
