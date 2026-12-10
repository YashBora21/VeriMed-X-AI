// Evaluation — KPI grid, verdict distribution donut, confidence bars,
// top retrieved sources and safety-miss analysis.

import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertTriangle, ShieldCheck } from "lucide-react";
import { useMetrics } from "@/hooks/useApi";
import { VERDICT_COLORS, type VerdictKey } from "@/constants/colors";
import { pct } from "@/lib/utils";

export function EvaluationPage() {
  const { data, isLoading, isError, error } = useMetrics();

  if (isLoading) {
    return <div className="card p-6 text-[13px] text-[var(--text-muted)]">Loading metrics…</div>;
  }
  if (isError) {
    return (
      <div className="card p-6 text-[13px]" style={{ borderColor: "var(--danger)", color: "var(--danger)" }}>
        Failed: {(error as Error).message}
      </div>
    );
  }
  if (!data) return null;

  const totalClaims = data.total_claims;
  const totalSessions = data.total_sessions;
  const missRate = data.safety_miss.miss_rate_pct;
  const meanConf = data.confidence_by_verdict.length
    ? data.confidence_by_verdict.reduce((acc, x) => acc + x.mean_confidence * x.n, 0)
      / Math.max(1, data.confidence_by_verdict.reduce((acc, x) => acc + x.n, 0))
    : 0;

  const verdictDonut = data.verdict_distribution.map((v) => ({
    name: v.verdict,
    value: v.count,
    pct: v.pct,
    color: VERDICT_COLORS[v.verdict as VerdictKey]?.badge ?? "var(--text-muted)",
  }));

  const confByVerdict = data.confidence_by_verdict.map((x) => ({
    verdict: x.verdict,
    mean: x.mean_confidence,
    color: VERDICT_COLORS[x.verdict as VerdictKey]?.badge ?? "var(--text-muted)",
  }));

  const tooltipStyle = {
    backgroundColor: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: 0,
    color: "var(--text)",
    fontSize: 12,
    fontFamily: "var(--font-mono)",
  };

  return (
    <div className="space-y-10">
      {/* KPIs */}
      <div
        className="grid grid-cols-2 gap-px border lg:grid-cols-4"
        style={{ background: "var(--border)", borderColor: "var(--border)" }}
      >
        <Kpi label="Total claims" value={totalClaims.toLocaleString()} />
        <Kpi label="Total sessions" value={totalSessions.toLocaleString()} />
        <Kpi
          label="Safety miss rate"
          value={missRate == null ? "—" : pct(missRate, 1)}
          tone={missRate == null ? "neutral" : missRate > 10 ? "bad" : missRate > 5 ? "warn" : "good"}
        />
        <Kpi label="Mean confidence" value={pct(meanConf, 1)} />
      </div>

      {/* Donut + Bar */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="card p-6">
          <h3 className="text-[15px] font-medium text-[var(--text-strong)]">Verdict distribution</h3>
          {verdictDonut.every((d) => d.value === 0) ? (
            <EmptyChart msg="No claims yet — run a query to populate metrics." />
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie data={verdictDonut} dataKey="value" nameKey="name" innerRadius={60} outerRadius={100} paddingAngle={2}>
                    {verdictDonut.map((d, i) => <Cell key={i} fill={d.color} />)}
                  </Pie>
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(v: number, _n, p) => [`${v} (${(p.payload as { pct: number }).pct}%)`, (p.payload as { name: string }).name]}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
          <div className="mt-4 flex flex-wrap gap-4 border-t pt-4" style={{ borderColor: "var(--border)" }}>
            {verdictDonut.map((d) => (
              <div key={d.name} className="flex items-center gap-2">
                <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: d.color }} />
                <span className="mono text-[11px] text-[var(--text)]">{d.name}</span>
                <span className="mono text-[11px] text-[var(--text-muted)]">({d.value})</span>
              </div>
            ))}
          </div>
        </div>

        <div className="card p-6">
          <h3 className="text-[15px] font-medium text-[var(--text-strong)]">Mean confidence by verdict</h3>
          {confByVerdict.length === 0 ? (
            <EmptyChart msg="No confidence data yet." />
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={confByVerdict} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis dataKey="verdict" tick={{ fontSize: 10, fill: "var(--text-muted)" }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "var(--text-muted)" }} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => pct(v, 2)} />
                  <Bar dataKey="mean" radius={[0, 0, 0, 0]}>
                    {confByVerdict.map((d, i) => <Cell key={i} fill={d.color} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Top sources */}
      <div className="card p-6">
        <h3 className="text-[15px] font-medium text-[var(--text-strong)]">Top retrieved sources</h3>
        {data.top_sources.length === 0 ? (
          <EmptyChart msg="No source data yet." />
        ) : (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.top_sources} layout="vertical" margin={{ top: 10, right: 30, left: 80, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis type="number" tick={{ fontSize: 10, fill: "var(--text-muted)" }} />
                <YAxis type="category" dataKey="source_name" tick={{ fontSize: 10, fill: "var(--text)" }} width={140} />
                <Tooltip
                  contentStyle={tooltipStyle}
                  formatter={(v: number, _n, p) => {
                    const auth = (p.payload as { mean_authority: number }).mean_authority;
                    return [`${v} retrievals · ${pct(auth)} authority`, "Source"];
                  }}
                />
                <Bar dataKey="retrieval_count" fill="var(--accent)" radius={[0, 0, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Safety miss */}
      <div className="card p-6">
        <h3 className="flex items-center gap-2 text-[15px] font-medium text-[var(--text-strong)]">
          <ShieldCheck size={18} style={{ color: "var(--accent-ink)" }} /> Safety miss analysis
        </h3>
        <p className="mt-3 max-w-3xl text-[14px] leading-relaxed text-[var(--text-muted)]">
          Priority claims (dosage, contraindication, interaction) that have no supporting evidence
          are counted as <span className="font-medium text-[var(--text)]">safety misses</span> — the system must
          flag them, not just classify as INSUFFICIENT.
        </p>
        <div
          className="mt-6 grid grid-cols-1 gap-px border sm:grid-cols-3"
          style={{ background: "var(--border)", borderColor: "var(--border)" }}
        >
          <Mini label="Priority claims" value={data.safety_miss.total_priority_claims.toString()} />
          <Mini label="Safety misses" value={data.safety_miss.safety_misses.toString()} />
          <Mini
            label="Miss rate"
            value={missRate == null ? "—" : pct(missRate, 1)}
            tone={missRate == null ? "neutral" : missRate > 10 ? "bad" : missRate > 5 ? "warn" : "good"}
          />
        </div>
        {missRate != null && missRate > 5 && (
          <div className="mt-6 flex items-start gap-3 border-l-2 p-4 text-[13px] text-[var(--text)]" style={{ borderColor: "var(--warn)", background: "var(--surface-2)" }}>
            <AlertTriangle size={16} className="mt-0.5 shrink-0" style={{ color: "var(--warn)" }} />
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
  const color = {
    good: "var(--success)",
    warn: "var(--warn)",
    bad: "var(--danger)",
    neutral: "var(--text-strong)",
  }[tone ?? "neutral"];
  return (
    <div className="bg-[var(--surface)] p-6">
      <p className="eyebrow">{label}</p>
      <p className="metric-value mt-2" style={{ color }}>{value}</p>
    </div>
  );
}

function Mini({ label, value, tone }: { label: string; value: string; tone?: "good" | "warn" | "bad" | "neutral" }) {
  const color = {
    good: "var(--success)",
    warn: "var(--warn)",
    bad: "var(--danger)",
    neutral: "var(--text-strong)",
  }[tone ?? "neutral"];
  return (
    <div className="bg-[var(--surface)] p-5">
      <p className="eyebrow">{label}</p>
      <p className="mono mt-2 text-[26px] font-medium tracking-tight" style={{ color }}>{value}</p>
    </div>
  );
}

function EmptyChart({ msg }: { msg: string }) {
  return <div className="flex h-72 items-center justify-center text-[13px] text-[var(--text-muted)]">{msg}</div>;
}
